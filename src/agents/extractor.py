"""src/agents/extractor.py

Agente Extractor: nodo de LangGraph que rellena state["extraction"].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from src.agents.evidence import supporting_pages
from src.rag.qa import Answer, answer_question, is_refusal
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.agents.state import GraphState

@dataclass
class SourcedItem:
    """Un dato extraído junto con las páginas que lo respaldan.

    Mismo patrón que Source en rag/qa.py: las páginas no son las que el LLM
    "dice" que citó, sino aquellas cuyo texto contiene de verdad las cifras y
    siglas del dato.

    Guarda `pages` y no una sola página porque una respuesta sintetiza varios
    fragmentos recuperados, que pueden venir de páginas distintas. Citar solo
    la del fragmento más relevante hacía que el informe señalase una página
    que no contenía el dato -- y ahí se cae la promesa de verificabilidad.
    """

    value: str
    pages: tuple[int, ...]

    @property
    def page(self) -> int:
        """Página principal: la primera que respalda el dato.

        Existe para lo que necesita una sola página (una línea de informe, una
        consulta al store). `pages` sigue siendo la verdad.
        """
        return self.pages[0] if self.pages else 0


@dataclass
class ExtractionResult:
    """Los datos que el Extractor consigue sacar del paper.

    Los campos únicos son `None` cuando el paper no reporta ese dato, y las
    listas quedan vacías: esa ausencia es justo lo que evalúa el Agente Rigor.
    """

    paper_id: str

    research_question: SourcedItem | None
    methodology: SourcedItem | None
    dataset: SourcedItem | None
    code_availability: SourcedItem | None
    result_variation: SourcedItem | None
    compute_infrastructure: SourcedItem | None

    metrics: list[SourcedItem] = field(default_factory=list)
    results: list[SourcedItem] = field(default_factory=list)
    hyperparameters: list[SourcedItem] = field(default_factory=list)

    # Grupos cuya respuesta no se pudo trocear por campos. Sin esto, un fallo
    # de formato del modelo produce un informe entero en "no especificado",
    # indistinguible de un paper que no reporta nada -- el mismo fallo
    # silencioso con salida verosímil que ya ha mordido tres veces aquí.
    unparsed_groups: tuple[str, ...] = ()

# Los 9 campos se resuelven en 3 llamadas, no en 9. Se agrupan por afinidad:
# campos que viven en la misma parte de un paper comparten la recuperación.
#
# Medido antes de escribirlo (sin gastar LLM, con evals/retrieval.py): agrupar
# no pierde recuperación — la cobertura de páginas esperadas es 12/13 tanto con
# una consulta por campo como con las tres agrupadas. Lo que sí cambia es el
# coste: el gasto lo dominan los tokens de entrada, y agrupar solo las llamadas
# sin agrupar la recuperación no habría ahorrado nada.
@dataclass(frozen=True)
class FieldGroup:
    """Un puñado de campos que se resuelven con una sola consulta."""

    name: str
    fields: tuple[str, ...]
    question: str


GROUPS = (
    FieldGroup(
        name="planteamiento",
        fields=("research_question", "methodology"),
        question=(
            "¿Cuál es la pregunta de investigación principal del paper y qué "
            "metodología o enfoque técnico propone para responderla?"
        ),
    ),
    FieldGroup(
        name="experimentos",
        fields=("dataset", "metrics", "results"),
        question=(
            "¿Qué datasets usa el paper, qué métricas de evaluación reporta y con "
            "qué valores, y cuáles son sus resultados o conclusiones principales?"
        ),
    ),
    FieldGroup(
        name="reproducibilidad",
        fields=("code_availability", "result_variation", "compute_infrastructure", "hyperparameters"),
        question=(
            "¿El paper indica si el código está disponible públicamente, qué "
            "hiperparámetros usa (learning rate, batch size, épocas), en qué "
            "infraestructura de cómputo se entrenó, y reporta desviación estándar "
            "o intervalos de confianza en sus resultados?"
        ),
    ),
)

# Etiqueta con la que el modelo separa cada campo en su respuesta. Se usan los
# nombres internos y no algo legible porque solo los lee el parser, y así no
# hay que mantener dos vocabularios en paralelo.
_LABEL = "### "

# Frase exacta que se le pide para los campos ausentes. Cae dentro de los
# marcadores de `is_refusal`, así que se descarta por el mismo camino que
# cualquier otra negativa: no hace falta un caso especial.
_MISSING = "No se menciona en el paper."

_GROUP_PROMPT = f"""Responde usando únicamente el contexto proporcionado.

Te pido varios apartados a la vez. Escribe cada uno empezando por su etiqueta
exacta en una línea propia, en este formato:

{_LABEL}nombre_del_apartado
respuesta

Reglas:
- Usa exactamente las etiquetas que se te piden, sin traducirlas ni cambiarlas.
- Responde a todos los apartados, en el orden pedido.
- Si el contexto no contiene la información de un apartado, escribe justo
  "{_MISSING}" y pasa al siguiente. No inventes ni deduzcas.
- Sé conciso: unas pocas frases por apartado.
"""


def _group_question(group: FieldGroup) -> str:
    """Pregunta que se manda al LLM, con los apartados que debe rellenar."""
    apartados = "\n".join(f"{_LABEL}{campo}" for campo in group.fields)
    return f"{group.question}\n\nApartados a rellenar, en este orden:\n{apartados}"


def split_by_field(answer_text: str, fields: tuple[str, ...]) -> dict[str, str]:
    """Reparte una respuesta agrupada en el texto de cada campo.

    Devuelve solo los campos que el modelo llegó a etiquetar. Un campo que
    falte se trata como ausente, no como error: el resto de la extracción no
    tiene por qué caerse porque el modelo se saltara un apartado.

    RIESGO CONOCIDO: si el modelo dejara de seguir el formato por completo,
    esto devolvería vacío y el informe saldría entero en "no especificado" --
    indistinguible de un paper que no reporta nada. Es el mismo modo de fallo
    silencioso que ya ha mordido tres veces en este proyecto. El arreglo de
    fondo es salida estructurada validada (Sprint 5), donde el formato deja de
    ser una petición en prosa y pasa a ser un esquema que se valida.
    Mientras tanto, `run_extractor` registra en `unparsed_groups` los grupos
    que no dejaron ni un campo, y el CLI lo enseña: el fallo será visible en
    vez de disfrazarse de paper sin información.
    """
    trozos: dict[str, str] = {}
    campo_actual: str | None = None
    lineas_actuales: list[str] = []

    def _cerrar() -> None:
        """Guarda el campo que se estaba leyendo antes de pasar al siguiente."""
        if campo_actual is not None:
            trozos[campo_actual] = "\n".join(lineas_actuales).strip()

    for linea in answer_text.splitlines():
        etiqueta = linea.strip().lstrip("#").strip().lower() if linea.strip().startswith(_LABEL.strip()) else None
        if etiqueta in fields:
            _cerrar()
            campo_actual, lineas_actuales = etiqueta, []
        elif campo_actual is not None:
            lineas_actuales.append(linea)

    _cerrar()
    return {campo: texto for campo, texto in trozos.items() if texto}


def _extract_group(
    group: FieldGroup, paper_id: str, store, llm
) -> tuple[dict[str, SourcedItem | None], bool]:
    """Resuelve todos los campos de un grupo con una sola llamada al LLM.

    Devuelve los campos y si la respuesta se pudo trocear. Cada campo conserva
    su propia cita: el troceo devuelve su texto por separado y las páginas se
    calculan sobre ese texto, no sobre la respuesta entera. Así un dato de la
    página 7 no hereda la cita de otro de la 5.
    """
    answer = answer_question(
        _group_question(group),
        paper_id=paper_id,
        store=store,
        llm=llm,
        system_prompt=_GROUP_PROMPT,
    )

    trozos = split_by_field(answer.answer, group.fields)
    # Un grupo sin ninguna etiqueta reconocible, pero con respuesta y sin ser
    # una negativa, es un fallo de formato -- no un paper que calla. La
    # distinción importa: lo segundo es información, lo primero es un error
    # que hay que enseñar.
    formato_roto = (
        not trozos and bool(answer.sources) and not is_refusal(answer.answer)
    )

    resultados: dict[str, SourcedItem | None] = {}
    for campo in group.fields:
        texto = trozos.get(campo)
        if texto is None:
            resultados[campo] = None
            continue
        por_campo = Answer(question=campo, answer=texto, sources=answer.sources)
        resultados[campo] = _first_source(por_campo, store, paper_id)
    return resultados, not formato_roto


def _first_source(answer: Answer, vector_store=None, paper_id: str = "") -> SourcedItem | None:
    """Convierte una Answer de qa.py en un SourcedItem.

    Si no hay fuentes -- caso NO_CONTEXT_MESSAGE, ver qa.py -- no hay nada que
    extraer: None. Una negativa explícita del modelo se trata igual.

    Con `vector_store` se comprueba cuáles de las páginas recuperadas contienen
    de verdad las cifras y siglas de la respuesta, y se citan esas. Sin él, o
    cuando la respuesta es prosa sin nada comprobable, se cae al criterio
    anterior: la página del fragmento más relevante, que es la mejor conjetura
    disponible.
    """
    if not answer.sources:
        return None
    if is_refusal(answer.answer):
        return None

    principal = (answer.sources[0].page,)
    if vector_store is None:
        return SourcedItem(value=answer.answer, pages=principal)

    candidatas = sorted({source.page for source in answer.sources})
    texto_por_pagina = _page_texts(vector_store, paper_id, candidatas)
    respaldan = supporting_pages(answer.answer, texto_por_pagina)

    return SourcedItem(value=answer.answer, pages=respaldan or principal)


def _page_texts(vector_store, paper_id: str, pages: list[int]) -> dict[int, str]:
    """Texto completo de cada página, agrupando sus fragmentos.

    Se relee del store en vez de usar `answer.sources` porque allí el texto
    viene recortado a un extracto de 180 caracteres, y una cifra puede quedar
    fuera del recorte. Es una consulta por metadatos: ni embeddings ni LLM.
    """
    textos: dict[int, str] = {}
    for chunk in vector_store.get_by_pages(paper_id, pages):
        textos[chunk.page] = textos.get(chunk.page, "") + "\n" + chunk.text
    return textos


def run_extractor(state: GraphState, vector_store, llm) -> dict:
    """Primer nodo del grafo: extrae los 9 campos en 3 llamadas al LLM.

    Antes era una consulta por campo. Se agruparon tras medir que no cuesta
    recuperación (ver el comentario de GROUPS) y sí ahorra dos tercios del
    gasto -- que con la cuota del tier gratuito no es un detalle: una tanda de
    evaluación la agotaba.
    """
    paper_id = state["paper_id"]

    campos: dict[str, SourcedItem | None] = {}
    sin_trocear: list[str] = []
    for group in GROUPS:
        resultados, ok = _extract_group(group, paper_id, vector_store, llm)
        campos.update(resultados)
        if not ok:
            sin_trocear.append(group.name)

    def lista(campo: str) -> list[SourcedItem]:
        """Los campos de lista guardan un solo elemento por ahora."""
        item = campos.get(campo)
        return [item] if item else []

    extraction = ExtractionResult(
        paper_id=paper_id,
        research_question=campos.get("research_question"),
        methodology=campos.get("methodology"),
        dataset=campos.get("dataset"),
        code_availability=campos.get("code_availability"),
        result_variation=campos.get("result_variation"),
        compute_infrastructure=campos.get("compute_infrastructure"),
        metrics=lista("metrics"),
        results=lista("results"),
        hyperparameters=lista("hyperparameters"),
        unparsed_groups=tuple(sin_trocear),
    )

    return {"extraction": extraction}
