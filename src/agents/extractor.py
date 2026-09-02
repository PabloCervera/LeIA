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

# Una pregunta fija por cada campo único. Vive aquí (no en config.py) porque
# es un detalle de implementación de este agente concreto, no una variable
# de entorno ni una ruta.
_QUESTIONS = {
    "research_question": "¿Cuál es la pregunta de investigación principal del paper?",
    "methodology": "¿Qué metodología o enfoque técnico utiliza el paper?",
    "dataset": "¿Qué dataset o datos utiliza el paper para sus experimentos?",
    "code_availability": "¿El paper menciona si el código está disponible públicamente, por ejemplo en un repositorio? Si no lo menciona, indícalo.",
    "result_variation": "¿Los resultados se reportan con desviación estándar, error bars o intervalos de confianza, o como un único número sin variación?",
    "compute_infrastructure": "¿Qué infraestructura de cómputo (GPU, CPU, cluster) se usó para los experimentos, si se menciona?",
}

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


def _extract_single_fields(paper_id: str, store, llm) -> dict[str, SourcedItem | None]:
    """Lanza una pregunta por cada campo único (research_question, methodology, dataset)."""
    results: dict[str, SourcedItem | None] = {}
    for field_name, question in _QUESTIONS.items():
        answer = answer_question(question, paper_id=paper_id, store=store, llm=llm)
        results[field_name] = _first_source(answer, store, paper_id)
    return results


def _extract_metrics(paper_id: str, store, llm) -> list[SourcedItem]:
    """Pregunta por métricas. TODO: por ahora una sola pregunta agregada;
    pendiente de decidir si conviene trocear en varias preguntas más
    específicas si la calidad de extracción no es suficiente."""
    answer = answer_question(
        "¿Qué métricas de evaluación reporta el paper y con qué valores?",
        paper_id=paper_id, store=store, llm=llm,
    )
    item = _first_source(answer, store, paper_id)
    return [item] if item else []


def _extract_results(paper_id: str, store, llm) -> list[SourcedItem]:
    """Igual que _extract_metrics pero para resultados/conclusiones. TODO:
    mismo pendiente de decidir sobre trocear en varias preguntas."""
    answer = answer_question(
        "¿Cuáles son los resultados o conclusiones principales del paper?",
        paper_id=paper_id, store=store, llm=llm,
    )
    item = _first_source(answer, store, paper_id)
    return [item] if item else []

def _extract_hyperparameters(paper_id: str, store, llm) -> list[SourcedItem]:
    """TODO: mismo pendiente que metrics/results — una sola pregunta agregada
    por ahora, pendiente de decidir si conviene trocear."""
    answer = answer_question(
        "¿Qué hiperparámetros usa el paper (learning rate, batch size, épocas, etc.) y con qué valores?",
        paper_id=paper_id, store=store, llm=llm,
    )
    item = _first_source(answer, store, paper_id)
    return [item] if item else []

def run_extractor(state: GraphState, vector_store, llm) -> dict:
    """Primer nodo del grafo: lanza una consulta al RAG por cada campo.

    Son 9 consultas, no una agregada, para que cada dato traiga su propia
    página de origen. `vector_store`/`llm` llegan por `partial`, no por estado.
    """
    paper_id = state["paper_id"]

    single_fields = _extract_single_fields(paper_id, vector_store, llm)
    metrics = _extract_metrics(paper_id, vector_store, llm)
    results = _extract_results(paper_id, vector_store, llm)
    hyperparameters = _extract_hyperparameters(paper_id, vector_store, llm)

    extraction = ExtractionResult(
        paper_id=paper_id,
        research_question=single_fields["research_question"],
        methodology=single_fields["methodology"],
        dataset=single_fields["dataset"],
        code_availability=single_fields["code_availability"],
        result_variation=single_fields["result_variation"],
        compute_infrastructure=single_fields["compute_infrastructure"],
        metrics=metrics,
        results=results,
        hyperparameters=hyperparameters,
    )

    return {"extraction": extraction}
