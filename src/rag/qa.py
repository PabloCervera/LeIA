"""Corazón del RAG: recupera los fragmentos relevantes de un paper, se los da
al LLM como único contexto permitido y devuelve la respuesta con las páginas
de las que salió. Los agentes del Sprint 2 se apoyan en esto, no lo sustituyen.
"""
import re
from dataclasses import dataclass

from src.agents.evidence import appears_in, extract_checkable
from src.llm.groq_client import GroqClient
from src.vectorstore.chroma_store import DEFAULT_TOP_K, ChromaStore, RetrievedChunk

SYSTEM_PROMPT = """Responde a la pregunta usando únicamente el contexto proporcionado.
Si la respuesta no aparece en el contexto, di que no tienes suficiente información.
Indica siempre la fuente de la respuesta con el número de página.
"""

# El idioma de la respuesta NO está fijado en el prompt, a propósito.
#
# Se probó añadir "Responde siempre en español" y empeora lo medido. Sobre el
# dataset dorado (16 casos, preguntas en español): 13/16 -> 11/16 casos, 2 -> 3
# negativas indebidas. Repetida 4 veces la pregunta que cambió, con el prompt
# viejo se negó 0 de 4 y con el nuevo 2 de 4. Y no compensa: con preguntas en
# español ya salen en español 16 de 16 respuestas (antes y después), así que la
# deriva de idioma solo afecta a preguntas en inglés. Se revirtió.
#
# Consecuencia a tener presente: `is_refusal` reconoce las negativas por
# marcadores, y una pregunta en inglés puede recibir una negativa en inglés.
# Por eso la lista de marcadores incluye también las formas inglesas más
# comunes (ver `_MARCADORES_FIRMES` y `_MARCADORES_FLEXIBLES`).

NO_CONTEXT_MESSAGE = "No tengo suficiente contexto en este paper para responder con confianza."

# Línea que se añade al prompt solo cuando el contexto abarca varios papers.
# Se deja fuera del SYSTEM_PROMPT a propósito: con un solo paper sobra, y
# cambiarlo movería una medida que ya está tomada sobre el dataset dorado.
MULTI_PAPER_RULE = (
    "\nEl contexto viene de varios papers distintos. Di siempre de qué paper "
    "sale cada afirmación, y no mezcles datos de papers distintos como si "
    "fueran del mismo.\n"
)


# Marcadores de "esto el paper no lo dice". El SYSTEM_PROMPT obliga al modelo a
# declararlo cuando el contexto no basta, pero lo hace en prosa libre.
#
# El Extractor ya no depende de esto: pide JSON y lo valida contra un esquema,
# donde la ausencia es un `null` y no una frase que reconocer a ojo. Aquí sigue
# haciendo falta por dos motivos, y ninguno se arregla con un esquema:
#   1. En `--ask` la prosa es la salida que se quiere, no un formato a corregir.
#   2. Un esquema valida la forma, no el contenido: el modelo puede meter una
#      negativa dentro de una cadena perfectamente válida (ver `_EMPTY_VALUES`
#      en extractor.py, que nació justo de eso).
# Las frases que el propio SYSTEM_PROMPT manda decir cuando el contexto no basta
# ("no tienes suficiente información"). Son negativas SIEMPRE, aunque lo que sigue
# mencione cifras: "No tengo suficiente información para determinar X. El texto
# menciona valores de 1e-4 y 0.001..." es una negativa que explica por qué.
_MARCADORES_FIRMES = (
    "no tengo suficiente informacion",
    "no hay suficiente informacion",
    "no dispongo de suficiente informacion",
    "no tengo suficiente contexto",
    "i don't have enough information",
    "i don’t have enough information",
    "i do not have enough information",
    "not enough information",
)

# Formas libres de decir "esto no está". Aquí sí hay ambigüedad: "usa C3VD, pero
# no se menciona el tamaño, y el split es 7200/2888" contesta aunque lo contenga.
# Por eso estas solo cuentan como negativa si la respuesta no trae cifras
# concretas (ver `_CIFRA_CONCRETA`).
_MARCADORES_FLEXIBLES = (
    "no se especifica",
    "no se menciona",
    # Visto de verdad: "No se indica en el texto proporcionado si el código está
    # disponible..." es una negativa correcta, y sin este marcador el dataset
    # dorado la contó como alucinación (el caso `code-availability-absent`).
    "no se indica",
    "el contexto no",
    # En inglés. El prompt no fija el idioma de la respuesta (ver más arriba), así
    # que una pregunta en inglés puede recibir una negativa en inglés, y sin esto
    # la API devolvería `is_refusal: false` sobre ella.
    "the context does not",
    # Formas que se reprodujeron sin reconocer, en los dos idiomas.
    "no hay informacion",
    "no indica",
    "no especifica",
    "no proporciona",
    "there is no information",
    "no information",
    "does not mention",
    "does not specify",
    "does not state",
    "does not provide",
    "does not say",
    "do not specify",
    "not mentioned",
    "not specified",
    "not stated",
    "cannot be determined",
)

# Cifras concretas: un decimal ("4.37") o un número de tres cifras o más ("7200").
# NO cuentan los de una o dos cifras, que salen en cualquier negativa ("[Fragmento
# 5 - página 1]").
_CIFRA_CONCRETA = re.compile(r"\d+[.,]\d+|\d{3,}")

# Solo se mira el arranque de la respuesta: una respuesta buena puede mencionar
# de pasada que algo "no se menciona" ("usa C3VD, pero no se menciona su
# tamaño") y esa sí es información que hay que conservar.
_NO_INFO_PREFIX_LENGTH = 120

_ACCENTS = str.maketrans("áéíóúü", "aeiouu")


def is_refusal(text: str) -> bool:
    """True si la respuesta es, en el fondo, "el paper no lo dice".

    Vive aquí junto a NO_CONTEXT_MESSAGE porque son las dos caras de lo mismo:
    aquella es la negativa determinista (no había ni un chunk que leer), esta
    es la del modelo, en prosa libre, que hay que reconocer a ojo.

    Sin esto, una negativa larga contaba como dato extraído: el Agente Rigor
    solo mira la longitud del valor, así que un "no tengo suficiente
    información en el contexto proporcionado para determinar..." (>40
    caracteres) se marcaba CUMPLE. Encontrado verificando --analyze contra un
    paper real: el informe daba como fortalezas justo los campos en los que la
    extracción había fallado.
    """
    # La negativa propia se compara por igualdad y no por marcadores: así,
    # si alguien reescribe NO_CONTEXT_MESSAGE, esto la sigue reconociendo.
    if text.strip() == NO_CONTEXT_MESSAGE:
        return True

    normalized = text.strip().lower().translate(_ACCENTS).lstrip("*# ")
    prefix = normalized[:_NO_INFO_PREFIX_LENGTH]
    if any(marker in prefix for marker in _MARCADORES_FIRMES):
        return True
    if not any(marker in prefix for marker in _MARCADORES_FLEXIBLES):
        return False

    # Con una forma libre, una respuesta con cifras concretas no es una negativa
    # pura: "El paper usa C3VD; no se menciona el tamaño, pero el split es
    # 7200/2888" contesta, y tratarla como negativa perdía el dato. Reproducido
    # contra la versión anterior, que miraba solo los marcadores.
    return _CIFRA_CONCRETA.search(text) is None


@dataclass
class Source:
    """Una página citada, con un extracto del texto real que la respalda.

    Sale siempre del chunk recuperado, nunca de lo que el LLM diga que citó:
    así el usuario puede verificar la respuesta por su cuenta.

    Lleva el `paper_id` porque una pregunta puede abarcar varios papers, y
    entonces "página 6" a secas no basta para ir a comprobarlo.
    """

    page: int
    snippet: str
    paper_id: str = ""
    # True si la respuesta se apoya en este fragmento: el modelo lo citó en el
    # texto ("[Fragmento 3 – página 6]") o contiene una cifra de la respuesta. Los
    # demás se recuperaron y se le dieron al modelo, pero la respuesta no los
    # usa. Antes todos salían como "fuente" y solo el 34% de los mostrados eran de
    # una página correcta (35 de 104, sobre el dataset dorado).
    cited: bool = True


@dataclass
class Answer:
    """Respuesta del RAG junto con la pregunta y las fuentes que la sostienen."""

    question: str
    answer: str
    sources: list[Source]


def answer_question(
    question: str,
    paper_id: str | list[str] | None,
    store: ChromaStore,
    llm: GroqClient,
    top_k: int = DEFAULT_TOP_K,
    include_references: bool = False,
    system_prompt: str = SYSTEM_PROMPT,
    json_mode: bool = False,
    extra_chunks: list[RetrievedChunk] | None = None,
) -> Answer:
    """Responde a `question` usando solo el contenido del paper indicado.

    Si el recuperador no devuelve nada, corta y responde `NO_CONTEXT_MESSAGE`
    sin llamar al LLM: es una llamada de pago que ya se sabe que no puede
    responder bien.

    Por defecto no mira la bibliografía. Se activa con `include_references`
    para preguntas sobre las fuentes citadas por el propio paper.

    `system_prompt` permite a un agente pedir otro formato de respuesta sin
    duplicar el montaje del contexto ni la construcción de las fuentes. Lo usa
    el Extractor para resolver varios campos en una sola llamada.

    `extra_chunks` añade fragmentos al contexto además de los recuperados. Lo
    usa el Extractor para pasar los fragmentos con enlace a repositorio.

    `paper_id` acepta uno, varios o ninguno. Cuando la respuesta acaba
    apoyándose en más de un paper, el contexto identifica de cuál viene cada
    fragmento y se le pide al modelo que lo diga. Con un solo paper el prompt
    queda exactamente igual que antes, para no mover una medida que ya está
    tomada.
    """
    chunks: list[RetrievedChunk] = store.query(
        question, top_k=top_k, paper_id=paper_id, include_references=include_references
    )

    # Fragmentos que quien llama sabe que hacen falta y el recuperador no trae
    # (ver `repo_link_chunks`). Se añaden al final, sin duplicar los que ya
    # estaban, y cuentan como fuentes igual que el resto: así la cita sigue
    # saliendo de un fragmento real. Sin este parámetro, nada cambia.
    if extra_chunks:
        ya_estan = {(c.paper_id, c.page, c.text) for c in chunks}
        chunks = chunks + [c for c in extra_chunks if (c.paper_id, c.page, c.text) not in ya_estan]

    if not chunks:
        return Answer(question=question, answer=NO_CONTEXT_MESSAGE, sources=[])

    varios_papers = len({chunk.paper_id for chunk in chunks}) > 1

    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        origen = f"{chunk.paper_id}, página {chunk.page}" if varios_papers else f"página {chunk.page}"
        context_parts.append(f"[Fragmento {index} - {origen}] {chunk.text}")

    context = "\n\n".join(context_parts)

    messages = [
        {"role": "system", "content": system_prompt + (MULTI_PAPER_RULE if varios_papers else "")},
        {"role": "user", "content": f"Contexto:\n{context}\n\nPregunta: {question}"},
    ]

    answer_text = llm.chat(messages, json_mode=json_mode)
    usados = cited_fragments(answer_text, chunks)
    sources = [
        Source(
            page=chunk.page,
            snippet=_snippet(chunk.text),
            paper_id=chunk.paper_id,
            cited=indice in usados,
        )
        for indice, chunk in enumerate(chunks, start=1)
    ]

    return Answer(question=question, answer=answer_text, sources=sources) 

# "Fragmento 3", "Fragmentos 1, 3 y 5", "Fragment 2". El modelo escribe las marcas
# con guiones y corchetes de varios tipos ("【Fragmento 1‑página 6】"); solo importa
# el número que sigue a la palabra.
_MARCA_FRAGMENTO = re.compile(r"fragment(?:os|o|s)?\s*(\d+(?:\s*(?:,|y|and|&)\s*\d+)*)", re.IGNORECASE)
_NUMERO_SUELTO = re.compile(r"\d+")
# Las marcas de cita entre corchetes: se quitan antes de buscar cifras, que si no
# "página 6" y "Fragmento 1" contarían como datos de la respuesta.
_MARCA_ENTRE_CORCHETES = re.compile(r"[\[【][^\]】]*[\]】]")


def cited_fragments(answer_text: str, chunks: list[RetrievedChunk]) -> set[int]:
    """Números (desde 1) de los fragmentos en los que se apoya la respuesta.

    Son los que el modelo cita en el texto, más los que contienen una cifra de la
    respuesta: así un dato bien respaldado no se pierde porque el modelo olvidara
    etiquetarlo. Un número que cita y no existe (el modelo se inventa un
    "Fragmento 12" con 8 fragmentos) se ignora.

    Si no queda ninguno -- la respuesta no cita nada ni lleva cifras --, no hay
    forma de saber cuáles usó y se devuelven TODOS, que es lo que se hacía antes:
    ocultar fuentes sin criterio sería peor que enseñar de más.

    No cambia el prompt, a propósito: la línea base del dataset dorado se midió
    con él, y esto se calcula sobre lo que el modelo ya escribe.
    """
    existentes = set(range(1, len(chunks) + 1))

    citados: set[int] = set()
    for grupo in _MARCA_FRAGMENTO.findall(answer_text):
        citados |= {int(n) for n in _NUMERO_SUELTO.findall(grupo)}
    citados &= existentes

    sin_marcas = _MARCA_ENTRE_CORCHETES.sub(" ", answer_text)
    cifras = [t for t in extract_checkable(sin_marcas) if any(c.isdigit() for c in t)]
    por_cifras = {
        indice
        for indice, chunk in enumerate(chunks, start=1)
        if any(appears_in(cifra, chunk.text) for cifra in cifras)
    }

    elegidos = citados | por_cifras
    return elegidos or existentes


def _snippet(text: str, max_len: int = 180) -> str:
    """Recorta un fragmento para enseñarlo como fuente, sin cortar palabras."""
    text = text.replace("\n", " ")
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "…"