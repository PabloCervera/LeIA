"""Corazón del RAG: recupera los fragmentos relevantes de un paper, se los da
al LLM como único contexto permitido y devuelve la respuesta con las páginas
de las que salió. Los agentes del Sprint 2 se apoyan en esto, no lo sustituyen.
"""
from dataclasses import dataclass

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
# comunes (ver `_NO_INFO_MARKERS`).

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
_NO_INFO_MARKERS = (
    "no tengo suficiente informacion",
    "no hay suficiente informacion",
    "no dispongo de suficiente informacion",
    "no se especifica",
    "no se menciona",
    # Visto de verdad: "No se indica en el texto proporcionado si el código está
    # disponible..." es una negativa correcta, y sin este marcador el dataset
    # dorado la contó como alucinación (el caso `code-availability-absent`).
    "no se indica",
    "no tengo suficiente contexto",
    "el contexto no",
    # Negativas en inglés. El prompt no fija el idioma de la respuesta (ver más
    # arriba), así que una pregunta en inglés puede recibir una negativa en
    # inglés, y sin esto la API devolvería `is_refusal: false` sobre ella. Las
    # dos grafías del apóstrofo: el modelo emite a veces el tipográfico.
    "i don't have enough information",
    "i don’t have enough information",
    "i do not have enough information",
    "not enough information",
    "the context does not",
)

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
    return any(marker in prefix for marker in _NO_INFO_MARKERS)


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
    sources = [
        Source(page=chunk.page, snippet=_snippet(chunk.text), paper_id=chunk.paper_id)
        for chunk in chunks
    ]

    return Answer(question=question, answer=answer_text, sources=sources) 

def _snippet(text: str, max_len: int = 180) -> str:
    """Recorta un fragmento para enseñarlo como fuente, sin cortar palabras."""
    text = text.replace("\n", " ")
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "…"