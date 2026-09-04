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

NO_CONTEXT_MESSAGE = "No tengo suficiente contexto en este paper para responder con confianza."


# Marcadores de "esto el paper no lo dice". El SYSTEM_PROMPT obliga al modelo a
# declararlo cuando el contexto no basta, pero lo hace en prosa libre: no hay
# todavía ninguna señal estructurada que distinguir.
# TODO: la solución de verdad es salida estructurada validada (Sprint 5);
# esto es un parche honesto mientras tanto.
_NO_INFO_MARKERS = (
    "no tengo suficiente informacion",
    "no hay suficiente informacion",
    "no dispongo de suficiente informacion",
    "no se especifica",
    "no se menciona",
    "no tengo suficiente contexto",
    "el contexto no",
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
    """

    page: int
    snippet: str


@dataclass
class Answer:
    """Respuesta del RAG junto con la pregunta y las fuentes que la sostienen."""

    question: str
    answer: str
    sources: list[Source]


def answer_question(
    question: str,
    paper_id: str,
    store: ChromaStore,
    llm: GroqClient,
    top_k: int = DEFAULT_TOP_K,
    include_references: bool = False,
    system_prompt: str = SYSTEM_PROMPT,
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
    """
    chunks: list[RetrievedChunk] = store.query(
        question, top_k=top_k, paper_id=paper_id, include_references=include_references
    )

    if not chunks:
        return Answer(question=question, answer=NO_CONTEXT_MESSAGE, sources=[])

    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(f"[Fragmento {index} - página {chunk.page}] {chunk.text}")

    context = "\n\n".join(context_parts)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Contexto:\n{context}\n\nPregunta: {question}"},
    ]

    answer_text = llm.chat(messages)
    sources = [Source(page=chunk.page, snippet=_snippet(chunk.text)) for chunk in chunks]

    return Answer(question=question, answer=answer_text, sources=sources) 

def _snippet(text: str, max_len: int = 180) -> str:
    """Recorta un fragmento para enseñarlo como fuente, sin cortar palabras."""
    text = text.replace("\n", " ")
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "…"