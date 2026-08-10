from dataclasses import dataclass

from src.llm.groq_client import GroqClient
from src.vectorstore.chroma_store import ChromaStore, RetrievedChunk

SYSTEM_PROMPT = """Responde a la pregunta usando únicamente el contexto proporcionado.
Si la respuesta no aparece en el contexto, di que no tienes suficiente información.
Indica siempre la fuente de la respuesta con el número de página.
"""

NO_CONTEXT_MESSAGE = "No tengo suficiente contexto en este paper para responder con confianza."


@dataclass
class Source:
    page: int
    snippet: str


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]


def answer_question(
    question: str,
    paper_id: str,
    store: ChromaStore,
    llm: GroqClient,
    top_k: int = 5,
) -> Answer:
    chunks: list[RetrievedChunk] = store.query(question, top_k=top_k, paper_id=paper_id)

    if not chunks:
        return Answer(question=question, answer=NO_CONTEXT_MESSAGE, sources=[])

    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(f"[Fragmento {index} - página {chunk.page}] {chunk.text}")

    context = "\n\n".join(context_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Contexto:\n{context}\n\nPregunta: {question}"},
    ]

    answer_text = llm.chat(messages)
    sources = [Source(page=chunk.page, snippet=_snippet(chunk.text)) for chunk in chunks]

    return Answer(question=question, answer=answer_text, sources=sources) 

def _snippet(text: str, max_len: int = 180) -> str:
    text = text.replace("\n", " ")
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "…"