from src.rag.qa import (
    NO_CONTEXT_MESSAGE,
    SYSTEM_PROMPT,
    _snippet,
    answer_question,
)
from src.vectorstore.chroma_store import RetrievedChunk


class FakeStore:
    """Sustituye a ChromaStore: no necesita chromadb ni embeddings.

    Guarda las llamadas a `query` para poder comprobar que `answer_question`
    propaga bien `top_k` y `paper_id`.
    """

    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self._chunks = chunks if chunks is not None else []
        self.query_calls: list[dict] = []

    def query(self, question: str, top_k: int = 5, paper_id: str | None = None) -> list[RetrievedChunk]:
        self.query_calls.append({"question": question, "top_k": top_k, "paper_id": paper_id})
        return self._chunks


class FakeLLM:
    """Sustituye a GroqClient: no llama a ninguna API."""

    def __init__(self, answer: str = "respuesta del modelo"):
        self._answer = answer
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str = "none") -> str:
        self.chat_calls.append(messages)
        return self._answer


def make_retrieved(texts_and_pages: list[tuple[str, int]], paper_id: str = "paper-a") -> list[RetrievedChunk]:
    return [
        RetrievedChunk(text=text, paper_id=paper_id, page=page, score=0.1 * index)
        for index, (text, page) in enumerate(texts_and_pages)
    ]


def test_answer_question_without_chunks_does_not_call_the_llm() -> None:
    store = FakeStore(chunks=[])
    llm = FakeLLM()

    answer = answer_question("¿De qué trata el paper?", paper_id="paper-a", store=store, llm=llm)

    assert answer.answer == NO_CONTEXT_MESSAGE
    assert answer.sources == []
    assert answer.question == "¿De qué trata el paper?"
    assert llm.chat_calls == []


def test_answer_question_forwards_paper_id_and_top_k_to_the_store() -> None:
    store = FakeStore(make_retrieved([("contenido", 1)]))

    answer_question("una pregunta", paper_id="paper-b", store=store, llm=FakeLLM(), top_k=3)

    assert store.query_calls == [{"question": "una pregunta", "top_k": 3, "paper_id": "paper-b"}]


def test_answer_question_uses_top_k_5_by_default() -> None:
    store = FakeStore(make_retrieved([("contenido", 1)]))

    answer_question("una pregunta", paper_id="paper-a", store=store, llm=FakeLLM())

    assert store.query_calls[0]["top_k"] == 5


def test_answer_question_builds_prompt_with_system_message_and_context() -> None:
    store = FakeStore(make_retrieved([("primer hallazgo", 3), ("segundo hallazgo", 7)]))
    llm = FakeLLM()

    answer_question("¿Cuál es el resultado?", paper_id="paper-a", store=store, llm=llm)

    messages = llm.chat_calls[0]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT

    user_content = messages[1]["content"]
    assert "[Fragmento 1 - página 3] primer hallazgo" in user_content
    assert "[Fragmento 2 - página 7] segundo hallazgo" in user_content
    assert "Pregunta: ¿Cuál es el resultado?" in user_content


def test_answer_question_returns_the_llm_answer_and_one_source_per_chunk() -> None:
    store = FakeStore(make_retrieved([("primer hallazgo", 3), ("segundo hallazgo", 7)]))
    llm = FakeLLM(answer="El resultado es X (página 3).")

    answer = answer_question("¿Cuál es el resultado?", paper_id="paper-a", store=store, llm=llm)

    assert answer.question == "¿Cuál es el resultado?"
    assert answer.answer == "El resultado es X (página 3)."
    assert [source.page for source in answer.sources] == [3, 7]
    assert [source.snippet for source in answer.sources] == ["primer hallazgo", "segundo hallazgo"]


def test_answer_question_truncates_long_snippets_in_the_sources() -> None:
    long_text = "palabra " * 60
    store = FakeStore(make_retrieved([(long_text, 1)]))

    answer = answer_question("una pregunta", paper_id="paper-a", store=store, llm=FakeLLM())

    snippet = answer.sources[0].snippet
    assert snippet.endswith("…")
    assert len(snippet) < len(long_text)


def test_snippet_leaves_short_text_untouched() -> None:
    assert _snippet("texto corto") == "texto corto"


def test_snippet_flattens_newlines() -> None:
    assert _snippet("linea uno\nlinea dos") == "linea uno linea dos"


def test_snippet_truncates_without_cutting_words() -> None:
    snippet = _snippet("palabra " * 60, max_len=180)

    assert snippet.endswith("…")
    assert len(snippet) <= 181
    assert all(word == "palabra" for word in snippet.rstrip("…").split())
