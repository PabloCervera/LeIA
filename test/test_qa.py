"""Tests de answer_question con FakeStore y FakeLLM.

Fijan lo que hace al RAG fiable: no llamar al LLM sin contexto y construir
las fuentes desde los chunks recuperados, no desde lo que el modelo cite.
"""
from src.rag.qa import (
    NO_CONTEXT_MESSAGE,
    is_refusal,
    SYSTEM_PROMPT,
    _snippet,
    answer_question,
)
from src.vectorstore.chroma_store import DEFAULT_TOP_K, RetrievedChunk


class FakeStore:
    """Sustituye a ChromaStore: no necesita chromadb ni embeddings.

    Guarda las llamadas a `query` para poder comprobar que `answer_question`
    propaga bien `top_k` y `paper_id`.
    """

    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self._chunks = chunks if chunks is not None else []
        self.query_calls: list[dict] = []

    def query(
        self,
        question: str,
        top_k: int = 5,
        paper_id: str | None = None,
        include_references: bool = False,
    ) -> list[RetrievedChunk]:
        """Registra la llamada, incluido si se pidieron las referencias."""
        self.query_calls.append(
            {
                "question": question,
                "top_k": top_k,
                "paper_id": paper_id,
                "include_references": include_references,
            }
        )
        return self._chunks


class FakeLLM:
    """Sustituye a GroqClient: no llama a ninguna API."""

    def __init__(self, answer: str = "respuesta del modelo"):
        self._answer = answer
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str = "none", json_mode: bool = False) -> str:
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

    assert store.query_calls == [
        {
            "question": "una pregunta",
            "top_k": 3,
            "paper_id": "paper-b",
            "include_references": False,
        }
    ]


def test_answer_question_uses_the_measured_default_top_k() -> None:
    """El valor no se elige a ojo: salió de medirlo end-to-end (11/16 -> 12/16)
    y sobre 50 papers de QASPER. Ver el comentario en chroma_store.py."""
    store = FakeStore(make_retrieved([("contenido", 1)]))

    answer_question("una pregunta", paper_id="paper-a", store=store, llm=FakeLLM())

    assert store.query_calls[0]["top_k"] == DEFAULT_TOP_K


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


# --- is_refusal ---------------------------------------------------------------
#
# Las cadenas de esta seccion son literales de una ejecucion real de --analyze
# sobre el paper LightDepth. Sin esta guarda, el Agente Rigor marcaba CUMPLE
# tres campos en los que la extraccion habia fallado, solo porque la negativa
# del modelo superaba su umbral de 40 caracteres.

REAL_REFUSALS = [
    "No tengo suficiente información en el contexto proporcionado para determinar cuál"
    " es la pregunta de investigación principal del paper.",
    "No tengo suficiente información." + "\n\n" + "El contexto"
    " proporcionado menciona que el método no requiere estimación de movimiento.",
    "No tengo suficiente información en el contexto proporcionado para determinar si"
    " los resultados se reportan con desviación estándar.",
]

REAL_ANSWERS = [
    "El paper utiliza el dataset **C3VD** y el dataset **EndoMapper**.",
    "Se utilizó una NVIDIA GeForce RTX 3090.",
    "Basado en el contexto proporcionado, el paper reporta MAE, MedAE y RMSE.",
]


def test_is_refusal_detects_the_refusals_seen_in_a_real_run() -> None:
    assert all(is_refusal(text) for text in REAL_REFUSALS)


def test_is_refusal_leaves_the_real_answers_of_that_same_run_alone() -> None:
    assert not any(is_refusal(text) for text in REAL_ANSWERS)


def test_is_refusal_ignores_a_late_mention_of_missing_data() -> None:
    """Una respuesta buena puede aclarar de pasada que algo falta; eso no la
    convierte en una negativa y el dato que si trae hay que conservarlo."""
    answer = (
        "El paper entrena con el dataset C3VD y con EndoMapper, ambos de colonoscopia, "
        "usando las particiones oficiales de train y test descritas por los autores. "
        "El tamaño exacto de cada partición no se menciona en el texto."
    )

    assert not is_refusal(answer)


def test_is_refusal_survives_markdown_and_capitalisation() -> None:
    assert is_refusal("**No se especifica** en el paper.")


def test_is_refusal_survives_missing_accents() -> None:
    """El modelo no siempre acentua igual; la deteccion no debe depender de eso."""
    assert is_refusal("No tengo suficiente informacion en el contexto.")


def test_the_deterministic_no_context_message_is_also_a_refusal() -> None:
    """Las dos formas de negativa del sistema tienen que reconocerse igual:
    la del modelo en prosa y la determinista de answer_question."""
    assert is_refusal(NO_CONTEXT_MESSAGE)


# --- respuestas que abarcan varios papers -------------------------------------


def multi_paper_chunks() -> list[RetrievedChunk]:
    """Fragmentos recuperados de dos papers distintos."""
    return [
        RetrievedChunk(text="usa C3VD", paper_id="lightdepth", page=5, score=0.1),
        RetrievedChunk(text="usa EndoMapper", paper_id="nrslam", page=3, score=0.2),
    ]


def test_every_source_says_which_paper_it_came_from() -> None:
    """Con varios papers, "página 6" a secas no basta para ir a comprobarlo."""
    store = FakeStore(multi_paper_chunks())

    answer = answer_question("¿qué datasets?", paper_id=None, store=store, llm=FakeLLM())

    assert [s.paper_id for s in answer.sources] == ["lightdepth", "nrslam"]


def test_the_context_identifies_the_paper_when_there_is_more_than_one() -> None:
    """Sin esto el modelo no puede atribuir cada dato a su paper."""
    llm = FakeLLM()

    answer_question("¿qué datasets?", paper_id=None, store=FakeStore(multi_paper_chunks()), llm=llm)

    contexto = llm.chat_calls[0][1]["content"]
    assert "lightdepth, página 5" in contexto
    assert "nrslam, página 3" in contexto


def test_the_model_is_told_to_attribute_each_claim() -> None:
    llm = FakeLLM()

    answer_question("¿qué datasets?", paper_id=None, store=FakeStore(multi_paper_chunks()), llm=llm)

    assert "varios papers" in llm.chat_calls[0][0]["content"]


def test_with_a_single_paper_the_prompt_stays_exactly_as_before() -> None:
    """Deliberado: el dataset dorado se midió con este prompt, y cambiarlo
    invalidaría la línea base sin ganar nada."""
    llm = FakeLLM()

    answer_question("una pregunta", paper_id="paper-a", store=FakeStore(make_retrieved([("t", 1)])), llm=llm)

    assert llm.chat_calls[0][0]["content"] == SYSTEM_PROMPT
    assert "página 1]" in llm.chat_calls[0][1]["content"]
