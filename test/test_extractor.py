"""Tests del Agente Extractor.

Mismo criterio que test_qa.py: FakeStore/FakeLLM cumpliendo el contrato sin
heredar de nada. Ningún test toca red, API real ni modelo de embeddings.
"""
from src.agents.extractor import (
    _QUESTIONS,
    _is_refusal,
    ExtractionResult,
    SourcedItem,
    _first_source,
    run_extractor,
)
from src.rag.qa import NO_CONTEXT_MESSAGE, Answer, Source
from src.vectorstore.chroma_store import RetrievedChunk

# El Extractor lanza una pregunta por campo único, más una por metrics,
# results e hyperparameters.
EXPECTED_QUESTION_COUNT = len(_QUESTIONS) + 3


class FakeStore:
    """Devuelve siempre los mismos chunks y registra cada llamada a query."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self._chunks = chunks if chunks is not None else []
        self.query_calls: list[dict] = []

    def query(self, question: str, top_k: int = 5, paper_id: str | None = None) -> list[RetrievedChunk]:
        self.query_calls.append({"question": question, "top_k": top_k, "paper_id": paper_id})
        return self._chunks


class FakeLLM:
    def __init__(self, answer: str = "respuesta del modelo"):
        self._answer = answer
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str | None = None) -> str:
        self.chat_calls.append(messages)
        return self._answer


def make_retrieved(texts_and_pages: list[tuple[str, int]], paper_id: str = "paper-a") -> list[RetrievedChunk]:
    return [
        RetrievedChunk(text=text, paper_id=paper_id, page=page, score=0.1 * index)
        for index, (text, page) in enumerate(texts_and_pages)
    ]


def make_state(paper_id: str = "paper-a") -> dict:
    return {"paper_id": paper_id, "extraction": None, "evaluation": None, "summary": None}


# --- _first_source -----------------------------------------------------------


def test_first_source_returns_none_when_the_answer_has_no_sources() -> None:
    answer = Answer(question="q", answer=NO_CONTEXT_MESSAGE, sources=[])

    assert _first_source(answer) is None


def test_first_source_uses_the_first_source_because_query_returns_sorted_by_score() -> None:
    answer = Answer(
        question="q",
        answer="texto de la respuesta",
        sources=[Source(page=4, snippet="a"), Source(page=9, snippet="b")],
    )

    item = _first_source(answer)

    assert item == SourcedItem(value="texto de la respuesta", page=4)


def test_first_source_takes_the_page_from_the_chunk_not_from_the_llm_text() -> None:
    """El LLM dice "página 99"; la página buena es la del chunk recuperado."""
    answer = Answer(
        question="q",
        answer="El dataset es X (página 99).",
        sources=[Source(page=2, snippet="a")],
    )

    assert _first_source(answer).page == 2


# --- run_extractor -----------------------------------------------------------


def test_run_extractor_returns_only_the_extraction_key() -> None:
    """Un nodo de LangGraph devuelve solo el trozo de estado que actualiza."""
    store = FakeStore(make_retrieved([("contenido", 1)]))

    update = run_extractor(make_state(), vector_store=store, llm=FakeLLM())

    assert list(update.keys()) == ["extraction"]
    assert isinstance(update["extraction"], ExtractionResult)


def test_run_extractor_asks_one_question_per_field() -> None:
    store = FakeStore(make_retrieved([("contenido", 1)]))

    run_extractor(make_state(), vector_store=store, llm=FakeLLM())

    assert len(store.query_calls) == EXPECTED_QUESTION_COUNT


def test_run_extractor_forwards_the_paper_id_of_the_state_to_every_query() -> None:
    store = FakeStore(make_retrieved([("contenido", 1)]))

    run_extractor(make_state(paper_id="paper-z"), vector_store=store, llm=FakeLLM())

    assert {call["paper_id"] for call in store.query_calls} == {"paper-z"}


def test_run_extractor_asks_different_questions_never_the_same_one_twice() -> None:
    store = FakeStore(make_retrieved([("contenido", 1)]))

    run_extractor(make_state(), vector_store=store, llm=FakeLLM())

    questions = [call["question"] for call in store.query_calls]
    assert len(set(questions)) == EXPECTED_QUESTION_COUNT


def test_run_extractor_fills_every_field_when_the_store_has_content() -> None:
    store = FakeStore(make_retrieved([("contenido", 6)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM("un valor"))["extraction"]

    assert extraction.paper_id == "paper-a"
    for field_name in _QUESTIONS:
        assert getattr(extraction, field_name) == SourcedItem(value="un valor", page=6)
    assert extraction.metrics == [SourcedItem(value="un valor", page=6)]
    assert extraction.results == [SourcedItem(value="un valor", page=6)]
    assert extraction.hyperparameters == [SourcedItem(value="un valor", page=6)]


def test_run_extractor_without_context_leaves_everything_empty_and_never_calls_the_llm() -> None:
    """Caso real: --analyze sobre un paper_id que no está ingestado. El grafo
    no revienta; degrada a extracción vacía sin gastar una sola llamada al LLM."""
    store = FakeStore(chunks=[])
    llm = FakeLLM()

    extraction = run_extractor(make_state(), vector_store=store, llm=llm)["extraction"]

    for field_name in _QUESTIONS:
        assert getattr(extraction, field_name) is None
    assert extraction.metrics == []
    assert extraction.results == []
    assert extraction.hyperparameters == []
    assert llm.chat_calls == []


def test_run_extractor_uses_the_page_of_the_most_relevant_chunk() -> None:
    store = FakeStore(make_retrieved([("mejor", 11), ("peor", 12)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM())["extraction"]

    assert extraction.methodology.page == 11


# --- detección de negativas ---------------------------------------------------
#
# Las cadenas de esta sección son literales de una ejecución real de
# `--analyze` sobre el paper LightDepth: sin esta guarda, el informe marcaba
# CUMPLE (y las listaba como fortalezas) tres campos en los que la extracción
# había fallado, solo porque la negativa del modelo superaba los 40
# caracteres del umbral de rigor.py.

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
    assert all(_is_refusal(text) for text in REAL_REFUSALS)


def test_is_refusal_leaves_the_real_answers_of_that_same_run_alone() -> None:
    assert not any(_is_refusal(text) for text in REAL_ANSWERS)


def test_is_refusal_ignores_a_late_mention_of_missing_data() -> None:
    """Una respuesta buena puede aclarar de pasada que algo falta; eso no la
    convierte en una negativa y el dato que sí trae hay que conservarlo."""
    answer = (
        "El paper entrena con el dataset C3VD y con EndoMapper, ambos de colonoscopia, "
        "usando las particiones oficiales de train y test descritas por los autores. "
        "El tamaño exacto de cada partición no se menciona en el texto."
    )

    assert not _is_refusal(answer)


def test_is_refusal_survives_markdown_and_capitalisation() -> None:
    assert _is_refusal("**No se especifica** en el paper.")


def test_is_refusal_survives_missing_accents() -> None:
    """El modelo no siempre acentúa igual; la detección no debe depender de eso."""
    assert _is_refusal("No tengo suficiente informacion en el contexto.")


def test_a_refused_field_is_not_extracted_even_though_there_are_chunks() -> None:
    """Hay contexto recuperado (y por tanto páginas), pero el modelo dice que
    el paper no lo cuenta: eso es None, no un dato citado."""
    store = FakeStore(make_retrieved([("contenido", 5)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM(REAL_REFUSALS[0]))["extraction"]

    assert extraction.methodology is None
    assert extraction.metrics == []


def test_a_refused_field_never_ends_up_cited_as_a_source() -> None:
    """La consecuencia que importa: no se cita una página como respaldo de
    algo que el paper en realidad no dice."""
    store = FakeStore(make_retrieved([("contenido", 5)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM(REAL_REFUSALS[2]))["extraction"]

    assert all(getattr(extraction, name) is None for name in _QUESTIONS)
