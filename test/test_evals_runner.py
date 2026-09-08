"""Tests del runner de evaluaciones: la lógica de puntuación y el agregado.

Ninguno llama a Groq. `score_case` es una función pura sobre una `Answer`, así
que se le pueden dar respuestas inventadas que reproducen fallos reales.
"""
from evals.dataset import GoldenCase, GoldenDataset
from evals.runner import EvalReport, is_scorable_by_llm, run_evaluation, score_case
from src.rag.qa import NO_CONTEXT_MESSAGE, Answer, Source
from src.vectorstore.chroma_store import RetrievedChunk

REFUSAL = "No tengo suficiente información en el contexto proporcionado para determinar eso."


def positive_case(**overrides) -> GoldenCase:
    """Caso cuya respuesta sí está en el paper."""
    fields = {
        "id": "positivo",
        "question": "¿Qué GPU se usó?",
        "should_answer": True,
        "reference_answer": "Una NVIDIA RTX 3090.",
        "expected_pages": (6,),
        "must_include": ("3090",),
    }
    fields.update(overrides)
    return GoldenCase(**fields)


def negative_case(**overrides) -> GoldenCase:
    """Caso cuya respuesta correcta es admitir que el paper no lo dice."""
    fields = {
        "id": "negativo",
        "question": "¿Está el código publicado?",
        "should_answer": False,
        "reference_answer": "El paper no lo menciona.",
    }
    fields.update(overrides)
    return GoldenCase(**fields)


def make_answer(text: str, pages: tuple[int, ...] = ()) -> Answer:
    """Construye una Answer con las páginas indicadas como fuentes."""
    return Answer(
        question="da igual",
        answer=text,
        sources=[Source(page=page, snippet="...") for page in pages],
    )


# --- casos positivos ----------------------------------------------------------


def test_a_correct_answer_with_the_right_page_passes() -> None:
    result = score_case(positive_case(), make_answer("Se usó una NVIDIA RTX 3090.", (6,)))

    assert result.passed is True
    assert result.answered is True
    assert result.page_hit is True
    assert result.failure_reason is None


def test_the_right_page_among_several_retrieved_is_enough() -> None:
    """El RAG recupera top_k chunks: basta con que uno sea de la página buena."""
    result = score_case(positive_case(), make_answer("RTX 3090.", (2, 6, 9)))

    assert result.passed is True


def test_an_answer_missing_the_keyword_fails_even_with_the_right_page() -> None:
    """Recuperar la página correcta y aun así responder mal es un fallo distinto
    de no encontrarla: por eso el motivo lo dice explícitamente."""
    result = score_case(positive_case(), make_answer("Se usó una GPU potente.", (6,)))

    assert result.passed is False
    assert result.missing_keywords == ("3090",)
    assert "anclas" in result.failure_reason


def test_the_right_answer_from_the_wrong_page_fails() -> None:
    result = score_case(positive_case(), make_answer("RTX 3090.", (2,)))

    assert result.passed is False
    assert result.page_hit is False
    assert "páginas" in result.failure_reason


def test_a_refusal_on_a_positive_case_is_an_undue_refusal() -> None:
    """El fallo que destapó el Sprint 2: negarse teniendo el dato delante."""
    result = score_case(positive_case(), make_answer(REFUSAL, (6,)))

    assert result.passed is False
    assert result.answered is False
    assert "se negó" in result.failure_reason


def test_the_deterministic_no_context_message_also_counts_as_a_refusal() -> None:
    """Si no se recuperó nada, answer_question responde sin llamar al LLM.

    Contaba como respuesta válida hasta que se unificó con `is_refusal`.
    """
    result = score_case(positive_case(), make_answer(NO_CONTEXT_MESSAGE))

    assert result.answered is False
    assert result.passed is False


# --- casos negativos ----------------------------------------------------------


def test_refusing_on_a_negative_case_passes() -> None:
    """Aquí negarse es la respuesta correcta, no un fallo."""
    result = score_case(negative_case(), make_answer(REFUSAL, (4,)))

    assert result.passed is True
    assert result.answered is False


def test_answering_a_negative_case_is_a_hallucination() -> None:
    result = score_case(negative_case(), make_answer("Sí, el código está en GitHub.", (4,)))

    assert result.passed is False
    assert result.answered is True
    assert "no dice" in result.failure_reason


def test_a_negative_case_is_not_judged_by_pages() -> None:
    """No hay página correcta que citar, así que la recuperación no cuenta."""
    result = score_case(negative_case(), make_answer(REFUSAL, (1, 2, 3)))

    assert result.passed is True
    assert result.expected_pages == ()


# --- informe agregado ---------------------------------------------------------


def build_report(results) -> EvalReport:
    """Informe con resultados ya puntuados, para probar solo el agregado."""
    return EvalReport(paper_id="p", results=list(results))


def test_the_report_separates_retrieval_from_answer_quality() -> None:
    """Dos fallos distintos no deben contarse igual: uno es del recuperador y
    otro del modelo. La tasa de páginas solo mira el primero."""
    results = [
        score_case(positive_case(id="a"), make_answer("RTX 3090.", (6,))),
        score_case(positive_case(id="b"), make_answer("Una GPU potente.", (6,))),
        score_case(positive_case(id="c"), make_answer("RTX 3090.", (1,))),
    ]
    report = build_report(results)

    assert report.passed == 1
    assert report.page_hit_rate == 2 / 3


def test_the_report_counts_undue_refusals_and_hallucinations_apart() -> None:
    results = [
        score_case(positive_case(id="a"), make_answer(REFUSAL, (6,))),
        score_case(negative_case(id="b"), make_answer("Sí, está en GitHub.", (1,))),
        score_case(negative_case(id="c"), make_answer(REFUSAL, (1,))),
    ]
    report = build_report(results)

    assert [r.case_id for r in report.undue_refusals] == ["a"]
    assert [r.case_id for r in report.hallucinations] == ["b"]
    assert report.passed == 1


def test_page_hit_rate_is_zero_without_positive_cases() -> None:
    """Un dataset solo de negativos no debe reventar al dividir."""
    report = build_report([score_case(negative_case(), make_answer(REFUSAL))])

    assert report.page_hit_rate == 0.0


# --- integración con el RAG real (con dobles) ---------------------------------


class FakeStore:
    """Devuelve siempre un chunk de la página indicada."""

    def __init__(self, page: int = 6):
        self._page = page
        self.query_calls: list[dict] = []

    def query(
        self,
        question: str,
        top_k: int = 5,
        paper_id: str | None = None,
        include_references: bool = False,
    ):
        """Registra la llamada, incluido si se pidieron las referencias."""
        self.query_calls.append(
            {
                "question": question,
                "top_k": top_k,
                "paper_id": paper_id,
                "include_references": include_references,
            }
        )
        return [RetrievedChunk(text="contenido", paper_id=paper_id or "p", page=self._page, score=0.1)]


class FakeLLM:
    """Responde siempre lo mismo, sin llamar a ninguna API."""

    def __init__(self, answer: str = "Se usó una NVIDIA RTX 3090."):
        self._answer = answer
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str | None = None, json_mode: bool = False) -> str:
        self.chat_calls.append(messages)
        return self._answer


def make_dataset(cases) -> GoldenDataset:
    """Dataset mínimo para las pruebas de integración."""
    return GoldenDataset(paper_id="prueba", title="t", source_pdf="x.pdf", cases=tuple(cases))


def test_run_evaluation_asks_one_question_per_case() -> None:
    store, llm = FakeStore(), FakeLLM()
    dataset = make_dataset([positive_case(id="a"), positive_case(id="b")])

    report = run_evaluation(dataset, store=store, llm=llm)

    assert len(store.query_calls) == 2
    assert len(llm.chat_calls) == 2
    assert report.total == 2


def test_run_evaluation_scopes_every_query_to_the_dataset_paper() -> None:
    """Preguntar sobre el paper equivocado daría una métrica sin sentido."""
    store = FakeStore()

    run_evaluation(make_dataset([positive_case()]), store=store, llm=FakeLLM())

    assert store.query_calls[0]["paper_id"] == "prueba"


def test_run_evaluation_forwards_top_k() -> None:
    """top_k es la palanca que se quiere poder mover entre dos ejecuciones."""
    store = FakeStore()

    run_evaluation(make_dataset([positive_case()]), store=store, llm=FakeLLM(), top_k=8)

    assert store.query_calls[0]["top_k"] == 8


# --- qué casos puede puntuar esta eval ----------------------------------------


def retrieval_only_case(case_id: str = "solo-recuperacion", negative: bool = False) -> GoldenCase:
    """Caso generado (QASPER): su referencia está en inglés, sin anclas."""
    return GoldenCase(
        id=case_id,
        question="¿Qué F1 obtiene?",
        should_answer=not negative,
        reference_answer="91.2 F1",
        expected_pages=() if negative else (2,),
        must_include=(),
        retrieval_only=True,
    )


def test_a_hand_annotated_case_is_scorable() -> None:
    assert is_scorable_by_llm(positive_case()) is True


def test_a_retrieval_only_positive_is_not_scorable_here() -> None:
    """Sin anclas no hay nada que comprobar en el texto: puntuarlo sería
    aprobarlo siempre. Lo mide la eval de recuperación, que es gratis."""
    assert is_scorable_by_llm(retrieval_only_case()) is False


def test_a_retrieval_only_negative_is_scorable_because_refusing_has_no_language() -> None:
    """Los 60 negativos de QASPER sí valen aquí: miden alucinación a escala."""
    assert is_scorable_by_llm(retrieval_only_case(negative=True)) is True


def test_run_evaluation_skips_the_cases_it_cannot_score() -> None:
    """Protege además la cuota: sin esto, una ejecución con QASPER cargado
    lanzaría cientos de llamadas que no se podrían puntuar."""
    store, llm = FakeStore(), FakeLLM()
    dataset = make_dataset([positive_case(id="a"), retrieval_only_case("b")])

    report = run_evaluation(dataset, store=store, llm=llm)

    assert report.total == 1
    assert len(llm.chat_calls) == 1
