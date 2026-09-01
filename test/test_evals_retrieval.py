"""Tests de la evaluación de solo recuperación.

Esta eval existe porque `page_hit` no depende del LLM: permite barrer top_k,
tamaño de chunk y modelo de embeddings sin gastar cuota de API.
"""
from evals.dataset import GoldenCase, GoldenDataset
from evals.retrieval import RetrievalReport, RetrievalResult, evaluate_retrieval
from src.vectorstore.chroma_store import RetrievedChunk


class FakeStore:
    """Devuelve las páginas que se le digan, en ese orden."""

    def __init__(self, pages: tuple[int, ...] = (6,)):
        self._pages = pages
        self.query_calls: list[dict] = []

    def query(
        self,
        question: str,
        top_k: int = 5,
        paper_id: str | None = None,
        include_references: bool = False,
    ):
        """Registra la llamada y devuelve un chunk por página configurada."""
        self.query_calls.append(
            {
                "question": question,
                "top_k": top_k,
                "paper_id": paper_id,
                "include_references": include_references,
            }
        )
        return [
            RetrievedChunk(text="t", paper_id=paper_id or "p", page=page, score=0.1)
            for page in self._pages[:top_k]
        ]


def positive_case(case_id: str = "positivo", pages: tuple[int, ...] = (6,)) -> GoldenCase:
    """Caso con respuesta en el paper y páginas esperadas."""
    return GoldenCase(
        id=case_id,
        question="¿Qué GPU se usó?",
        should_answer=True,
        reference_answer="Una RTX 3090.",
        expected_pages=pages,
        must_include=("3090",),
    )


def negative_case(case_id: str = "negativo") -> GoldenCase:
    """Caso sin respuesta en el paper."""
    return GoldenCase(
        id=case_id,
        question="¿Está el código publicado?",
        should_answer=False,
        reference_answer="No lo menciona.",
    )


def make_dataset(cases) -> GoldenDataset:
    """Dataset mínimo para las pruebas."""
    return GoldenDataset(paper_id="prueba", title="t", source_pdf="x.pdf", cases=tuple(cases))


# --- acierto y posición -------------------------------------------------------


def test_a_result_hits_when_an_expected_page_was_retrieved() -> None:
    result = RetrievalResult("c", "q", expected_pages=(6,), retrieved_pages=(2, 6, 9))

    assert result.hit is True


def test_a_result_misses_when_no_expected_page_was_retrieved() -> None:
    result = RetrievalResult("c", "q", expected_pages=(6,), retrieved_pages=(2, 9))

    assert result.hit is False
    assert result.rank is None


def test_the_rank_is_the_position_of_the_first_expected_page() -> None:
    """No es lo mismo traer la página buena la primera que la quinta: si llega
    la última, el LLM la lee enterrada entre cuatro fragmentos que no vienen
    a cuento."""
    result = RetrievalResult("c", "q", expected_pages=(6,), retrieved_pages=(2, 9, 6))

    assert result.rank == 3


def test_the_rank_is_one_when_the_first_chunk_is_already_correct() -> None:
    result = RetrievalResult("c", "q", expected_pages=(6, 7), retrieved_pages=(7, 1))

    assert result.rank == 1


# --- agregado -----------------------------------------------------------------


def test_the_report_counts_hits_and_lists_misses() -> None:
    report = RetrievalReport(
        label="x",
        results=[
            RetrievalResult("a", "q", (6,), (6,)),
            RetrievalResult("b", "q", (5,), (1, 2)),
        ],
    )

    assert report.hits == 1
    assert report.hit_rate == 0.5
    assert [m.case_id for m in report.misses] == ["b"]


def test_the_mean_rank_ignores_the_misses() -> None:
    """Promediar la posición de algo que no se encontró no significa nada."""
    report = RetrievalReport(
        label="x",
        results=[
            RetrievalResult("a", "q", (6,), (6,)),
            RetrievalResult("b", "q", (5,), (1, 5)),
            RetrievalResult("c", "q", (4,), (1, 2)),
        ],
    )

    assert report.mean_rank == 1.5


def test_the_mean_rank_is_none_without_any_hit() -> None:
    report = RetrievalReport(label="x", results=[RetrievalResult("a", "q", (6,), (1,))])

    assert report.mean_rank is None


def test_an_empty_report_does_not_divide_by_zero() -> None:
    report = RetrievalReport(label="x")

    assert report.hit_rate == 0.0
    assert report.mean_rank is None


# --- recorrido del dataset ----------------------------------------------------


def test_negative_cases_are_skipped() -> None:
    """Un negativo no tiene página correcta que recuperar: puntuarlo aquí
    mezclaría la calidad del buscador con la del LLM negándose."""
    dataset = make_dataset([positive_case(), negative_case()])
    store = FakeStore()

    report = evaluate_retrieval(dataset, store)

    assert report.total == 1
    assert len(store.query_calls) == 1


def test_every_query_is_scoped_to_the_dataset_paper() -> None:
    store = FakeStore()

    evaluate_retrieval(make_dataset([positive_case()]), store)

    assert store.query_calls[0]["paper_id"] == "prueba"


def test_top_k_is_forwarded_because_it_is_the_parameter_being_swept() -> None:
    store = FakeStore()

    evaluate_retrieval(make_dataset([positive_case()]), store, top_k=12)

    assert store.query_calls[0]["top_k"] == 12


def test_the_bibliography_stays_excluded_by_default() -> None:
    store = FakeStore()

    evaluate_retrieval(make_dataset([positive_case()]), store)

    assert store.query_calls[0]["include_references"] is False


def test_the_label_defaults_to_the_top_k_used() -> None:
    """Las ejecuciones se comparan entre sí, así que cada una debe saber
    con qué configuración se hizo."""
    report = evaluate_retrieval(make_dataset([positive_case()]), FakeStore(), top_k=8)

    assert report.label == "top_k=8"
