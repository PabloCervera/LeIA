"""Tests del Agente Resumen.

run_summarizer también es función pura: lee extraction + evaluation y no
llama a ningún LLM. Ese "sin LLM" es una decisión de diseño (cero riesgo de
alucinación) y por eso hay un test que lo fija explícitamente.
"""
from src.agents.extractor import ExtractionResult, SourcedItem
from src.agents.rigor import ChecklistItemEvaluation, ChecklistStatus, EvaluationResult
from src.agents.summarizer import _NOT_SPECIFIED, SummaryResult, run_summarizer


def make_extraction(paper_id: str = "paper-a", **overrides) -> ExtractionResult:
    fields = {
        "research_question": None,
        "methodology": None,
        "dataset": None,
        "code_availability": None,
        "result_variation": None,
        "compute_infrastructure": None,
        "metrics": [],
        "results": [],
        "hyperparameters": [],
    }
    fields.update(overrides)
    return ExtractionResult(paper_id=paper_id, **fields)


def make_evaluation(statuses: dict[str, ChecklistStatus], paper_id: str = "paper-a") -> EvaluationResult:
    return EvaluationResult(
        paper_id=paper_id,
        items=[
            ChecklistItemEvaluation(item=item, status=status, justification=f"just-{item}", pages=(1,))
            for item, status in statuses.items()
        ],
    )


def summarize(extraction: ExtractionResult, evaluation: EvaluationResult) -> SummaryResult:
    state = {
        "paper_id": extraction.paper_id,
        "extraction": extraction,
        "evaluation": evaluation,
        "summary": None,
    }
    return run_summarizer(state)["summary"]


def test_run_summarizer_returns_only_the_summary_key() -> None:
    update = run_summarizer(
        {
            "paper_id": "paper-a",
            "extraction": make_extraction(),
            "evaluation": make_evaluation({}),
            "summary": None,
        }
    )

    assert list(update.keys()) == ["summary"]
    assert isinstance(update["summary"], SummaryResult)


def test_run_summarizer_propagates_the_paper_id() -> None:
    summary = summarize(make_extraction(paper_id="paper-z"), make_evaluation({}, paper_id="paper-z"))

    assert summary.paper_id == "paper-z"


# --- overview ----------------------------------------------------------------


def test_overview_uses_the_three_narrative_fields() -> None:
    extraction = make_extraction(
        research_question=SourcedItem(value="¿Funciona X?", pages=(1,)),
        methodology=SourcedItem(value="SLAM monocular", pages=(2,)),
        dataset=SourcedItem(value="Hamlyn", pages=(3,)),
    )

    overview = summarize(extraction, make_evaluation({})).overview

    assert "Pregunta de investigación: ¿Funciona X?" in overview
    assert "Metodología: SLAM monocular" in overview
    assert "Dataset: Hamlyn" in overview


def test_overview_falls_back_to_a_neutral_phrase_for_missing_fields() -> None:
    """Nunca inventa: si el campo no está, lo dice."""
    overview = summarize(make_extraction(), make_evaluation({})).overview

    assert overview.count(_NOT_SPECIFIED) == 3


def test_overview_never_mentions_metrics_or_results_it_only_uses_extraction() -> None:
    extraction = make_extraction(metrics=[SourcedItem(value="accuracy 0.99", pages=(4,))])

    assert "accuracy" not in summarize(extraction, make_evaluation({})).overview


# --- strengths / limitations -------------------------------------------------


def test_strengths_are_only_the_cumple_items() -> None:
    evaluation = make_evaluation(
        {
            "dataset": ChecklistStatus.CUMPLE,
            "metrics": ChecklistStatus.PARCIAL,
            "results": ChecklistStatus.NO_CUMPLE,
            "code_availability": ChecklistStatus.NO_APLICA,
        }
    )

    strengths = summarize(make_extraction(), evaluation).strengths

    assert strengths == ["dataset: just-dataset"]


def test_limitations_join_parcial_and_no_cumple_with_the_status_visible() -> None:
    evaluation = make_evaluation(
        {"metrics": ChecklistStatus.PARCIAL, "results": ChecklistStatus.NO_CUMPLE}
    )

    limitations = summarize(make_extraction(), evaluation).limitations

    assert limitations == ["metrics (parcial): just-metrics", "results (no_cumple): just-results"]


def test_no_aplica_items_appear_in_neither_list() -> None:
    """Un ítem que no aplica no es ni fortaleza ni carencia: se excluye de las dos."""
    evaluation = make_evaluation({"compute_infrastructure": ChecklistStatus.NO_APLICA})

    summary = summarize(make_extraction(), evaluation)

    assert summary.strengths == []
    assert summary.limitations == []


# --- citations ---------------------------------------------------------------


def test_citations_flatten_single_fields_and_list_fields_skipping_the_nones() -> None:
    extraction = make_extraction(
        research_question=SourcedItem(value="pregunta", pages=(1,)),
        dataset=SourcedItem(value="dataset", pages=(2,)),
        metrics=[SourcedItem(value="accuracy", pages=(3,))],
        hyperparameters=[SourcedItem(value="lr 1e-4", pages=(4,))],
    )

    citations = summarize(extraction, make_evaluation({})).citations

    assert [(c.value, c.page) for c in citations] == [
        ("pregunta", 1),
        ("dataset", 2),
        ("accuracy", 3),
        ("lr 1e-4", 4),
    ]


def test_citations_are_empty_when_nothing_was_extracted() -> None:
    assert summarize(make_extraction(), make_evaluation({})).citations == []


def test_citations_are_not_deduplicated_by_page_documented_todo() -> None:
    """Dos campos citando la misma página aparecen dos veces: comportamiento
    conocido y aceptado por ahora (ver TODO en _build_citations)."""
    extraction = make_extraction(
        research_question=SourcedItem(value="pregunta", pages=(1,)),
        methodology=SourcedItem(value="metodología", pages=(1,)),
    )

    assert [c.page for c in summarize(extraction, make_evaluation({})).citations] == [1, 1]
