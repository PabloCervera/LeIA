"""Tests del Agente Rigor.

run_rigor es una función pura sobre state["extraction"]: no hace falta ni
FakeStore ni FakeLLM, solo construir ExtractionResult a mano.
"""
from src.agents.extractor import ExtractionResult, SourcedItem
from src.agents.rigor import (
    _MIN_SUBSTANTIAL_LENGTH,
    ChecklistStatus,
    EvaluationResult,
    _has_experiments,
    run_rigor,
)

# Valor largo: por encima del umbral -> CUMPLE. Valor corto: por debajo -> PARCIAL.
LONG_VALUE = "x" * (_MIN_SUBSTANTIAL_LENGTH + 10)
SHORT_VALUE = "x" * (_MIN_SUBSTANTIAL_LENGTH - 10)

CHECKLIST_ITEMS = [
    "methodology",
    "dataset",
    "code_availability",
    "result_variation",
    "compute_infrastructure",
    "metrics",
    "results",
    "hyperparameters",
]


def make_extraction(paper_id: str = "paper-a", **overrides) -> ExtractionResult:
    """ExtractionResult vacío por defecto; se rellena solo lo que el test necesita."""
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


def make_state(extraction: ExtractionResult) -> dict:
    return {"paper_id": extraction.paper_id, "extraction": extraction, "evaluation": None, "summary": None}


def status_of(evaluation: EvaluationResult, item: str) -> ChecklistStatus:
    return next(i.status for i in evaluation.items if i.item == item)


def evaluate(**overrides) -> EvaluationResult:
    return run_rigor(make_state(make_extraction(**overrides)))["evaluation"]


def with_experiments(**overrides) -> EvaluationResult:
    """metrics no vacío = el paper tiene componente empírico (ver _has_experiments)."""
    overrides.setdefault("metrics", [SourcedItem(value=LONG_VALUE, pages=(5,))])
    return evaluate(**overrides)


# --- _has_experiments --------------------------------------------------------


def test_has_experiments_is_false_without_metrics_nor_results() -> None:
    assert _has_experiments(make_extraction()) is False


def test_has_experiments_is_true_with_only_metrics() -> None:
    assert _has_experiments(make_extraction(metrics=[SourcedItem(value="acc 0.9", pages=(1,))])) is True


def test_has_experiments_is_true_with_only_results() -> None:
    assert _has_experiments(make_extraction(results=[SourcedItem(value="mejora un 3%", pages=(1,))])) is True


# --- forma del resultado -----------------------------------------------------


def test_run_rigor_returns_only_the_evaluation_key() -> None:
    update = run_rigor(make_state(make_extraction()))

    assert list(update.keys()) == ["evaluation"]
    assert isinstance(update["evaluation"], EvaluationResult)


def test_run_rigor_evaluates_the_eight_checklist_items() -> None:
    evaluation = evaluate()

    assert [i.item for i in evaluation.items] == CHECKLIST_ITEMS


def test_run_rigor_propagates_the_paper_id_of_the_extraction() -> None:
    assert evaluate(paper_id="paper-z").paper_id == "paper-z"


# --- campos únicos: CUMPLE / PARCIAL / NO_CUMPLE -----------------------------


def test_a_substantial_value_is_cumple_and_keeps_its_page() -> None:
    evaluation = with_experiments(dataset=SourcedItem(value=LONG_VALUE, pages=(7,)))

    item = next(i for i in evaluation.items if i.item == "dataset")
    assert item.status == ChecklistStatus.CUMPLE
    assert item.justification == LONG_VALUE
    assert item.page == 7


def test_a_short_value_is_parcial_because_it_reads_as_vague() -> None:
    evaluation = with_experiments(dataset=SourcedItem(value=SHORT_VALUE, pages=(7,)))

    item = next(i for i in evaluation.items if i.item == "dataset")
    assert item.status == ChecklistStatus.PARCIAL
    assert item.page == 7


def test_a_missing_value_is_no_cumple_and_has_no_page_to_cite() -> None:
    evaluation = with_experiments()

    item = next(i for i in evaluation.items if i.item == "dataset")
    assert item.status == ChecklistStatus.NO_CUMPLE
    assert item.page is None


# --- heurística NO_APLICA ----------------------------------------------------


def test_without_experiments_the_three_empirical_items_are_no_aplica() -> None:
    """Un paper puramente teórico no "incumple" por no reportar GPUs."""
    evaluation = evaluate()

    for item in ("code_availability", "result_variation", "compute_infrastructure"):
        assert status_of(evaluation, item) == ChecklistStatus.NO_APLICA


def test_with_experiments_the_same_three_items_missing_are_no_cumple() -> None:
    evaluation = with_experiments()

    for item in ("code_availability", "result_variation", "compute_infrastructure"):
        assert status_of(evaluation, item) == ChecklistStatus.NO_CUMPLE


def test_methodology_and_dataset_are_always_applicable_even_without_experiments() -> None:
    """Todo paper tiene metodología: su ausencia es NO_CUMPLE, nunca NO_APLICA."""
    evaluation = evaluate()

    assert status_of(evaluation, "methodology") == ChecklistStatus.NO_CUMPLE
    assert status_of(evaluation, "dataset") == ChecklistStatus.NO_CUMPLE


# --- campos lista ------------------------------------------------------------


def test_an_empty_list_field_is_no_cumple_never_no_aplica() -> None:
    """Asimetría de diseño: la lista vacía *es* la señal de "sin experimentos",
    así que marcarla NO_APLICA respecto a sí misma sería circular."""
    evaluation = evaluate()

    for item in ("metrics", "results", "hyperparameters"):
        assert status_of(evaluation, item) == ChecklistStatus.NO_CUMPLE


def test_a_list_field_joins_every_value_and_cites_the_first_page() -> None:
    evaluation = evaluate(
        metrics=[SourcedItem(value="accuracy 0.91", pages=(4,)), SourcedItem(value="F1 0.88", pages=(6,))]
    )

    item = next(i for i in evaluation.items if i.item == "metrics")
    assert item.status == ChecklistStatus.CUMPLE
    assert item.justification == "accuracy 0.91; F1 0.88"
    assert item.page == 4


def test_a_short_list_value_is_still_cumple_the_threshold_only_applies_to_single_fields() -> None:
    evaluation = evaluate(metrics=[SourcedItem(value="F1 0.88", pages=(4,))])

    assert status_of(evaluation, "metrics") == ChecklistStatus.CUMPLE
