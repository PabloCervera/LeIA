"""Tests del Agente Comparador.

Compara criterios de reproducibilidad, no contenido. Se probó primero a poner
los campos en prosa uno al lado de otro y no funcionó: con dos papers reales
las celdas quedaban recortadas a 16 caracteres y no se podía comparar nada.

Es una función pura sobre varias `ExtractionResult`: ni LLM ni RAG.
"""
from src.agents.comparator import CriterionRow, compare
from src.agents.extractor import ExtractionResult, SourcedItem
from src.agents.rigor import ChecklistStatus

# Valor por encima del umbral de rigor.py, para que el criterio salga CUMPLE.
SUSTANCIAL = "Un valor descrito con detalle suficiente para superar el umbral."


def item(valor: str = SUSTANCIAL, *paginas: int) -> SourcedItem:
    """Un dato extraído con las páginas que lo respaldan."""
    return SourcedItem(value=valor, pages=paginas or (1,))


def extraction(paper_id: str, **overrides) -> ExtractionResult:
    """ExtractionResult vacío salvo lo que pida el test."""
    campos = {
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
    campos.update(overrides)
    return ExtractionResult(paper_id=paper_id, **campos)


def fila(resultado, criterio: str) -> CriterionRow:
    """La fila de un criterio concreto."""
    return next(row for row in resultado.rows if row.item == criterio)


# --- la tabla -----------------------------------------------------------------


def test_the_rows_are_the_checklist_criteria_in_its_own_order() -> None:
    """El orden lo fija `rigor.py`, no el comparador: así un criterio nuevo
    aparece aquí solo."""
    resultado = compare([extraction("a"), extraction("b")])

    assert [row.item for row in resultado.rows] == [
        "methodology", "dataset", "code_availability", "result_variation",
        "compute_infrastructure", "metrics", "results", "hyperparameters",
    ]


def test_the_column_order_is_the_one_the_user_asked_for() -> None:
    """Comparar es una lectura: si nombró b antes que a, será por algo."""
    assert compare([extraction("b"), extraction("a")]).paper_ids == ("b", "a")


def test_each_paper_gets_its_status_for_every_criterion() -> None:
    resultado = compare([extraction("a", dataset=item()), extraction("b")])

    row = fila(resultado, "dataset")
    assert row.statuses["a"] == ChecklistStatus.CUMPLE
    assert row.statuses["b"] == ChecklistStatus.NO_CUMPLE


def test_a_row_keeps_the_pages_that_back_each_paper() -> None:
    """Para poder decir dónde mirar cuando solo uno cumple el criterio."""
    resultado = compare([extraction("a", dataset=item(SUSTANCIAL, 5, 7))])

    assert fila(resultado, "dataset").pages["a"] == (5, 7)


def test_an_empty_comparison_has_no_rows() -> None:
    assert compare([]).rows == []


# --- lo que hace interesante una comparación ----------------------------------


def test_a_criterion_only_one_paper_meets_is_distinctive() -> None:
    """Es la observación con más valor: no que dos papers coincidan, sino que
    uno documente algo que el otro calla."""
    resultado = compare([
        extraction("a", metrics=[item()], compute_infrastructure=item()),
        extraction("b", metrics=[item()]),
    ])

    assert "compute_infrastructure" in [row.item for row in resultado.distinctive]


def test_a_criterion_both_papers_meet_is_not_distinctive() -> None:
    resultado = compare([extraction("a", dataset=item()), extraction("b", dataset=item())])

    assert "dataset" not in [row.item for row in resultado.distinctive]


def test_a_criterion_nobody_meets_is_a_shared_gap() -> None:
    """Un hueco del área, no de un paper concreto. Es lo que salió al comparar
    dos papers de NLP reales: ninguno documentaba hardware ni código."""
    resultado = compare([extraction("a"), extraction("b")])

    assert "code_availability" in [row.item for row in resultado.shared_gaps]


def test_a_single_paper_has_nothing_distinctive() -> None:
    """Con un solo paper, "solo lo cumple uno" no significa nada."""
    resultado = compare([extraction("a", dataset=item())])

    assert resultado.distinctive == []


def test_a_partial_criterion_does_not_count_as_met() -> None:
    """PARCIAL no es cumplir: contarlo como tal inflaría la comparación.

    Rigor ya no produce PARCIAL (salía de una heurística de longitud), pero el
    valor sigue existiendo para lo ya guardado y para quien lo consuma, así que
    se prueba sobre la fila directamente.
    """
    from src.agents.comparator import CriterionRow

    fila_parcial = CriterionRow(
        item="dataset",
        statuses={"a": ChecklistStatus.PARCIAL, "b": ChecklistStatus.NO_CUMPLE},
    )

    assert fila_parcial.met_by == ()


def test_a_negated_criterion_does_not_count_as_met() -> None:
    """Un paper que dice que NO publica su código no lo cumple, aunque lo diga
    con un párrafo entero."""
    negado = item("The authors state that the code will not be released.")
    negado.estado = "negado"

    resultado = compare([extraction("a", code_availability=negado, metrics=[item("MAE")]), extraction("b")])

    assert fila(resultado, "code_availability").statuses["a"] == ChecklistStatus.NO_CUMPLE
    assert fila(resultado, "code_availability").met_by == ()


# --- puntuación ---------------------------------------------------------------


def test_the_score_counts_met_over_applicable() -> None:
    resultado = compare([extraction("a", metrics=[item()], compute_infrastructure=item())])

    cumple, aplican = resultado.scores["a"]
    assert cumple == 2
    assert aplican == 8


def test_criteria_that_do_not_apply_are_out_of_the_denominator() -> None:
    """Un paper sin experimentos no suspende por no reportar GPUs."""
    _, aplican = compare([extraction("a")]).scores["a"]

    assert aplican < 8


def test_the_best_documented_paper_is_named() -> None:
    resultado = compare([extraction("a", dataset=item()), extraction("b")])

    assert resultado.best_documented() == "a"


def test_a_tie_names_nobody() -> None:
    """Inventar un ganador donde no lo hay es el tipo de conclusión de más que
    este proyecto lleva evitando."""
    assert compare([extraction("a"), extraction("b")]).best_documented() is None


def test_an_empty_comparison_names_nobody() -> None:
    assert compare([]).best_documented() is None
