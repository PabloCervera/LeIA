"""Tests de la persistencia de extracciones.

Existe para que comparar papers no obligue a reextraerlos. Lo que más importa
aquí es que una extracción vieja no se cuele como actual: enseñar datos de otra
versión del documento sin avisar es el fallo silencioso de siempre.
"""
import json

import pytest

from src.agents.extractor import ExtractionResult, SourcedItem
from src.analysis_store import (
    NotAnalyzedError,
    extraction_path,
    load_extraction,
    save_extraction,
)


def item(valor: str, *paginas: int) -> SourcedItem:
    """Un dato extraído con las páginas que lo respaldan."""
    return SourcedItem(value=valor, pages=paginas or (1,))


def extraction(paper_id: str = "prueba", **overrides) -> ExtractionResult:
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


# --- ida y vuelta -------------------------------------------------------------


def test_an_extraction_survives_the_round_trip(tmp_path) -> None:
    original = extraction(
        dataset=item("C3VD y EndoMapper", 5, 7),
        metrics=[item("MAE 4.37", 6), item("RMSE 6.31", 6)],
    )

    save_extraction(original, chunk_count=75, directory=tmp_path)
    recuperada = load_extraction("prueba", directory=tmp_path).extraction

    assert recuperada == original


def test_the_pages_come_back_as_a_tuple(tmp_path) -> None:
    """JSON no tiene tuplas: sin reconstruirlas, comparar SourcedItem fallaría."""
    save_extraction(extraction(dataset=item("C3VD", 5, 7)), chunk_count=1, directory=tmp_path)

    assert load_extraction("prueba", directory=tmp_path).extraction.dataset.pages == (5, 7)


def test_empty_fields_stay_empty(tmp_path) -> None:
    save_extraction(extraction(), chunk_count=1, directory=tmp_path)

    recuperada = load_extraction("prueba", directory=tmp_path).extraction
    assert recuperada.dataset is None
    assert recuperada.metrics == []


def test_the_format_warning_is_preserved(tmp_path) -> None:
    """Si el modelo rompió el formato al analizar, la comparación tiene que
    seguir sabiéndolo: si no, esos huecos se leerían como papers que callan."""
    original = extraction()
    original.unparsed_groups = ("experimentos",)

    save_extraction(original, chunk_count=1, directory=tmp_path)

    assert load_extraction("prueba", directory=tmp_path).extraction.unparsed_groups == ("experimentos",)


# --- caducidad ----------------------------------------------------------------


def test_an_extraction_is_stale_when_the_paper_changed(tmp_path) -> None:
    """Reingestar un paper deja la extracción hablando de otra versión del
    documento. Compararla sin avisar sería enseñar datos viejos como actuales."""
    save_extraction(extraction(), chunk_count=75, directory=tmp_path)

    guardada = load_extraction("prueba", directory=tmp_path)

    assert guardada.is_stale(current_chunk_count=90) is True
    assert guardada.is_stale(current_chunk_count=75) is False


def test_the_analysis_date_is_recorded(tmp_path) -> None:
    """Para poder decirle al usuario de cuándo son los datos que está viendo."""
    save_extraction(extraction(), chunk_count=1, directory=tmp_path)

    assert load_extraction("prueba", directory=tmp_path).analyzed_at


# --- ausencias y errores ------------------------------------------------------


def test_a_paper_never_analyzed_says_so(tmp_path) -> None:
    """Se distingue de "el paper no existe": son dos problemas con dos
    soluciones distintas, y decir cuál ahorra adivinar."""
    with pytest.raises(NotAnalyzedError, match="no se ha analizado"):
        load_extraction("fantasma", directory=tmp_path)


def test_a_corrupt_file_is_reported_as_not_analyzed(tmp_path) -> None:
    """Se resuelve igual que la ausencia —volver a ejecutar --analyze— así que
    no merece una excepción distinta."""
    ruta = extraction_path("roto", tmp_path)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text("{esto no es json", encoding="utf-8")

    with pytest.raises(NotAnalyzedError, match="--analyze"):
        load_extraction("roto", directory=tmp_path)


def test_a_file_missing_its_fields_is_also_reported(tmp_path) -> None:
    ruta = extraction_path("incompleto", tmp_path)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps({"paper_id": "incompleto"}), encoding="utf-8")

    with pytest.raises(NotAnalyzedError):
        load_extraction("incompleto", directory=tmp_path)


def test_saving_creates_the_directory(tmp_path) -> None:
    destino = save_extraction(extraction(), chunk_count=1, directory=tmp_path / "nueva")

    assert destino.exists()
