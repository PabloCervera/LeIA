"""Tests del cargador de datasets dorados y del propio dataset de LightDepth.

Hay dos clases de test aquí: los que validan el cargador con JSON escrito al
vuelo, y los que validan el contenido real anotado a mano contra el paper.
"""
import json
from pathlib import Path

import pytest

from evals.dataset import (
    GOLDEN_DIR,
    GoldenDatasetError,
    load_all_golden_datasets,
    load_golden_dataset,
)
from src.ingest.parser import SimplePDFParser

LIGHTDEPTH = GOLDEN_DIR / "lightdepth.json"
PAPER_PDF = Path(__file__).resolve().parent.parent / "prueba.pdf"


def write_dataset(tmp_path, cases: list[dict], paper: dict | None = None):
    """Escribe un dataset mínimo en disco y devuelve su ruta."""
    payload = {"paper": paper if paper is not None else {"paper_id": "p"}, "cases": cases}
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def valid_case(**overrides) -> dict:
    """Un caso positivo válido, con lo justo para pasar la validación."""
    case = {
        "id": "un-caso",
        "question": "¿Una pregunta?",
        "should_answer": True,
        "reference_answer": "La respuesta correcta.",
        "expected_pages": [3],
        "must_include": ["ancla"],
    }
    case.update(overrides)
    return case


# --- carga y validación -------------------------------------------------------


def test_loads_a_minimal_valid_dataset(tmp_path) -> None:
    """El camino feliz: un caso bien escrito se carga tal cual."""
    dataset = load_golden_dataset(write_dataset(tmp_path, [valid_case()]))

    assert dataset.paper_id == "p"
    assert len(dataset) == 1
    assert dataset.cases[0].expected_pages == (3,)


def test_a_missing_file_raises_file_not_found(tmp_path) -> None:
    """Un dataset que no existe no es un error de formato, es otra cosa."""
    with pytest.raises(FileNotFoundError):
        load_golden_dataset(tmp_path / "no-existe.json")


def test_malformed_json_raises_golden_dataset_error(tmp_path) -> None:
    """El error de json no debe escapar: quien llama captura GoldenDatasetError."""
    path = tmp_path / "roto.json"
    path.write_text("{esto no es json", encoding="utf-8")

    with pytest.raises(GoldenDatasetError):
        load_golden_dataset(path)


def test_a_positive_case_without_keywords_is_rejected(tmp_path) -> None:
    """Sin nada que comprobar el caso aprobaría siempre.

    Es el fallo más peligroso de un dataset: no rompe nada, solo infla la
    métrica y da una falsa sensación de cobertura.
    """
    path = write_dataset(tmp_path, [valid_case(must_include=[])])

    with pytest.raises(GoldenDatasetError, match="aprobaría siempre"):
        load_golden_dataset(path)


def test_a_positive_case_without_pages_is_rejected(tmp_path) -> None:
    """Si se espera respuesta, hay que decir de qué página debería salir."""
    with pytest.raises(GoldenDatasetError, match="páginas"):
        load_golden_dataset(write_dataset(tmp_path, [valid_case(expected_pages=[])]))


def test_a_negative_case_cannot_demand_pages(tmp_path) -> None:
    """Si el paper no lo dice, no hay página buena que citar: sería contradictorio."""
    case = valid_case(should_answer=False, expected_pages=[2], must_include=[])

    with pytest.raises(GoldenDatasetError):
        load_golden_dataset(write_dataset(tmp_path, [case]))


def test_a_negative_case_is_valid_without_pages_or_keywords(tmp_path) -> None:
    """El caso negativo bien escrito sí se carga."""
    case = valid_case(should_answer=False, expected_pages=[], must_include=[])

    dataset = load_golden_dataset(write_dataset(tmp_path, [case]))

    assert dataset.cases[0].is_negative is True


def test_a_case_without_reference_answer_is_rejected(tmp_path) -> None:
    """Hoy no se puntúa, pero es el ground truth que necesitará Ragas."""
    with pytest.raises(GoldenDatasetError, match="Ragas"):
        load_golden_dataset(write_dataset(tmp_path, [valid_case(reference_answer="")]))


def test_page_zero_is_rejected_because_pages_start_at_one(tmp_path) -> None:
    """Las páginas se numeran como las ve el usuario al abrir el PDF."""
    with pytest.raises(GoldenDatasetError, match="desde 1"):
        load_golden_dataset(write_dataset(tmp_path, [valid_case(expected_pages=[0])]))


def test_duplicate_ids_are_rejected(tmp_path) -> None:
    """Con ids repetidos no se puede seguir un caso entre dos ejecuciones."""
    cases = [valid_case(id="repetido"), valid_case(id="repetido")]

    with pytest.raises(GoldenDatasetError, match="repetidos"):
        load_golden_dataset(write_dataset(tmp_path, cases))


def test_an_empty_dataset_is_rejected(tmp_path) -> None:
    """Un dataset sin casos pasaría las evals sin medir nada."""
    with pytest.raises(GoldenDatasetError, match="ni un caso"):
        load_golden_dataset(write_dataset(tmp_path, []))


# --- el dataset real de LightDepth -------------------------------------------


def test_the_lightdepth_dataset_loads() -> None:
    """El dataset anotado a mano cumple su propio formato."""
    dataset = load_golden_dataset(LIGHTDEPTH)

    assert dataset.paper_id == "prueba"
    assert "LightDepth" in dataset.title
    assert len(dataset) >= 15


def test_the_lightdepth_dataset_has_negative_cases() -> None:
    """Sin casos negativos el dataset no mide la alucinación, que es medio sprint."""
    dataset = load_golden_dataset(LIGHTDEPTH)

    negative_ids = {case.id for case in dataset.negatives}
    assert {"code-availability-absent", "result-variation-absent"} <= negative_ids


def test_the_lightdepth_pages_are_within_the_paper() -> None:
    """El paper tiene 11 páginas: citar la 12 sería un error de anotación."""
    dataset = load_golden_dataset(LIGHTDEPTH)

    for case in dataset.cases:
        for page in case.expected_pages:
            assert 1 <= page <= 11, f"{case.id} apunta a la página {page}"


def test_the_lightdepth_dataset_covers_every_extractor_field() -> None:
    """Los 9 campos del Extractor son donde falló el Sprint 2.

    Si un campo se queda sin caso, ese campo sigue sin medirse y el sprint no
    cumple su objetivo.
    """
    dataset = load_golden_dataset(LIGHTDEPTH)
    covered = {case.extractor_field for case in dataset.cases if case.extractor_field}

    assert covered == {
        "research_question",
        "methodology",
        "dataset",
        "code_availability",
        "result_variation",
        "compute_infrastructure",
        "metrics",
        "results",
        "hyperparameters",
    }


def test_load_all_finds_the_lightdepth_dataset() -> None:
    """La carga por carpeta encuentra el dataset anotado a mano.

    No se comprueba el total: junto a este conviven los generados desde
    QASPER, que están en una subcarpeta y cuyo número depende de cuántos
    papers se hayan convertido.
    """
    paper_ids = [d.paper_id for d in load_all_golden_datasets()]

    assert "prueba" in paper_ids


def test_load_all_also_reaches_the_generated_datasets_in_subfolders() -> None:
    """Los de QASPER viven en evals/golden/qasper/ para no mezclarse con el
    anotado a mano, así que la carga tiene que ser recursiva."""
    generated = GOLDEN_DIR / "qasper"
    if not generated.exists():
        return

    paper_ids = [d.paper_id for d in load_all_golden_datasets()]

    assert any(pid.startswith("qasper-") for pid in paper_ids)


# El PDF NO está en el repositorio: es un paper de ICCV 2023 con copyright de sus
# autores, y redistribuirlo en un repositorio público no es nuestra decisión. Se
# retiró del árbol y de todo el historial antes de publicarlo. Para ejecutar este
# test, descárgalo y guárdalo en la raíz con el nombre `prueba.pdf` (está en
# .gitignore, así que no se versiona por error):
#   https://openaccess.thecvf.com/content/ICCV2023/papers/Rodriguez-Puigvert_LightDepth_Single-View_Depth_Self-Supervision_from_Illumination_Decline_ICCV_2023_paper.pdf
# Sin él, el test se omite: en CI pierde esta cobertura, y localmente se nota
# porque aparece como `skipped` en el resumen.
@pytest.mark.skipif(
    not PAPER_PDF.exists(),
    reason="falta prueba.pdf (el paper de LightDepth, no incluido por su copyright): ver el comentario sobre este test",
)
def test_every_keyword_really_appears_in_the_page_the_dataset_claims() -> None:
    """Contrasta la anotación a mano contra el PDF de verdad.

    Es el único test que puede cazar un error de anotación humana: que alguien
    escriba la página equivocada o una palabra clave que no está donde dice.
    Un dataset dorado mal anotado no rompe nada, solo mide mal para siempre.

    Sigue siendo offline y determinista: lee `prueba.pdf` en local, sin red ni
    API. El PDF no se versiona (ver el comentario sobre este test).
    """
    paper = SimplePDFParser().parse(PAPER_PDF, "prueba")
    pages = {page.page_number: page.text.lower() for page in paper.page_list}
    dataset = load_golden_dataset(LIGHTDEPTH)

    for case in dataset.cases:
        for keyword in case.must_include:
            found_in = {n for n, text in pages.items() if keyword.lower() in text}
            assert found_in & set(case.expected_pages), (
                f"{case.id}: {keyword!r} aparece en las páginas {sorted(found_in)}, "
                f"pero el dataset dice {list(case.expected_pages)}"
            )
