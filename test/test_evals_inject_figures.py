"""Tests del experimento de cifras inyectadas: su lógica pura, sin LLM ni modelo.

Lo que importa es que el experimento sea reproducible (semilla fija) y que cada
tipo de falsificación haga lo que dice, porque sus cifras acaban en el README.
"""
import re

from evals.inject_figures import Afirmacion, estado, estado_anterior, evaluar, fabricar

TEXTO = (
    "We train for 20 epochs with batch 8 on an RTX 3090. Results: MAE 3.72, RMSE 2.59, SSIM 0.9315. "
    "The learning rate is 10.952 over 1000 images, with 4.372 samples per scene."
)


def afirmaciones() -> list[Afirmacion]:
    valores = [
        "20 epochs, batch 8, RTX 3090",
        "MAE 3.72 y RMSE 2.59",
        "SSIM 0.9315",
        "learning rate 10.952 sobre 1000 images",
    ]
    return [Afirmacion("p", "x", v, TEXTO) for v in valores]


def test_the_same_seed_gives_the_same_forgeries() -> None:
    assert fabricar(afirmaciones(), semilla=7) == fabricar(afirmaciones(), semilla=7)


def test_a_different_seed_gives_different_forgeries() -> None:
    assert fabricar(afirmaciones(), semilla=1) != fabricar(afirmaciones(), semilla=2)


def test_every_forgery_differs_from_the_original_claim() -> None:
    originales = {a.valor for a in afirmaciones()}

    assert all(f.valor not in originales for f in fabricar(afirmaciones()))


def test_type_a_uses_a_figure_that_is_nowhere_in_the_paper() -> None:
    for f in (f for f in fabricar(afirmaciones()) if f.tipo == "A"):
        nuevas = set(re.findall(r"\d+(?:\.\d+)?", f.valor)) - set(re.findall(r"\d+(?:\.\d+)?", TEXTO))
        assert nuevas, f.valor
        assert estado(f.valor, f.texto) == "sospechoso"


def test_type_d_swaps_the_two_figures() -> None:
    d = [f for f in fabricar(afirmaciones()) if f.tipo == "D"]

    assert d, "debería haber al menos una afirmación con dos métricas"
    assert any("MAE 2.59" in f.valor and "RMSE 3.72" in f.valor for f in d)


def test_the_current_verifier_catches_what_the_previous_one_let_through() -> None:
    """Los tres casos que motivaron el experimento."""
    assert estado_anterior("MAE 2.59 y RMSE 3.72", TEXTO) == "verificado"
    assert estado("MAE 2.59 y RMSE 3.72", TEXTO) == "dudoso"
    assert estado_anterior("64 épocas, batch 32, RTX 3090", TEXTO) == "verificado"
    assert estado("64 épocas, batch 32, RTX 3090", TEXTO) == "dudoso"


def test_evaluation_counts_detection_and_false_alarms() -> None:
    resultado = evaluar(afirmaciones(), fabricar(afirmaciones()))

    assert resultado["ahora"] >= resultado["antes"]
    assert resultado["afirmaciones"] == 4
    assert resultado["total"] == sum(d["n"] for d in resultado["por_tipo"].values())


def test_correct_claims_are_not_flagged_by_the_current_verifier() -> None:
    resultado = evaluar(afirmaciones(), [])

    assert resultado["alarmas_ahora"] <= 1
