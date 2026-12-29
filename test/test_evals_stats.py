"""Tests del intervalo de confianza de Wilson, que acompaña a cada porcentaje."""
import pytest

from evals.stats import con_intervalo, wilson_interval


def test_the_interval_of_11_out_of_13_is_wide() -> None:
    """Es el 85% del README: con 13 preguntas, el intervalo cubre de ~58% a ~96%."""
    bajo, alto = wilson_interval(11, 13)

    assert bajo == pytest.approx(0.578, abs=0.01)
    assert alto == pytest.approx(0.957, abs=0.01)


def test_a_larger_sample_gives_a_narrower_interval() -> None:
    """El 86% de QASPER (117 de 136) es mucho más firme que el de un paper."""
    estrecho = wilson_interval(117, 136)
    ancho = wilson_interval(11, 13)

    assert (estrecho[1] - estrecho[0]) < (ancho[1] - ancho[0])


def test_the_interval_stays_inside_zero_and_one() -> None:
    assert wilson_interval(0, 5)[0] == 0.0
    assert wilson_interval(5, 5)[1] == 1.0


def test_with_no_data_nothing_is_known() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert con_intervalo(0, 0) == "n/d"


def test_the_two_headline_figures_cannot_be_told_apart() -> None:
    """85% y 62% sobre 13 preguntas se solapan: no se puede decir que uno sea
    mejor. Es la razón de enseñar el intervalo."""
    alto_62 = wilson_interval(8, 13)[1]
    bajo_85 = wilson_interval(11, 13)[0]

    assert bajo_85 < alto_62


def test_formatting_shows_the_figure_and_its_interval() -> None:
    assert con_intervalo(11, 13) == "85% [58%-96%]"
