"""Tests de la lógica léxica compartida entre Extractor y Verificador.

Vive aparte porque los dos la usan para cosas distintas: el Extractor para
elegir qué páginas citar, el Verificador para detectar cifras inventadas.
"""
from src.agents.evidence import appears_in, extract_checkable, supporting_pages


# --- qué se considera comprobable ---------------------------------------------


def test_numbers_and_acronyms_are_checkable() -> None:
    """Es lo único que sobrevive a que el paper esté en inglés y la respuesta
    en castellano: la misma regla que las anclas del dataset dorado."""
    tokens = extract_checkable("Se usó una RTX 3090 con MAE de 4.37")

    assert "3090" in tokens
    assert "4.37" in tokens
    assert "RTX" in tokens


def test_ordinary_words_are_not_checkable() -> None:
    """Contrastar prosa comparando cadenas no verifica nada: fingir que sí
    daría una falsa sensación de comprobación."""
    assert extract_checkable("el paper propone un método novedoso") == ()


def test_very_short_tokens_are_ignored() -> None:
    """Un '1' suelto aparece en cualquier página: coincidiría por casualidad."""
    assert "1" not in extract_checkable("la figura 1 del paper")


def test_generic_hardware_words_are_not_treated_as_acronyms() -> None:
    """'GPU' aparece en cualquier paper de ML: no distingue nada."""
    assert extract_checkable("Se usó una GPU potente") == ()


def test_a_token_is_not_repeated() -> None:
    assert extract_checkable("MAE de 4.37 y MAE de 5.21").count("MAE") == 1


# --- comparación contra el texto ----------------------------------------------


def test_the_comparison_is_case_insensitive() -> None:
    assert appears_in("C3VD", "we evaluate on c3vd")


def test_both_decimal_separators_are_accepted() -> None:
    """El modelo escribe 7.200 donde el paper pone 7,200."""
    assert appears_in("7.200", "we use 7,200 images")
    assert appears_in("7,200", "we use 7.200 images")


def test_a_figure_that_is_not_there_is_not_found() -> None:
    assert not appears_in("9.99", "MAE 4.37 and RMSE 6.31")


def test_an_acronym_written_in_lowercase_is_not_extracted() -> None:
    """Limitación consciente: la detección exige mayúscula. Se prefiere dejar
    pasar algo a acusar de inventado un dato que sí estaba."""
    assert extract_checkable("usa c3vd") == ()


# --- qué páginas respaldan un dato --------------------------------------------


PAGINAS = {
    6: "RTX 3090. We evaluate on C3VD with MAE 4.37 and RMSE 6.31.",
    7: "Table 5 reports the ablation with MAE 6.05 and MedAE 4.95.",
    9: "[1] Some reference, 2022.",
}


def test_only_the_pages_containing_the_data_are_returned() -> None:
    """El arreglo de fondo: antes se citaba la página del fragmento más
    relevante, y una respuesta que mezcla páginas señalaba una que no
    contenía el dato."""
    assert supporting_pages("MAE 4.37 y RMSE 6.31", PAGINAS) == (6,)


def test_a_datum_spanning_two_pages_cites_both() -> None:
    assert supporting_pages("MAE 4.37 y también MAE 6.05", PAGINAS) == (6, 7)


def test_the_pages_come_out_in_order() -> None:
    """La cita se lee de izquierda a derecha; el orden del dict no debe mandar."""
    desordenadas = {7: PAGINAS[7], 6: PAGINAS[6]}

    assert supporting_pages("MAE 6.05 y MAE 4.37", desordenadas) == (6, 7)


def test_prose_without_figures_supports_no_page() -> None:
    """No hay nada que comprobar, así que no se puede afirmar qué la respalda:
    quien llame decide qué hacer con el vacío."""
    assert supporting_pages("un método novedoso", PAGINAS) == ()


def test_a_datum_found_nowhere_supports_no_page() -> None:
    assert supporting_pages("El MAE es 9.99", PAGINAS) == ()


def test_one_matching_token_is_enough_to_support_a_page() -> None:
    """La respuesta mezcla datos de varias páginas: exigir que una página
    contenga *todas* las cifras dejaría casi cualquier cita vacía."""
    assert supporting_pages("MAE 4.37 y MAE 6.05", {6: PAGINAS[6]}) == (6,)


def test_an_acronym_alone_does_not_make_a_page_support_the_datum() -> None:
    """"MAE" es una etiqueta de categoría y sale en media docena de páginas.
    Si bastara con ella, cualquier página parecería respaldar el dato y la
    cita dejaría de señalar nada."""
    assert supporting_pages("MAE 4.37", PAGINAS) == (6,)


def test_acronyms_decide_when_the_answer_has_no_figures() -> None:
    """Sin cifras no hay nada más específico a lo que agarrarse, así que la
    sigla vuelve a valer aunque señale de más."""
    assert supporting_pages("Se reporta el MAE", PAGINAS) == (6, 7)


def test_an_acronym_carrying_a_digit_counts_as_discriminante() -> None:
    """"C3VD" es un nombre propio, no una etiqueta de categoría: señala un
    sitio concreto igual que lo haría una cifra."""
    assert supporting_pages("Se evaluó con C3VD", PAGINAS) == (6,)


# --- tokens que no distinguen -------------------------------------------------


PAPER_CON_NOMBRE = {
    1: "LightDepth propone auto-supervisión de vista única.",
    2: "LightDepth U-Net y LightDepth DPT son las dos arquitecturas.",
    5: "Entrenamos LightDepth DPT con ResNet50.",
    8: "LightDepth DPT en EndoMapper.",
}


def test_a_token_present_on_every_candidate_page_does_not_choose() -> None:
    """Caso real: la respuesta sobre metodología se apoyaba en "LightDepth",
    el nombre del propio método, presente en 8 de las 11 páginas, y acababa
    citando 5. Un token que está en todas no ayuda a elegir entre ellas."""
    paginas = supporting_pages("LightDepth usa DPT", PAPER_CON_NOMBRE)

    assert paginas == (2, 5, 8)


def test_when_every_token_is_ubiquitous_the_citation_is_kept() -> None:
    """No citar nada sería peor que citar de más: si ningún token distingue,
    se conserva lo que hay."""
    paginas = supporting_pages("LightDepth es el método", PAPER_CON_NOMBRE)

    assert paginas == (1, 2, 5, 8)


def test_with_a_single_candidate_page_nothing_is_dropped() -> None:
    """Con una sola página no hay entre qué elegir, así que la regla no aplica."""
    assert supporting_pages("LightDepth", {1: PAPER_CON_NOMBRE[1]}) == (1,)


def test_a_specific_figure_still_points_at_its_page() -> None:
    """La regla no puede volverse contra los tokens que sí distinguen."""
    assert supporting_pages("Usa ResNet50", PAPER_CON_NOMBRE) == (5,)
