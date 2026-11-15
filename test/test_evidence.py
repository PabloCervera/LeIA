"""Tests de la lógica léxica compartida entre Extractor y Verificador.

Vive aparte porque los dos la usan para cosas distintas: el Extractor para
elegir qué páginas citar, el Verificador para detectar cifras inventadas.
"""
import pytest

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


# --- plurales de siglas ---------------------------------------------------------
#
# Visto de verdad en LightGlue: el modelo escribió "2 Nvidia RTX 3090 GPUs" y el
# paper solo dice "GPU" (5 veces, nunca "GPUs"). El Verificador acusó de
# inventado un dato correcto.


def test_a_plural_acronym_is_checked_in_its_singular_form() -> None:
    assert "CNN" in extract_checkable("Usa varias CNNs")
    assert "CNNs" not in extract_checkable("Usa varias CNNs")


def test_the_plural_of_a_noise_word_is_noise_too() -> None:
    """El caso real: `_RUIDO` solo conocía "GPU", y "GPUs" se colaba."""
    assert extract_checkable("entrenado en 2 GPUs") == ()
    assert extract_checkable("entrenado en 2 CPUs y 4 NVIDIA GPUs") == ()


def test_a_plural_acronym_is_found_when_the_paper_writes_the_singular() -> None:
    tokens = extract_checkable("Se reportan MAEs y RMSEs")

    assert all(appears_in(t, "Metrics: MAE and RMSE are reported") for t in tokens)


def test_a_plural_acronym_is_found_when_the_paper_writes_the_plural_too() -> None:
    tokens = extract_checkable("Se reportan MAEs")

    assert tokens == ("MAE",)
    assert appears_in("MAE", "we compare MAEs across runs")


def test_an_invented_plural_acronym_is_still_caught() -> None:
    """Lo que NO debe pasar: que el arreglo convierta el Verificador en
    permisivo. Una sigla que no está en el paper, en singular ni en plural,
    sigue sin aparecer."""
    tokens = extract_checkable("Se mide con NRPEs")

    assert tokens == ("NRPE",)
    assert not appears_in("NRPE", "Normalized errors on TartanAir. MAE and RMSE.")


def test_a_word_with_lowercase_in_the_middle_is_not_a_plural_acronym() -> None:
    """CamelCase como "ResNets" o "LightGlues" no es una sigla en mayúsculas
    seguida de una `s`: se queda tal cual, sin recortar."""
    assert extract_checkable("usa ResNets") == ("ResNets",)
    assert extract_checkable("propone LightGlues") == ("LightGlues",)


def test_a_capitalised_name_ending_in_s_is_left_alone() -> None:
    """Un nombre propio no es comprobable (ni sigla, ni cifra)."""
    assert extract_checkable("Lo propone Dubois") == ()


def test_a_plural_acronym_with_digits_keeps_them() -> None:
    assert extract_checkable("dos U2NETs") == ("U2NET",)


# --- enlaces a repositorios ---------------------------------------------------
#
# Medido sobre 10 papers: preguntar por el código junto a otros tres campos
# encontraba el enlace en 3 de 7 casos, porque es una nota al pie corta que
# pierde por similitud frente a párrafos densos. Es un dato literal, así que se
# busca como tal.

from src.agents.evidence import repo_link_chunks
from src.vectorstore.chroma_store import RetrievedChunk


def _c(texto: str, pagina: int) -> RetrievedChunk:
    return RetrievedChunk(text=texto, paper_id="p", page=pagina, score=0.0)


def test_a_chunk_with_a_repository_link_is_found() -> None:
    chunks = [_c("Code: github.com/jmorlana/ColonMapper. I. INTRODUCTION", 1)]

    assert repo_link_chunks(chunks) == chunks


def test_chunks_without_a_link_are_left_out() -> None:
    chunks = [_c("We train for 100 epochs on two GPUs.", 3), _c("see the github of the authors", 2)]

    assert repo_link_chunks(chunks) == []


@pytest.mark.parametrize(
    "texto",
    [
        "https://github.com/princeton-vl/DROID-SLAM .",
        "Code is available at: https://gitlab.com/grupo/proyecto",
        "weights on huggingface.co/org/modelo",
        "project page: https://smbonilla.github.io/GaussianPancakes/",
        "mirror at bitbucket.org/equipo/repo",
        "CODE: GITHUB.COM/Org/Repo",
    ],
)
def test_the_common_hosts_are_recognised(texto) -> None:
    assert len(repo_link_chunks([_c(texto, 1)])) == 1


def test_the_chunks_come_out_ordered_by_page() -> None:
    chunks = [_c("github.com/a/b", 9), _c("github.com/c/d", 1), _c("github.com/e/f", 4)]

    assert [c.page for c in repo_link_chunks(chunks)] == [1, 4, 9]


def test_the_number_of_chunks_is_capped_keeping_the_earliest_pages() -> None:
    """Cada fragmento extra son tokens de entrada, y el enlace propio casi
    siempre está en las primeras páginas."""
    chunks = [_c(f"github.com/x/y{i}", pagina) for i, pagina in enumerate([8, 1, 5, 2, 3])]

    assert [c.page for c in repo_link_chunks(chunks, limit=2)] == [1, 2]
