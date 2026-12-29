"""Tests del Chunker: solape, no mezclar páginas y el caso borde de una
palabra más larga que chunk_size, que se acepta entera a propósito.
"""
import pytest

from src.ingest.chunker import (
    SECTION_BODY,
    SECTION_REFERENCES,
    Chunker,
    _is_reference_heading,
)
from src.ingest.parser import Page, Paper


def test_chunker_rejects_overlap_equal_or_greater_than_size() -> None:
    try:
        Chunker(chunk_size=100, chunk_overlap=100)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when chunk_overlap >= chunk_size")


def test_chunker_splits_pages_without_mixing_content() -> None:
    paper = Paper(
        paper_id="paper-1",
        title="Sample",
        page_list=[
            Page(page_number=1, text="one two three four five six seven eight"),
            Page(page_number=2, text="alpha beta gamma delta epsilon zeta eta theta"),
        ],
    )

    chunks = Chunker(chunk_size=20, chunk_overlap=5).split(paper)

    assert [chunk.page for chunk in chunks] == [1, 1, 1, 2, 2, 2]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3, 4, 5]
    assert chunks[0].id == "paper-1::p1::c0"
    assert chunks[3].id == "paper-1::p2::c0"
    assert all(chunk.paper_id == "paper-1" for chunk in chunks)
    assert all(chunk.section == SECTION_BODY for chunk in chunks)
    assert "one two" in chunks[0].text
    assert "alpha beta" in chunks[3].text


def test_chunker_respects_overlap_without_cutting_words() -> None:
    chunker = Chunker(chunk_size=16, chunk_overlap=6)

    chunks = chunker._split_text("abc def ghi jkl mno pqr stu vwx")

    assert len(chunks) >= 2
    assert all(len(chunk) <= 16 for chunk in chunks)
    assert all(not chunk.endswith(" ") for chunk in chunks)
    assert chunks[0].split()[-1] == chunks[1].split()[0]


def test_chunker_keeps_single_overlong_word_as_its_own_chunk() -> None:
    chunker = Chunker(chunk_size=5, chunk_overlap=2)
    overlong_word = "supercalifragilisticexpialidocious"

    chunks = chunker._split_text(overlong_word)

    assert chunks == [overlong_word]


# --- marcado de la bibliografía -----------------------------------------------
#
# Medido contra el dataset dorado: la bibliografía ocupaba el 30% de los
# fragmentos recuperados, y ninguna pregunta sobre el contenido del paper se
# responde con la lista de referencias. No se descarta, se etiqueta.


def test_a_lone_references_heading_is_detected() -> None:
    assert _is_reference_heading("References")
    assert _is_reference_heading("  REFERENCES  ")
    assert _is_reference_heading("Bibliografía")


def test_a_numbered_references_heading_is_detected() -> None:
    """Muchos papers numeran la sección: '6. References'."""
    assert _is_reference_heading("6. References")


def test_a_sentence_mentioning_references_is_not_a_heading() -> None:
    """Si bastara con la subcadena, esta frase partiría el paper por la mitad."""
    assert not _is_reference_heading("We compare our references with prior work")
    assert not _is_reference_heading("See the references section for details")


def test_the_body_before_the_heading_stays_body() -> None:
    """La bibliografía suele empezar a mitad de página, después de las
    conclusiones: no vale con clasificar páginas enteras."""
    paper = Paper(
        paper_id="p",
        title="t",
        page_list=[Page(page_number=1, text="conclusiones del trabajo\nReferences\n[1] Alguien et al.")],
    )

    chunks = Chunker(chunk_size=100, chunk_overlap=10).split(paper)

    secciones = {chunk.section: chunk.text for chunk in chunks}
    assert "conclusiones del trabajo" in secciones[SECTION_BODY]
    assert "[1] Alguien et al." in secciones[SECTION_REFERENCES]


def test_every_page_after_the_heading_is_references() -> None:
    """El encabezado solo aparece una vez, pero la bibliografía sigue páginas."""
    paper = Paper(
        paper_id="p",
        title="t",
        page_list=[
            Page(page_number=1, text="cuerpo del paper"),
            Page(page_number=2, text="References\n[1] Uno"),
            Page(page_number=3, text="[2] Dos\n[3] Tres"),
        ],
    )

    chunks = Chunker(chunk_size=100, chunk_overlap=10).split(paper)
    por_pagina = {chunk.page: chunk.section for chunk in chunks}

    assert por_pagina[1] == SECTION_BODY
    assert por_pagina[2] == SECTION_REFERENCES
    assert por_pagina[3] == SECTION_REFERENCES


def test_the_references_are_kept_not_discarded() -> None:
    """No se borran: hacen falta para preguntar de dónde sale un dato."""
    paper = Paper(
        paper_id="p",
        title="t",
        page_list=[Page(page_number=1, text="cuerpo\nReferences\n[1] EndoMapper dataset")],
    )

    chunks = Chunker(chunk_size=100, chunk_overlap=10).split(paper)

    assert any("EndoMapper" in chunk.text for chunk in chunks)


def test_chunk_ids_stay_unique_when_a_page_has_both_sections() -> None:
    """Si se repitiera un id, el upsert de Chroma perdería un chunk."""
    paper = Paper(
        paper_id="p",
        title="t",
        page_list=[Page(page_number=1, text="cuerpo del paper\nReferences\n[1] Uno et al.")],
    )

    chunks = Chunker(chunk_size=100, chunk_overlap=10).split(paper)
    ids = [chunk.id for chunk in chunks]

    assert len(ids) == len(set(ids))


def test_a_paper_without_bibliography_is_all_body() -> None:
    paper = Paper(page_list=[Page(page_number=1, text="solo cuerpo")], paper_id="p", title="t")

    chunks = Chunker(chunk_size=100, chunk_overlap=10).split(paper)

    assert all(chunk.section == SECTION_BODY for chunk in chunks)


# --- apéndices tras la bibliografía --------------------------------------------
#
# Medido en 11 documentos: 2 tenían un apéndice detrás de la bibliografía
# (Gaussian Pancakes, 3 de sus 12 páginas; RoMa, material suplementario en 3 de
# 14) y los dos quedaban enteros marcados como bibliografía. En muchos papers de
# ML los hiperparámetros, el hardware y las semillas están justo ahí.

from src.ingest.chunker import _is_appendix_heading  # noqa: E402


def _secciones_por_pagina(paginas: list[str]) -> dict[int, set[str]]:
    paper = Paper(
        paper_id="p",
        title="t",
        page_list=[Page(page_number=i + 1, text=t) for i, t in enumerate(paginas)],
    )
    resultado: dict[int, set[str]] = {}
    for chunk in Chunker(chunk_size=200, chunk_overlap=10).split(paper):
        resultado.setdefault(chunk.page, set()).add(chunk.section)
    return resultado


def test_an_appendix_after_the_references_goes_back_to_body() -> None:
    secciones = _secciones_por_pagina(
        [
            "cuerpo del paper",
            "References\n[1] Uno\n[2] Dos",
            "Appendix A. Training details\nlearning rate 1e-4, batch size 8, 20 epochs",
        ]
    )

    assert secciones[2] == {SECTION_REFERENCES}
    assert secciones[3] == {SECTION_BODY}


def test_the_appendix_can_start_in_the_middle_of_the_page_of_the_references() -> None:
    secciones = _secciones_por_pagina(
        ["cuerpo", "References\n[1] Uno\n[2] Dos\nA Appendix\nhiperparámetros: lr 1e-4"]
    )

    assert secciones[2] == {SECTION_REFERENCES, SECTION_BODY}


def test_the_appendix_heading_is_kept_in_the_body() -> None:
    paper = Paper(
        paper_id="p",
        title="t",
        page_list=[Page(page_number=1, text="cuerpo\nReferences\n[1] Uno\nSupplementary Material\ndetalles")],
    )

    cuerpo = " ".join(c.text for c in Chunker().split(paper) if c.section == SECTION_BODY)

    assert "Supplementary Material" in cuerpo
    assert "detalles" in cuerpo


def test_the_references_before_the_appendix_stay_references() -> None:
    paper = Paper(
        paper_id="p",
        title="t",
        page_list=[Page(page_number=1, text="cuerpo\nReferences\n[1] Uno\n[2] Dos\nAppendix\nlr 1e-4")],
    )

    refs = " ".join(c.text for c in Chunker().split(paper) if c.section == SECTION_REFERENCES)

    assert "[1] Uno" in refs and "[2] Dos" in refs
    assert "lr 1e-4" not in refs


@pytest.mark.parametrize(
    "linea",
    [
        "Appendix",
        "A Appendix",
        "Appendix B. Further details",
        "APPENDIX A",
        "Supplementary Material",
        "Supplementary Materials",
        "Supplemental Material",
        "Apéndice A",
        "Anexo 1",
        "A. Training Details",
    ],
)
def test_appendix_headings_are_recognised(linea) -> None:
    assert _is_appendix_heading(linea)


@pytest.mark.parametrize(
    "linea",
    [
        # Falsos positivos que este filtro debe evitar: sacarían referencias de la
        # bibliografía y las meterían en las búsquedas, y eso ya se midió que
        # cuesta acierto.
        "A. Smith, B. Jones, and C. Lee. Deep learning. 2020.",
        "A. Smith and B. Jones",
        "A. Smith",
        "[12] A. Dosovitskiy, L. Beyer. An image is worth 16x16 words.",
        "In this supplementary material, we provide further details",
        "See Appendix B for the hyperparameters used in all our experiments.",
        "B. Training Details",
        "",
        "   ",
        "x" * 200,
    ],
)
def test_references_and_ordinary_sentences_are_not_appendix_headings(linea) -> None:
    assert not _is_appendix_heading(linea)


def test_a_paper_without_an_appendix_keeps_all_its_references_as_references() -> None:
    """El caso de siempre no cambia: la bibliografía llega hasta el final."""
    secciones = _secciones_por_pagina(["cuerpo", "References\n[1] Uno", "[2] Dos\n[3] Tres"])

    assert secciones[2] == {SECTION_REFERENCES}
    assert secciones[3] == {SECTION_REFERENCES}


def test_two_appendix_headings_in_a_row_do_not_break_anything() -> None:
    secciones = _secciones_por_pagina(["cuerpo\nReferences\n[1] Uno", "Appendix A\ntexto", "Appendix B\notro"])

    assert secciones[2] == {SECTION_BODY}
    assert secciones[3] == {SECTION_BODY}


# --- numeración romana en el encabezado de la bibliografía ----------------------


@pytest.mark.parametrize("linea", ["VII. REFERENCES", "VII REFERENCES", "IV. References", "xii. bibliography"])
def test_a_roman_numbered_references_heading_is_detected(linea) -> None:
    """Es la numeración de IEEE y otras revistas. Sin esto, la bibliografía
    entraba como cuerpo. (No apareció en ninguno de los 10 papers medidos; se
    soporta por ser un formato corriente y casi gratis.)"""
    assert _is_reference_heading(linea)


def test_a_sentence_starting_with_a_roman_looking_word_is_not_a_heading() -> None:
    assert not _is_reference_heading("mix references are discussed below")
