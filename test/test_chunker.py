"""Tests del Chunker: solape, no mezclar páginas y el caso borde de una
palabra más larga que chunk_size, que se acepta entera a propósito.
"""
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
