"""Tests de SimplePDFParser y del contrato Parser.

Los PDFs de prueba se generan al vuelo con fpdf2 en vez de guardar
ficheros binarios fijos en el repositorio.
"""
from pathlib import Path

import pytest
from fpdf import FPDF

from src.ingest.parser import NoExtractableTextError, SimplePDFParser


def _make_pdf(tmp_path: Path, pages_text: list[str]) -> Path:
    """Genera un PDF real con una página por cada string de `pages_text`."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages_text:
        pdf.add_page()
        pdf.multi_cell(0, 10, text)
    out_path = tmp_path / "sample.pdf"
    pdf.output(str(out_path))
    return out_path


def _make_blank_pdf(tmp_path: Path, num_pages: int = 1) -> Path:
    pdf = FPDF()
    for _ in range(num_pages):
        pdf.add_page()
    out_path = tmp_path / "blank.pdf"
    pdf.output(str(out_path))
    return out_path


def test_parse_pdf_with_two_text_pages(tmp_path: Path) -> None:
    pdf_path = _make_pdf(
        tmp_path,
        [
            "Page one text\nFirst page only.",
            "Page two text\nSecond page only.",
        ],
    )

    paper = SimplePDFParser().parse(pdf_path, paper_id="paper-1")

    assert len(paper.page_list) == 2
    assert "Page one text" in paper.page_list[0].text
    assert "First page only." in paper.page_list[0].text
    assert "Page two text" in paper.page_list[1].text
    assert "Second page only." in paper.page_list[1].text


def test_parse_guesses_title_when_not_provided(tmp_path: Path) -> None:
    expected_title = "Guessed Title From First Page"
    pdf_path = _make_pdf(
        tmp_path,
        [
            f"{expected_title}\nBody text on the first page.",
        ],
    )

    paper = SimplePDFParser().parse(pdf_path, paper_id="paper-2")

    assert expected_title in paper.title


def test_parse_explicit_title_wins_over_heuristic(tmp_path: Path) -> None:
    pdf_path = _make_pdf(
        tmp_path,
        [
            "Guessed title that should be ignored\nBody text on the first page.",
        ],
    )

    paper = SimplePDFParser().parse(
        pdf_path,
        paper_id="paper-3",
        title="Explicit paper title",
    )

    assert paper.title == "Explicit paper title"


def test_parse_raises_file_not_found_error_for_missing_path(tmp_path: Path) -> None:
    missing_path = tmp_path / "does-not-exist.pdf"

    with pytest.raises(FileNotFoundError):
        SimplePDFParser().parse(missing_path, paper_id="paper-4")


def test_parse_raises_no_extractable_text_error_for_blank_pdf(tmp_path: Path) -> None:
    pdf_path = _make_blank_pdf(tmp_path, num_pages=1)

    with pytest.raises(NoExtractableTextError):
        SimplePDFParser().parse(pdf_path, paper_id="paper-5")