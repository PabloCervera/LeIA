"""Tests de pipeline.py: lo que comparten el CLI, la interfaz y la API.

La reingesta se prueba con PDFs reales generados al vuelo y un store real en
memoria: lo que importa es lo que queda indexado, y un doble no lo vería.
"""
from pathlib import Path

import pytest

pytest.importorskip("fpdf", reason="fpdf2 solo hace falta para generar PDFs de prueba")
from fpdf import FPDF  # noqa: E402

from src.embeddings.embedder import FakeEmbedder  # noqa: E402
from src.pipeline import ingest_pdf  # noqa: E402
from src.vectorstore.chroma_store import ChromaStore  # noqa: E402


def make_pdf(path: Path, paginas: list[str]) -> Path:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for texto in paginas:
        pdf.add_page()
        pdf.multi_cell(0, 10, texto)
    pdf.output(str(path))
    return path


@pytest.fixture
def store():
    return ChromaStore(embedder=FakeEmbedder(dimension=8), in_memory=True)


def test_reingesting_a_shorter_pdf_leaves_no_chunks_of_the_old_version(tmp_path, store) -> None:
    """El bug de punta a punta: un paper de 3 páginas reemplazado por uno de 1
    seguía respondiendo con texto de las páginas 2 y 3, que ya no existen."""
    vieja = make_pdf(tmp_path / "v1.pdf", ["Pagina uno vieja", "Pagina dos vieja", "Pagina tres vieja"])
    nueva = make_pdf(tmp_path / "v2.pdf", ["Pagina unica nueva"])

    ingest_pdf(vieja, "p", store)
    assert store.count("p") == 3
    ingest_pdf(nueva, "p", store)

    assert store.count("p") == 1
    textos = " ".join(c.text for c in store.get_by_pages("p", [1, 2, 3]))
    assert "nueva" in textos
    assert "vieja" not in textos


def test_reingesting_changes_the_fingerprint(tmp_path, store) -> None:
    ingest_pdf(make_pdf(tmp_path / "a.pdf", ["Contenido original del paper"]), "p", store)
    antes = store.fingerprint("p")

    ingest_pdf(make_pdf(tmp_path / "b.pdf", ["Contenido totalmente distinto"]), "p", store)

    assert store.fingerprint("p") != antes
