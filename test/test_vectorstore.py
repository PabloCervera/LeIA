"""Tests de ChromaStore contra Chroma real en memoria, sin mockear.

Solo se mockea lo externo de verdad (red, APIs de pago); la lógica
propia del proyecto se prueba contra la librería real.
"""
import pytest

from src.embeddings.embedder import FakeEmbedder
from src.ingest.chunker import SECTION_BODY, SECTION_REFERENCES, Chunk
from src.vectorstore.chroma_store import ChromaStore


@pytest.fixture
def store():
    return ChromaStore(embedder=FakeEmbedder(dimension=8), in_memory=True)


def make_chunks(paper_id: str, texts: list[str]) -> list[Chunk]:
    """Helper para no repetir la construcción de Chunk en cada test."""
    return [
        Chunk(id=f"{paper_id}::c{i}", paper_id=paper_id, text=t, page=1, section=None, chunk_index=i)
        for i, t in enumerate(texts)
    ]


def test_add_chunks_and_count(store):
    chunks = make_chunks("paper-a", ["primer fragmento", "segundo fragmento"])

    added = store.add_chunks(chunks)

    assert added == 2
    assert store.count() == 2
    assert store.count(paper_id="paper-a") == 2
    assert store.count(paper_id="paper-inexistente") == 0


def test_add_empty_list_is_noop(store):
    assert store.add_chunks([]) == 0
    assert store.count() == 0


def test_query_returns_at_most_top_k_results(store):
    paper_id = "paper-a"
    chunks = make_chunks(paper_id, [f"fragmento {i}" for i in range(10)])
    store.add_chunks(chunks)

    results = store.query("una pregunta cualquiera", top_k=3)

    assert len(results) == 3
    assert all(result.paper_id == paper_id for result in results)


def test_query_filters_by_paper_id(store):
    paper_a_chunks = make_chunks("paper-a", [f"contenido A{i}" for i in range(6)])
    paper_b_chunks = make_chunks("paper-b", [f"contenido B{i}" for i in range(6)])
    store.add_chunks(paper_a_chunks)
    store.add_chunks(paper_b_chunks)

    results = store.query("una pregunta cualquiera", top_k=5, paper_id="paper-a")

    assert len(results) == 5
    assert all(result.paper_id == "paper-a" for result in results)
    assert all(result.paper_id != "paper-b" for result in results)


def test_two_in_memory_stores_do_not_share_data(store):
    """Este es el que de verdad prueba el fix del aislamiento que hicimos."""
    store.add_chunks(make_chunks("paper-a", ["fragmento aislado"]))

    second_store = ChromaStore(embedder=FakeEmbedder(dimension=8), in_memory=True)

    assert second_store.count() == 0
    assert second_store.query("una pregunta cualquiera", top_k=5) == []


# --- filtro de bibliografía ---------------------------------------------------


def reference_chunk(chunk_id: str, text: str, page: int) -> Chunk:
    """Chunk marcado como bibliografía."""
    return Chunk(
        id=chunk_id, paper_id="paper-a", text=text, page=page,
        section=SECTION_REFERENCES, chunk_index=0,
    )


def body_chunk(chunk_id: str, text: str, page: int) -> Chunk:
    """Chunk marcado como cuerpo del paper."""
    return Chunk(
        id=chunk_id, paper_id="paper-a", text=text, page=page,
        section=SECTION_BODY, chunk_index=1,
    )


def store_with_both_sections(store) -> None:
    """Indexa un chunk de cuerpo y uno de bibliografía sobre el mismo tema."""
    store.add_chunks([
        body_chunk("b1", "usamos el dataset C3VD para evaluar", 5),
        reference_chunk("r1", "[5] C3VD: a colonoscopy dataset, 2022", 9),
    ])


def test_query_excludes_the_bibliography_by_default(store) -> None:
    """Ninguna pregunta sobre el contenido se responde con la lista de referencias."""
    store_with_both_sections(store)

    results = store.query("C3VD", top_k=10, paper_id="paper-a")

    assert [chunk.page for chunk in results] == [5]


def test_query_can_include_the_bibliography_when_asked(store) -> None:
    """Sigue indexada: para "¿de dónde sale este dataset?" hace falta."""
    store_with_both_sections(store)

    results = store.query("C3VD", top_k=10, paper_id="paper-a", include_references=True)

    assert {chunk.page for chunk in results} == {5, 9}


def test_the_bibliography_filter_also_works_without_paper_id(store) -> None:
    """Los dos filtros se combinan, pero cada uno debe valer por su cuenta."""
    store_with_both_sections(store)

    results = store.query("C3VD", top_k=10)

    assert [chunk.page for chunk in results] == [5]
