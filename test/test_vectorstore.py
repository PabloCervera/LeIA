import pytest

from src.embeddings.embedder import FakeEmbedder
from src.ingest.chunker import Chunk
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
