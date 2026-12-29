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


# --- recuperación por páginas -------------------------------------------------


def test_get_by_pages_returns_only_the_requested_pages(store) -> None:
    """Consulta por metadatos, sin embeddings: se usa para reconstruir el
    contexto que el dataset dorado dice que debería haberse recuperado."""
    store.add_chunks([
        body_chunk("b1", "contenido de la pagina 5", 5),
        body_chunk("b2", "contenido de la pagina 6", 6),
        body_chunk("b3", "contenido de la pagina 7", 7),
    ])

    chunks = store.get_by_pages("paper-a", [5, 7])

    assert [c.page for c in chunks] == [5, 7]


def test_get_by_pages_excludes_the_bibliography_by_default(store) -> None:
    store.add_chunks([
        body_chunk("b1", "cuerpo de la pagina 9", 9),
        reference_chunk("r1", "[5] una referencia de la pagina 9", 9),
    ])

    chunks = store.get_by_pages("paper-a", [9])

    assert [c.text for c in chunks] == ["cuerpo de la pagina 9"]


def test_get_by_pages_returns_nothing_without_pages(store) -> None:
    """Un caso negativo no tiene páginas esperadas: no hay nada que pedir."""
    store.add_chunks([body_chunk("b1", "contenido", 5)])

    assert store.get_by_pages("paper-a", []) == []


def test_get_by_pages_is_ordered_so_two_runs_build_the_same_context(store) -> None:
    """Si el orden cambiara, dos ejecuciones darían contextos de referencia
    distintos y las métricas no serían comparables."""
    store.add_chunks([
        body_chunk("b1", "zzz ultimo", 7),
        body_chunk("b2", "aaa primero", 5),
        body_chunk("b3", "mmm medio", 5),
    ])

    chunks = store.get_by_pages("paper-a", [5, 7])

    assert [c.text for c in chunks] == ["aaa primero", "mmm medio", "zzz ultimo"]


def test_get_by_pages_does_not_mix_papers(store) -> None:
    store.add_chunks([
        body_chunk("b1", "del paper a", 5),
        Chunk(id="otro", paper_id="paper-b", text="del paper b", page=5,
              section=SECTION_BODY, chunk_index=0),
    ])

    chunks = store.get_by_pages("paper-a", [5])

    assert [c.text for c in chunks] == ["del paper a"]


# --- listado de papers --------------------------------------------------------


def test_list_papers_groups_chunks_by_paper(store) -> None:
    """Sin esto no había forma de saber qué hay ingestado: había que
    acordarse de los paper_id de memoria."""
    store.add_chunks([body_chunk("a1", "uno", 1), body_chunk("a2", "dos", 2)], paper_title="Paper A")
    store.add_chunks(
        [Chunk(id="b1", paper_id="paper-b", text="tres", page=1, section=SECTION_BODY, chunk_index=0)],
        paper_title="Paper B",
    )

    papers = store.list_papers()

    assert [(p.paper_id, p.title, p.chunks, p.pages) for p in papers] == [
        ("paper-a", "Paper A", 2, 2),
        ("paper-b", "Paper B", 1, 1),
    ]


def test_list_papers_counts_distinct_pages_not_chunks(store) -> None:
    """Dos fragmentos de la misma página son una página, no dos."""
    store.add_chunks([body_chunk("a1", "uno", 3), body_chunk("a2", "dos", 3)], paper_title="A")

    assert store.list_papers()[0].pages == 1


def test_list_papers_survives_papers_ingested_before_titles_existed(store) -> None:
    """Los indexados antes de guardar el título no lo tienen: el listado
    enseña el identificador y sigue funcionando."""
    store.add_chunks([body_chunk("a1", "uno", 1)])

    assert store.list_papers()[0].title == ""


def test_list_papers_is_empty_on_a_fresh_store(store) -> None:
    assert store.list_papers() == []


def test_list_papers_counts_the_bibliography_too(store) -> None:
    """El listado dice qué hay indexado, no qué se busca por defecto."""
    store.add_chunks(
        [body_chunk("a1", "cuerpo", 1), reference_chunk("r1", "[1] una cita", 9)],
        paper_title="A",
    )

    assert store.list_papers()[0].chunks == 2


# --- búsqueda en uno, varios o todos los papers -------------------------------


def tres_papers(store) -> None:
    """Indexa un chunk en cada uno de tres papers distintos."""
    for paper in ("a", "b", "c"):
        store.add_chunks([
            Chunk(id=f"{paper}1", paper_id=paper, text=f"contenido del paper {paper}",
                  page=1, section=SECTION_BODY, chunk_index=0)
        ])


def test_query_without_paper_id_searches_everything(store) -> None:
    """Es lo que permite preguntar a la biblioteca entera."""
    tres_papers(store)

    resultados = store.query("contenido", top_k=10)

    assert {c.paper_id for c in resultados} == {"a", "b", "c"}


def test_query_with_a_list_searches_only_those_papers(store) -> None:
    """"Uno o varios": poder preguntar a un subconjunto sin elegir entre un
    paper y toda la biblioteca."""
    tres_papers(store)

    resultados = store.query("contenido", top_k=10, paper_id=["a", "c"])

    assert {c.paper_id for c in resultados} == {"a", "c"}


def test_query_with_a_single_string_still_filters_to_one(store) -> None:
    tres_papers(store)

    resultados = store.query("contenido", top_k=10, paper_id="b")

    assert {c.paper_id for c in resultados} == {"b"}


def test_an_empty_list_of_papers_searches_everything(store) -> None:
    """Una lista vacía no puede significar "ningún paper": eso no devolvería
    nada y se leería como que la biblioteca está vacía."""
    tres_papers(store)

    resultados = store.query("contenido", top_k=10, paper_id=[])

    assert {c.paper_id for c in resultados} == {"a", "b", "c"}


# --- reingesta: reemplazar un paper, no sumar versiones -----------------------
#
# Reproducido: un paper de 3 páginas sustituido por uno de 1 dejaba 3
# fragmentos (1 nuevo y 2 antiguos), porque add_chunks hace upsert y los ids
# (paper::página::índice) solo se pisan si coinciden. LeIA podía responder con
# texto que ya no estaba en el PDF.


def paginas(paper_id: str, textos: list[str]) -> list[Chunk]:
    """Un fragmento por página, con ids deterministas como los del Chunker."""
    return [
        Chunk(id=f"{paper_id}::p{i + 1}::c0", paper_id=paper_id, text=t, page=i + 1, section=SECTION_BODY, chunk_index=i)
        for i, t in enumerate(textos)
    ]


def test_replacing_a_paper_with_a_shorter_one_drops_the_leftover_chunks(store):
    store.replace_paper("p", paginas("p", ["vieja 1", "vieja 2", "vieja 3"]))

    store.replace_paper("p", paginas("p", ["nueva 1"]))

    assert store.count("p") == 1
    assert [c.text for c in store.get_by_pages("p", [1, 2, 3])] == ["nueva 1"]


def test_add_chunks_alone_still_leaves_the_old_ones_which_is_why_replace_exists(store):
    """Documenta el comportamiento que motivó el cambio: `add_chunks` es un
    upsert y no borra. Si algún día esto cambiara, replace_paper sobraría."""
    store.add_chunks(paginas("p", ["vieja 1", "vieja 2", "vieja 3"]))
    store.add_chunks(paginas("p", ["nueva 1"]))

    assert store.count("p") == 3


def test_replacing_a_paper_does_not_touch_the_others(store):
    store.replace_paper("a", paginas("a", ["a1", "a2"]))
    store.replace_paper("b", paginas("b", ["b1", "b2"]))

    store.replace_paper("a", paginas("a", ["a nueva"]))

    assert store.count("a") == 1
    assert store.count("b") == 2


def test_replacing_with_the_same_chunks_changes_nothing(store):
    chunks = paginas("p", ["uno", "dos"])
    store.replace_paper("p", chunks)

    assert store.replace_paper("p", chunks) == 2
    assert store.count("p") == 2


def test_replacing_a_paper_that_was_not_there_just_adds_it(store):
    assert store.replace_paper("nuevo", paginas("nuevo", ["x"])) == 1
    assert store.count("nuevo") == 1


# --- huella del contenido --------------------------------------------------------


def test_the_fingerprint_of_a_missing_paper_is_empty(store):
    assert store.fingerprint("no-existe") == ""


def test_the_same_content_gives_the_same_fingerprint(store):
    store.replace_paper("p", paginas("p", ["uno", "dos"]))
    primera = store.fingerprint("p")

    store.replace_paper("p", paginas("p", ["uno", "dos"]))

    assert store.fingerprint("p") == primera != ""


def test_different_text_with_the_same_number_of_chunks_changes_the_fingerprint(store):
    """El caso que el recuento de fragmentos no veía: un PDF distinto que da
    el mismo número de fragmentos parecía el mismo y se enseñaban datos viejos."""
    store.replace_paper("p", paginas("p", ["version uno", "version dos"]))
    antes, cuenta = store.fingerprint("p"), store.count("p")

    store.replace_paper("p", paginas("p", ["version TRES", "version cuatro"]))

    assert store.count("p") == cuenta
    assert store.fingerprint("p") != antes


def test_the_fingerprint_is_per_paper(store):
    store.replace_paper("a", paginas("a", ["contenido"]))
    store.replace_paper("b", paginas("b", ["contenido"]))

    assert store.fingerprint("a") != store.fingerprint("b")
