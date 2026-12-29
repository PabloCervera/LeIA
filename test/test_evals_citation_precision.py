"""Tests de la medición de precisión de citas, sin LLM ni modelo de embeddings."""
from evals.citation_precision import medir
from src.vectorstore.chroma_store import RetrievedChunk


def chunk(pagina: int, texto: str) -> RetrievedChunk:
    return RetrievedChunk(text=texto, paper_id="p", page=pagina, score=0.1)


def caso(respuesta: str, esperadas: list[int], paginas: list[int]) -> dict:
    return {"question": "q", "answer": respuesta, "expected_pages": esperadas, "retrieved_pages": paginas}


CHUNKS = [chunk(1, "intro"), chunk(6, "el MAE es 4.37"), chunk(9, "otro")]


def test_showing_only_the_used_sources_raises_the_precision() -> None:
    r = medir([caso("El MAE es 4.37 [Fragmento 2 – página 6].", [6], [1, 6, 9])], lambda q: CHUNKS)

    assert r["precision_antes"] == 1 / 3
    assert r["precision_despues"] == 1.0
    assert r["fuentes_antes"] == 3 and r["fuentes_despues"] == 1


def test_a_hit_that_is_lost_by_filtering_is_visible() -> None:
    """Si filtrar quita justo la fuente buena, el acierto baja: tiene que verse."""
    r = medir([caso("Habla del Fragmento 1.", [6], [1, 6, 9])], lambda q: CHUNKS)

    assert r["acierto_antes"] == 1
    assert r["acierto_despues"] == 0


def test_refusals_and_negative_cases_are_not_evaluated() -> None:
    resultados = [
        caso("No tengo suficiente información en el contexto.", [6], [1, 6, 9]),
        caso("El MAE es 4.37", [], [1, 6, 9]),
    ]

    assert medir(resultados, lambda q: CHUNKS)["respuestas"] == 0


def test_a_case_whose_retrieval_changed_is_skipped_not_misjudged() -> None:
    """Si hoy se recupera otra cosa, el "Fragmento 2" de la respuesta ya no apunta
    a lo mismo: se salta en vez de dar un número sin sentido."""
    r = medir([caso("El MAE es 4.37", [6], [9, 9, 9])], lambda q: CHUNKS)

    assert r["respuestas"] == 0 and r["saltadas"] == 1
