"""Tests de las piezas puras de los experimentos de recuperación: BM25 y RRF."""
from evals.retrieval_experiments import BM25, fusion_rrf, puntuar_variante, tokenizar


def test_tokenizing_keeps_compound_names_and_numbers() -> None:
    assert tokenizar("The U-Net gets MAE 4.37 on C3VD.") == ["the", "u-net", "gets", "mae", "4.37", "on", "c3vd"]


def test_bm25_ranks_the_document_with_the_rare_term_first() -> None:
    docs = [tokenizar(t) for t in ["the model uses a unet backbone", "we evaluate on c3vd", "the model is trained for epochs"]]

    assert BM25(docs).ranking(tokenizar("dataset c3vd"))[0] == 1


def test_bm25_gives_no_score_when_nothing_matches() -> None:
    assert BM25([tokenizar("alpha beta")]).puntuar(tokenizar("gamma")) == [0.0]


def test_a_rarer_term_weighs_more_than_a_common_one() -> None:
    docs = [tokenizar(t) for t in ["common common rare", "common common", "common x"]]

    puntos = BM25(docs).puntuar(tokenizar("rare"))

    assert puntos[0] > puntos[1] == 0.0


def test_rrf_prefers_what_both_rankings_like() -> None:
    """El 5 es el primero de una lista y el segundo de la otra; el 3 y el 1 solo
    destacan en una. (RRF es simétrico: en [0,1,2] y [2,1,0] el 1 NO gana, porque
    1/61 + 1/63 supera a 2/62. Una primera versión de este test lo suponía.)"""
    assert fusion_rrf([[5, 1, 2], [3, 5, 4]])[0] == 5


def test_rrf_keeps_documents_only_one_ranking_returned() -> None:
    assert set(fusion_rrf([[0, 1], [2]])) == {0, 1, 2}


def test_scoring_counts_hits_and_the_mean_rank_of_the_first_correct_page() -> None:
    casos = [({5}, [1, 5, 9]), ({7}, [1, 2, 3]), ({1}, [1, 2])]

    r = puntuar_variante("x", casos)

    assert (r.aciertos, r.total) == (2, 3)
    assert r.rango_medio == 1.5
