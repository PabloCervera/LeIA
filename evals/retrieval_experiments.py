"""Variantes de recuperación, una a una y sin LLM: ¿alguna mejora a la actual?

`python -m evals.retrieval_experiments --dataset evals/golden/lightdepth.json`

Prueba, siempre contra la línea base (búsqueda semántica con `top_k`):

  prefijo    Prefijo de consulta de BGE. La ficha de `bge-small-en-v1.5` recomienda
             anteponer una instrucción a las PREGUNTAS (no a los fragmentos) en
             recuperación de pasajes. Hoy se codifican igual.
  bm25       BM25 léxico, implementado aquí (sin dependencias nuevas).
  híbrida    Fusión por rangos (RRF) de la semántica y BM25.
  híbrida+p  Lo mismo con el prefijo en la parte semántica.

NO prueba un reranker (necesita descargar un modelo cruzado) ni el título de
sección dentro de cada fragmento (necesita que el parser lo detecte). Ni se han
podido probar sobre QASPER: el dataset no está en el repositorio.

Léelo con la humildad que merece una muestra pequeña. Sobre 13 preguntas de un
paper, pasar de 11 a 12 aciertos es UNA pregunta. Sirve para descartar una idea
ruinosa, no para presumir de una buena.

Un detalle que conviene tener presente: las preguntas del dataset dorado están en
español y los fragmentos en inglés. BM25 compara palabras, así que solo puede
ayudar con lo que se escribe igual en los dos idiomas (nombres propios, siglas,
cifras: "U-Net", "Monodepth2", "C3VD").
"""
from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass

PREFIJO_BGE = "Represent this sentence for searching relevant passages: "
_PALABRA = re.compile(r"[\w][\w.-]*", re.UNICODE)
RRF_K = 60


def tokenizar(texto: str) -> list[str]:
    """Palabras en minúsculas, conservando guiones y puntos internos ("u-net", "4.37")."""
    return [t.strip(".-") for t in _PALABRA.findall(texto.lower()) if t.strip(".-")]


class BM25:
    """BM25 clásico (Okapi) sobre una lista de documentos ya tokenizados."""

    def __init__(self, documentos: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.documentos = documentos
        self.k1, self.b = k1, b
        self.longitud_media = sum(len(d) for d in documentos) / max(1, len(documentos))
        self.frecuencias = [Counter(d) for d in documentos]
        n = len(documentos)
        df: Counter = Counter()
        for d in documentos:
            df.update(set(d))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def puntuar(self, consulta: list[str]) -> list[float]:
        puntos = []
        for doc, frec in zip(self.documentos, self.frecuencias):
            p = 0.0
            for t in set(consulta):
                f = frec.get(t, 0)
                if not f:
                    continue
                norma = 1 - self.b + self.b * len(doc) / (self.longitud_media or 1)
                p += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * norma)
            puntos.append(p)
        return puntos

    def ranking(self, consulta: list[str]) -> list[int]:
        """Índices de los documentos de mejor a peor; los que no puntúan, al final."""
        puntos = self.puntuar(consulta)
        return sorted(range(len(puntos)), key=lambda i: (-puntos[i], i))


def fusion_rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: combina rankings sin tener que comparar sus puntuaciones."""
    puntos: dict[int, float] = {}
    for ranking in rankings:
        for posicion, doc in enumerate(ranking):
            puntos[doc] = puntos.get(doc, 0.0) + 1.0 / (k + posicion + 1)
    return sorted(puntos, key=lambda d: (-puntos[d], d))


@dataclass(frozen=True)
class Resultado:
    nombre: str
    aciertos: int
    total: int
    rango_medio: float | None


def puntuar_variante(nombre: str, casos: list[tuple[set[int], list[int]]]) -> Resultado:
    """`casos`: por pregunta, (páginas esperadas, páginas de los fragmentos en orden)."""
    aciertos, rangos = 0, []
    for esperadas, paginas in casos:
        rango = next((i + 1 for i, p in enumerate(paginas) if p in esperadas), None)
        if rango is not None:
            aciertos += 1
            rangos.append(rango)
    return Resultado(nombre, aciertos, len(casos), sum(rangos) / len(rangos) if rangos else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Variantes de recuperación contra la línea base (sin LLM)")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--paper-id", default=None, help="Por defecto, el del dataset")
    parser.add_argument("--top-k", type=int, nargs="+", default=[5, 8])
    parser.add_argument("--candidatos", type=int, default=30)
    args = parser.parse_args()

    from evals.dataset import load_golden_dataset
    from src.embeddings.embedder import SentenceTransformerEmbedder
    from src.vectorstore.chroma_store import ChromaStore

    dataset = load_golden_dataset(args.dataset)
    pid = args.paper_id or dataset.paper_id
    embedder = SentenceTransformerEmbedder()
    store = ChromaStore(embedder=embedder)
    cuerpo = store.collection.get(
        where={"$and": [{"paper_id": pid}, {"section": {"$ne": "references"}}]}, include=["documents", "metadatas"]
    )
    if not cuerpo["ids"]:
        raise SystemExit(f"No hay nada ingestado con paper_id={pid!r}.")
    ids, textos = cuerpo["ids"], cuerpo["documents"]
    paginas = [int(m["page"]) for m in cuerpo["metadatas"]]
    bm25 = BM25([tokenizar(t) for t in textos])
    posicion = {i: n for n, i in enumerate(ids)}

    def semantico(pregunta: str, prefijo: str) -> list[int]:
        res = store.collection.query(
            query_embeddings=embedder.embed([prefijo + pregunta]),
            n_results=min(args.candidatos, len(ids)),
            where={"$and": [{"paper_id": pid}, {"section": {"$ne": "references"}}]},
        )
        return [posicion[i] for i in res["ids"][0]]

    positivos = [c for c in dataset.cases if not c.is_negative]
    variantes = {
        "base (semántica)": lambda q: semantico(q, ""),
        "prefijo BGE": lambda q: semantico(q, PREFIJO_BGE),
        "bm25": lambda q: bm25.ranking(tokenizar(q)),
        "híbrida": lambda q: fusion_rrf([semantico(q, ""), bm25.ranking(tokenizar(q))]),
        "híbrida + prefijo": lambda q: fusion_rrf([semantico(q, PREFIJO_BGE), bm25.ranking(tokenizar(q))]),
    }
    for k in args.top_k:
        print(f"\n== top_k={k}  ({len(positivos)} preguntas de {pid!r}) ==")
        for nombre, buscar in variantes.items():
            casos = [(set(c.expected_pages), [paginas[i] for i in buscar(c.question)[:k]]) for c in positivos]
            r = puntuar_variante(nombre, casos)
            rm = f"{r.rango_medio:.2f}" if r.rango_medio else "-"
            print(f"  {nombre:20} aciertos {r.aciertos:>2}/{r.total}  rango medio {rm}")


if __name__ == "__main__":
    main()
