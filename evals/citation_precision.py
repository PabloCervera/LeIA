"""Precisión de las citas de `--ask`, sobre respuestas ya guardadas: sin LLM.

`python -m evals.citation_precision informe.json --paper-id prueba`

Hay dos cosas distintas que "acertar la página":

- ACIERTO DE RECUPERACIÓN: alguno de los fragmentos recuperados es de una página
  correcta. Es lo que mide `evals.retrieval` y lo que lleva el README. Subir
  `top_k` lo sube casi por definición.
- PRECISIÓN DE CITAS: de las fuentes que se MUESTRAN al usuario, cuántas son de una
  página correcta. Es lo que de verdad ve quien lee la respuesta.

Con las 8 fuentes mezcladas la precisión era del 34% (35 de 104, dataset dorado).
Este módulo mide cuánto sube al enseñar solo las que la respuesta usa
(`cited_fragments`), y si de paso se pierde algún acierto.

Reutiliza las respuestas guardadas de una ejecución de `evals.cli` y repite la
recuperación, que es determinista y gratuita: no hace falta llamar al modelo.
Solo cuenta respuestas con contenido (las negativas no tienen fuentes que evaluar).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from src.rag.qa import cited_fragments, is_refusal


def medir(resultados: list[dict], recuperar: Callable[[str], list]) -> dict:
    """Precisión de citas antes (todas las fuentes) y después (solo las usadas).

    `recuperar(pregunta)` devuelve los fragmentos recuperados, en orden. Si lo
    recuperado hoy no coincide con lo que se recuperó entonces (otro modelo de
    embeddings, otro troceo), el caso se salta: los números de fragmento de la
    respuesta ya no apuntarían a lo mismo.
    """
    n = saltados = 0
    mostradas_antes = ok_antes = mostradas_despues = ok_despues = 0
    acierto_antes = acierto_despues = 0

    for r in resultados:
        if not r["expected_pages"] or is_refusal(r["answer"]):
            continue
        chunks = recuperar(r["question"])
        if [c.page for c in chunks] != r["retrieved_pages"]:
            saltados += 1
            continue
        esperadas = set(r["expected_pages"])
        usados = cited_fragments(r["answer"], chunks)
        paginas_usadas = [chunks[i - 1].page for i in sorted(usados)]

        n += 1
        mostradas_antes += len(chunks)
        ok_antes += sum(c.page in esperadas for c in chunks)
        mostradas_despues += len(paginas_usadas)
        ok_despues += sum(p in esperadas for p in paginas_usadas)
        acierto_antes += any(c.page in esperadas for c in chunks)
        acierto_despues += any(p in esperadas for p in paginas_usadas)

    return {
        "respuestas": n,
        "saltadas": saltados,
        "fuentes_antes": mostradas_antes,
        "fuentes_despues": mostradas_despues,
        "precision_antes": ok_antes / mostradas_antes if mostradas_antes else 0.0,
        "precision_despues": ok_despues / mostradas_despues if mostradas_despues else 0.0,
        "acierto_antes": acierto_antes,
        "acierto_despues": acierto_despues,
    }


def imprimir(r: dict) -> None:
    n = r["respuestas"]
    if not n:
        print("Ninguna respuesta evaluable (¿la recuperación de hoy coincide con la guardada?).")
        return
    print(f"Respuestas con contenido evaluadas: {n} (saltadas por recuperación distinta: {r['saltadas']})")
    print(f"Fuentes mostradas por respuesta: {r['fuentes_antes'] / n:.1f} -> {r['fuentes_despues'] / n:.1f}")
    print(f"Precisión de citas: {r['precision_antes']:.0%} -> {r['precision_despues']:.0%}")
    print(f"Acierto (alguna fuente de página correcta): {r['acierto_antes']}/{n} -> {r['acierto_despues']}/{n}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Precisión de las citas sobre respuestas guardadas (sin LLM)")
    parser.add_argument("informe", type=Path, nargs="+", help="JSON(s) de `evals.cli --out`")
    parser.add_argument("--paper-id", required=True, help="Paper sobre el que se hicieron las preguntas")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    from src.embeddings.embedder import SentenceTransformerEmbedder
    from src.vectorstore.chroma_store import ChromaStore

    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    resultados: list[dict] = []
    for ruta in args.informe:
        resultados += json.loads(ruta.read_text(encoding="utf-8"))["results"]
    imprimir(medir(resultados, lambda pregunta: store.query(pregunta, top_k=args.top_k, paper_id=args.paper_id)))


if __name__ == "__main__":
    main()
