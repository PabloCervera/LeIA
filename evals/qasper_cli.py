"""Genera los datasets dorados de QASPER e ingesta sus papers:
`python -m evals.qasper_cli --source qasper-dev-v0.3.json --papers 50`.
No gasta LLM — solo embeddings locales.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from evals.dataset import GOLDEN_DIR
from evals.qasper import build_paper, convert_paper, load_qasper
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingest.chunker import Chunker
from src.vectorstore.chroma_store import ChromaStore

QASPER_DIR = GOLDEN_DIR / "qasper"


def generate(source: Path, limit: int, out_dir: Path) -> list[tuple[str, dict]]:
    """Convierte los primeros `limit` papers utilizables y escribe sus datasets.

    Se ordenan por id de arXiv para que dos ejecuciones con el mismo `limit`
    den el mismo subconjunto: si el subconjunto cambiara solo, dos medidas no
    serían comparables y las evals perderían su sentido.
    """
    raw = load_qasper(source)
    out_dir.mkdir(parents=True, exist_ok=True)

    generated: list[tuple[str, dict]] = []
    for arxiv_id in sorted(raw):
        if len(generated) >= limit:
            break
        payload = convert_paper(arxiv_id, raw[arxiv_id])
        if payload is None:
            continue

        path = out_dir / f"{arxiv_id}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        generated.append((arxiv_id, raw[arxiv_id]))

    return generated


def ingest(papers: list[tuple[str, dict]], store: ChromaStore, chunker: Chunker) -> int:
    """Trocea e indexa los papers generados. Devuelve cuántos chunks añadió."""
    total = 0
    for position, (arxiv_id, raw_paper) in enumerate(papers, start=1):
        paper = build_paper(arxiv_id, raw_paper)
        chunks = chunker.split(paper)
        total += store.add_chunks(chunks, paper_title=paper.title)
        print(f"  [{position}/{len(papers)}] {paper.paper_id}: {len(paper.page_list)} secciones, {len(chunks)} chunks")
    return total


def main() -> None:
    """Convierte QASPER a datasets dorados e ingesta sus papers."""
    parser = argparse.ArgumentParser(description="Genera el subconjunto de QASPER para las evals")
    parser.add_argument("--source", type=Path, required=True, help="Fichero qasper-*-v0.3.json")
    parser.add_argument("--papers", type=int, default=50, help="Cuántos papers convertir")
    parser.add_argument("--out", type=Path, default=QASPER_DIR, help="Carpeta de salida")
    parser.add_argument("--clean", action="store_true", help="Borra la carpeta de salida antes de generar")
    parser.add_argument("--no-ingest", action="store_true", help="Solo genera los JSON, sin indexar")
    args = parser.parse_args()

    if not args.source.exists():
        sys.exit(f"No existe el fichero de QASPER {args.source}.")

    if args.clean and args.out.exists():
        shutil.rmtree(args.out)

    papers = generate(args.source, args.papers, args.out)
    if not papers:
        sys.exit("QASPER no dejó ni un paper con casos utilizables.")

    casos = sum(len(json.loads((args.out / f"{aid}.json").read_text(encoding="utf-8"))["cases"]) for aid, _ in papers)
    print(f"Generados {len(papers)} datasets ({casos} casos) en {args.out}")

    if args.no_ingest:
        return

    print("Indexando (embeddings locales, sin LLM)...")
    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    total = ingest(papers, store, Chunker())
    print(f"Indexados {total} chunks de {len(papers)} papers.")


if __name__ == "__main__":
    main()
