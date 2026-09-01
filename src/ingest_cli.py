"""Punto de entrada por terminal: ingesta un PDF (`--pdf`), pregunta sobre un
paper ya ingestado (`--ask`) o lanza el informe completo de agentes
(`--analyze`). Todo fallo esperable sale como una línea, sin traceback.
"""
import argparse
import sys
from pathlib import Path

from src.agents.orchestrator import run as run_agents
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingest.chunker import Chunker
from src.ingest.parser import ParserError, SimplePDFParser
from src.llm.groq_client import GroqClient, GroqError
from src.rag.qa import answer_question
from src.vectorstore.chroma_store import ChromaStore


def ingest(pdf_path: Path, paper_id: str) -> None:
    """Parsea, trocea, calcula embeddings y guarda un paper en la vector DB."""
    paper = SimplePDFParser().parse(pdf_path, paper_id)
    print(f"Parseado: {len(paper.page_list)} páginas, título: {paper.title}")

    chunks = Chunker().split(paper)
    print(f"Troceado: {len(chunks)} chunks")

    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    indexed = store.add_chunks(chunks)
    print(f"Indexado: {indexed} chunks con paper_id={paper_id}")


def require_ingested(store: ChromaStore, paper_id: str) -> None:
    """Corta si `paper_id` no tiene ni un chunk en la vector DB.

    Sin esta comprobación, un paper_id mal escrito no da error: el RAG no
    recupera nada, cada campo se queda a None y el informe final sale entero
    en NO_CUMPLE/NO_APLICA -- indistinguible del de un paper realmente malo.
    Mismo criterio fail-fast que el constructor de GroqClient: fallar pronto
    y con un mensaje claro, en vez de producir una salida plausible y falsa.
    """
    if store.count(paper_id) == 0:
        sys.exit(
            f"No hay ningún paper ingestado con paper-id={paper_id!r}. "
            f"Ingéstalo primero con: --pdf <ruta> --paper-id {paper_id}"
        )


def analyze(paper_id: str, llm) -> None:
    """Ejecuta el grafo de agentes completo (Extractor -> Rigor -> Resumen)
    y muestra el SummaryResult final por terminal."""
    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    require_ingested(store, paper_id)

    final_state = run_agents(paper_id, store=store, llm=llm)

    summary = final_state["summary"]
    if summary is None:
        sys.exit("El grafo terminó sin generar resumen. Revisa el estado intermedio.")

    print(summary.overview)

    if summary.strengths:
        print("\nFortalezas:")
        for s in summary.strengths:
            print(f"  + {s}")

    if summary.limitations:
        print("\nLimitaciones:")
        for l in summary.limitations:
            print(f"  - {l}")

    if summary.citations:
        print("\nCitas:")
        for c in summary.citations:
            print(f"  - página {c.page}: {c.value}")


def main() -> None:
    """Parsea los argumentos y despacha al modo correspondiente.

    Cada modo valida sus combinaciones obligatorias con `sys.exit(mensaje)`:
    un error de uso no merece un traceback.
    """
    parser = argparse.ArgumentParser(description="Ingesta y consulta de papers en LeIA")
    parser.add_argument("--pdf", type=Path, help="Ruta del PDF a ingestar")
    parser.add_argument("--paper-id", help="Identificador del paper; obligatorio con --pdf, --ask y --analyze")
    parser.add_argument("--ask", help="Pregunta a responder usando el paper ya ingestado")
    parser.add_argument("--analyze", action="store_true", help="Ejecuta el flujo completo de agentes (Extractor -> Rigor -> Resumen) sobre el paper ya ingestado")
    args = parser.parse_args()

    if args.ask:
        if not args.paper_id:
            sys.exit("--ask necesita también --paper-id: hay que saber en qué paper buscar.")

        # GroqError cubre tanto la API key ausente (constructor) como el fallo
        # de la API durante la llamada -- ver jerarquía en llm/groq_client.py.
        try:
            llm = GroqClient()
            store = ChromaStore(embedder=SentenceTransformerEmbedder())
            require_ingested(store, args.paper_id)

            result = answer_question(args.ask, paper_id=args.paper_id, store=store, llm=llm)
        except GroqError as error:
            sys.exit(str(error))

        print(result.answer)
        if result.sources:
            print("\nFuentes:")
            for source in result.sources:
                print(f"  - página {source.page}: {source.snippet}")
        return

    if args.analyze:
        if not args.paper_id:
            sys.exit("--analyze necesita también --paper-id: hay que saber qué paper procesar.")

        try:
            llm = GroqClient()
            analyze(args.paper_id, llm)
        except GroqError as error:
            sys.exit(str(error))
        return

    if args.pdf:
        if not args.paper_id:
            sys.exit("--pdf necesita también --paper-id para identificar el paper en la vector DB.")

        # NoExtractableTextError hereda de ParserError, así que este except cubre
        # tanto el PDF escaneado sin texto como el PDF corrupto o cifrado.
        try:
            ingest(args.pdf, args.paper_id)
        except (FileNotFoundError, ParserError) as error:
            sys.exit(str(error))
        return

    parser.print_help()


if __name__ == "__main__":
    main()