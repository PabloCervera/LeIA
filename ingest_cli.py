import argparse
import sys
from pathlib import Path

from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingest.chunker import Chunker
from src.ingest.parser import ParserError, SimplePDFParser
from src.llm.groq_client import GroqClient, GroqNotConfiguredError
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta y consulta de papers en LeIA")
    parser.add_argument("--pdf", type=Path, help="Ruta del PDF a ingestar")
    parser.add_argument("--paper-id", help="Identificador del paper; obligatorio con --pdf y con --ask")
    parser.add_argument("--ask", help="Pregunta a responder usando el paper ya ingestado")
    args = parser.parse_args()

    if args.ask:
        if not args.paper_id:
            sys.exit("--ask necesita también --paper-id: hay que saber en qué paper buscar.")

        try:
            llm = GroqClient()
        except GroqNotConfiguredError as error:
            sys.exit(str(error))

        store = ChromaStore(embedder=SentenceTransformerEmbedder())
        result = answer_question(args.ask, paper_id=args.paper_id, store=store, llm=llm)

        print(result.answer)
        if result.sources:
            print("\nFuentes:")
            for source in result.sources:
                print(f"  - página {source.page}: {source.snippet}")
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
