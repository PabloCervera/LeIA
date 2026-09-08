"""Las operaciones del sistema, sin nada de presentación: ingestar y analizar
devuelven datos en vez de imprimirlos, para que una interfaz gráfica pueda
pintarlos a su manera.

NOTA: `ingest_cli.py` tiene por ahora su propia copia de estas dos secuencias,
por decisión consciente de no tocar código que ya funciona y está commiteado.
Son unas seis líneas por operación. Si alguna cambia, hay que cambiarla en los
dos sitios -- y ese es exactamente el momento de unificarlas.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.agents.orchestrator import run as run_agents
from src.analysis_store import save_extraction
from src.ingest.chunker import Chunker
from src.ingest.parser import Paper, SimplePDFParser
from src.vectorstore.chroma_store import ChromaStore


@dataclass(frozen=True)
class IngestResult:
    """Lo que hace falta contar después de ingestar un paper."""

    paper: Paper
    chunks_indexed: int

    @property
    def pages(self) -> int:
        """Páginas con texto extraíble que tenía el PDF."""
        return len(self.paper.page_list)


def ingest_pdf(pdf_path: Path, paper_id: str, store: ChromaStore) -> IngestResult:
    """Parsea, trocea, calcula embeddings e indexa un PDF.

    El store se recibe en vez de construirlo aquí: montarlo carga el modelo de
    embeddings, y una interfaz web que lo rehiciera en cada interacción sería
    inusable.
    """
    paper = SimplePDFParser().parse(pdf_path, paper_id)
    chunks = Chunker().split(paper)
    indexed = store.add_chunks(chunks, paper_title=paper.title)
    return IngestResult(paper=paper, chunks_indexed=indexed)


def analyze_paper(paper_id: str, store: ChromaStore, llm) -> dict:
    """Ejecuta el grafo de agentes y guarda la extracción. Devuelve el estado.

    Guardar aquí y no en cada llamante es lo que garantiza que `--compare`
    encuentre la extracción venga el análisis del CLI o de la interfaz.
    """
    final_state = run_agents(paper_id, store=store, llm=llm)

    extraction = final_state.get("extraction")
    if extraction is not None:
        save_extraction(extraction, chunk_count=store.count(paper_id))

    return final_state
