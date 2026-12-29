"""Las operaciones del sistema, sin nada de presentación: ingestar y analizar
devuelven datos en vez de imprimirlos, para que una interfaz gráfica pueda
pintarlos a su manera.

Es el único sitio donde viven estas secuencias: el CLI, la interfaz y la API las
llaman. Hubo una copia en `ingest_cli.py`, que se unificó aquí cuando hubo que
cambiar la reingesta y el guardado de la huella en las dos a la vez.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.agents.orchestrator import run as run_agents
from src.analysis_store import save_extraction
from src.ingest.chunker import Chunker
from src.ingest.parser import Paper, SimplePDFParser
from src.paper_ids import validate_paper_id
from src.security.injection import InjectionFinding, scan_pages
from src.vectorstore.chroma_store import ChromaStore


@dataclass(frozen=True)
class IngestResult:
    """Lo que hace falta contar después de ingestar un paper."""

    paper: Paper
    chunks_indexed: int
    # Texto del PDF que intenta dar órdenes al modelo. Se avisa al ingestar, no
    # solo al analizar, para que se sepa antes de gastar cuota en un paper que
    # a lo mejor no se quiere analizar.
    injection_findings: tuple[InjectionFinding, ...] = ()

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
    # Antes de tocar nada: el identificador acaba formando una ruta (ver
    # paper_ids.py), y lo usan por igual el CLI, la interfaz y la API.
    validate_paper_id(paper_id)
    paper = SimplePDFParser().parse(pdf_path, paper_id)
    chunks = Chunker().split(paper)
    # replace_paper y no add_chunks: reingestar un PDF cambiado no debe dejar
    # fragmentos de la versión anterior (ver ChromaStore.replace_paper).
    indexed = store.replace_paper(paper_id, chunks, paper_title=paper.title)

    # Se revisa el texto parseado, no los chunks: el troceo puede partir una
    # inyección en dos y dejarla sin reconocer por ninguna de las dos mitades.
    paginas = {pagina.page_number: pagina.text for pagina in paper.page_list}

    return IngestResult(
        paper=paper,
        chunks_indexed=indexed,
        injection_findings=tuple(scan_pages(paginas)),
    )


def scan_paper_for_injection(paper_id: str, store: ChromaStore) -> list[InjectionFinding]:
    """Revisa un paper ya ingestado en busca de instrucciones dirigidas al modelo.

    Se vuelve a mirar al analizar y no solo al ingestar porque es al analizar
    cuando ese texto entra de verdad en el contexto del LLM, y porque un paper
    puede haberse ingestado antes de que existiera esta comprobación.
    """
    return scan_pages(store.get_paper_text(paper_id))


def analyze_paper(paper_id: str, store: ChromaStore, llm) -> dict:
    """Ejecuta el grafo de agentes y guarda la extracción. Devuelve el estado.

    Guardar aquí y no en cada llamante es lo que garantiza que `--compare`
    encuentre la extracción venga el análisis del CLI o de la interfaz.
    """
    final_state = run_agents(paper_id, store=store, llm=llm)

    extraction = final_state.get("extraction")
    if extraction is not None:
        save_extraction(
            extraction,
            chunk_count=store.count(paper_id),
            fingerprint=store.fingerprint(paper_id),
        )

    return final_state
