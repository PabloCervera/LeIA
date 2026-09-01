"""Estado compartido que viaja por el grafo de agentes: cada nodo lee lo que
escribieron los anteriores y añade su parte. Es el único canal de salida del
grafo, porque `invoke()` de LangGraph solo devuelve este estado final.
"""
from typing import TypedDict

from src.agents.extractor import ExtractionResult
from src.agents.rigor import EvaluationResult
from src.agents.summarizer import SummaryResult
from src.agents.verifier import VerificationResult


class GraphState(TypedDict):
    """Lo que cada nodo del grafo puede leer y escribir.

    Los tres resultados arrancan en `None` y se van rellenando en orden
    (Extractor → Rigor → Resumen → Verificador). `store` y `llm` no están aquí a propósito:
    son infraestructura, no datos de dominio, y se inyectan con `partial`.
    """

    paper_id: str
    extraction: ExtractionResult | None
    evaluation: EvaluationResult | None
    summary: SummaryResult | None
    verification: VerificationResult | None