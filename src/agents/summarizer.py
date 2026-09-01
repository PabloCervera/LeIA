"""
Agente Resumen: tercer nodo del grafo. Lee state["extraction"] +
state["evaluation"] (sin LLM, sin RAG) y construye un resumen ejecutivo
estructurado, con las citas de página separadas del texto en prosa.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.agents.extractor import ExtractionResult, SourcedItem
from src.agents.rigor import ChecklistStatus, EvaluationResult
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.agents.state import GraphState
_NOT_SPECIFIED = "no especificado en el paper"


@dataclass
class SummaryResult:
    """El informe final que ve el usuario.

    Las citas van en su propia lista, separadas de la prosa, para que se
    puedan verificar una a una contra el PDF.
    """

    paper_id: str
    overview: str
    strengths: list[str]
    limitations: list[str]
    citations: list[SourcedItem] = field(default_factory=list)


def _value_or_default(item: SourcedItem | None) -> str:
    """Texto del dato, o una frase neutra si el paper no lo reporta.

    Nunca inventa un valor: decir "no especificado" es la respuesta correcta.
    """
    return item.value if item is not None else _NOT_SPECIFIED


def _build_overview(extraction: ExtractionResult) -> str:
    """Plantilla fija. TODO: suena robótico por construcción (es texto
    concatenado, no redactado) -- aceptado a cambio de cero riesgo de
    alucinación, según lo decidido para este agente."""
    return (
        f"Pregunta de investigación: {_value_or_default(extraction.research_question)}. "
        f"Metodología: {_value_or_default(extraction.methodology)}. "
        f"Dataset: {_value_or_default(extraction.dataset)}."
    )


def _build_strengths(evaluation: EvaluationResult) -> list[str]:
    """Fortalezas del paper: solo los ítems del checklist que cumplen."""
    return [
        f"{i.item}: {i.justification}"
        for i in evaluation.items
        if i.status == ChecklistStatus.CUMPLE
    ]


def _build_limitations(evaluation: EvaluationResult) -> list[str]:
    """PARCIAL y NO_CUMPLE se listan juntos como limitaciones -- NO_APLICA
    se excluye a propósito (no es una carencia real, ver docstring del módulo)."""
    return [
        f"{i.item} ({i.status.value}): {i.justification}"
        for i in evaluation.items
        if i.status in (ChecklistStatus.PARCIAL, ChecklistStatus.NO_CUMPLE)
    ]


def _build_citations(extraction: ExtractionResult) -> list[SourcedItem]:
    """Todos los SourcedItem no-None de extraction, en un único listado
    plano. TODO: no hay deduplicación por página -- si dos campos citan
    la misma página, aparece dos veces. Aceptable por ahora, pero revisar
    si el listado de citas empieza a verse ruidoso en papers reales."""
    single_fields = [
        extraction.research_question,
        extraction.methodology,
        extraction.dataset,
        extraction.code_availability,
        extraction.result_variation,
        extraction.compute_infrastructure,
    ]
    list_fields = extraction.metrics + extraction.results + extraction.hyperparameters

    return [item for item in single_fields if item is not None] + list_fields


def run_summarizer(state: GraphState) -> dict:
    """Nodo de LangGraph. Sin llm/store en la firma -- función pura sobre
    extraction + evaluation, igual criterio que run_rigor."""
    extraction: ExtractionResult = state["extraction"]
    evaluation: EvaluationResult = state["evaluation"]

    summary = SummaryResult(
        paper_id=extraction.paper_id,
        overview=_build_overview(extraction),
        strengths=_build_strengths(evaluation),
        limitations=_build_limitations(evaluation),
        citations=_build_citations(extraction),
    )

    return {"summary": summary}