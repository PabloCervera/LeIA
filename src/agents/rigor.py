"""
Agente Rigor: segundo nodo del grafo. Lee state["extraction"] (sin volver
a consultar el RAG) y lo evalúa contra un subconjunto del ML Reproducibility
Checklist (Pineau et al., v2.0) -- solo los ítems verificables a partir de
los campos que el Extractor ya captura.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.agents.extractor import ExtractionResult, SourcedItem
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.agents.state import GraphState

# Longitud mínima para considerar una respuesta "completa" y no "vaga".
# TODO: valor elegido a ojo, sin validar contra casos reales todavía.
_MIN_SUBSTANTIAL_LENGTH = 40


class ChecklistStatus(Enum):
    CUMPLE = "cumple"
    PARCIAL = "parcial"
    NO_CUMPLE = "no_cumple"
    NO_APLICA = "no_aplica"


@dataclass
class ChecklistItemEvaluation:
    item: str  # nombre del campo evaluado, p. ej. "dataset"
    status: ChecklistStatus
    justification: str
    page: int | None  # None si no hay SourcedItem que citar (p. ej. NO_CUMPLE)


@dataclass
class EvaluationResult:
    paper_id: str
    items: list[ChecklistItemEvaluation]


def _has_experiments(extraction: ExtractionResult) -> bool:
    """Señal indirecta: si no hay métricas ni resultados, se asume que el
    paper no tiene componente empírico -- ver nota de diseño arriba."""
    return bool(extraction.metrics or extraction.results)


def _evaluate_single(
    field_name: str,
    item: SourcedItem | None,
    *,
    applicable: bool,
) -> ChecklistItemEvaluation:
    if not applicable:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.NO_APLICA,
            justification="Paper sin componente empírico detectado (sin métricas ni resultados).",
            page=None,
        )
    if item is None:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.NO_CUMPLE,
            justification="No se encontró información en el paper para este ítem.",
            page=None,
        )
    if len(item.value) < _MIN_SUBSTANTIAL_LENGTH:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.PARCIAL,
            justification=item.value, page=item.page,
        )
    return ChecklistItemEvaluation(
        item=field_name, status=ChecklistStatus.CUMPLE,
        justification=item.value, page=item.page,
    )


def _evaluate_list(field_name: str, items: list[SourcedItem]) -> ChecklistItemEvaluation:
    """metrics/results/hyperparameters: siempre se consideran aplicables --
    si un paper de ML no reporta ninguna métrica, eso ya es en sí mismo
    un NO_CUMPLE, no un NO_APLICA."""
    if not items:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.NO_CUMPLE,
            justification="No se encontraron elementos para este ítem.",
            page=None,
        )
    # Usa el primero como representante para la cita de página.
    combined = "; ".join(i.value for i in items)
    return ChecklistItemEvaluation(
        item=field_name, status=ChecklistStatus.CUMPLE,
        justification=combined, page=items[0].page,
    )


def run_rigor(state: GraphState) -> dict:
    """Nodo de LangGraph. Sin store/llm en la firma a propósito: es una
    función pura sobre state["extraction"], no vuelve a tocar el RAG."""
    extraction: ExtractionResult = state["extraction"]
    has_experiments = _has_experiments(extraction)

    items = [
        _evaluate_single("methodology", extraction.methodology, applicable=True),
        _evaluate_single("dataset", extraction.dataset, applicable=True),
        _evaluate_single("code_availability", extraction.code_availability, applicable=has_experiments),
        _evaluate_single("result_variation", extraction.result_variation, applicable=has_experiments),
        _evaluate_single("compute_infrastructure", extraction.compute_infrastructure, applicable=has_experiments),
        _evaluate_list("metrics", extraction.metrics),
        _evaluate_list("results", extraction.results),
        _evaluate_list("hyperparameters", extraction.hyperparameters),
    ]

    evaluation = EvaluationResult(paper_id=extraction.paper_id, items=items)
    return {"evaluation": evaluation}