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
# Validado contra un paper real y encontrado insuficiente: mide longitud, no
# contenido, así que una negativa larga del modelo puntuaba como respuesta
# buena. El parche vive en is_refusal() de rag/qa.py, que descarta esas
# negativas antes de llegar aquí.
# TODO: el arreglo de fondo es salida estructurada validada (Sprint 5), donde
# "no disponible" sea un valor del esquema y no prosa que haya que adivinar.
_MIN_SUBSTANTIAL_LENGTH = 40


class ChecklistStatus(Enum):
    """Veredicto de un ítem del checklist.

    `NO_APLICA` y `NO_CUMPLE` son distintos a propósito: un paper teórico no
    incumple por no reportar GPUs, simplemente no le aplica.
    """

    CUMPLE = "cumple"
    PARCIAL = "parcial"
    NO_CUMPLE = "no_cumple"
    NO_APLICA = "no_aplica"


@dataclass
class ChecklistItemEvaluation:
    """Veredicto de un ítem concreto, con lo que lo justifica."""

    item: str  # nombre del campo evaluado, p. ej. "dataset"
    status: ChecklistStatus
    justification: str
    # Vacío cuando no hay SourcedItem que citar (p. ej. NO_CUMPLE). Son varias
    # y no una porque un dato puede estar respaldado por varias páginas -- ver
    # SourcedItem en extractor.py.
    pages: tuple[int, ...] = ()

    @property
    def page(self) -> int | None:
        """Página principal, o None si el ítem no cita ninguna."""
        return self.pages[0] if self.pages else None


@dataclass
class EvaluationResult:
    """El checklist entero ya evaluado para un paper."""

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
    """Evalúa un campo único del checklist.

    Si no aplica, `NO_APLICA`; si falta, `NO_CUMPLE`; si es muy corto se
    considera vago y sale `PARCIAL`. Ese umbral de longitud es una heurística
    frágil: mide cuánto se ha escrito, no si responde -- ver `is_refusal` en
    `rag/qa.py`, que filtra antes las negativas que lo engañaban.
    """
    if not applicable:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.NO_APLICA,
            justification="Paper sin componente empírico detectado (sin métricas ni resultados).",
        )
    if item is None:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.NO_CUMPLE,
            justification="No se encontró información en el paper para este ítem.",
        )
    if len(item.value) < _MIN_SUBSTANTIAL_LENGTH:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.PARCIAL,
            justification=item.value, pages=item.pages,
        )
    return ChecklistItemEvaluation(
        item=field_name, status=ChecklistStatus.CUMPLE,
        justification=item.value, pages=item.pages,
    )


def _evaluate_list(field_name: str, items: list[SourcedItem]) -> ChecklistItemEvaluation:
    """metrics/results/hyperparameters: siempre se consideran aplicables --
    si un paper de ML no reporta ninguna métrica, eso ya es en sí mismo
    un NO_CUMPLE, no un NO_APLICA."""
    if not items:
        return ChecklistItemEvaluation(
            item=field_name, status=ChecklistStatus.NO_CUMPLE,
            justification="No se encontraron elementos para este ítem.",
        )
    # La justificación junta el valor de todos los elementos, así que la cita
    # tiene que cubrir todas sus páginas, no solo las del primero.
    combined = "; ".join(i.value for i in items)
    paginas = tuple(sorted({p for i in items for p in i.pages}))
    return ChecklistItemEvaluation(
        item=field_name, status=ChecklistStatus.CUMPLE,
        justification=combined, pages=paginas,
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