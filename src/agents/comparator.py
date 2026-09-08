"""Agente Comparador: enfrenta el checklist de reproducibilidad de varios
papers. No usa LLM ni RAG — recalcula el checklist sobre extracciones ya
hechas, así que comparar es una función pura y gratis.

Compara criterios cumplidos, no contenido. Se probó primero a poner los campos
en prosa uno al lado de otro y no funcionó: son resúmenes de 200 caracteres y
la columna de un terminal da para 16, así que no se podía comparar nada. Los
valores cortos del checklist sí caben, y responden a una pregunta que alguien
se hace de verdad: de estos papers, ¿cuáles podría reproducir?
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.agents.extractor import ExtractionResult
from src.agents.rigor import ChecklistItemEvaluation, ChecklistStatus, run_rigor


@dataclass(frozen=True)
class CriterionRow:
    """Un criterio del checklist y cómo queda en cada paper."""

    item: str
    statuses: dict[str, ChecklistStatus]
    pages: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def met_by(self) -> tuple[str, ...]:
        """Papers que cumplen el criterio, en el orden de la tabla."""
        return tuple(p for p, estado in self.statuses.items() if estado == ChecklistStatus.CUMPLE)

    @property
    def is_distinctive(self) -> bool:
        """True si solo un paper cumple este criterio.

        Es la observación con más valor de una comparación: no que dos papers
        coincidan, sino que uno documente algo que el otro calla.
        """
        return len(self.met_by) == 1 and len(self.statuses) > 1

    @property
    def nobody_meets(self) -> bool:
        """True si ningún paper lo cumple: un hueco del área, no de un paper."""
        return not self.met_by


@dataclass
class Comparison:
    """Checklist de reproducibilidad de varios papers, enfrentado."""

    paper_ids: tuple[str, ...]
    rows: list[CriterionRow] = field(default_factory=list)
    scores: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def distinctive(self) -> list[CriterionRow]:
        """Criterios que solo cumple un paper."""
        return [row for row in self.rows if row.is_distinctive]

    @property
    def shared_gaps(self) -> list[CriterionRow]:
        """Criterios que no cumple ninguno."""
        return [row for row in self.rows if row.nobody_meets]

    def best_documented(self) -> str | None:
        """Paper con más criterios cumplidos, o None si hay empate.

        Se devuelve None a propósito: inventar un ganador donde no lo hay es
        el tipo de conclusión de más que este proyecto lleva evitando.
        """
        if not self.scores:
            return None
        ordenados = sorted(self.scores.items(), key=lambda par: par[1][0], reverse=True)
        if len(ordenados) > 1 and ordenados[0][1][0] == ordenados[1][1][0]:
            return None
        return ordenados[0][0]


def _evaluate(extraction: ExtractionResult) -> list[ChecklistItemEvaluation]:
    """Recalcula el checklist de un paper desde su extracción.

    Se recalcula en vez de guardarlo porque `run_rigor` es una función pura:
    guardar lo derivado abriría la puerta a que se desincronizara de su origen.
    """
    estado = {
        "paper_id": extraction.paper_id,
        "extraction": extraction,
        "evaluation": None,
        "summary": None,
        "verification": None,
    }
    return run_rigor(estado)["evaluation"].items


def compare(extractions: list[ExtractionResult]) -> Comparison:
    """Enfrenta el checklist de reproducibilidad de varias extracciones.

    El orden de las columnas es el de entrada: comparar es una lectura, y el
    usuario nombró los papers en un orden por algo.
    """
    paper_ids = tuple(extraction.paper_id for extraction in extractions)
    resultado = Comparison(paper_ids=paper_ids)

    evaluaciones = {e.paper_id: _evaluate(e) for e in extractions}
    if not evaluaciones:
        return resultado

    # El orden de los criterios lo fija el checklist, no este módulo: así una
    # fila nueva en `rigor.py` aparece aquí sola.
    criterios = [item.item for item in next(iter(evaluaciones.values()))]

    for criterio in criterios:
        statuses: dict[str, ChecklistStatus] = {}
        paginas: dict[str, tuple[int, ...]] = {}
        for paper_id, items in evaluaciones.items():
            evaluado = next(i for i in items if i.item == criterio)
            statuses[paper_id] = evaluado.status
            paginas[paper_id] = evaluado.pages
        resultado.rows.append(CriterionRow(item=criterio, statuses=statuses, pages=paginas))

    resultado.scores = {
        paper_id: (
            sum(1 for i in items if i.status == ChecklistStatus.CUMPLE),
            sum(1 for i in items if i.status != ChecklistStatus.NO_APLICA),
        )
        for paper_id, items in evaluaciones.items()
    }
    return resultado
