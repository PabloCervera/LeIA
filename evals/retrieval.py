"""Evaluación de solo recuperación: mide si el buscador trae las páginas
correctas, sin llamar al LLM. Es gratis y determinista, así que permite barrer
parámetros (top_k, tamaño de chunk, modelo de embeddings) sin gastar cuota.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from evals.dataset import GoldenCase, GoldenDataset


@dataclass(frozen=True)
class RetrievalResult:
    """Qué páginas trajo el buscador para un caso, frente a las esperadas."""

    case_id: str
    question: str
    expected_pages: tuple[int, ...]
    retrieved_pages: tuple[int, ...]

    @property
    def hit(self) -> bool:
        """True si alguna página recuperada era una de las esperadas."""
        return bool(set(self.retrieved_pages) & set(self.expected_pages))

    @property
    def rank(self) -> int | None:
        """Posición (1 = primera) del primer chunk de una página esperada.

        Dice algo que el acierto por sí solo esconde: no es lo mismo traer la
        página buena la primera que la quinta. Si el fragmento correcto llega
        el último, el LLM lo lee enterrado entre cuatro que no vienen a cuento.
        """
        for position, page in enumerate(self.retrieved_pages, start=1):
            if page in self.expected_pages:
                return position
        return None


@dataclass
class RetrievalReport:
    """Resultado agregado de una evaluación de recuperación."""

    label: str
    results: list[RetrievalResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Casos evaluados."""
        return len(self.results)

    @property
    def hits(self) -> int:
        """Casos en los que se recuperó alguna página esperada."""
        return sum(1 for r in self.results if r.hit)

    @property
    def hit_rate(self) -> float:
        """Proporción de aciertos.

        Ojo al comparar entre distintos `top_k`: pedir más fragmentos sube esta
        cifra por pura fuerza bruta. Para eso está `mean_rank`, que empeora
        cuando la página buena aparece tarde.
        """
        return self.hits / self.total if self.total else 0.0

    @property
    def mean_rank(self) -> float | None:
        """Posición media de la primera página correcta, entre los aciertos.

        Más baja es mejor. Comparada junto al acierto, distingue "ahora lo
        encuentra" de "lo encuentra igual, pero más arriba".
        """
        ranks = [r.rank for r in self.results if r.rank is not None]
        return sum(ranks) / len(ranks) if ranks else None

    @property
    def misses(self) -> list[RetrievalResult]:
        """Casos en los que no se recuperó ninguna página esperada."""
        return [r for r in self.results if not r.hit]


def evaluate_retrieval(
    dataset: GoldenDataset,
    store,
    top_k: int = 5,
    include_references: bool = False,
    label: str = "",
) -> RetrievalReport:
    """Lanza solo la búsqueda de cada caso positivo y puntúa las páginas.

    Los casos negativos se saltan: no tienen página correcta que recuperar, y
    si aciertan o no depende de que el LLM se niegue, que aquí no interviene.
    """
    report = RetrievalReport(label=label or f"top_k={top_k}")

    for case in dataset.cases:
        if case.is_negative:
            continue
        report.results.append(_retrieve_case(case, dataset.paper_id, store, top_k, include_references))

    return report


def _retrieve_case(
    case: GoldenCase, paper_id: str, store, top_k: int, include_references: bool
) -> RetrievalResult:
    """Ejecuta la búsqueda de un caso y devuelve las páginas que trajo."""
    chunks = store.query(
        case.question, top_k=top_k, paper_id=paper_id, include_references=include_references
    )
    return RetrievalResult(
        case_id=case.id,
        question=case.question,
        expected_pages=case.expected_pages,
        retrieved_pages=tuple(chunk.page for chunk in chunks),
    )
