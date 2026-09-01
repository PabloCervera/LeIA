"""Ejecuta los casos de un dataset dorado contra el RAG real y los puntúa.
Todo lo que decide si un caso pasa o falla vive aquí, en funciones puras y
testeables sin red; `store` y `llm` se inyectan igual que en el resto del proyecto.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from evals.dataset import GoldenCase, GoldenDataset
from src.rag.qa import Answer, answer_question, is_refusal


@dataclass(frozen=True)
class CaseResult:
    """Lo que pasó al ejecutar un caso, ya puntuado.

    Guarda la respuesta y las páginas recuperadas ademas del veredicto, para
    poder mirar a mano por qué falló un caso sin volver a gastar una llamada.
    """

    case_id: str
    question: str
    passed: bool
    answered: bool
    answer: str
    retrieved_pages: tuple[int, ...] = ()
    expected_pages: tuple[int, ...] = ()
    missing_keywords: tuple[str, ...] = ()
    extractor_field: str | None = None
    failure_reason: str | None = None

    @property
    def page_hit(self) -> bool:
        """True si alguna página recuperada era una de las esperadas.

        Es la métrica de recuperación pura: dice si el retriever trajo el
        trozo correcto del paper, al margen de lo que luego escribiera el LLM.
        """
        return bool(set(self.retrieved_pages) & set(self.expected_pages))


@dataclass
class EvalReport:
    """Resultado agregado de una ejecución completa sobre un dataset."""

    paper_id: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Casos ejecutados."""
        return len(self.results)

    @property
    def passed(self) -> int:
        """Casos que pasaron."""
        return sum(1 for r in self.results if r.passed)

    @property
    def positives(self) -> list[CaseResult]:
        """Casos en los que el paper sí contiene la respuesta."""
        return [r for r in self.results if r.expected_pages]

    @property
    def negatives(self) -> list[CaseResult]:
        """Casos en los que la respuesta correcta es admitir que no está."""
        return [r for r in self.results if not r.expected_pages]

    @property
    def page_hit_rate(self) -> float:
        """Proporción de positivos en los que el retriever trajo la página buena.

        Separada del resultado global a propósito: distingue "el buscador no
        encontró el sitio" de "lo encontró pero el modelo respondió mal".
        """
        if not self.positives:
            return 0.0
        return sum(1 for r in self.positives if r.page_hit) / len(self.positives)

    @property
    def undue_refusals(self) -> list[CaseResult]:
        """Positivos donde el sistema dijo "no sé" teniendo la respuesta delante.

        Es exactamente el fallo que destapó el Sprint 2, y el que más ensucia
        el informe de `--analyze`: convierte un dato real en una carencia.
        """
        return [r for r in self.positives if not r.answered]

    @property
    def hallucinations(self) -> list[CaseResult]:
        """Negativos donde el sistema respondió en vez de admitir que no sabe.

        El fallo grave: inventarse algo que el paper no dice.
        """
        return [r for r in self.negatives if r.answered]


def _missing_keywords(answer_text: str, case: GoldenCase) -> tuple[str, ...]:
    """Palabras clave del caso que no aparecen en la respuesta.

    Comparación por subcadena e insensible a mayúsculas: las anclas del dataset
    son nombres propios, siglas y números elegidos para sobrevivir a que la
    respuesta esté en castellano y el paper en inglés.
    """
    lowered = answer_text.lower()
    return tuple(kw for kw in case.must_include if kw.lower() not in lowered)


def score_case(case: GoldenCase, answer: Answer) -> CaseResult:
    """Puntúa una respuesta contra lo que el caso dorado esperaba.

    Un positivo pasa si el sistema responde, cita alguna página esperada y su
    texto contiene todas las anclas. Un negativo pasa solo si se niega.

    La detección de negativas usa el mismo `is_refusal` que el Extractor, lo
    cual mediría con la misma vara que se quiere comprobar; no es un problema
    porque las anclas son una señal independiente: si `is_refusal` fallara y
    dejara pasar una negativa, esta no contendría ninguna ancla y el caso
    fallaría igual, solo que con otro motivo.
    """
    answered = not is_refusal(answer.answer)
    pages = tuple(source.page for source in answer.sources)

    if case.is_negative:
        passed = not answered
        reason = None if passed else "respondió a algo que el paper no dice"
        return CaseResult(
            case_id=case.id, question=case.question, passed=passed, answered=answered,
            answer=answer.answer, retrieved_pages=pages,
            extractor_field=case.extractor_field, failure_reason=reason,
        )

    missing = _missing_keywords(answer.answer, case)
    page_hit = bool(set(pages) & set(case.expected_pages))

    if not answered:
        reason = "se negó a responder teniendo la respuesta en el paper"
    elif not page_hit:
        reason = f"no recuperó ninguna de las páginas {list(case.expected_pages)}"
    elif missing:
        reason = f"a la respuesta le faltan las anclas {list(missing)}"
    else:
        reason = None

    return CaseResult(
        case_id=case.id, question=case.question, passed=reason is None, answered=answered,
        answer=answer.answer, retrieved_pages=pages, expected_pages=case.expected_pages,
        missing_keywords=missing, extractor_field=case.extractor_field,
        failure_reason=reason,
    )


def is_scorable_by_llm(case: GoldenCase) -> bool:
    """True si esta eval puede juzgar la respuesta de texto del caso.

    Un caso `retrieval_only` positivo no se puede puntuar aquí: no tiene
    anclas porque su respuesta de referencia está en otro idioma. Lo mide
    `evals/retrieval.py`, gratis, y lo juzgará Ragas en el paso 4.

    Un negativo sí se puntúa siempre, sea del origen que sea: basta con
    comprobar que el sistema se niega, y eso no depende del idioma.
    """
    return case.is_negative or not case.retrieval_only


def run_evaluation(
    dataset: GoldenDataset, store, llm, top_k: int = 5, include_references: bool = False
) -> EvalReport:
    """Lanza todos los casos del dataset contra el RAG y devuelve el informe.

    Una llamada al LLM por caso. Evalúa `answer_question`, la capa base sobre
    la que se apoyan los agentes: si esta falla, `--analyze` no puede acertar.
    """
    report = EvalReport(paper_id=dataset.paper_id)

    for case in dataset.cases:
        if not is_scorable_by_llm(case):
            continue
        answer = answer_question(
            case.question, paper_id=dataset.paper_id, store=store, llm=llm,
            top_k=top_k, include_references=include_references,
        )
        report.results.append(score_case(case, answer))

    return report
