"""Puente entre nuestros datasets dorados y Ragas: convierte un caso más su
recuperación en una muestra que Ragas pueda puntuar. Ragas es dependencia
opcional — el pipeline funciona sin ella, igual que con chromadb.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from evals.dataset import GoldenCase, GoldenDataset
from src.rag.qa import answer_question

try:
    from ragas.dataset_schema import SingleTurnSample

    # Ojo con la ruta: `ragas.metrics` avisa de que está deprecada y remite a
    # `ragas.metrics.collections`, pero las cuatro métricas que se usan aquí
    # solo funcionan por la ruta vieja:
    #   - las `NonLLM*` (las que no gastan cuota) no existen en `collections`;
    #   - `ResponseRelevancy` tampoco;
    #   - el `Faithfulness` de `collections` exige un `InstructorBaseRagasLLM`,
    #     otra interfaz distinta de la que implementa GroqRagasLLM.
    # Por eso `requirements-evals.txt` fija ragas==0.4.3.
    # TODO: migrar a ragas 1.x obligará a reescribir los adaptadores de
    # evals/ragas_llm.py contra la interfaz Instructor.
    from ragas.metrics import (  # noqa: F401
        NonLLMContextPrecisionWithReference,
        NonLLMContextRecall,
    )
    from ragas.metrics import Faithfulness, ResponseRelevancy
except ImportError:  # pragma: no cover - depende de una dependencia opcional
    SingleTurnSample = None
    NonLLMContextPrecisionWithReference = None
    NonLLMContextRecall = None
    Faithfulness = ResponseRelevancy = None


class RagasNotInstalledError(RuntimeError):
    """Ragas no está instalado.

    Se comprueba al construir el evaluador y no en mitad de una tanda, mismo
    criterio fail-fast que `GroqClient` con la API key.
    """


@dataclass(frozen=True)
class RagasCaseScore:
    """Las métricas de Ragas para un caso concreto."""

    case_id: str
    context_precision: float
    context_recall: float


@dataclass(frozen=True)
class JudgedScore:
    """Métricas de un caso puntuadas por un juez LLM.

    `faithfulness` mide si la respuesta se sostiene en el contexto recuperado
    -- es la medida graduada de alucinación que el Verificador no puede dar,
    porque él solo sabe de cifras y siglas. `response_relevancy` mide si la
    respuesta contesta a la pregunta que se hizo.
    """

    case_id: str
    faithfulness: float
    response_relevancy: float


@dataclass
class RagasReport:
    """Resultado agregado de una tanda de puntuación con Ragas."""

    paper_id: str
    scores: list[RagasCaseScore] = field(default_factory=list)

    @property
    def total(self) -> int:
        """Casos puntuados."""
        return len(self.scores)

    @property
    def mean_context_precision(self) -> float:
        """Media de context_precision. Sensible al orden de los fragmentos.

        Baja cuando el fragmento correcto llega detrás de los irrelevantes,
        aunque acabe estando: mide algo que un acierto binario no ve.
        """
        if not self.scores:
            return 0.0
        return sum(s.context_precision for s in self.scores) / len(self.scores)

    @property
    def mean_context_recall(self) -> float:
        """Media de context_recall: cuánto del contexto correcto se recuperó."""
        if not self.scores:
            return 0.0
        return sum(s.context_recall for s in self.scores) / len(self.scores)


def require_ragas() -> None:
    """Falla con un mensaje accionable si Ragas no está instalado."""
    if SingleTurnSample is None:
        raise RagasNotInstalledError(
            "Ragas no está instalado. Es una dependencia opcional: "
            "instálala con `pip install ragas rapidfuzz`."
        )


def build_sample(
    case: GoldenCase,
    retrieved_texts: list[str],
    reference_texts: list[str],
    response: str = "",
):
    """Construye la muestra de Ragas de un caso.

    `reference_contexts` es el texto de las páginas que el dataset dorado
    señala: el contexto que *debería* haberse recuperado. `response` se deja
    vacío mientras solo se usen métricas sin LLM, que no lo miran.
    """
    require_ragas()
    return SingleTurnSample(
        user_input=case.question,
        retrieved_contexts=list(retrieved_texts),
        reference_contexts=list(reference_texts),
        response=response,
        reference=case.reference_answer,
    )


def score_sample(sample) -> tuple[float, float]:
    """Puntúa una muestra con las dos métricas que no necesitan LLM.

    Devuelve (context_precision, context_recall). Ninguna gasta cuota de API:
    comparan cadenas con `rapidfuzz`, así que se pueden ejecutar tantas veces
    como haga falta al barrer parámetros.
    """
    require_ragas()
    precision = NonLLMContextPrecisionWithReference()
    recall = NonLLMContextRecall()

    async def _run() -> tuple[float, float]:
        """Lanza las dos métricas; Ragas solo expone la interfaz asíncrona."""
        return (
            await precision.single_turn_ascore(sample),
            await recall.single_turn_ascore(sample),
        )

    return asyncio.run(_run())


def evaluate_with_ragas(
    dataset: GoldenDataset, store, top_k: int = 5, include_references: bool = False
) -> RagasReport:
    """Puntúa con Ragas la recuperación de cada caso positivo del dataset.

    Los negativos se saltan: no tienen páginas de referencia, así que no hay
    contexto correcto contra el que comparar. Su medida es otra —que el
    sistema se niegue— y la lleva `evals/runner.py`.
    """
    require_ragas()
    report = RagasReport(paper_id=dataset.paper_id)

    for case in dataset.cases:
        if case.is_negative:
            continue

        retrieved = store.query(
            case.question,
            top_k=top_k,
            paper_id=dataset.paper_id,
            include_references=include_references,
        )
        reference = store.get_by_pages(
            dataset.paper_id, case.expected_pages, include_references=include_references
        )
        if not reference:
            # Sin contexto de referencia no se puede puntuar: pasaría por un
            # cero que no distingue "el sistema falló" de "falta el dato".
            continue

        sample = build_sample(
            case,
            retrieved_texts=[chunk.text for chunk in retrieved],
            reference_texts=[chunk.text for chunk in reference],
        )
        precision, recall = score_sample(sample)
        report.scores.append(
            RagasCaseScore(case_id=case.id, context_precision=precision, context_recall=recall)
        )

    return report


def build_judge(llm, embedder):
    """Construye las dos métricas con juez, apuntando a nuestro Groq.

    Se devuelven ya configuradas para no repetir el cableado en cada llamada.
    Ragas usaría OpenAI por defecto; aquí el juez es el mismo proveedor que
    genera las respuestas.
    """
    require_ragas()
    from evals.ragas_llm import GroqRagasLLM, LocalRagasEmbeddings

    juez = GroqRagasLLM(llm)
    vectores = LocalRagasEmbeddings(embedder)
    return Faithfulness(llm=juez), ResponseRelevancy(llm=juez, embeddings=vectores)


def score_sample_with_judge(sample, faithfulness, relevancy) -> tuple[float, float]:
    """Puntúa una muestra con las dos métricas que necesitan juez LLM.

    Cuesta varias llamadas por caso: `faithfulness` trocea la respuesta en
    afirmaciones y verifica cada una por separado. Con la cuota gratuita de
    Groq eso se nota, así que conviene ejecutarlo sobre pocos casos.
    """
    require_ragas()

    async def _run() -> tuple[float, float]:
        """Lanza las dos métricas; Ragas solo expone la interfaz asíncrona."""
        return (
            await faithfulness.single_turn_ascore(sample),
            await relevancy.single_turn_ascore(sample),
        )

    return asyncio.run(_run())


def evaluate_with_judge(
    dataset: GoldenDataset, store, llm, embedder, top_k: int = 5, limit: int | None = None
) -> list[JudgedScore]:
    """Genera la respuesta de cada caso positivo y la puntúa con el juez LLM.

    `limit` está para poder probar con dos o tres casos sin gastar la cuota
    del día: no es un detalle menor, la cuota gratuita da para poco.

    **Aviso metodológico**: por defecto el juez es el mismo modelo que genera
    la respuesta, porque es el único configurado. Un modelo juzgándose a sí
    mismo tiende a aprobarse, así que estas cifras valen para comparar dos
    configuraciones entre sí, no como nota absoluta. Se puede pasar otro
    cliente como `llm` del juez cuando haya presupuesto para ello.
    """
    require_ragas()
    faithfulness, relevancy = build_judge(llm, embedder)

    scores: list[JudgedScore] = []
    for case in dataset.cases:
        if case.is_negative:
            continue
        if limit is not None and len(scores) >= limit:
            break

        answer = answer_question(
            case.question, paper_id=dataset.paper_id, store=store, llm=llm, top_k=top_k
        )
        if not answer.sources:
            # Sin contexto no hay nada que juzgar: puntuarlo daría un cero que
            # mide la recuperación, no la fidelidad de la respuesta.
            continue

        sample = build_sample(
            case,
            retrieved_texts=[source.snippet for source in answer.sources],
            reference_texts=[source.snippet for source in answer.sources],
            response=answer.answer,
        )
        fidelidad, relevancia = score_sample_with_judge(sample, faithfulness, relevancy)
        scores.append(
            JudgedScore(case_id=case.id, faithfulness=fidelidad, response_relevancy=relevancia)
        )

    return scores
