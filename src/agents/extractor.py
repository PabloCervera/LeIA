"""src/agents/extractor.py

Agente Extractor: nodo de LangGraph que rellena state["extraction"].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from src.rag.qa import Answer, answer_question
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.agents.state import GraphState

@dataclass
class SourcedItem:
    """Un dato extraído junto con la página de la que proviene.

    Mismo patrón que Source en rag/qa.py: la página no es lo que el LLM
    "dice" que citó, sino la página real del chunk recuperado por el store.
    """
    value: str
    page: int


@dataclass
class ExtractionResult:
    paper_id: str

    research_question: SourcedItem | None
    methodology: SourcedItem | None
    dataset: SourcedItem | None
    code_availability: SourcedItem | None
    result_variation: SourcedItem | None
    compute_infrastructure: SourcedItem | None

    metrics: list[SourcedItem] = field(default_factory=list)
    results: list[SourcedItem] = field(default_factory=list)
    hyperparameters: list[SourcedItem] = field(default_factory=list)

# Una pregunta fija por cada campo único. Vive aquí (no en config.py) porque
# es un detalle de implementación de este agente concreto, no una variable
# de entorno ni una ruta.
_QUESTIONS = {
    "research_question": "¿Cuál es la pregunta de investigación principal del paper?",
    "methodology": "¿Qué metodología o enfoque técnico utiliza el paper?",
    "dataset": "¿Qué dataset o datos utiliza el paper para sus experimentos?",
    "code_availability": "¿El paper menciona si el código está disponible públicamente, por ejemplo en un repositorio? Si no lo menciona, indícalo.",
    "result_variation": "¿Los resultados se reportan con desviación estándar, error bars o intervalos de confianza, o como un único número sin variación?",
    "compute_infrastructure": "¿Qué infraestructura de cómputo (GPU, CPU, cluster) se usó para los experimentos, si se menciona?",
}

# Marcadores de "esto el paper no lo dice". El SYSTEM_PROMPT de qa.py obliga
# al modelo a declararlo cuando el contexto no basta, pero lo hace en prosa
# libre: no hay todavía ninguna señal estructurada que distinguir.
# TODO: la solución de verdad es salida estructurada validada (Sprint 5);
# esto es un parche honesto mientras tanto.
_NO_INFO_MARKERS = (
    "no tengo suficiente informacion",
    "no hay suficiente informacion",
    "no dispongo de suficiente informacion",
    "no se especifica",
    "no se menciona",
    "el contexto no",
)

# Solo se mira el arranque de la respuesta: una respuesta buena puede
# mencionar de pasada que algo "no se menciona" ("usa C3VD, pero no se
# menciona su tamaño") y esa sí es información que hay que conservar.
_NO_INFO_PREFIX_LENGTH = 120

_ACCENTS = str.maketrans("áéíóúü", "aeiouu")


def _is_refusal(text: str) -> bool:
    """True si la respuesta es, en el fondo, "el paper no lo dice".

    Sin esto, una negativa larga cuenta como dato extraído: el Agente Rigor
    solo mira la longitud del valor, así que un "no tengo suficiente
    información en el contexto proporcionado para determinar..." (>40
    caracteres) se marcaba CUMPLE. Encontrado verificando --analyze contra
    un paper real: el informe daba como fortalezas justo los campos en los
    que la extracción había fallado.
    """
    normalized = text.strip().lower().translate(_ACCENTS).lstrip("*# ")
    prefix = normalized[:_NO_INFO_PREFIX_LENGTH]
    return any(marker in prefix for marker in _NO_INFO_MARKERS)


def _first_source(answer: Answer) -> SourcedItem | None:
    """Convierte una Answer de qa.py en un SourcedItem.

    Usa la primera fuente (la más relevante, porque store.query() devuelve
    ordenado por score) como página de origen. Si no hay fuentes -- caso
    NO_CONTEXT_MESSAGE, ver qa.py -- no hay nada que extraer: None.
    Una negativa explícita del modelo se trata igual: None, no un dato.
    """
    if not answer.sources:
        return None
    if _is_refusal(answer.answer):
        return None
    return SourcedItem(value=answer.answer, page=answer.sources[0].page)


def _extract_single_fields(paper_id: str, store, llm) -> dict[str, SourcedItem | None]:
    """Lanza una pregunta por cada campo único (research_question, methodology, dataset)."""
    results: dict[str, SourcedItem | None] = {}
    for field_name, question in _QUESTIONS.items():
        answer = answer_question(question, paper_id=paper_id, store=store, llm=llm)
        results[field_name] = _first_source(answer)
    return results


def _extract_metrics(paper_id: str, store, llm) -> list[SourcedItem]:
    """Pregunta por métricas. TODO: por ahora una sola pregunta agregada;
    pendiente de decidir si conviene trocear en varias preguntas más
    específicas si la calidad de extracción no es suficiente."""
    answer = answer_question(
        "¿Qué métricas de evaluación reporta el paper y con qué valores?",
        paper_id=paper_id, store=store, llm=llm,
    )
    item = _first_source(answer)
    return [item] if item else []


def _extract_results(paper_id: str, store, llm) -> list[SourcedItem]:
    """Igual que _extract_metrics pero para resultados/conclusiones. TODO:
    mismo pendiente de decidir sobre trocear en varias preguntas."""
    answer = answer_question(
        "¿Cuáles son los resultados o conclusiones principales del paper?",
        paper_id=paper_id, store=store, llm=llm,
    )
    item = _first_source(answer)
    return [item] if item else []

def _extract_hyperparameters(paper_id: str, store, llm) -> list[SourcedItem]:
    """TODO: mismo pendiente que metrics/results — una sola pregunta agregada
    por ahora, pendiente de decidir si conviene trocear."""
    answer = answer_question(
        "¿Qué hiperparámetros usa el paper (learning rate, batch size, épocas, etc.) y con qué valores?",
        paper_id=paper_id, store=store, llm=llm,
    )
    item = _first_source(answer)
    return [item] if item else []

def run_extractor(state: GraphState, vector_store, llm) -> dict:
    paper_id = state["paper_id"]

    single_fields = _extract_single_fields(paper_id, vector_store, llm)
    metrics = _extract_metrics(paper_id, vector_store, llm)
    results = _extract_results(paper_id, vector_store, llm)
    hyperparameters = _extract_hyperparameters(paper_id, vector_store, llm)

    extraction = ExtractionResult(
        paper_id=paper_id,
        research_question=single_fields["research_question"],
        methodology=single_fields["methodology"],
        dataset=single_fields["dataset"],
        code_availability=single_fields["code_availability"],
        result_variation=single_fields["result_variation"],
        compute_infrastructure=single_fields["compute_infrastructure"],
        metrics=metrics,
        results=results,
        hyperparameters=hyperparameters,
    )

    return {"extraction": extraction}
