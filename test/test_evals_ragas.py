"""Tests del puente con Ragas.

Ragas es dependencia opcional, así que estos tests se saltan si no está
instalada. Ninguno llama a un LLM: solo se usan las métricas `NonLLM*`, que
comparan cadenas y no gastan cuota.
"""
import pytest

import evals.ragas_eval as ragas_eval

from evals.dataset import GoldenCase, GoldenDataset
from evals.ragas_eval import (
    RagasCaseScore,
    RagasNotInstalledError,
    RagasReport,
    build_sample,
    evaluate_with_ragas,
    require_ragas,
    score_sample,
)
from src.vectorstore.chroma_store import RetrievedChunk

# Se salta con la misma señal que usa el código de producción, no con
# importorskip: este solo salta ante un ModuleNotFoundError y relanza cualquier
# otro ImportError por considerarlo instalación rota. Pero "instalada y rota"
# es justo lo que pasó con ragas 0.4.3 y langchain-community 0.4, y en ese caso
# la funcionalidad tampoco está disponible: saltar es lo correcto.
pytestmark = pytest.mark.skipif(
    ragas_eval.SingleTurnSample is None,
    reason="Ragas es una dependencia opcional: no está instalada o no importa",
)

GPU = "Se usó una NVIDIA GeForce RTX 3090 para los experimentos."
RUIDO = "El colon humano es un órgano del aparato digestivo."


def positive_case(case_id: str = "gpu", pages: tuple[int, ...] = (6,)) -> GoldenCase:
    """Caso con respuesta en el paper."""
    return GoldenCase(
        id=case_id,
        question="¿Qué GPU se usó?",
        should_answer=True,
        reference_answer="Una NVIDIA RTX 3090.",
        expected_pages=pages,
        must_include=("3090",),
    )


def negative_case() -> GoldenCase:
    """Caso sin respuesta en el paper."""
    return GoldenCase(
        id="sin-codigo",
        question="¿Está el código publicado?",
        should_answer=False,
        reference_answer="No se menciona.",
    )


class FakeStore:
    """Devuelve lo que se le diga al buscar y al pedir páginas."""

    def __init__(self, retrieved: list[str], reference: list[str]):
        self._retrieved = retrieved
        self._reference = reference
        self.query_calls: list[dict] = []
        self.page_calls: list[tuple] = []

    def query(self, question, top_k=5, paper_id=None, include_references=False):
        """Registra la búsqueda y devuelve los textos configurados."""
        self.query_calls.append({"question": question, "top_k": top_k, "paper_id": paper_id})
        return [RetrievedChunk(text=t, paper_id=paper_id or "p", page=1, score=0.1) for t in self._retrieved]

    def get_by_pages(self, paper_id, pages, include_references=False):
        """Registra la petición y devuelve el contexto de referencia."""
        self.page_calls.append((paper_id, tuple(pages)))
        return [RetrievedChunk(text=t, paper_id=paper_id, page=1, score=0.0) for t in self._reference]


def make_dataset(cases) -> GoldenDataset:
    """Dataset mínimo para las pruebas."""
    return GoldenDataset(paper_id="prueba", title="t", source_pdf="x.pdf", cases=tuple(cases))


# --- disponibilidad -----------------------------------------------------------


def test_require_ragas_passes_when_it_is_installed() -> None:
    require_ragas()  # no debe lanzar


def test_require_ragas_explains_how_to_install_it(monkeypatch) -> None:
    """Falla al construir y no a mitad de una tanda, como GroqClient."""
    import evals.ragas_eval as modulo

    monkeypatch.setattr(modulo, "SingleTurnSample", None)

    with pytest.raises(RagasNotInstalledError, match="pip install ragas"):
        require_ragas()


# --- construcción de la muestra ----------------------------------------------


def test_the_sample_carries_question_contexts_and_reference() -> None:
    sample = build_sample(positive_case(), retrieved_texts=[GPU], reference_texts=[GPU])

    assert sample.user_input == "¿Qué GPU se usó?"
    assert sample.retrieved_contexts == [GPU]
    assert sample.reference_contexts == [GPU]
    assert sample.reference == "Una NVIDIA RTX 3090."


# --- puntuación ---------------------------------------------------------------


def test_a_perfect_context_scores_one_on_both_metrics() -> None:
    precision, recall = score_sample(build_sample(positive_case(), [GPU], [GPU]))

    assert precision == pytest.approx(1.0, abs=1e-6)
    assert recall == pytest.approx(1.0, abs=1e-6)


def test_noise_before_the_good_chunk_lowers_precision() -> None:
    """Lo que aporta Ragas frente a un acierto binario: no es lo mismo traer
    el fragmento bueno el primero que el segundo, aunque acabe estando."""
    delante, _ = score_sample(build_sample(positive_case(), [GPU, RUIDO], [GPU]))
    detras, _ = score_sample(build_sample(positive_case(), [RUIDO, GPU], [GPU]))

    assert delante > detras


def test_a_context_of_pure_noise_scores_zero() -> None:
    precision, recall = score_sample(build_sample(positive_case(), [RUIDO], [GPU]))

    assert precision == pytest.approx(0.0, abs=1e-6)
    assert recall == pytest.approx(0.0, abs=1e-6)


# --- informe agregado ---------------------------------------------------------


def test_the_report_averages_both_metrics() -> None:
    report = RagasReport(
        paper_id="p",
        scores=[
            RagasCaseScore("a", context_precision=1.0, context_recall=0.5),
            RagasCaseScore("b", context_precision=0.0, context_recall=0.5),
        ],
    )

    assert report.mean_context_precision == 0.5
    assert report.mean_context_recall == 0.5
    assert report.total == 2


def test_an_empty_report_does_not_divide_by_zero() -> None:
    report = RagasReport(paper_id="p")

    assert report.mean_context_precision == 0.0
    assert report.mean_context_recall == 0.0


# --- recorrido del dataset ----------------------------------------------------


def test_negative_cases_are_skipped() -> None:
    """No tienen páginas de referencia: no hay contexto correcto con el que
    comparar. Su medida es que el sistema se niegue, y la lleva el runner."""
    store = FakeStore(retrieved=[GPU], reference=[GPU])

    report = evaluate_with_ragas(make_dataset([positive_case(), negative_case()]), store)

    assert report.total == 1
    assert len(store.query_calls) == 1


def test_the_reference_context_is_built_from_the_expected_pages() -> None:
    store = FakeStore(retrieved=[GPU], reference=[GPU])

    evaluate_with_ragas(make_dataset([positive_case(pages=(6, 7))]), store)

    assert store.page_calls == [("prueba", (6, 7))]


def test_a_case_without_reference_context_is_skipped_instead_of_scoring_zero() -> None:
    """Un cero ahí no distinguiría "el sistema falló" de "falta el dato en el
    índice", y ensuciaría la media con un fallo que no es del sistema."""
    store = FakeStore(retrieved=[GPU], reference=[])

    report = evaluate_with_ragas(make_dataset([positive_case()]), store)

    assert report.total == 0


def test_top_k_is_forwarded_because_it_is_the_parameter_being_swept() -> None:
    store = FakeStore(retrieved=[GPU], reference=[GPU])

    evaluate_with_ragas(make_dataset([positive_case()]), store, top_k=8)

    assert store.query_calls[0]["top_k"] == 8


# --- adaptadores del juez -----------------------------------------------------


class FakeGroq:
    """Doble de GroqClient: registra los prompts sin llamar a ninguna API."""

    def __init__(self, respuesta: str = "una respuesta del juez"):
        self._respuesta = respuesta
        self.chat_calls: list[dict] = []

    def chat(self, messages, temperature=0.0, reasoning_effort=None, json_mode=False):
        """Devuelve siempre lo mismo y anota con qué temperatura se pidió."""
        self.chat_calls.append({"messages": messages, "temperature": temperature})
        return self._respuesta


class FakePrompt:
    """Lo mínimo que Ragas pasa a un juez: algo con to_string()."""

    def __init__(self, texto: str = "¿Se sostiene esta afirmación?"):
        self._texto = texto

    def to_string(self) -> str:
        return self._texto


def test_the_judge_wraps_our_groq_client_instead_of_pulling_langchain_groq() -> None:
    """Así el juez hereda la config, el control de errores y el
    reasoning_effort del proyecto, y no entra otra dependencia."""
    from evals.ragas_llm import GroqRagasLLM

    cliente = FakeGroq()
    resultado = GroqRagasLLM(cliente).generate_text(FakePrompt())

    assert resultado.generations[0][0].text == "una respuesta del juez"
    assert cliente.chat_calls[0]["messages"][0]["content"] == "¿Se sostiene esta afirmación?"


def test_the_judge_defaults_to_temperature_zero() -> None:
    """Una nota que cambia entre ejecuciones no sirve para comparar dos
    configuraciones, que es justo para lo que existen estas métricas."""
    from evals.ragas_llm import GroqRagasLLM

    cliente = FakeGroq()
    GroqRagasLLM(cliente).generate_text(FakePrompt())

    assert cliente.chat_calls[0]["temperature"] == 0.0


def test_the_async_judge_returns_the_same_as_the_sync_one() -> None:
    """Ragas evalúa en async y GroqClient es síncrono: se saca a un hilo."""
    import asyncio

    from evals.ragas_llm import GroqRagasLLM

    juez = GroqRagasLLM(FakeGroq())
    resultado = asyncio.run(juez.agenerate_text(FakePrompt()))

    assert resultado.generations[0][0].text == "una respuesta del juez"


def test_the_embeddings_adapter_reuses_the_projects_embedder() -> None:
    """Medir con un modelo distinto al que indexa compararía cosas que no son
    comparables."""
    from evals.ragas_llm import LocalRagasEmbeddings
    from src.embeddings.embedder import FakeEmbedder

    adaptador = LocalRagasEmbeddings(FakeEmbedder(dimension=8))

    assert len(adaptador.embed_query("hola")) == 8
    assert len(adaptador.embed_documents(["a", "b"])) == 2


def test_build_judge_points_both_metrics_at_our_own_infrastructure() -> None:
    """Ragas usaría OpenAI por defecto: sin esto, el juez sería otro modelo
    y haría falta otra API key."""
    from evals.ragas_eval import build_judge
    from evals.ragas_llm import GroqRagasLLM, LocalRagasEmbeddings
    from src.embeddings.embedder import FakeEmbedder

    faithfulness, relevancy = build_judge(FakeGroq(), FakeEmbedder(dimension=8))

    assert isinstance(faithfulness.llm, GroqRagasLLM)
    assert isinstance(relevancy.llm, GroqRagasLLM)
    assert isinstance(relevancy.embeddings, LocalRagasEmbeddings)


def test_the_judge_honours_the_number_of_generations_ragas_asks_for() -> None:
    """`response_relevancy` pide varias y promedia. Devolver solo una no da
    error pero deja la métrica apoyada en una sola muestra."""
    from evals.ragas_llm import GroqRagasLLM

    cliente = FakeGroq()
    resultado = GroqRagasLLM(cliente).generate_text(FakePrompt(), n=3)

    assert len(resultado.generations[0]) == 3
    assert len(cliente.chat_calls) == 3


def test_the_judge_always_returns_at_least_one_generation() -> None:
    from evals.ragas_llm import GroqRagasLLM

    resultado = GroqRagasLLM(FakeGroq()).generate_text(FakePrompt(), n=0)

    assert len(resultado.generations[0]) == 1
