"""Tests del orquestador: el grafo Extractor -> Rigor -> Resumen completo.

Estos tests fijan por escrito los dos supuestos sobre LangGraph que hasta
ahora solo estaban comprobados a mano:

  1. LangGraph invoca cada nodo pasándole únicamente `state`, que es lo que
     permite inyectar store/llm con functools.partial.
  2. invoke() devuelve el State final completo -- no hay otro canal de salida,
     así que todo lo que se necesite después tiene que vivir en el State.

Si una futura versión de LangGraph rompe cualquiera de los dos, falla aquí y
no en producción.
"""
import json
import re

from src.agents.extractor import GROUPS, ExtractionResult
from src.agents.orchestrator import build_graph, run
from src.agents.rigor import ChecklistStatus, EvaluationResult
from src.agents.summarizer import SummaryResult
from src.vectorstore.chroma_store import RetrievedChunk

EXPECTED_QUESTION_COUNT = len(GROUPS)

# Respuesta con contenido. Ya no hay umbral de longitud: el checklist decide por
# el `estado` que declara el modelo, y el doble lo declara siempre "reportado".
SUBSTANTIAL_ANSWER = "una respuesta lo bastante larga como para no considerarse vaga"


class FakeStore:
    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self._chunks = chunks if chunks is not None else []
        self.query_calls: list[dict] = []
        self.page_calls: list[tuple] = []

    def query(
        self,
        question: str,
        top_k: int = 5,
        paper_id: str | None = None,
        include_references: bool = False,
    ) -> list[RetrievedChunk]:
        """Registra la llamada, incluido si se pidieron las referencias."""
        self.query_calls.append(
            {
                "question": question,
                "top_k": top_k,
                "paper_id": paper_id,
                "include_references": include_references,
            }
        )
        return self._chunks

    def get_by_pages(self, paper_id: str, pages, include_references: bool = False):
        """Lo usa el Verificador para releer la página que cita cada dato."""
        self.page_calls.append((paper_id, tuple(pages)))
        return [c for c in self._chunks if c.page in set(pages)]


class FakeLLM:
    def __init__(self, answer: str = SUBSTANTIAL_ANSWER):
        self._answer = answer
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str | None = None, json_mode: bool = False) -> str:
        """Responde con el objeto JSON que pide el prompt de grupo."""
        self.chat_calls.append(messages)
        claves = re.findall(r'^- "(\w+)"$', messages[-1]["content"], flags=re.MULTILINE)
        if not claves:
            return self._answer
        return json.dumps({campo: {"estado": "reportado", "valor": self._answer} for campo in claves})


def store_with_content(page: int = 3) -> FakeStore:
    return FakeStore([RetrievedChunk(text="contenido del paper", paper_id="paper-a", page=page, score=0.1)])


def test_run_returns_a_state_with_the_three_stages_filled() -> None:
    final_state = run("paper-a", store=store_with_content(), llm=FakeLLM())

    assert final_state["paper_id"] == "paper-a"
    assert isinstance(final_state["extraction"], ExtractionResult)
    assert isinstance(final_state["evaluation"], EvaluationResult)
    assert isinstance(final_state["summary"], SummaryResult)


def test_run_injects_store_and_llm_into_the_extractor_node() -> None:
    """Supuesto 1: si LangGraph llamase a los nodos con una firma distinta,
    el partial no encajaría y esto reventaría."""
    store = store_with_content()
    llm = FakeLLM()

    run("paper-a", store=store, llm=llm)

    assert len(store.query_calls) == EXPECTED_QUESTION_COUNT
    assert len(llm.chat_calls) == EXPECTED_QUESTION_COUNT


def test_run_propagates_the_paper_id_through_the_three_stages() -> None:
    final_state = run("paper-z", store=store_with_content(), llm=FakeLLM())

    assert final_state["extraction"].paper_id == "paper-z"
    assert final_state["evaluation"].paper_id == "paper-z"
    assert final_state["summary"].paper_id == "paper-z"
    assert {call["paper_id"] for call in store_with_content().query_calls} <= {"paper-z", None}


def test_the_pages_cited_at_the_end_come_from_the_chunks_the_store_returned() -> None:
    final_state = run("paper-a", store=store_with_content(page=12), llm=FakeLLM())

    citations = final_state["summary"].citations
    assert citations
    assert {c.page for c in citations} == {12}


def test_rigor_reads_what_the_extractor_wrote_not_the_store() -> None:
    """El segundo nodo no vuelve a consultar el RAG: las consultas son todas
    del Extractor. Si Rigor consultase el store, habría más."""
    store = store_with_content()

    final_state = run("paper-a", store=store, llm=FakeLLM())

    assert len(store.query_calls) == EXPECTED_QUESTION_COUNT
    assert all(i.status == ChecklistStatus.CUMPLE for i in final_state["evaluation"].items)


def test_an_empty_store_degrades_instead_of_raising_and_costs_zero_llm_calls() -> None:
    """Caso real: --analyze sobre un paper_id que no se ha ingestado nunca.
    El grafo termina, pero el informe resultante es indistinguible del de un
    paper malo de verdad -- por eso el CLI corta antes (ver test_ingest_cli)."""
    llm = FakeLLM()

    final_state = run("paper-fantasma", store=FakeStore(chunks=[]), llm=llm)

    assert llm.chat_calls == []
    assert final_state["summary"].strengths == []
    assert final_state["summary"].citations == []
    assert {i.status for i in final_state["evaluation"].items} == {
        ChecklistStatus.NO_CUMPLE,
        ChecklistStatus.NO_APLICA,
    }


def test_build_graph_returns_a_compiled_graph_reusable_for_several_papers() -> None:
    """Supuesto 2: invoke() devuelve el State final completo."""
    graph = build_graph(store_with_content(), FakeLLM())

    def initial(paper_id: str) -> dict:
        return {
            "paper_id": paper_id,
            "extraction": None,
            "evaluation": None,
            "summary": None,
            "verification": None,
        }

    first = graph.invoke(initial("paper-1"))
    second = graph.invoke(initial("paper-2"))

    assert first["summary"].paper_id == "paper-1"
    assert second["summary"].paper_id == "paper-2"
