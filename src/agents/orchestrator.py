"""src/agents/orchestrator.py

Construye el grafo de LangGraph: Extractor -> Rigor -> Resumen ->
Verificador, en secuencia.
Expone run(paper_id) como único punto de entrada para el flujo de agentes.
"""

from functools import partial

from langgraph.graph import StateGraph, END

from src.agents.state import GraphState
from src.agents.extractor import run_extractor
from src.agents.rigor import run_rigor
from src.agents.summarizer import run_summarizer
from src.agents.verifier import run_verifier


def build_graph(store, llm):
    """El Extractor necesita store y llm; el Verificador solo el store, para
    releer la página que cada dato dice citar. Rigor y Resumen son funciones
    puras y se registran tal cual."""
    graph = StateGraph(GraphState)

    graph.add_node("extractor", partial(run_extractor, vector_store=store, llm=llm))
    graph.add_node("rigor", run_rigor)
    graph.add_node("summarizer", run_summarizer)
    graph.add_node("verifier", partial(run_verifier, vector_store=store))

    graph.set_entry_point("extractor")
    graph.add_edge("extractor", "rigor")
    graph.add_edge("rigor", "summarizer")
    graph.add_edge("summarizer", "verifier")
    graph.add_edge("verifier", END)

    return graph.compile()


def run(paper_id: str, store, llm) -> GraphState:
    """Único punto de entrada del Sprint 2. state inicial: solo paper_id,
    el resto arranca en None y se va rellenando nodo a nodo."""
    compiled_graph = build_graph(store, llm)

    initial_state: GraphState = {
        "paper_id": paper_id,
        "extraction": None,
        "evaluation": None,
        "summary": None,
        "verification": None,
    }

    return compiled_graph.invoke(initial_state)