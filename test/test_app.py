"""Tests de la interfaz web con el runner de Streamlit.

Ejecutan `app.py` de verdad —no comprueban solo que importe— usando `AppTest`,
que corre el script y deja inspeccionar los widgets. Ninguno llama al LLM ni
toca la red, y ninguno lee la biblioteca de quien los ejecuta.

Streamlit es dependencia opcional, así que se saltan si no está instalada.
"""
from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip(
    "streamlit.testing.v1", reason="Streamlit es una dependencia opcional"
)

import streamlit as st  # noqa: E402 - solo tiene sentido si la guarda de arriba pasó

from src.embeddings.embedder import FakeEmbedder  # noqa: E402
from src.ingest.chunker import Chunk  # noqa: E402
from src.vectorstore.chroma_store import ChromaStore  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _biblioteca_minima(carpeta: Path) -> None:
    """Deja dos papers indexados en `carpeta`, sin modelo de embeddings real.

    Sirve `FakeEmbedder` porque la aplicación, al cargar, solo lista papers: eso
    lee metadatos y no calcula ningún vector.
    """
    store = ChromaStore(embedder=FakeEmbedder(), persist_directory=carpeta)
    for paper_id in ("paper-a", "paper-b"):
        store.add_chunks(
            [
                Chunk(
                    id=f"{paper_id}::1::0",
                    paper_id=paper_id,
                    text="Usamos el dataset C3VD y reportamos MAE.",
                    page=1,
                    section="body",
                    chunk_index=0,
                )
            ],
            paper_title=f"Título de {paper_id}",
        )


@pytest.fixture(scope="module")
def llamadas_al_modelo() -> list:
    """Registro de las llamadas a `GroqClient.chat` mientras corre la aplicación."""
    return []


@pytest.fixture(scope="module")
def app(tmp_path_factory, llamadas_al_modelo):
    """Ejecuta la aplicación una vez, sobre una biblioteca y una clave propias.

    Antes corría contra la biblioteca real de quien ejecutara los tests, y dos
    de ellos solo pasaban porque esa biblioteca tenía papers: en un checkout
    limpio la aplicación no pinta selectores ni botones, y fallaban. Encontrado
    al preparar el CI -- verde en local con 51 papers, rojo sin datos. La clave
    daba igual: se comprobó con y sin ella, y fallaba por la biblioteca vacía.

    La clave es falsa a propósito: basta para construir el cliente, que no toca
    la red hasta llamar a `chat`, y `chat` se sustituye por un registro.
    """
    carpeta = tmp_path_factory.mktemp("biblioteca")
    _biblioteca_minima(carpeta / "chroma")

    def chat_registrado(self, messages, *args, **kwargs) -> str:
        """Apunta la llamada en vez de mandarla a Groq."""
        llamadas_al_modelo.append(messages)
        return ""

    with pytest.MonkeyPatch.context() as parche:
        parche.setattr("src.vectorstore.chroma_store.CHROMA_DIR", carpeta / "chroma")
        parche.setattr("src.analysis_store.EXTRACTIONS_DIR", carpeta / "extracciones")
        parche.setattr("src.llm.groq_client.GROQ_API_KEY", "gsk_falsa_para_tests")
        parche.setattr("src.llm.groq_client.GroqClient.chat", chat_registrado)

        # `get_store` y `get_llm` van con `st.cache_resource`, que vive lo que
        # el proceso: sin vaciarla, una ejecución anterior en el mismo proceso
        # dejaría puesto el store o el cliente de antes del parche.
        st.cache_resource.clear()
        yield streamlit_testing.AppTest.from_file(APP, default_timeout=180).run()
        st.cache_resource.clear()


def test_the_app_runs_without_raising(app) -> None:
    """La comprobación que más vale: que el script entero se ejecute."""
    assert not app.exception


def test_the_four_screens_are_there(app) -> None:
    """Las cuatro pestañas son el mapa de la aplicación."""
    assert [tab.label for tab in app.tabs] == ["Biblioteca", "Preguntar", "Informe", "Comparar"]


def test_the_title_names_the_project(app) -> None:
    """El título es lo primero que se ve."""
    assert app.title[0].value == "LeIA"


def test_asking_lets_you_pick_several_papers_or_none(app) -> None:
    """El multiselect vacío significa "toda la biblioteca", que es lo que hace
    útil la pantalla de preguntar."""
    selectores = [m for m in app.multiselect if "preguntar" in m.label.lower()]

    assert selectores, "falta el selector de papers de la pantalla Preguntar"
    assert selectores[0].value == []


def test_nothing_is_asked_to_the_model_until_a_button_is_pressed(app, llamadas_al_modelo) -> None:
    """Abrir la aplicación no debe gastar cuota: con tres límites distintos en
    el tier gratuito, una interfaz que consulte al cargar se vuelve inusable.

    Se comprueba la promesa directamente -- cero llamadas a `chat` -- y además
    que existan los botones que son el único disparador. Antes solo se miraban
    los botones, que es una señal indirecta y dependía de tener papers.
    """
    assert not app.exception
    assert llamadas_al_modelo == [], "la aplicación consultó al modelo al cargar"
    assert [b.label for b in app.button] == ["Preguntar", "Analizar"]
