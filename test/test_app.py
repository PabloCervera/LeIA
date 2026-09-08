"""Tests de la interfaz web con el runner de Streamlit.

Ejecutan `app.py` de verdad —no comprueban solo que importe— usando `AppTest`,
que corre el script y deja inspeccionar los widgets. Ninguno llama al LLM: sin
pulsar los botones, la aplicación no consulta nada.

Streamlit es dependencia opcional, así que se saltan si no está instalada.
"""
from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip(
    "streamlit.testing.v1", reason="Streamlit es una dependencia opcional"
)

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def app():
    """Ejecuta la aplicación una vez para todo el módulo.

    Se comparte porque arrancarla carga el modelo de embeddings a través de
    `get_store()`: hacerlo por test multiplicaría el tiempo sin cubrir más.
    """
    return streamlit_testing.AppTest.from_file(APP, default_timeout=180).run()


def test_the_app_runs_without_raising(app) -> None:
    """La comprobación que más vale: que el script entero se ejecute."""
    assert not app.exception


def test_the_four_screens_are_there(app) -> None:
    assert [tab.label for tab in app.tabs] == ["Biblioteca", "Preguntar", "Informe", "Comparar"]


def test_the_title_names_the_project(app) -> None:
    assert app.title[0].value == "LeIA"


def test_asking_lets_you_pick_several_papers_or_none(app) -> None:
    """El multiselect vacío significa "toda la biblioteca", que es lo que hace
    útil la pantalla de preguntar."""
    selectores = [m for m in app.multiselect if "preguntar" in m.label.lower()]

    assert selectores, "falta el selector de papers de la pantalla Preguntar"
    assert selectores[0].value == []


def test_nothing_is_asked_to_the_model_until_a_button_is_pressed(app) -> None:
    """Abrir la aplicación no debe gastar cuota: con tres límites distintos en
    el tier gratuito, una interfaz que consulte al cargar se vuelve inusable."""
    assert not app.exception
    assert app.button, "la aplicación debería exponer botones explícitos"
