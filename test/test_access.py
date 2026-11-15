"""Tests de la contraseña de acceso a la instancia pública.

El riesgo que cubre no es técnico sino de dinero: sin esto, cualquiera con la
URL gasta la cuota de Groq del dueño.
"""
from pathlib import Path

import pytest

from src.security.access import is_access_granted

# --- la regla ----------------------------------------------------------------


@pytest.mark.parametrize("sin_clave", [None, ""])
def test_without_a_configured_password_the_app_is_open(sin_clave) -> None:
    """Local y `docker compose up` no llevan contraseña, y no deben pedirla.

    La cadena vacía cuenta como no definida, igual que en config._env: es lo
    que entrega compose con `${VAR:-}` cuando el anfitrión no la define.
    """
    assert is_access_granted(sin_clave, None)
    assert is_access_granted(sin_clave, "lo-que-sea")


def test_the_right_password_is_accepted() -> None:
    assert is_access_granted("clave-correcta", "clave-correcta")


def test_a_wrong_password_is_rejected() -> None:
    assert not is_access_granted("clave-correcta", "clave-incorrecta")


@pytest.mark.parametrize("vacia", [None, ""])
def test_an_empty_attempt_never_passes_when_a_password_is_required(vacia) -> None:
    """El caso que importa: sin esta comprobación explícita, un `"" == ""`
    dejaría la puerta abierta si alguien arranca con la variable mal escrita."""
    assert not is_access_granted("clave-correcta", vacia)


def test_a_password_that_is_only_a_prefix_does_not_pass() -> None:
    assert not is_access_granted("clave-larga", "clave")
    assert not is_access_granted("clave", "clave-larga")


def test_non_ascii_passwords_do_not_crash() -> None:
    """`hmac.compare_digest` con `str` lanza TypeError si hay una ñ. Una
    contraseña española no debe tumbar la pantalla de acceso."""
    assert is_access_granted("contraseña-ñandú", "contraseña-ñandú")
    assert not is_access_granted("contraseña-ñandú", "contrasena-nandu")


# --- la pantalla -------------------------------------------------------------

streamlit_testing = pytest.importorskip(
    "streamlit.testing.v1", reason="Streamlit es una dependencia opcional"
)

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def instancia_privada(monkeypatch):
    """Simula una instancia desplegada con contraseña.

    `app.py` hace `from src.config import ACCESS_PASSWORD` al ejecutarse, así
    que basta con parchear el atributo antes de lanzarla.
    """
    monkeypatch.setattr("src.config.ACCESS_PASSWORD", "clave-de-prueba")


def test_a_private_instance_shows_only_the_password_screen(instancia_privada) -> None:
    app = streamlit_testing.AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert [campo.label for campo in app.text_input] == ["Contraseña"]
    # Nada de la aplicación de verdad: ni pestañas ni botones.
    assert len(app.tabs) == 0
    assert len(app.button) == 0


def test_the_password_screen_does_not_load_the_embedding_model(instancia_privada, monkeypatch) -> None:
    """Sin la clave, no se gasta memoria: montar el store carga ~420 MB.

    En una máquina de 1 GB eso es lo que decide si un visitante cualquiera
    puede tumbar la instancia sin ni siquiera tener la contraseña.
    """
    # `get_store` está cacheado con `st.cache_resource`, que es GLOBAL al
    # proceso: si otro test ya montó el store, la llamada de abajo daría un
    # acierto de caché y este test pasaría aunque el gate no existiera. Se
    # comprobó rompiendo el gate a propósito -- pasaba en verde sin esta línea.
    import streamlit as st

    st.cache_resource.clear()

    llamadas: list[int] = []
    monkeypatch.setattr(
        "src.vectorstore.chroma_store.ChromaStore.__init__",
        lambda self, *a, **k: llamadas.append(1),
    )

    streamlit_testing.AppTest.from_file(APP, default_timeout=60).run()

    assert llamadas == []


def test_a_wrong_password_keeps_the_door_closed(instancia_privada) -> None:
    app = streamlit_testing.AppTest.from_file(APP, default_timeout=60).run()

    app.text_input[0].set_value("incorrecta").run()

    assert not app.exception
    assert [e.value for e in app.error] == ["Contraseña incorrecta."]
    assert len(app.tabs) == 0


def test_the_right_password_opens_the_app(instancia_privada) -> None:
    app = streamlit_testing.AppTest.from_file(APP, default_timeout=180).run()

    app.text_input[0].set_value("clave-de-prueba").run()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["Biblioteca", "Preguntar", "Informe", "Comparar"]
