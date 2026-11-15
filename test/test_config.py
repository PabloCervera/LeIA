"""Tests de la lectura de configuración: que una variable de entorno definida
pero vacía se trate como ausente. Es el caso normal en contenedores y hasta
ahora tumbaba el arranque entero.
"""
import importlib

import pytest

from src import config
from src.config import _env


@pytest.fixture
def config_sin_entorno(monkeypatch):
    """Recarga `config` con el entorno limpio, para ver los valores POR DEFECTO.

    Sin esto, el `.env` de quien ejecute los tests decide el resultado: quien
    tuviera GROQ_MAX_TOKENS=500 vería fallar un test que habla del defecto, y
    en CI (sin `.env`) pasaría. Es la misma fuga que tenía `configured_env` en
    test_groq_client.py, y aquí se evita desde el principio.

    `load_dotenv()` no vuelve a pisar lo borrado: por defecto no sobreescribe
    variables ya presentes, y las que borramos no están en el proceso.
    """
    for nombre in ("GROQ_MODEL", "GROQ_MAX_TOKENS", "GROQ_REASONING_EFFORT"):
        monkeypatch.delenv(nombre, raising=False)

    recargado = importlib.reload(config)
    yield recargado
    # Se deja el módulo como estaba para no contaminar a los demás tests, que
    # importan `src.config` y verían los valores de esta recarga.
    importlib.reload(config)


# --- los valores por defecto, afirmados donde les corresponde ----------------
#
# Estaban afirmados de rebote en test_groq_client.py, a través de un fixture
# que no aislaba GROQ_MAX_TOKENS: subir el tope por defecto hizo fallar dos
# tests del cliente que en realidad no hablaban de valores por defecto.


def test_the_output_cap_leaves_room_for_the_reasoning_tokens(config_sin_entorno) -> None:
    """800 dejó `--analyze` inservible y el error no mencionaba los tokens.

    Con un modelo que razona (gpt-oss-120b), el razonamiento se cobra de este
    mismo presupuesto. El grupo `experimentos` del Extractor gasta entre 1.196
    y 1.544 tokens medidos: con 800 se quedaba sin margen antes de emitir el
    JSON, la generación llegaba vacía y la API devolvía `400
    json_validate_failed` -- un error que habla de JSON y manda a mirar el
    prompt.

    El número concreto importa menos que el suelo: tiene que quedar por encima
    del grupo más caro con margen, porque quedarse corto no acorta la
    respuesta, la anula entera.
    """
    assert config_sin_entorno.GROQ_MAX_TOKENS >= 2000


def test_there_is_a_default_model_so_a_fresh_clone_runs(config_sin_entorno) -> None:
    """Sin GROQ_MODEL en el `.env` el proyecto tiene que arrancar igual.

    El defecto anterior (`qwen/qwen3.6-27b`) fue retirado por Groq y quien
    clonara el repositorio se encontraba un 404 que no nombra el modelo. No se
    puede comprobar desde un test offline que el modelo siga vivo -- eso solo
    lo dice la API -- pero sí que haya uno y que no sea el que ya caducó.
    """
    assert config_sin_entorno.GROQ_MODEL
    assert config_sin_entorno.GROQ_MODEL != "qwen/qwen3.6-27b"


def test_a_variable_that_is_not_defined_falls_back_to_the_default(monkeypatch) -> None:
    """El caso de siempre: sin variable, se usa el valor por defecto."""
    monkeypatch.delenv("LEIA_TEST_VAR", raising=False)

    assert _env("LEIA_TEST_VAR", "800") == "800"


def test_an_empty_variable_also_falls_back_to_the_default(monkeypatch) -> None:
    """El caso que rompía: definida a "" es distinto de no estar.

    `os.environ.get(nombre, defecto)` solo aplica el defecto cuando la clave no
    existe, y "" existe. `docker compose` con `${VAR:-}` entrega exactamente eso
    cuando el anfitrión no define la variable, así que `int("")` reventaba al
    importar config y el CLI moría antes de ejecutar nada.
    """
    monkeypatch.setenv("LEIA_TEST_VAR", "")

    assert _env("LEIA_TEST_VAR", "800") == "800"


def test_a_variable_with_only_spaces_counts_as_empty(monkeypatch) -> None:
    """Un valor de solo espacios viene de un .env mal copiado, no es un valor."""
    monkeypatch.setenv("LEIA_TEST_VAR", "   ")

    assert _env("LEIA_TEST_VAR", "800") == "800"


def test_a_real_value_is_returned_and_trimmed(monkeypatch) -> None:
    """Y un valor de verdad llega limpio: `VAR= 900` en un .env deja el espacio."""
    monkeypatch.setenv("LEIA_TEST_VAR", " 900 ")

    assert _env("LEIA_TEST_VAR", "800") == "900"


def test_the_numeric_setting_survives_an_empty_variable(monkeypatch) -> None:
    """La conversión a int es la que rompía en producción; se fija aquí."""
    monkeypatch.setenv("GROQ_MAX_TOKENS", "")

    assert int(_env("GROQ_MAX_TOKENS", "800")) == 800


def test_an_empty_path_does_not_become_the_working_directory(monkeypatch) -> None:
    """El mismo fallo, pero silencioso: con CHROMA_DIR="" la ruta era `Path(".")`.

    No habría reventado -- habría escrito la base vectorial en el directorio de
    trabajo sin decir nada, que es peor.
    """
    from pathlib import Path

    monkeypatch.setenv("CHROMA_DIR", "")
    ruta = Path(_env("CHROMA_DIR") or "/datos/por/defecto")

    assert ruta != Path(".")
    assert ruta == Path("/datos/por/defecto")


def test_surrounding_quotes_are_stripped(monkeypatch) -> None:
    """No todos los lectores de `.env` quitan las comillas igual.

    `python-dotenv` y el `env_file` de `docker compose` sí; `docker run
    --env-file` no. Con GROQ_API_KEY="gsk_..." en el .env, ese camino entrega la
    clave con las comillas dentro y la autenticación falla con un error que no
    menciona las comillas por ningún lado. Comprobado con los dos comandos.
    """
    monkeypatch.setenv("LEIA_TEST_VAR", '"qwen/qwen3.6-27b"')

    assert _env("LEIA_TEST_VAR") == "qwen/qwen3.6-27b"


def test_single_quotes_are_stripped_too(monkeypatch) -> None:
    """Un .env escrito con comillas simples tiene el mismo problema."""
    monkeypatch.setenv("LEIA_TEST_VAR", "'valor'")

    assert _env("LEIA_TEST_VAR") == "valor"


def test_quotes_inside_the_value_are_left_alone(monkeypatch) -> None:
    """Solo se quitan las que envuelven: una comilla interna es parte del dato."""
    monkeypatch.setenv("LEIA_TEST_VAR", 'dice "hola" y ya')

    assert _env("LEIA_TEST_VAR") == 'dice "hola" y ya'


def test_an_unbalanced_quote_is_not_stripped(monkeypatch) -> None:
    """Quitar solo una de las dos dejaría un valor peor que el original."""
    monkeypatch.setenv("LEIA_TEST_VAR", '"sin cerrar')

    assert _env("LEIA_TEST_VAR") == '"sin cerrar'


def test_a_quoted_empty_value_falls_back_to_the_default(monkeypatch) -> None:
    """`VAR=""` es tan vacío como `VAR=`, y debe comportarse igual."""
    monkeypatch.setenv("LEIA_TEST_VAR", '""')

    assert _env("LEIA_TEST_VAR", "800") == "800"


# --- contraseña de acceso -----------------------------------------------------


@pytest.mark.parametrize("valor", ["", "   ", '""'])
def test_an_empty_access_password_means_the_app_is_open(monkeypatch, valor) -> None:
    """`docker compose` entrega `""` cuando el anfitrión no define la variable,
    y un `.env` mal copiado deja espacios o comillas vacías. Ninguno de los tres
    debe activar la pantalla de contraseña en local, donde nadie la quiere."""
    monkeypatch.setenv("LEIA_ACCESS_PASSWORD", valor)

    recargado = importlib.reload(config)
    try:
        assert recargado.ACCESS_PASSWORD is None
    finally:
        importlib.reload(config)


def test_a_defined_access_password_is_read_trimmed(monkeypatch) -> None:
    monkeypatch.setenv("LEIA_ACCESS_PASSWORD", "  una-clave  ")

    recargado = importlib.reload(config)
    try:
        assert recargado.ACCESS_PASSWORD == "una-clave"
    finally:
        monkeypatch.delenv("LEIA_ACCESS_PASSWORD", raising=False)
        importlib.reload(config)
