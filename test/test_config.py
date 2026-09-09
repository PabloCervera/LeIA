"""Tests de la lectura de configuración: que una variable de entorno definida
pero vacía se trate como ausente. Es el caso normal en contenedores y hasta
ahora tumbaba el arranque entero.
"""
import pytest

from src.config import _env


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
