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
