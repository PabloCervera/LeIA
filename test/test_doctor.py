"""Tests de `python -m src.doctor`, sin red: el proveedor se sustituye por un doble.

Lo que importa es que cada fallo del proveedor salga con una causa legible. Esos
fallos nunca los ve la suite offline: ya hubo 367 tests en verde con `--analyze`
inservible.
"""
import json
import re
from types import SimpleNamespace

import pytest

from src import doctor
from src.doctor import AVISO, FALLO, OK, comprobar
from src.llm.groq_client import GroqAPIError, GroqNotConfiguredError

MODELOS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "whisper-large-v3"]


class FakeLLM:
    """Doble de GroqClient. `estado_codigo` es lo que el "modelo" dice del código."""

    def __init__(self, model="openai/gpt-oss-120b", modelos=None, estado_codigo="negado",
                 error_chat: Exception | None = None, respuesta_json: str | None = None,
                 formato_roto: bool = False, error_modelos: Exception | None = None):
        self.model = model
        self._modelos = MODELOS if modelos is None else modelos
        self._estado_codigo = estado_codigo
        self._error_chat = error_chat
        self._respuesta_json = respuesta_json
        self._formato_roto = formato_roto
        self._error_modelos = error_modelos
        self.usage = SimpleNamespace(total_tokens=321)
        self.chat_calls = 0

    def list_models(self):
        if self._error_modelos:
            raise self._error_modelos
        return list(self._modelos)

    def chat(self, messages, temperature=0.0, reasoning_effort=None, json_mode=False):
        self.chat_calls += 1
        if self._error_chat:
            raise self._error_chat
        claves = re.findall(r'^- "(\w+)"$', messages[-1]["content"], flags=re.MULTILINE)
        if not claves:  # la comprobación del JSON mínimo
            return self._respuesta_json if self._respuesta_json is not None else '{"ok": true}'
        if self._formato_roto:
            return json.dumps({c: "texto suelto" for c in claves})
        datos = {c: {"estado": "ausente", "valor": None} for c in claves}
        if self._estado_codigo == "negado":
            datos["code_availability"] = {"estado": "negado", "valor": "the code will not be released"}
        elif self._estado_codigo == "reportado":
            datos["code_availability"] = {"estado": "reportado", "valor": "github.com/x/y"}
        return json.dumps(datos)


def estados(resultados) -> list[str]:
    return [r.estado for r in resultados]


def test_everything_in_order_gives_four_ok() -> None:
    resultados = comprobar(lambda: FakeLLM())

    assert estados(resultados) == [OK, OK, OK, OK]
    assert [r.nombre for r in resultados] == ["Clave de API", "Modelo configurado", "JSON mínimo", "Extractor"]


def test_a_missing_key_fails_and_stops() -> None:
    def sin_clave():
        raise GroqNotConfiguredError("No hay API key de Groq configurada.")

    resultados = comprobar(sin_clave)

    assert estados(resultados) == [FALLO]
    assert "API key" in resultados[0].detalle


def test_a_failing_model_list_fails_and_stops() -> None:
    llm = FakeLLM(error_modelos=GroqAPIError("401 Invalid API Key"))

    resultados = comprobar(lambda: llm)

    assert estados(resultados) == [OK, FALLO]
    assert "401" in resultados[1].detalle
    assert llm.chat_calls == 0


def test_a_retired_model_names_itself_and_offers_alternatives() -> None:
    """El caso que motivó el comando: `qwen/qwen3.6-27b` retirado por Groq, con un
    404 que no decía cuál era el modelo."""
    llm = FakeLLM(model="qwen/qwen3.6-27b")

    resultados = comprobar(lambda: llm)

    assert resultados[-1].estado == FALLO
    assert "qwen/qwen3.6-27b" in resultados[-1].detalle
    assert "retirado" in resultados[-1].detalle
    assert "openai/gpt-oss-120b" in resultados[-1].detalle
    assert llm.chat_calls == 0, "no debe gastar tokens si el modelo ni siquiera existe"


def test_non_chat_models_are_not_suggested_as_alternatives() -> None:
    resultados = comprobar(lambda: FakeLLM(model="inexistente"))

    assert "whisper" not in resultados[-1].detalle


def test_without_llm_it_spends_no_tokens() -> None:
    llm = FakeLLM()

    resultados = comprobar(lambda: llm, con_llm=False)

    assert estados(resultados) == [OK, OK]
    assert llm.chat_calls == 0


def test_a_json_validation_error_points_at_the_token_budget() -> None:
    """Es el fallo real que hizo `--analyze` inservible: la API dice
    `json_validate_failed` y habla de JSON, cuando el problema eran los tokens."""
    llm = FakeLLM(error_chat=GroqAPIError("400 json_validate_failed"))

    resultados = comprobar(lambda: llm)

    assert resultados[-1].nombre == "JSON mínimo"
    assert resultados[-1].estado == FALLO
    assert "GROQ_MAX_TOKENS" in resultados[-1].detalle


def test_a_non_json_reply_fails_the_minimal_json_check() -> None:
    resultados = comprobar(lambda: FakeLLM(respuesta_json="Claro, aquí tienes"))

    assert resultados[-1].estado == FALLO
    assert "no es JSON" in resultados[-1].detalle


def test_the_extractor_is_not_tried_if_the_minimal_json_already_failed() -> None:
    llm = FakeLLM(respuesta_json="no es json")

    comprobar(lambda: llm)

    assert llm.chat_calls == 1


def test_a_model_that_ignores_the_state_schema_fails() -> None:
    resultados = comprobar(lambda: FakeLLM(formato_roto=True))

    assert resultados[-1].nombre == "Extractor"
    assert resultados[-1].estado == FALLO
    assert "estado" in resultados[-1].detalle


@pytest.mark.parametrize("visto", ["ausente", "reportado"])
def test_a_model_that_labels_the_negation_differently_is_only_a_warning(visto) -> None:
    """El formato es correcto: eso no bloquea. Pero se avisa, porque un modelo que
    ya no distingue negar de no decir nada estropearía el checklist."""
    resultados = comprobar(lambda: FakeLLM(estado_codigo=visto))

    assert resultados[-1].estado == AVISO
    assert visto in resultados[-1].detalle


def test_the_exit_code_is_1_when_something_fails(monkeypatch, capsys) -> None:
    monkeypatch.setattr(doctor, "comprobar", lambda **_: [doctor.Comprobacion("x", FALLO, "roto")])

    assert doctor.main([]) == 1
    assert "FALLAN" in capsys.readouterr().out


def test_a_warning_does_not_make_the_exit_code_fail(monkeypatch) -> None:
    monkeypatch.setattr(doctor, "comprobar", lambda **_: [doctor.Comprobacion("x", AVISO, "raro")])

    assert doctor.main([]) == 0


def test_the_flag_sin_llm_is_passed_through(monkeypatch) -> None:
    recibido = {}
    monkeypatch.setattr(doctor, "comprobar", lambda **kw: recibido.update(kw) or [])

    doctor.main(["--sin-llm"])

    assert recibido == {"con_llm": False}
