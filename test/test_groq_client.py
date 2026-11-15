"""Tests de GroqClient con un doble de la clase Groq: ninguno abre una
conexión ni gasta cuota. Cubren la resolución de configuración y que los
errores de la API salgan como GroqAPIError y no como excepción de groq.
"""
import httpx
import pytest
from groq import APIError

from src.llm import groq_client as groq_client_module
from src.llm.groq_client import (
    GroqAPIError,
    GroqClient,
    GroqError,
    GroqJSONValidationError,
    GroqNotConfiguredError,
)


class _FakeMessage:
    def __init__(self, content: str | None):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str | None):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str | None, usage=None):
        self.choices = [_FakeChoice(content)]
        self.usage = usage


class _FakeCompletions:
    def __init__(self):
        self.response_content: str | None = "respuesta del modelo"
        self.usage = None
        self.create_calls: list[dict] = []

    def create(self, **kwargs) -> _FakeResponse:
        self.create_calls.append(kwargs)
        return _FakeResponse(self.response_content, usage=self.usage)


class _FakeChat:
    def __init__(self):
        self.completions = _FakeCompletions()


class _FakeGroq:
    """Doble de `groq.Groq`: no abre ninguna conexión ni gasta cuota."""

    def __init__(self, api_key: str, max_retries: int = 2):
        self.api_key = api_key
        self.max_retries = max_retries
        self.chat = _FakeChat()


@pytest.fixture
def groq_instances(monkeypatch):
    """Reemplaza `Groq` en el módulo y devuelve la lista de dobles creados."""
    instances: list[_FakeGroq] = []

    def _build(api_key: str, max_retries: int = 2) -> _FakeGroq:
        instance = _FakeGroq(api_key=api_key, max_retries=max_retries)
        instances.append(instance)
        return instance

    monkeypatch.setattr(groq_client_module, "Groq", _build)
    return instances


@pytest.fixture
def configured_env(monkeypatch):
    """Config por defecto para los tests que no la sobreescriben.

    GROQ_REASONING_EFFORT se fija a None a propósito: sin esto, el valor real
    del `.env` de quien ejecute los tests se colaría dentro y cambiaría los
    kwargs esperados en las llamadas a la API.

    GROQ_MAX_TOKENS se fija por el mismo motivo, y se añadió tarde: este
    fixture aislaba tres de las cuatro variables, y la cuarta se coló. Al subir
    el tope por defecto de 800 a 2.000, dos tests que afirmaban `max_tokens:
    800` empezaron a fallar -- no porque el cliente estuviera mal, sino porque
    estaban leyendo la configuración de producción a través del hueco.
    Es la segunda vez que este mismo fixture aísla solo una parte de lo que
    debía (ver el bug 3.5 #7 en ESTADO_PROYECTO_LEIA.md): una abstracción que
    cubre el caso fácil y deja escapar el difícil.

    El valor por defecto de verdad se afirma donde le corresponde, en
    test_config.py, no de rebote aquí.
    """
    monkeypatch.setattr(groq_client_module, "GROQ_API_KEY", "clave-de-config")
    monkeypatch.setattr(groq_client_module, "GROQ_MODEL", "modelo-de-config")
    monkeypatch.setattr(groq_client_module, "GROQ_REASONING_EFFORT", None)
    monkeypatch.setattr(groq_client_module, "GROQ_MAX_TOKENS", 800)


@pytest.mark.parametrize("missing_key", [None, ""])
def test_init_raises_when_there_is_no_api_key(monkeypatch, groq_instances, missing_key) -> None:
    monkeypatch.setattr(groq_client_module, "GROQ_API_KEY", missing_key)

    with pytest.raises(GroqNotConfiguredError):
        GroqClient()

    assert groq_instances == []


def test_groq_not_configured_error_is_a_runtime_error() -> None:
    assert issubclass(GroqNotConfiguredError, RuntimeError)


def test_init_falls_back_to_the_config_values(configured_env, groq_instances) -> None:
    client = GroqClient()

    assert client.model == "modelo-de-config"
    assert [instance.api_key for instance in groq_instances] == ["clave-de-config"]


def test_init_explicit_arguments_win_over_the_config(configured_env, groq_instances) -> None:
    client = GroqClient(model="modelo-explicito", api_key="clave-explicita")

    assert client.model == "modelo-explicito"
    assert [instance.api_key for instance in groq_instances] == ["clave-explicita"]


def test_init_accepts_an_explicit_api_key_when_the_config_is_empty(monkeypatch, groq_instances) -> None:
    monkeypatch.setattr(groq_client_module, "GROQ_API_KEY", None)
    monkeypatch.setattr(groq_client_module, "GROQ_MODEL", "modelo-de-config")

    client = GroqClient(api_key="clave-explicita")

    assert client.model == "modelo-de-config"
    assert [instance.api_key for instance in groq_instances] == ["clave-explicita"]


def test_chat_omits_reasoning_effort_when_it_is_not_requested(configured_env, groq_instances) -> None:
    client = GroqClient()
    messages = [{"role": "user", "content": "hola"}]

    answer = client.chat(messages)

    assert answer == "respuesta del modelo"
    assert groq_instances[0].chat.completions.create_calls == [
        {
            "model": "modelo-de-config",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 800,
        }
    ]


def test_chat_forwards_temperature_and_reasoning_effort(configured_env, groq_instances) -> None:
    client = GroqClient()

    client.chat([{"role": "user", "content": "hola"}], temperature=0.7, reasoning_effort="high")

    call = groq_instances[0].chat.completions.create_calls[0]
    assert call["temperature"] == 0.7
    assert call["reasoning_effort"] == "high"


def test_chat_returns_an_empty_string_when_the_model_answers_none(configured_env, groq_instances) -> None:
    client = GroqClient()
    groq_instances[0].chat.completions.response_content = None

    assert client.chat([{"role": "user", "content": "hola"}]) == ""


# --- errores de la API durante la llamada ------------------------------------


def _raise_api_error(**kwargs):
    """Simula un 404 de modelo retirado: pasó de verdad en producción con
    `llama-3.1-8b-instant` después de que Groq lo diera de baja."""
    raise APIError(
        message="The model `modelo-retirado` does not exist",
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        body=None,
    )


def test_chat_wraps_api_errors_so_the_groq_library_never_leaks_out(configured_env, groq_instances) -> None:
    """Misma promesa que ParserError: quien llame captura GroqError y no
    necesita importar nada de `groq`."""
    client = GroqClient()
    groq_instances[0].chat.completions.create = _raise_api_error

    with pytest.raises(GroqAPIError):
        client.chat([{"role": "user", "content": "hola"}])


def test_the_wrapped_error_names_the_model_and_keeps_the_original_cause(configured_env, groq_instances) -> None:
    client = GroqClient()
    groq_instances[0].chat.completions.create = _raise_api_error

    with pytest.raises(GroqAPIError) as error_info:
        client.chat([{"role": "user", "content": "hola"}])

    assert "modelo-de-config" in str(error_info.value)
    assert isinstance(error_info.value.__cause__, APIError)


def test_both_failure_modes_share_one_base_so_the_cli_needs_a_single_except(configured_env, groq_instances) -> None:
    client = GroqClient()
    groq_instances[0].chat.completions.create = _raise_api_error

    with pytest.raises(GroqError):
        client.chat([{"role": "user", "content": "hola"}])

    assert issubclass(GroqNotConfiguredError, GroqError)


# --- el 400 de JSON, que es distinto de los demás ----------------------------
#
# Cuerpo real devuelto por la API con gpt-oss-120b y max_tokens corto: el
# razonamiento agota el presupuesto de salida antes de empezar el JSON, la
# generación llega vacía y la petición se rechaza entera.
_CUERPO_JSON_INVALIDO = {
    "error": {
        "message": "Failed to validate JSON. Please adjust your prompt.",
        "type": "invalid_request_error",
        "code": "json_validate_failed",
        "failed_generation": "",
    }
}


def _raise_json_validation_error(**kwargs):
    raise APIError(
        message="Error code: 400 - " + str(_CUERPO_JSON_INVALIDO),
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        body=_CUERPO_JSON_INVALIDO,
    )


def test_a_json_validation_failure_gets_its_own_error_type(configured_env, groq_instances) -> None:
    """Para que el Extractor pueda anotar el grupo y seguir con los otros dos.

    Antes subía como GroqAPIError y un solo grupo pasado de presupuesto
    abortaba el informe de un paper cuyos otros seis campos se habrían
    extraído sin problema.
    """
    client = GroqClient()
    groq_instances[0].chat.completions.create = _raise_json_validation_error

    with pytest.raises(GroqJSONValidationError):
        client.chat([{"role": "user", "content": "hola"}], json_mode=True)


def test_the_json_error_is_still_an_api_error(configured_env, groq_instances) -> None:
    """Quien no quiera distinguirlo no tiene que hacer nada: sigue siendo un
    GroqAPIError, así que los `except` que ya existían lo recogen igual."""
    client = GroqClient()
    groq_instances[0].chat.completions.create = _raise_json_validation_error

    with pytest.raises(GroqAPIError):
        client.chat([{"role": "user", "content": "hola"}], json_mode=True)

    assert issubclass(GroqJSONValidationError, GroqAPIError)


def test_other_api_errors_are_not_mistaken_for_a_json_failure(configured_env, groq_instances) -> None:
    """Lo importante del cambio es justo esto.

    Un 401 o un 404 de modelo retirado afectan a las TRES llamadas del
    Extractor. Si se colaran por la rama de "formato roto", el informe saldría
    completo y diciendo que el paper no reporta nada -- el fallo silencioso
    con salida verosímil que ya ha mordido tres veces en este proyecto.
    """
    client = GroqClient()
    groq_instances[0].chat.completions.create = _raise_api_error

    with pytest.raises(GroqAPIError) as error_info:
        client.chat([{"role": "user", "content": "hola"}], json_mode=True)

    assert not isinstance(error_info.value, GroqJSONValidationError)


def test_the_json_failure_is_recognised_without_a_structured_body(configured_env, groq_instances) -> None:
    """El cuerpo estructurado es el contrato, pero no siempre llega: el SDK
    deja `body=None` cuando no puede parsear la respuesta. Ahí queda el texto,
    que es peor contrato pero mejor que tratar el caso como un 401."""

    def _raise_sin_cuerpo(**kwargs):
        raise APIError(
            message="Error code: 400 - json_validate_failed",
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
            body=None,
        )

    client = GroqClient()
    groq_instances[0].chat.completions.create = _raise_sin_cuerpo

    with pytest.raises(GroqJSONValidationError):
        client.chat([{"role": "user", "content": "hola"}], json_mode=True)


# --- reasoning_effort ---------------------------------------------------------


def test_chat_omits_reasoning_effort_when_nothing_is_configured(configured_env, groq_instances) -> None:
    """Un modelo sin razonamiento (Llama) devuelve 400 si el parámetro llega,
    aunque sea con valor "none" -- ver POSTMORTEM bug 6."""
    GroqClient().chat([{"role": "user", "content": "hola"}])

    assert "reasoning_effort" not in groq_instances[0].chat.completions.create_calls[0]


def test_chat_uses_the_reasoning_effort_from_config_without_the_caller_knowing(
    monkeypatch, configured_env, groq_instances
) -> None:
    """qa.py y los agentes llaman a chat() a secas: el ajuste del modelo con
    razonamiento tiene que venir de config, no de cada llamante."""
    monkeypatch.setattr(groq_client_module, "GROQ_REASONING_EFFORT", "none")

    GroqClient().chat([{"role": "user", "content": "hola"}])

    assert groq_instances[0].chat.completions.create_calls[0]["reasoning_effort"] == "none"


def test_the_constructor_argument_overrides_config(monkeypatch, configured_env, groq_instances) -> None:
    monkeypatch.setattr(groq_client_module, "GROQ_REASONING_EFFORT", "none")

    GroqClient(reasoning_effort="high").chat([{"role": "user", "content": "hola"}])

    assert groq_instances[0].chat.completions.create_calls[0]["reasoning_effort"] == "high"


def test_the_call_argument_overrides_the_client_default(monkeypatch, configured_env, groq_instances) -> None:
    monkeypatch.setattr(groq_client_module, "GROQ_REASONING_EFFORT", "none")

    GroqClient().chat([{"role": "user", "content": "hola"}], reasoning_effort="high")

    assert groq_instances[0].chat.completions.create_calls[0]["reasoning_effort"] == "high"


def test_the_client_retries_because_the_free_tier_limits_by_minute(configured_env, groq_instances) -> None:
    """El tier gratuito corta a 8.000 tokens/minuto y una tanda de evaluación
    lo supera. Sin reintentos, la tanda se queda a medias."""
    GroqClient()

    assert groq_instances[0].max_retries == 5


def test_the_retry_count_can_be_lowered(configured_env, groq_instances) -> None:
    GroqClient(max_retries=0)

    assert groq_instances[0].max_retries == 0


def test_the_output_is_capped_because_the_free_tier_limits_it_per_minute(configured_env, groq_instances) -> None:
    """Sin `max_tokens` la API asume el máximo del modelo y el tier gratuito
    rechaza la petición entera por su tamaño *esperado*. No se sortea
    reintentando: hay que pedir menos salida."""
    GroqClient().chat([{"role": "user", "content": "hola"}])

    assert groq_instances[0].chat.completions.create_calls[0]["max_tokens"] == 800


def test_the_output_cap_can_be_raised(configured_env, groq_instances) -> None:
    GroqClient(max_tokens=2000).chat([{"role": "user", "content": "hola"}])

    assert groq_instances[0].chat.completions.create_calls[0]["max_tokens"] == 2000


# --- contabilidad de tokens ---------------------------------------------------


class _FakeUsage:
    """El objeto de uso que devuelve la API de Groq, con lo que se lee de él."""

    def __init__(self, prompt_tokens: int, completion_tokens: int):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


def test_a_client_starts_without_having_spent_anything(configured_env, groq_instances) -> None:
    assert GroqClient().usage.total_tokens == 0
    assert GroqClient().usage.calls == 0


def test_every_call_adds_up(configured_env, groq_instances) -> None:
    """El tier gratuito tiene tres límites distintos y hasta ahora el sistema
    no decía lo que gastaba: solo se descubría al chocar con uno."""
    client = GroqClient()
    groq_instances[0].chat.completions.usage = _FakeUsage(100, 20)

    client.chat([{"role": "user", "content": "hola"}])
    client.chat([{"role": "user", "content": "adiós"}])

    assert client.usage.calls == 2
    assert client.usage.prompt_tokens == 200
    assert client.usage.completion_tokens == 40
    assert client.usage.total_tokens == 240


def test_a_response_without_usage_still_counts_the_call(configured_env, groq_instances) -> None:
    """Contar mal es mejor que reventar por una estadística."""
    client = GroqClient()

    client.chat([{"role": "user", "content": "hola"}])

    assert client.usage.calls == 1
    assert client.usage.total_tokens == 0


def test_the_summary_reads_like_a_sentence(configured_env, groq_instances) -> None:
    client = GroqClient()
    groq_instances[0].chat.completions.usage = _FakeUsage(1500, 300)
    client.chat([{"role": "user", "content": "hola"}])

    resumen = client.usage.summary()

    assert "1 llamada" in resumen
    assert "1.800 tokens" in resumen


def test_a_client_that_never_called_says_so(configured_env, groq_instances) -> None:
    assert GroqClient().usage.summary() == "sin llamadas al modelo"


def test_each_client_counts_its_own_spending(configured_env, groq_instances) -> None:
    """Se acumula por cliente y no globalmente: lo que se enseña es el gasto
    de la operación en curso, no el de toda la sesión."""
    primero, segundo = GroqClient(), GroqClient()
    groq_instances[0].chat.completions.usage = _FakeUsage(10, 5)

    primero.chat([{"role": "user", "content": "hola"}])

    assert primero.usage.calls == 1
    assert segundo.usage.calls == 0


def test_the_separator_between_the_two_figures_survives(configured_env, groq_instances) -> None:
    """Regresión: formatear los miles sobre la frase entera convertía también
    la coma que separa entrada y salida, y quedaba "1.898 de entrada. 19"."""
    client = GroqClient()
    groq_instances[0].chat.completions.usage = _FakeUsage(1898, 19)
    client.chat([{"role": "user", "content": "hola"}])

    assert "1.898 de entrada, 19 de salida" in client.usage.summary()
