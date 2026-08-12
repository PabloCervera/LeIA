import pytest

from src.llm import groq_client as groq_client_module
from src.llm.groq_client import GroqClient, GroqNotConfiguredError


class _FakeMessage:
    def __init__(self, content: str | None):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str | None):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str | None):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self):
        self.response_content: str | None = "respuesta del modelo"
        self.create_calls: list[dict] = []

    def create(self, **kwargs) -> _FakeResponse:
        self.create_calls.append(kwargs)
        return _FakeResponse(self.response_content)


class _FakeChat:
    def __init__(self):
        self.completions = _FakeCompletions()


class _FakeGroq:
    """Doble de `groq.Groq`: no abre ninguna conexión ni gasta cuota."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.chat = _FakeChat()


@pytest.fixture
def groq_instances(monkeypatch):
    """Reemplaza `Groq` en el módulo y devuelve la lista de dobles creados."""
    instances: list[_FakeGroq] = []

    def _build(api_key: str) -> _FakeGroq:
        instance = _FakeGroq(api_key=api_key)
        instances.append(instance)
        return instance

    monkeypatch.setattr(groq_client_module, "Groq", _build)
    return instances


@pytest.fixture
def configured_env(monkeypatch):
    """Config por defecto para los tests que no la sobreescriben."""
    monkeypatch.setattr(groq_client_module, "GROQ_API_KEY", "clave-de-config")
    monkeypatch.setattr(groq_client_module, "GROQ_MODEL", "modelo-de-config")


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
