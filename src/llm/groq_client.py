from groq import APIError, Groq

from src.config import GROQ_API_KEY, GROQ_MODEL, GROQ_REASONING_EFFORT


class GroqError(RuntimeError):
    """Base de todos los fallos de esta capa.

    Mismo criterio que ParserError en ingest/parser.py: quien use GroqClient
    captura `GroqError` y no necesita conocer -- ni importar -- las excepciones
    propias de la librería `groq`.
    """


class GroqNotConfiguredError(GroqError):
    """Falta la API key. Se detecta en el constructor, no en la primera llamada."""


class GroqAPIError(GroqError):
    """La API respondió con un error (404 de modelo inexistente, 401, 429...).

    A diferencia de GroqNotConfiguredError, esto no se puede detectar hasta
    llamar de verdad: el modelo configurado puede haber sido retirado por el
    proveedor entre dos ejecuciones.
    """


class GroqClient:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
    ):
        resolved_model = model or GROQ_MODEL
        resolved_api_key = api_key or GROQ_API_KEY

        if not resolved_api_key:
            raise GroqNotConfiguredError(
                "No hay API key de Groq configurada. Define GROQ_API_KEY o pasa api_key al constructor."
            )

        self.model = resolved_model
        # Por defecto el de config, para que ningún llamante tenga que saber
        # si el modelo configurado razona o no.
        self.reasoning_effort = reasoning_effort or GROQ_REASONING_EFFORT
        self._client = Groq(api_key=resolved_api_key)

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str | None = None) -> str:
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        # El argumento explícito manda; si no, el del cliente. Si acaban los dos
        # en None, el parámetro no se manda en absoluto -- que es lo único que
        # aceptan los modelos que no soportan razonamiento (400 si se manda).
        resolved_effort = reasoning_effort or self.reasoning_effort
        if resolved_effort is not None:
            kwargs["reasoning_effort"] = resolved_effort

        # Sin este envoltorio, un 404 de modelo retirado sube como excepción
        # nativa de `groq` y el CLI la deja escapar como traceback.
        try:
            response = self._client.chat.completions.create(**kwargs)
        except APIError as error:
            raise GroqAPIError(
                f"La API de Groq falló usando el modelo {self.model!r}: {error}"
            ) from error

        content = response.choices[0].message.content
        if content is None:
            return ""
        return content