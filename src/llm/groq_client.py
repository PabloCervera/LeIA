"""Cliente del LLM: única puerta de salida hacia la API de Groq. Traduce sus
errores a una jerarquía propia para que el resto del proyecto no tenga que
importar nada de la librería `groq`.
"""
from groq import APIError, Groq

from src.config import GROQ_API_KEY, GROQ_MAX_TOKENS, GROQ_MODEL, GROQ_REASONING_EFFORT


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
    """Envoltorio mínimo sobre la API de chat de Groq."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        max_retries: int = 5,
        max_tokens: int | None = None,
    ):
        """Resuelve la configuración y falla ya si no hay API key.

        Fallar aquí y no en la primera llamada evita que el error salte en
        mitad de un flujo largo, cuando ya se ha gastado tiempo de ingesta.

        `max_retries` cubre los límites por minuto del tier gratuito: sin
        reintentos, una tanda de evaluación se corta a mitad.
        """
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
        self.max_tokens = max_tokens or GROQ_MAX_TOKENS
        # max_retries alto a propósito: el tier gratuito limita por minuto
        # (8.000 tokens/min), y una tanda de evaluación lo supera de largo. El
        # SDK respeta la cabecera Retry-After, así que reintentar es esperar lo
        # que la propia API pide, no machacarla.
        self._client = Groq(api_key=resolved_api_key, max_retries=max_retries)

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str | None = None) -> str:
        """Manda la conversación al modelo y devuelve el texto de la respuesta.

        Devuelve `""` si el modelo no produce contenido. Cualquier fallo de la
        API sube como `GroqAPIError`, nunca como excepción de la librería.
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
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