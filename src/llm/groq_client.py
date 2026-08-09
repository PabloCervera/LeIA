from groq import Groq
from src.config import GROQ_API_KEY, GROQ_MODEL

class GroqNotConfiguredError(RuntimeError):
    pass


class GroqClient:
    def __init__(self, model: str | None = None, api_key: str | None = None):
        resolved_model = model or GROQ_MODEL
        resolved_api_key = api_key or GROQ_API_KEY

        if not resolved_api_key:
            raise GroqNotConfiguredError(
                "No hay API key de Groq configurada. Define GROQ_API_KEY o pasa api_key al constructor."
            )

        self.model = resolved_model
        self._client = Groq(api_key=resolved_api_key)

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str = "none") -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )

        content = response.choices[0].message.content
        if content is None:
            return ""
        return content