"""Adaptadores para que Ragas use el Groq y los embeddings del proyecto en vez
de los de OpenAI que trae por defecto. Sin esto, las métricas con juez LLM
pedirían una API key distinta y medirían con un modelo que no es el nuestro.
"""
from __future__ import annotations

import asyncio

try:
    from langchain_core.outputs import Generation, LLMResult
    from ragas.embeddings.base import BaseRagasEmbeddings
    from ragas.llms.base import BaseRagasLLM
    from ragas.run_config import RunConfig

    _BASE_LLM = BaseRagasLLM
    _BASE_EMBEDDINGS = BaseRagasEmbeddings
except ImportError:  # pragma: no cover - depende de una dependencia opcional
    Generation = LLMResult = RunConfig = None
    _BASE_LLM = _BASE_EMBEDDINGS = object


class GroqRagasLLM(_BASE_LLM):
    """Presenta nuestro `GroqClient` con la interfaz que Ragas espera del juez.

    Se envuelve el cliente del proyecto en vez de instalar `langchain-groq`:
    así el juez hereda la configuración de `config.py`, el control de errores
    de `GroqError` y el `reasoning_effort` ya resuelto, y no entra otra
    dependencia más.
    """

    def __init__(self, client, temperature: float = 0.0):
        """Guarda el cliente que hará de juez.

        `temperature` baja por defecto: una nota que cambia entre ejecuciones
        no sirve para comparar dos configuraciones, que es para lo que existen
        estas métricas.
        """
        self.client = client
        self.temperature = temperature
        # BaseRagasLLM es un dataclass y estos tres campos no tienen valor por
        # defecto útil: al no llamar a su __init__, hay que ponerlos a mano o
        # Ragas revienta a mitad de la primera métrica.
        self.run_config = RunConfig()
        self.multiple_completion_supported = False
        self.cache = None

    def generate_text(
        self, prompt, n: int = 1, temperature: float | None = None, stop=None, callbacks=None
    ):
        """Manda el prompt de Ragas a Groq y devuelve su formato de resultado.

        Respeta `n`: `response_relevancy` pide varias generaciones y promedia
        entre ellas. Devolver solo una no da error, pero deja la métrica
        apoyada en una única muestra, que es justo lo que trataba de evitar.
        Cuesta n llamadas, así que se nota en la cuota.
        """
        mensajes = [{"role": "user", "content": prompt.to_string()}]
        elegida = self.temperature if temperature is None else temperature
        generaciones = [
            Generation(text=self.client.chat(mensajes, temperature=elegida))
            for _ in range(max(1, n))
        ]
        return LLMResult(generations=[generaciones])

    async def agenerate_text(
        self, prompt, n: int = 1, temperature: float | None = None, stop=None, callbacks=None
    ):
        """Versión asíncrona. Ragas evalúa en async, pero `GroqClient` es
        síncrono: se saca a un hilo para no bloquear el bucle de eventos."""
        return await asyncio.to_thread(
            self.generate_text, prompt, n=n, temperature=temperature, stop=stop, callbacks=callbacks
        )

    def is_finished(self, response) -> bool:
        """Groq no expone un motivo de parada útil aquí: se da por terminado.

        Ragas usa esto para reintentar generaciones truncadas; con este cliente
        no hay señal que consultar, así que no se reintenta.
        """
        return True


class LocalRagasEmbeddings(_BASE_EMBEDDINGS):
    """Presenta nuestro `Embedder` con la interfaz que Ragas espera.

    `ResponseRelevancy` necesita embeddings para comparar la pregunta original
    con las que el juez deduce de la respuesta. Se reutiliza el mismo modelo
    que indexa el corpus: medir con otro distinto compararía cosas que no son
    comparables.
    """

    def __init__(self, embedder):
        """Guarda el `Embedder` del proyecto (el mismo que usa el store)."""
        self.embedder = embedder

    def embed_query(self, text: str) -> list[float]:
        """Vector de una sola consulta."""
        return self.embedder.embed([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vectores de varios textos, en el mismo orden."""
        return self.embedder.embed(texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Versión asíncrona; el modelo es local y síncrono, va a un hilo."""
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Versión asíncrona de `embed_documents`."""
        return await asyncio.to_thread(self.embed_documents, texts)
