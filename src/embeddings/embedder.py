"""Convierte texto en vectores para poder buscarlo por significado y no por
palabras exactas. Define el contrato `Embedder` con dos implementaciones: la
real (`sentence-transformers`) y una falsa y determinista para los tests.
"""
import importlib
from hashlib import sha256
from typing import Protocol


class Embedder(Protocol):
    """Contrato que cumple cualquier generador de embeddings.

    Es un `Protocol`, así que no hay que heredar: basta con tener `dimension`
    y `embed`. Gracias a eso el vector store no sabe qué modelo hay detrás.
    """

    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Devuelve un vector por cada texto, en el mismo orden de entrada."""
        ...


class SentenceTransformerEmbedder:
    """Implementación real. Carga perezosa: el modelo NO se descarga al
    crear la instancia, solo la primera vez que se llama a `embed`.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """Guarda el nombre del modelo sin descargarlo todavía."""
        self.model_name = model_name
        self._model = None  # todavía no cargado

    @property
    def dimension(self) -> int:
        """Tamaño del vector que produce el modelo. Fuerza la carga."""
        return self._get_model().get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Vectoriza los textos, normalizados para poder comparar por coseno."""
        embeddings = self._get_model().encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def _get_model(self):
        """Carga el modelo la primera vez y lo cachea en la instancia.

        El import de `sentence_transformers` va aquí dentro y no en la cabecera
        del fichero para que quien solo necesite `FakeEmbedder` -- los tests --
        no tenga que tener la librería instalada.
        """
        if self._model is None:
            sentence_transformers = importlib.import_module("sentence_transformers")
            self._model = sentence_transformers.SentenceTransformer(self.model_name)

        return self._model


class FakeEmbedder:
    """Determinista, sin dependencias ni red. Vectores sin significado
    semántico real -> NUNCA usar fuera de tests."""

    def __init__(self, dimension: int = 32):
        """La dimensión es libre: nada depende de que coincida con un modelo real."""
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Deriva un vector del hash del texto: mismo texto, mismo vector.

        Avanza byte a byte sobre el digest (no de 4 en 4) porque con un digest
        de 32 bytes eso daba solo 8 posiciones de arranque y el vector repetía
        un patrón cada 8 posiciones -- bug real corregido durante el Sprint 1.
        """
        vectors: list[list[float]] = []

        for text in texts:
            digest = sha256(text.encode("utf-8")).digest()
            vector: list[float] = []

            for index in range(self.dimension):
                start = index % len(digest)
                chunk = digest[start : start + 4]
                chunk = chunk.ljust(4, b"\0")  # rellena con ceros si es necesario
                value = int.from_bytes(chunk, byteorder="big", signed=False)
                vector.append(value / 0xFFFFFFFF)

            vectors.append(vector)

        return vectors