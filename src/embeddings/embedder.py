import importlib
from hashlib import sha256
from typing import Protocol


class Embedder(Protocol):
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class SentenceTransformerEmbedder:
    """Implementación real. Carga perezosa: el modelo NO se descarga al
    crear la instancia, solo la primera vez que se llama a `embed`.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None  # todavía no cargado

    @property
    def dimension(self) -> int:
        return self._get_model().get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._get_model().encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def _get_model(self):
        if self._model is None:
            sentence_transformers = importlib.import_module("sentence_transformers")
            self._model = sentence_transformers.SentenceTransformer(self.model_name)

        return self._model


class FakeEmbedder:
    """Determinista, sin dependencias ni red. Vectores sin significado
    semántico real -> NUNCA usar fuera de tests."""

    def __init__(self, dimension: int = 32):
        self.dimension = dimension

    def embed(self, texts: list[str]) -> list[list[float]]:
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