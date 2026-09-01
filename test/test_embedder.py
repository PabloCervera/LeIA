"""Tests de los dos Embedder.

El real se prueba con carga perezosa interceptando sys.modules, para no
necesitar sentence-transformers instalado ni descargar ningún modelo.
"""
import sys
import types

from src.embeddings.embedder import FakeEmbedder, SentenceTransformerEmbedder


class _DummyArray:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class _DummyModel:
    def __init__(self):
        self.encode_calls = []

    def get_sentence_embedding_dimension(self):
        return 7

    def encode(self, texts, normalize_embeddings=True):
        self.encode_calls.append((texts, normalize_embeddings))
        return _DummyArray([[1.0, 2.0], [3.0, 4.0]])


def test_sentence_transformer_embedder_uses_lazy_model_and_dimension() -> None:
    embedder = SentenceTransformerEmbedder(model_name="custom-model")
    dummy_model = _DummyModel()
    embedder._model = dummy_model

    assert embedder.dimension == 7
    assert embedder.embed(["one", "two"]) == [[1.0, 2.0], [3.0, 4.0]]
    assert dummy_model.encode_calls == [(["one", "two"], True)]


def test_sentence_transformer_embedder_loads_model_lazily(monkeypatch) -> None:
    loaded_models = []

    class _SentenceTransformer:
        def __init__(self, model_name):
            loaded_models.append(model_name)

        def get_sentence_embedding_dimension(self):
            return 11

        def encode(self, texts, normalize_embeddings=True):
            return _DummyArray([[float(len(text))] for text in texts])

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = _SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    embedder = SentenceTransformerEmbedder(model_name="lazy-model")

    assert embedder._model is None
    assert embedder.dimension == 11
    assert embedder.embed(["abc"]) == [[3.0]]
    assert loaded_models == ["lazy-model"]
    assert embedder._model is not None


def test_fake_embedder_is_deterministic() -> None:
    embedder = FakeEmbedder(dimension=4)

    first = embedder.embed(["same text", "other text"])
    second = embedder.embed(["same text", "other text"])

    assert first == second
    assert len(first) == 2
    assert all(len(vector) == 4 for vector in first)
    assert first[0] != first[1]


def test_fake_embedder_vector_is_not_repeated_by_chunks() -> None:
    embedder = FakeEmbedder(dimension=16)

    vector = embedder.embed(["repetition check"])[0]

    assert vector[0:4] != vector[8:12]