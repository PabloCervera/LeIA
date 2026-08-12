from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

try:
    import chromadb
except ImportError:  # pragma: no cover - depends on optional runtime dependency
    chromadb = None

from src.config import CHROMA_DIR
from src.embeddings.embedder import Embedder
from src.ingest.chunker import Chunk

COLLECTION_NAME = "leia_papers"


@dataclass
class RetrievedChunk:
    text: str
    paper_id: str
    page: int
    score: float  # distancia: más bajo = más parecido


class ChromaStore:
    def __init__(self, embedder: Embedder, persist_directory: str | Path | None = None, in_memory: bool = False):
        if chromadb is None:
            raise ImportError("chromadb debe estar instalado para usar ChromaStore")

        self.embedder = embedder
        self.collection_name = COLLECTION_NAME
        if in_memory:
            self.collection_name = f"{COLLECTION_NAME}__{uuid4().hex}"
            self.client = chromadb.EphemeralClient()
        else:
            path = Path(persist_directory) if persist_directory is not None else CHROMA_DIR
            path.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(path))

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Calcula embeddings de `chunks` y los guarda. Devuelve cuántos añadió."""
        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed(texts)

        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    "paper_id": chunk.paper_id,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                    "section": chunk.section,
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def count(self, paper_id: str | None = None) -> int:
        if paper_id is None:
            return self.collection.count()

        return len(self.collection.get(where={"paper_id": paper_id})["ids"])

    def query(self, question: str, top_k: int = 5, paper_id: str | None = None) -> list[RetrievedChunk]:
        """Devuelve los `top_k` chunks más relevantes para `question`."""
        query_embedding = self.embedder.embed([question])[0]
        query_kwargs: dict[str, object] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if paper_id is not None:
            query_kwargs["where"] = {"paper_id": paper_id}

        results = self.collection.query(**query_kwargs)

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        retrieved_chunks: list[RetrievedChunk] = []
        for index, document in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = distances[index] if index < len(distances) else 0.0
            retrieved_chunks.append(
                RetrievedChunk(
                    text=document,
                    paper_id=str(metadata.get("paper_id", "")),
                    page=int(metadata.get("page", 0)),
                    score=float(distance),
                )
            )

        return retrieved_chunks