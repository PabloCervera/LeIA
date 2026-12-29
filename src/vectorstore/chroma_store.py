"""Guarda los chunks vectorizados y los recupera por similitud semántica.
Envuelve Chroma, pero los embeddings se calculan siempre fuera con la
abstracción `Embedder` y se le pasan ya hechos.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

try:
    import chromadb
except ImportError:  # pragma: no cover - depends on optional runtime dependency
    chromadb = None

from src.config import CHROMA_DIR
from src.embeddings.embedder import Embedder
from src.ingest.chunker import SECTION_REFERENCES, Chunk

COLLECTION_NAME = "leia_papers"

# Fragmentos que se recuperan por pregunta. Subido de 5 a 8 tras medirlo:
# end-to-end sobre el dataset dorado pasa de 11/16 a 12/16, y el acierto de
# página del 77% al 85% en el paper anotado y del 79% al 86% sobre 136 casos
# de 50 papers de QASPER, sin empeorar negativas indebidas ni alucinaciones.
# Contrapartida medida: la context_precision de Ragas baja (0.589 -> 0.558) y
# cada llamada gasta más tokens, lo que se nota en los límites del tier
# gratuito. Manda el end-to-end sobre la métrica intermedia.
DEFAULT_TOP_K = 8


@dataclass
class RetrievedChunk:
    """Un chunk devuelto por una búsqueda, con su distancia al query."""

    text: str
    paper_id: str
    page: int
    score: float  # distancia: más bajo = más parecido


@dataclass
class PaperSummary:
    """Lo que hace falta para enseñar un paper ingestado en una línea."""

    paper_id: str
    title: str
    chunks: int
    pages: int


class ChromaStore:
    """Índice vectorial de chunks, persistente en disco o en memoria."""

    def __init__(self, embedder: Embedder, persist_directory: str | Path | None = None, in_memory: bool = False):
        """Abre (o crea) la colección donde se indexan los chunks.

        Con `in_memory=True` el nombre de colección lleva un sufijo único:
        `EphemeralClient()` comparte estado entre instancias del mismo proceso
        y sin eso los tests se contaminaban entre sí.
        """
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

    def add_chunks(self, chunks: list[Chunk], paper_title: str = "") -> int:
        """Calcula embeddings de `chunks` y los guarda. Devuelve cuántos añadió.

        El título se repite en cada chunk a propósito: Chroma no tiene dónde
        guardar datos por documento, y es lo que permite que `list_papers()`
        enseñe algo legible en vez de un identificador suelto.
        """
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
                    "title": paper_title,
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def replace_paper(self, paper_id: str, chunks: list[Chunk], paper_title: str = "") -> int:
        """Indexa `chunks` como la versión actual de un paper, borrando la anterior.

        `add_chunks` hace `upsert`: actualiza los fragmentos con el mismo id y no
        borra los demás. Con ids deterministas (`paper::página::índice`), un PDF
        que se sustituye por otro más corto dejaba los fragmentos sobrantes de la
        versión vieja, y LeIA podía responder con texto que ya no está en el
        documento. Reproducido: un paper de 3 páginas reemplazado por uno de 1
        dejaba 3 fragmentos, 1 nuevo y 2 antiguos.

        Se añade primero y se borra después, y no al revés: si la inserción falla
        a medias, el paper no se queda sin ningún fragmento.

        Devuelve cuántos fragmentos indexó.
        """
        anteriores = set(self.collection.get(where={"paper_id": paper_id})["ids"])
        total = self.add_chunks(chunks, paper_title)
        sobrantes = anteriores - {chunk.id for chunk in chunks}
        if sobrantes:
            self.collection.delete(ids=sorted(sobrantes))
        return total

    def delete_paper(self, paper_id: str) -> int:
        """Borra todos los fragmentos de un paper y devuelve cuántos eran."""
        ids = self.collection.get(where={"paper_id": paper_id})["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def fingerprint(self, paper_id: str) -> str:
        """Huella del contenido indexado de un paper ("" si no hay ninguno).

        Sirve para saber si el paper cambió desde que se analizó. Contar los
        fragmentos no basta: un PDF distinto con el mismo número de fragmentos
        seguía pareciendo el mismo y se enseñaban datos viejos como actuales.
        Depende del texto y de los ids, no del orden en que Chroma los devuelva.
        """
        encontrados = self.collection.get(where={"paper_id": paper_id}, include=["documents"])
        pares = sorted(zip(encontrados["ids"], encontrados["documents"]))
        if not pares:
            return ""
        resumen = sha256()
        for chunk_id, texto in pares:
            resumen.update(chunk_id.encode("utf-8"))
            resumen.update(b"\0")
            resumen.update(texto.encode("utf-8"))
            resumen.update(b"\0")
        return resumen.hexdigest()

    def list_papers(self) -> list[PaperSummary]:
        """Resumen de cada paper indexado, ordenado por identificador.

        Existe porque sin esto no hay forma de saber qué hay ingestado: había
        que acordarse de los `paper_id` de memoria.
        """
        stored = self.collection.get(include=["metadatas"])

        resumen: dict[str, dict] = {}
        for metadata in stored["metadatas"]:
            paper_id = str(metadata.get("paper_id", ""))
            if not paper_id:
                continue
            datos = resumen.setdefault(paper_id, {"title": "", "chunks": 0, "pages": set()})
            datos["chunks"] += 1
            datos["pages"].add(int(metadata.get("page", 0)))
            # Los papers ingestados antes de que se guardara el título no lo
            # tienen: se queda vacío y el CLI enseña el identificador.
            if not datos["title"]:
                datos["title"] = str(metadata.get("title") or "")

        return [
            PaperSummary(
                paper_id=paper_id,
                title=datos["title"],
                chunks=datos["chunks"],
                pages=len(datos["pages"]),
            )
            for paper_id, datos in sorted(resumen.items())
        ]

    def count(self, paper_id: str | None = None) -> int:
        """Cuántos chunks hay indexados, en total o de un paper concreto."""
        if paper_id is None:
            return self.collection.count()

        return len(self.collection.get(where={"paper_id": paper_id})["ids"])

    def get_paper_text(self, paper_id: str) -> dict[int, str]:
        """Todo el texto indexado de un paper, agrupado por página.

        Tampoco usa embeddings: filtra por metadatos. Existe para poder revisar
        un paper entero sin recuperar nada -- por ejemplo, para buscar en él
        intentos de inyección de instrucciones, donde mirar solo los fragmentos
        recuperados dejaría fuera justo la página que interesa.
        """
        found = self.collection.get(where={"paper_id": paper_id})

        por_pagina: dict[int, str] = {}
        for document, metadata in zip(found["documents"], found["metadatas"]):
            page = int(metadata.get("page", 0))
            por_pagina[page] = por_pagina.get(page, "") + "\n" + (document or "")
        return por_pagina

    def get_by_pages(
        self,
        paper_id: str,
        pages: list[int] | tuple[int, ...],
        include_references: bool = False,
    ) -> list[RetrievedChunk]:
        """Devuelve los chunks de unas páginas concretas, sin buscar nada.

        No usa embeddings: es una consulta por metadatos. Existe para poder
        reconstruir el contexto que *debería* haberse recuperado según el
        dataset dorado, que es el `reference_contexts` que piden las métricas
        de Ragas.
        """
        if not pages:
            return []

        conditions: list[dict] = [
            {"paper_id": paper_id},
            {"page": {"$in": list(pages)}},
        ]
        if not include_references:
            conditions.append({"section": {"$ne": SECTION_REFERENCES}})

        found = self.collection.get(where={"$and": conditions})

        chunks = [
            RetrievedChunk(
                text=document,
                paper_id=str(metadata.get("paper_id", "")),
                page=int(metadata.get("page", 0)),
                score=0.0,  # no hay distancia: no se ha buscado, se ha filtrado
            )
            for document, metadata in zip(found["documents"], found["metadatas"])
        ]
        # Orden estable por página y por posición dentro del paper, para que
        # dos ejecuciones construyan el mismo contexto de referencia.
        return sorted(chunks, key=lambda chunk: (chunk.page, chunk.text))

    def query(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        paper_id: str | list[str] | None = None,
        include_references: bool = False,
    ) -> list[RetrievedChunk]:
        """Devuelve los `top_k` chunks más relevantes para `question`.

        `paper_id` acepta uno, varios o ninguno: con una cadena busca en ese
        paper, con una lista en ese conjunto, y sin nada en todo lo ingestado.
        Cuando abarca varios, los `top_k` se reparten por relevancia y no a
        partes iguales: si un paper no tiene nada que decir, no ocupa sitio.

        Por defecto excluye la bibliografía: ninguna pregunta sobre el
        contenido del paper se responde con la lista de referencias, y medido
        contra el dataset dorado ocupaba el 30% de los fragmentos recuperados.
        Con `include_references=True` se puede consultar igualmente, para
        preguntas del tipo "¿de dónde sale este dataset?".
        """
        query_embedding = self.embedder.embed([question])[0]
        query_kwargs: dict[str, object] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }

        conditions: list[dict] = []
        if isinstance(paper_id, str):
            conditions.append({"paper_id": paper_id})
        elif paper_id:
            conditions.append({"paper_id": {"$in": list(paper_id)}})
        if not include_references:
            conditions.append({"section": {"$ne": SECTION_REFERENCES}})

        if len(conditions) == 1:
            query_kwargs["where"] = conditions[0]
        elif conditions:
            query_kwargs["where"] = {"$and": conditions}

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