from dataclasses import dataclass

from src.ingest.parser import Paper


@dataclass
class Chunk:
    id: str
    paper_id: str
    text: str
    page: int
    section: str | None
    chunk_index: int


class Chunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap debe ser menor que chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, paper: Paper) -> list[Chunk]:
        """Recorre las páginas del paper y trocea el texto de cada una,
        sin mezclar contenido entre páginas distintas."""
        chunks: list[Chunk] = []
        global_chunk_index = 0

        for page in paper.page_list:
            page_chunks = self._split_text(page.text)
            for page_chunk_index, chunk_text in enumerate(page_chunks):
                chunks.append(
                    Chunk(
                        id=f"{paper.paper_id}::p{page.page_number}::c{page_chunk_index}",
                        paper_id=paper.paper_id,
                        text=chunk_text,
                        page=page.page_number,
                        section=None,
                        chunk_index=global_chunk_index,
                    )
                )
                global_chunk_index += 1

        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Trocea `text` en fragmentos de como mucho self.chunk_size
        caracteres, sin cortar palabras, con solape entre fragmentos."""
        words = text.split()
        if not words:
            return []

        chunks: list[str] = []
        current_words: list[str] = []
        index = 0

        while index < len(words):
            word = words[index]
            candidate_words = current_words + [word]
            candidate_text = " ".join(candidate_words)

            if len(candidate_text) <= self.chunk_size:
                current_words.append(word)
                index += 1
                continue

            if current_words:
                chunks.append(" ".join(current_words))
                current_words = self._overlap_suffix(current_words)
                continue

            chunks.append(word)
            index += 1

        if current_words:
            chunks.append(" ".join(current_words))

        return chunks

    def _overlap_suffix(self, words: list[str]) -> list[str]:
        if self.chunk_overlap <= 0 or len(words) <= 1:
            return []

        best_suffix: list[str] = []
        for start in range(1, len(words)):
            suffix = words[start:]
            if len(" ".join(suffix)) <= self.chunk_overlap:
                best_suffix = suffix

        return best_suffix