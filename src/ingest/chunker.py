"""Segundo paso de la ingesta: parte el texto de un `Paper` en fragmentos
indexables. Trocea cada página por separado, para que la página citada en una
respuesta sea siempre exacta y no una mezcla de dos.
"""
from dataclasses import dataclass

from src.ingest.parser import Paper

SECTION_BODY = "body"
SECTION_REFERENCES = "references"

# Encabezados con los que arranca la bibliografía. Se compara la línea entera,
# no una subcadena: "references" suelto aparece dentro de frases del cuerpo.
_REFERENCE_HEADINGS = frozenset(
    {"references", "bibliography", "referencias", "bibliografia", "referencias bibliograficas"}
)

_ACCENTS = str.maketrans("áéíóú", "aeiou")


@dataclass
class Chunk:
    """Un fragmento indexable, con la página de la que salió.

    El `id` es determinista (`paper::página::índice`) para que reindexar el
    mismo paper actualice los chunks en vez de duplicarlos.
    """

    id: str
    paper_id: str
    text: str
    page: int
    section: str | None
    chunk_index: int


def _is_reference_heading(line: str) -> bool:
    """True si la línea es el encabezado que abre la bibliografía.

    Acepta numeración delante ("6. References") y puntuación detrás, pero
    exige que no quede nada más en la línea: así una frase del cuerpo que
    mencione "references" de pasada no corta el paper por la mitad.
    """
    cleaned = line.strip().lower().translate(_ACCENTS).strip(".:")
    # Quita una numeración de sección tipo "6" o "6." al principio.
    head, _, tail = cleaned.partition(" ")
    if head.rstrip(".").isdigit() and tail:
        cleaned = tail.strip()
    return cleaned in _REFERENCE_HEADINGS


def _split_at_references(text: str) -> tuple[str, str]:
    """Parte el texto de una página en (cuerpo, bibliografía).

    La bibliografía suele empezar a mitad de página, después de las
    conclusiones o los agradecimientos, así que no basta con clasificar
    páginas enteras. Si no hay encabezado, todo es cuerpo.
    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if _is_reference_heading(line):
            return "\n".join(lines[:index]), "\n".join(lines[index + 1:])
    return text, ""


class Chunker:
    """Trocea papers en `Chunk`s con solape, sin cortar palabras a la mitad."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        """Valida la configuración en el constructor, no al trocear.

        Con `chunk_overlap >= chunk_size` el troceo no avanzaría nunca, así
        que se rechaza aquí en vez de colgarse más tarde.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap debe ser menor que chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, paper: Paper) -> list[Chunk]:
        """Recorre las páginas del paper y trocea el texto de cada una,
        sin mezclar contenido entre páginas distintas.

        Marca además cada chunk como cuerpo o bibliografía. No se descarta
        nada: la bibliografía se indexa igual, para poder preguntar de dónde
        sale un dato, pero queda etiquetada para no competir con el cuerpo en
        las búsquedas normales.
        """
        chunks: list[Chunk] = []
        global_chunk_index = 0
        in_references = False

        for page in paper.page_list:
            if in_references:
                parts = [(page.text, SECTION_REFERENCES)]
            else:
                body_text, references_text = _split_at_references(page.text)
                parts = [(body_text, SECTION_BODY)]
                if references_text:
                    in_references = True
                    parts.append((references_text, SECTION_REFERENCES))

            page_chunk_index = 0
            for text, section in parts:
                for chunk_text in self._split_text(text):
                    chunks.append(
                        Chunk(
                            id=f"{paper.paper_id}::p{page.page_number}::c{page_chunk_index}",
                            paper_id=paper.paper_id,
                            text=chunk_text,
                            page=page.page_number,
                            section=section,
                            chunk_index=global_chunk_index,
                        )
                    )
                    page_chunk_index += 1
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
        """Últimas palabras del chunk anterior que se repiten en el siguiente.

        Devuelve el sufijo más largo que quepa en `chunk_overlap` caracteres.
        El solape se calcula en palabras enteras, nunca a media palabra.
        """
        if self.chunk_overlap <= 0 or len(words) <= 1:
            return []

        best_suffix: list[str] = []
        for start in range(1, len(words)):
            suffix = words[start:]
            if len(" ".join(suffix)) <= self.chunk_overlap:
                best_suffix = suffix

        return best_suffix