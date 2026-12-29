"""Segundo paso de la ingesta: parte el texto de un `Paper` en fragmentos
indexables. Trocea cada página por separado, para que la página citada en una
respuesta sea siempre exacta y no una mezcla de dos.
"""
import re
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

# Numeración que puede llevar un encabezado: "6", "6." o romana ("VII", "VII.").
# La romana es la de IEEE y otras revistas; con ella, "VII. REFERENCES" no se
# reconocía y la bibliografía entraba como cuerpo.
_NUMERACION = re.compile(r"^(?:\d+|[ivxlcdm]+)\.?\s+(.+)$")

# Encabezados que abren un apéndice. La bibliografía suele cerrar el cuerpo, pero
# en muchos papers de ML detrás vienen apéndices con justo lo que el informe
# busca (hiperparámetros, hardware, semillas), y marcarlos como bibliografía los
# sacaba de las búsquedas. Medido en 11 documentos: 2 tenían apéndice tras la
# bibliografía (Gaussian Pancakes, 3 de sus 12 páginas; RoMa, "Supplementary
# Material" en 3 de 14), y los dos quedaban enteros como referencias.
#
# Palabra clave al principio de la línea, con una letra o número opcional delante
# ("A Appendix", "Appendix B") y línea corta: una frase del texto que mencione un
# apéndice de pasada no abre uno.
_APENDICE_PALABRA = re.compile(
    r"^(?:[a-z]\.?\s+|\d+\.?\s+)?"
    r"(?:appendix|appendices|supplementary\s+materials?|supplemental\s+materials?|"
    r"apendices?|anexos?)\b"
)
# "A. Training Details": primera sección de un apéndice sin palabra clave. Solo la
# letra A y solo si es un título (todas las palabras con mayúscula inicial, sin
# comas ni cifras): una referencia bibliográfica rota en dos líneas ("A. Smith,
# B. Jones") tiene comas o años, y por eso no encaja.
_APENDICE_SECCION_A = re.compile(r"^A\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,6}$")
_APENDICE_MAX_LINEA = 80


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
    # Quita una numeración de sección al principio: "6", "6." o romana ("VII.").
    numerada = _NUMERACION.match(cleaned)
    if numerada:
        cleaned = numerada.group(1).strip()
    return cleaned in _REFERENCE_HEADINGS


def _is_appendix_heading(line: str) -> bool:
    """True si la línea abre un apéndice o material suplementario.

    Solo se llama estando ya dentro de la bibliografía: es lo que permite volver
    al cuerpo. Es deliberadamente estricta -- línea corta, palabra clave al
    principio -- porque un falso positivo saca texto de la bibliografía y mete
    referencias en las búsquedas, y eso ya se midió que cuesta acierto.
    """
    texto = line.strip()
    if not texto or len(texto) > _APENDICE_MAX_LINEA:
        return False
    normalizado = texto.lower().translate(_ACCENTS)
    return bool(_APENDICE_PALABRA.match(normalizado) or _APENDICE_SECCION_A.match(texto))


def _segment_page(text: str, in_references: bool) -> tuple[list[tuple[str, str]], bool]:
    """Parte el texto de una página en tramos (texto, sección), línea a línea.

    Devuelve los tramos y si la página termina dentro de la bibliografía.

    La bibliografía empieza con su encabezado (que se descarta) y termina donde
    empieza un apéndice (cuyo encabezado se conserva, porque es parte del
    apéndice). Ambas cosas pasan a mitad de página, así que no basta con
    clasificar páginas enteras. Si no hay encabezados, todo es cuerpo.
    """
    tramos: list[tuple[str, str]] = []
    actuales: list[str] = []

    def cerrar() -> None:
        if actuales:
            tramos.append(("\n".join(actuales), SECTION_REFERENCES if in_references else SECTION_BODY))
            actuales.clear()

    for linea in text.splitlines():
        if not in_references and _is_reference_heading(linea):
            cerrar()
            in_references = True  # el encabezado en sí no se indexa
            continue
        if in_references and _is_appendix_heading(linea):
            cerrar()
            in_references = False
        actuales.append(linea)
    cerrar()
    return tramos, in_references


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
            parts, in_references = _segment_page(page.text, in_references)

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