"""Primer paso de la ingesta: convierte un PDF en un `Paper` con su texto
página a página. Define el contrato `Parser` y su jerarquía de excepciones,
para poder cambiar pypdf por GROBID sin tocar el resto del pipeline.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from pypdf import PdfReader

@dataclass
class Page:
    """Una página del PDF con su texto ya extraído.

    El número es 1-indexado, como lo ve el usuario al abrir el PDF: es el que
    acaba citándose en las respuestas, así que tiene que coincidir.
    """

    page_number: int
    text: str

@dataclass
class Paper:
    """Un paper ya parseado, listo para trocear en chunks."""

    paper_id: str
    title: str
    page_list: list[Page] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        """Texto completo del paper, concatenando las páginas al vuelo.

        Es una propiedad y no un campo a propósito: guardarlo aparte abriría
        la puerta a que se desincronizase de `page_list`.
        """
        return "\n\n".join(page.text for page in self.page_list)


class ParserError(Exception):
    """Fallo al convertir un fichero en un `Paper`.

    Vive aqui, junto al contrato, y no en la implementacion, porque forma
    parte del contrato: quien llame a `parse` tiene que poder capturar los
    fallos con `except ParserError` sin saber si por debajo hay pypdf,
    GROBID o lo que sea. Si dejaramos escapar las excepciones de pypdf, el
    resto del pipeline tendria que importar pypdf para capturarlas, y el
    Protocol no habria servido de nada.
    """


class NoExtractableTextError(ParserError):
    """El PDF no tiene ni una pagina con texto extraible.

    Caso tipico: un paper escaneado, que es imagen pura. No es un caso raro
    que se pueda ignorar en silencio: si siguieramos adelante indexariamos un
    documento vacio y el RAG responderia mal sin que nadie se entere. El
    usuario necesita saberlo para poder pasarle un OCR antes.
    """


class Parser(Protocol):
    """Contrato que cumple cualquier extractor de papers.

    No hay que heredar de esta clase: basta con tener un metodo `parse` con
    esta firma. Eso permite empezar con un parser simple (pypdf) y cambiarlo
    luego por GROBID sin tocar el resto del pipeline.
    """

    def parse(self, pdf_path: Path, paper_id: str) -> Paper:
        """Lee el PDF de `pdf_path` y devuelve el paper parseado.

        Raises:
            FileNotFoundError: si `pdf_path` no existe.
            NoExtractableTextError: si ninguna pagina tiene texto extraible.
            ParserError: cualquier otro fallo de lectura (PDF corrupto,
                cifrado, formato no soportado).
        """
        ...

class SimplePDFParser:
    """Implementación del contrato `Parser` basada en pypdf.

    No detecta estructura (secciones, referencias) -> eso lo dará GrobidParser
    más adelante. Aquí cada página del PDF se convierte en un `Page` con su
    texto plano, lo suficiente para tener un RAG con citas a nivel de página.
    """

    MIN_TITLE_LENGTH = 5 

    def parse(self, pdf_path: Path, paper_id: str, title: str | None = None) -> Paper:
        """Extrae el texto del PDF página a página, descartando las vacías.

        Si no se pasa `title`, se adivina con una heurística sobre la primera
        página. Ver el contrato `Parser.parse` para las excepciones.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"El fichero {pdf_path} no existe.")
            
        try:
            reader = PdfReader(pdf_path)
        except Exception as e:
            raise ParserError(f"Error al leer el PDF {pdf_path}: {e}") from e

        page_list: list[Page] = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text:
                page_list.append(Page(page_number=i, text=text))

        if not page_list:
            raise NoExtractableTextError(f"El PDF {pdf_path} no tiene texto extraible.")

        if title is None:
            title = self._guess_title(page_list[0].text)

        return Paper(paper_id=paper_id, title=title, page_list=page_list)

    def _guess_title(self, first_page_text: str) -> str:
        """Primera línea 'razonable' de la primera página con texto.
        """
        for line in first_page_text.splitlines():
            line = line.strip()
            if line and len(line) >= self.MIN_TITLE_LENGTH:
                return line[:100]
        return "Untitled"