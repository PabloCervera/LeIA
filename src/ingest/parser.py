

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

@dataclass
class Page:

    page_number: int
    text: str

@dataclass
class Paper:
    paper_id: str
    title: str
    page_list: list[Page] = field(default_factory=list)

    @property
    def full_text(self) -> str:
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



