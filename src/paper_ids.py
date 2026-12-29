"""Qué es un identificador de paper válido.

Existe porque `paper_id` acaba formando parte de una RUTA: la extracción de cada
paper se guarda en `EXTRACTIONS_DIR / f"{paper_id}.json"`. Sin validarlo, la API
aceptaba con un 201 identificadores como `../../fuera`, `a/b` o `..`
(reproducido). Después no se podían consultar (404) y la ruta de la extracción
apuntaría fuera de su carpeta. Quien llama a la API no escribía ahí en las
pruebas, pero el CLI usa la misma función, y un fallo de seguridad que depende de
que nadie llegue por otro camino no es una defensa.

Por eso la comprobación vive aquí y la llaman los sitios donde el identificador
se usa de verdad (`pipeline.ingest_pdf`, `analysis_store.extraction_path`), no
solo la capa HTTP.
"""
from __future__ import annotations

import re

# Letras, cifras, punto, guion y guion bajo; empieza por letra o cifra; hasta 100
# caracteres; y sin ".." en ningún sitio. Admite los identificadores que ya
# existen ("attention2017", "lightdepth", "1601.02403" de QASPER) y excluye todo
# lo que pueda moverse por un sistema de ficheros: separadores, "..", espacios.
PAPER_ID_PATTERN = r"^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._-]{0,99}$"
_PAPER_ID = re.compile(PAPER_ID_PATTERN)


class InvalidPaperIdError(ValueError):
    """El identificador no es válido. Es un `ValueError`: quien no lo conozca lo
    recoge igual, y las capas que sí (API, CLI, interfaz) lo traducen a un
    mensaje en vez de dejarlo salir como un traceback."""


def validate_paper_id(paper_id: str) -> str:
    """Devuelve el identificador si es válido, o lanza `InvalidPaperIdError`."""
    if not isinstance(paper_id, str) or not _PAPER_ID.match(paper_id):
        raise InvalidPaperIdError(
            f"Identificador no válido: {paper_id!r}. Usa letras, cifras, '.', '-' y '_' "
            "(hasta 100 caracteres), sin '..' y sin empezar por un signo."
        )
    return paper_id
