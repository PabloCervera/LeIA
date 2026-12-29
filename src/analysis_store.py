"""Guarda en disco el resultado del Extractor para no repetirlo. Comparar tres
papers sin esto costaría reextraerlos, 9 llamadas al LLM por comparación; con
esto, cero.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.agents.extractor import ExtractionResult, SourcedItem
from src.config import EXTRACTIONS_DIR
from src.paper_ids import InvalidPaperIdError, validate_paper_id

# Campos de ExtractionResult que guardan un solo dato, y los que guardan lista.
_SINGLE_FIELDS = (
    "research_question",
    "methodology",
    "dataset",
    "code_availability",
    "result_variation",
    "compute_infrastructure",
)
_LIST_FIELDS = ("metrics", "results", "hyperparameters")


class NotAnalyzedError(RuntimeError):
    """No hay extracción guardada para ese paper.

    Se distingue de "el paper no existe" a propósito: son dos problemas con
    dos soluciones distintas, y decirle al usuario cuál de los dos tiene le
    ahorra adivinar.
    """


@dataclass(frozen=True)
class StoredExtraction:
    """Una extracción guardada, con lo que hace falta para saber si sigue val.

    `fingerprint` es la huella del contenido que tenía el paper al analizarlo.
    Si hoy no coincide, el paper se reingestó y la extracción es de otra
    versión del documento: compararla sin avisar sería enseñar datos viejos
    como si fueran actuales.

    Antes solo se guardaba `chunk_count`, y contar fragmentos no detecta un PDF
    distinto con el mismo número de fragmentos. Se conserva como respaldo para
    las extracciones guardadas antes de que existiera la huella.
    """

    extraction: ExtractionResult
    analyzed_at: str
    chunk_count: int
    fingerprint: str = ""

    def is_stale(self, current_chunk_count: int, current_fingerprint: str = "") -> bool:
        """True si el paper cambió desde que se analizó.

        Compara la huella si hay una a cada lado; si no (extracciones antiguas,
        o quien llama no la pasa), recurre al recuento de fragmentos.
        """
        if self.fingerprint and current_fingerprint:
            return self.fingerprint != current_fingerprint
        return self.chunk_count != current_chunk_count


def extraction_path(paper_id: str, directory: Path | None = None) -> Path:
    """Fichero donde vive la extracción de un paper.

    Valida el identificador aquí, que es donde se convierte en una ruta: un
    `paper_id` como `../../fuera` apuntaría fuera de la carpeta de extracciones.
    """
    validate_paper_id(paper_id)
    return (directory or EXTRACTIONS_DIR) / f"{paper_id}.json"


def delete_extraction(paper_id: str, directory: Path | None = None) -> bool:
    """Borra la extracción guardada de un paper. True si existía."""
    ruta = extraction_path(paper_id, directory)
    if not ruta.exists():
        return False
    ruta.unlink()
    return True


def _item_to_dict(item: SourcedItem) -> dict:
    """Serializa un dato con sus páginas."""
    return {"value": item.value, "pages": list(item.pages), "estado": item.estado}


def _item_from_dict(raw: dict) -> SourcedItem:
    """Reconstruye un dato guardado."""
    # Lo guardado antes de que existiera `estado` era siempre un dato reportado.
    return SourcedItem(
        value=raw["value"],
        pages=tuple(raw.get("pages") or ()),
        estado=raw.get("estado", "reportado"),
    )


def save_extraction(
    extraction: ExtractionResult,
    chunk_count: int,
    directory: Path | None = None,
    fingerprint: str = "",
) -> Path:
    """Guarda la extracción de un paper y devuelve dónde.

    Solo se guarda la extracción, no el checklist ni el resumen: `run_rigor` y
    `run_summarizer` son funciones puras sobre ella, así que se recalculan
    gratis. Guardar lo derivado abriría la puerta a que se desincronizara.
    """
    destino = extraction_path(extraction.paper_id, directory)
    destino.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "paper_id": extraction.paper_id,
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        "chunk_count": chunk_count,
        "fingerprint": fingerprint,
        "unparsed_groups": list(extraction.unparsed_groups),
        "fields": {
            campo: (_item_to_dict(getattr(extraction, campo)) if getattr(extraction, campo) else None)
            for campo in _SINGLE_FIELDS
        },
        "lists": {
            campo: [_item_to_dict(item) for item in getattr(extraction, campo)]
            for campo in _LIST_FIELDS
        },
    }
    destino.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return destino


def load_extraction(paper_id: str, directory: Path | None = None) -> StoredExtraction:
    """Lee la extracción guardada de un paper.

    Raises:
        NotAnalyzedError: si nunca se analizó, o si el fichero está corrupto.
            Las dos cosas se resuelven igual —volver a ejecutar `--analyze`—
            así que no merecen excepciones distintas.
    """
    try:
        origen = extraction_path(paper_id, directory)
    except InvalidPaperIdError as error:
        # Un identificador así no puede tener extracción: es "no analizado", y
        # `NotAnalyzedError` ya se maneja en todas partes sin traceback.
        raise NotAnalyzedError(f"El paper '{paper_id}' no se ha analizado todavía.") from error
    if not origen.exists():
        raise NotAnalyzedError(f"El paper '{paper_id}' no se ha analizado todavía.")

    try:
        raw = json.loads(origen.read_text(encoding="utf-8"))
        campos = {
            campo: (_item_from_dict(valor) if valor else None)
            for campo, valor in raw["fields"].items()
        }
        listas = {
            campo: [_item_from_dict(item) for item in valores]
            for campo, valores in raw["lists"].items()
        }
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise NotAnalyzedError(
            f"La extracción guardada de '{paper_id}' está corrupta: {error}. "
            "Vuelve a ejecutar --analyze."
        ) from error

    return StoredExtraction(
        extraction=ExtractionResult(
            paper_id=raw["paper_id"],
            **campos,
            **listas,
            unparsed_groups=tuple(raw.get("unparsed_groups") or ()),
        ),
        analyzed_at=raw.get("analyzed_at", ""),
        chunk_count=int(raw.get("chunk_count", 0)),
        fingerprint=str(raw.get("fingerprint", "")),
    )
