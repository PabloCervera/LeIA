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

    `chunk_count` es el número de fragmentos que tenía el paper al analizarlo.
    Si hoy no coincide, el paper se reingestó y la extracción es de otra
    versión del documento: compararla sin avisar sería enseñar datos viejos
    como si fueran actuales.
    """

    extraction: ExtractionResult
    analyzed_at: str
    chunk_count: int

    def is_stale(self, current_chunk_count: int) -> bool:
        """True si el paper cambió desde que se analizó."""
        return self.chunk_count != current_chunk_count


def extraction_path(paper_id: str, directory: Path | None = None) -> Path:
    """Fichero donde vive la extracción de un paper."""
    return (directory or EXTRACTIONS_DIR) / f"{paper_id}.json"


def _item_to_dict(item: SourcedItem) -> dict:
    """Serializa un dato con sus páginas."""
    return {"value": item.value, "pages": list(item.pages)}


def _item_from_dict(raw: dict) -> SourcedItem:
    """Reconstruye un dato guardado."""
    return SourcedItem(value=raw["value"], pages=tuple(raw.get("pages") or ()))


def save_extraction(
    extraction: ExtractionResult, chunk_count: int, directory: Path | None = None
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
    origen = extraction_path(paper_id, directory)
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
    )
