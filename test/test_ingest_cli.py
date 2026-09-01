"""Tests del CLI: solo la guarda fail-fast de require_ingested.

El resto del CLI (parseo de argumentos, prints) no se testea aquí: es
cableado sobre piezas que ya tienen sus propios tests. Lo que sí se fija es
que un paper_id inexistente corte antes de gastar llamadas al LLM, porque
ahí el fallo silencioso produce un informe plausible pero falso.
"""
import pytest

from src.ingest_cli import require_ingested


class FakeStore:
    """Solo necesita count(paper_id); require_ingested no usa nada más."""

    def __init__(self, counts: dict[str, int]):
        self._counts = counts
        self.count_calls: list[str] = []

    def count(self, paper_id: str | None = None) -> int:
        self.count_calls.append(paper_id)
        return self._counts.get(paper_id, 0)


def test_require_ingested_passes_when_the_paper_has_chunks() -> None:
    store = FakeStore({"paper-a": 42})

    require_ingested(store, "paper-a")

    assert store.count_calls == ["paper-a"]


def test_require_ingested_exits_when_the_paper_was_never_ingested() -> None:
    with pytest.raises(SystemExit) as exit_info:
        require_ingested(FakeStore({}), "paper-fantasma")

    assert exit_info.value.code != 0


def test_the_exit_message_names_the_paper_id_and_how_to_fix_it() -> None:
    """Mensaje de una línea, accionable, sin traceback -- igual que el resto
    de validaciones del CLI."""
    with pytest.raises(SystemExit) as exit_info:
        require_ingested(FakeStore({}), "paper-fantasma")

    message = str(exit_info.value.code)
    assert "paper-fantasma" in message
    assert "--pdf" in message


def test_require_ingested_checks_the_paper_not_the_whole_collection() -> None:
    """Con otros papers ingestados pero no éste, tiene que cortar igual."""
    store = FakeStore({"otro-paper": 100})

    with pytest.raises(SystemExit):
        require_ingested(store, "paper-a")
