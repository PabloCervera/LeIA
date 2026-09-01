"""Tests del CLI: solo la guarda fail-fast de require_ingested.

El resto del CLI (parseo de argumentos, prints) no se testea aquí: es
cableado sobre piezas que ya tienen sus propios tests. Lo que sí se fija es
que un paper_id inexistente corte antes de gastar llamadas al LLM, porque
ahí el fallo silencioso produce un informe plausible pero falso.
"""
import pytest

from src.ingest_cli import _clean_answer, _shorten, require_ingested, slugify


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


# --- identificador automático -------------------------------------------------


def test_slugify_turns_a_filename_into_a_usable_id() -> None:
    """Obligar a inventarse un --paper-id en cada ingesta era el primer roce
    de uso del programa: el nombre del fichero ya es un buen identificador."""
    assert slugify("LightDepth Paper") == "lightdepth-paper"


def test_slugify_drops_accents_and_punctuation() -> None:
    """El id se teclea a mano en cada consulta: tiene que ser escribible."""
    assert slugify("Análisis de Ratón (v2).final") == "analisis-de-raton-v2-final"


def test_slugify_is_stable_so_reingesting_overwrites_instead_of_duplicating() -> None:
    assert slugify("mi-paper") == slugify("Mi Paper") == "mi-paper"


def test_slugify_never_returns_an_empty_id() -> None:
    """Un id vacío rompería el filtrado por paper_id en el store."""
    assert slugify("...") == "paper"


def test_slugify_caps_the_length() -> None:
    assert len(slugify("palabra " * 40)) <= 60


# --- limpieza de la respuesta para el informe ---------------------------------


def test_the_sources_block_written_by_the_model_is_stripped() -> None:
    """El prompt pide citar la página y muchos modelos añaden su propio bloque
    de fuentes. En el informe sobra: las páginas se muestran aparte, sacadas
    de los chunks reales."""
    respuesta = "El paper usa C3VD y EndoMapper.\nFuentes:\n- Fragmento 1, página 7: menciona C3VD"

    assert _clean_answer(respuesta) == "El paper usa C3VD y EndoMapper."


def test_cleaning_collapses_the_line_breaks_that_break_the_layout() -> None:
    assert _clean_answer("una\n\nrespuesta   larga") == "una respuesta larga"


def test_an_answer_without_a_sources_block_is_left_alone() -> None:
    assert _clean_answer("Se usó una RTX 3090.") == "Se usó una RTX 3090."


def test_a_mid_sentence_mention_of_sources_is_not_stripped() -> None:
    """Solo se corta un bloque que empieza en su propia línea."""
    texto = "El paper cita varias Fuentes: primarias y secundarias."

    assert _clean_answer(texto) == texto


# --- recorte para la tabla ----------------------------------------------------


def test_shorten_leaves_short_text_untouched() -> None:
    assert _shorten("corto", 20) == "corto"


def test_shorten_cuts_without_breaking_words() -> None:
    recortado = _shorten("palabra " * 20, 30)

    assert recortado.endswith("…")
    assert all(p == "palabra" for p in recortado.rstrip("…").split())
