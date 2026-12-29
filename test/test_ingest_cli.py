"""Tests del CLI: solo la guarda fail-fast de require_ingested.

El resto del CLI (parseo de argumentos, prints) no se testea aquí: es
cableado sobre piezas que ya tienen sus propios tests. Lo que sí se fija es
que un paper_id inexistente corte antes de gastar llamadas al LLM, porque
ahí el fallo silencioso produce un informe plausible pero falso.
"""
import pytest

from src.agents.extractor import ExtractionResult, SourcedItem
from src.agents.rigor import run_rigor
from src.agents.summarizer import run_summarizer
from src.agents.verifier import run_verifier
from src.ingest_cli import (
    _clean_answer,
    _shorten,
    configurar_salida_utf8,
    parse_paper_ids,
    print_report,
    require_any_ingested,
    require_ingested,
    slugify,
)


class FakeStore:
    """Solo necesita count(paper_id); require_ingested no usa nada más."""

    def __init__(self, counts: dict[str, int]):
        self._counts = counts
        self.count_calls: list[str] = []

    def count(self, paper_id: str | None = None) -> int:
        self.count_calls.append(paper_id)
        if paper_id is None:
            return sum(self._counts.values())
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


# --- el informe completo ------------------------------------------------------
#
# Estos tests existen porque `print_report` no estaba cubierto y eso dejó pasar
# un fallo real: al cambiar SourcedItem.page por pages se actualizó el CLI pero
# no ChecklistItemEvaluation, y `--analyze` reventaba a mitad del informe. La
# suite entera pasaba en verde.


def item(valor: str, *paginas: int) -> SourcedItem:
    """Un dato extraído con las páginas que lo respaldan."""
    return SourcedItem(value=valor, pages=paginas or (6,))


def make_report(capsys, *, con_verificacion=True) -> str:
    """Imprime un informe completo con datos realistas y devuelve la salida."""
    extraction = ExtractionResult(
        paper_id="prueba",
        research_question=None,
        methodology=item("Auto-supervisión de vista única.", 1),
        dataset=item("C3VD y EndoMapper.", 5, 6, 7),
        code_availability=None,
        result_variation=None,
        compute_infrastructure=item("Una NVIDIA RTX 3090.", 6),
        metrics=[item("MAE 4.37 y RMSE 6.31.", 6, 7)],
        results=[],
        hyperparameters=[],
    )
    evaluation = run_rigor({"paper_id": "prueba", "extraction": extraction,
                            "evaluation": None, "summary": None, "verification": None})["evaluation"]
    summary = run_summarizer({"paper_id": "prueba", "extraction": extraction,
                              "evaluation": evaluation, "summary": None, "verification": None})["summary"]
    verification = None
    if con_verificacion:
        verification = run_verifier(
            {"paper_id": "prueba", "extraction": extraction, "evaluation": evaluation,
             "summary": summary, "verification": None},
            vector_store=_StoreDelPaper(),
        )["verification"]

    print_report("prueba", extraction, evaluation, summary, verification)
    return capsys.readouterr().out


class _StoreDelPaper:
    """Devuelve el texto del paper para que el Verificador pueda contrastar."""

    def get_by_pages(self, paper_id, pages, include_references=False):
        from src.vectorstore.chroma_store import RetrievedChunk

        texto = "C3VD y EndoMapper. NVIDIA RTX 3090. MAE 4.37 and RMSE 6.31."
        return [RetrievedChunk(text=texto, paper_id=paper_id, page=6, score=0.0)]


def test_the_report_prints_end_to_end_without_blowing_up(capsys) -> None:
    """El test que faltaba: recorre el informe entero con los cuatro agentes."""
    salida = make_report(capsys)

    assert "QUÉ HACE EL PAPER" in salida
    assert "REPRODUCIBILIDAD" in salida
    assert "criterios cumplidos" in salida


def test_a_datum_backed_by_several_pages_cites_them_all(capsys) -> None:
    """Lo que se arregló: citar una sola página mandaba al usuario a un sitio
    donde el dato no estaba."""
    salida = make_report(capsys)

    assert "[págs. 5, 6, 7]" in salida


def test_a_datum_from_a_single_page_uses_the_singular(capsys) -> None:
    salida = make_report(capsys)

    assert "[pág. 6]" in salida


def test_a_field_the_paper_does_not_report_has_no_citation(capsys) -> None:
    salida = make_report(capsys)

    linea = next(l for l in salida.splitlines() if "Pregunta" in l)
    assert "pág" not in linea


def test_the_report_works_without_verification(capsys) -> None:
    """El grafo puede terminar sin verificación si algo falla antes."""
    salida = make_report(capsys, con_verificacion=False)

    assert "QUÉ HACE EL PAPER" in salida
    assert "Verificación" not in salida


def test_a_clean_verification_is_reported_in_one_line(capsys) -> None:
    """Un aviso que sale siempre acaba dejando de leerse."""
    salida = make_report(capsys)

    assert "sin discrepancias" in salida
    assert "ATENCIÓN" not in salida


def test_the_report_warns_when_the_model_broke_the_format(capsys) -> None:
    """El aviso distingue "el paper no lo dice" de "el modelo no respetó el
    formato": sin él, los dos casos se ven exactamente igual."""
    extraction = ExtractionResult(
        paper_id="prueba",
        research_question=None, methodology=None, dataset=None,
        code_availability=None, result_variation=None, compute_infrastructure=None,
        unparsed_groups=("experimentos",),
    )
    evaluation = run_rigor({"paper_id": "prueba", "extraction": extraction,
                            "evaluation": None, "summary": None, "verification": None})["evaluation"]
    summary = run_summarizer({"paper_id": "prueba", "extraction": extraction,
                              "evaluation": evaluation, "summary": None, "verification": None})["summary"]

    print_report("prueba", extraction, evaluation, summary)
    salida = capsys.readouterr().out

    assert "AVISO" in salida
    assert "experimentos" in salida


# --- selección de papers ------------------------------------------------------


def test_no_paper_id_means_search_everything() -> None:
    """Sin esto no habría forma de preguntar a la biblioteca entera."""
    assert parse_paper_ids(None) is None
    assert parse_paper_ids("") is None


def test_one_paper_id_stays_a_single_string() -> None:
    assert parse_paper_ids("lightdepth") == "lightdepth"


def test_several_paper_ids_become_a_list() -> None:
    """"Uno o varios": preguntar a un subconjunto sin elegir entre un paper
    y toda la biblioteca."""
    assert parse_paper_ids("lightdepth,nrslam") == ["lightdepth", "nrslam"]


def test_spaces_around_the_commas_are_tolerated() -> None:
    """Se teclea a mano; exigir el formato exacto sería innecesario."""
    assert parse_paper_ids(" lightdepth , nrslam ") == ["lightdepth", "nrslam"]


def test_an_empty_library_is_reported_as_such(capsys) -> None:
    """Preguntar sin papers devolvía "no tengo contexto", que suena a que el
    paper no lo dice en vez de a que no hay papers."""
    store = FakeStore({})

    with pytest.raises(SystemExit) as exit_info:
        require_any_ingested(store, None)

    assert "ningún paper ingestado" in str(exit_info.value.code)


def test_every_named_paper_must_exist() -> None:
    """Un id mal escrito entre varios se comería en silencio: el resto
    respondería y nadie notaría que falta uno."""
    store = FakeStore({"lightdepth": 10})

    with pytest.raises(SystemExit):
        require_any_ingested(store, ["lightdepth", "no-existe"])


def test_searching_everything_only_needs_something_ingested() -> None:
    require_any_ingested(FakeStore({"lightdepth": 10}), None)  # no debe lanzar


# --- la salida no puede reventar por un carácter del modelo -------------------


class _FlujoConCodificacion:
    """Doble de sys.stdout que registra cómo se le pide reconfigurarse."""

    def __init__(self, falla: Exception | None = None):
        self.llamadas: list[dict] = []
        self._falla = falla

    def reconfigure(self, **kwargs) -> None:
        self.llamadas.append(kwargs)
        if self._falla is not None:
            raise self._falla


def test_the_output_is_reconfigured_to_utf8(monkeypatch) -> None:
    """En Windows, con la salida redirigida, Python usa cp1252 y `print`
    lanza UnicodeEncodeError con cualquier carácter que no quepa.

    No es hipotético: gpt-oss cita con corchetes CJK (`【...】`) y la primera
    pregunta real tumbó el CLI con un traceback, después de haber gastado --
    y perdido -- la llamada de pago.
    """
    salida, error = _FlujoConCodificacion(), _FlujoConCodificacion()
    monkeypatch.setattr("sys.stdout", salida)
    monkeypatch.setattr("sys.stderr", error)

    configurar_salida_utf8()

    assert salida.llamadas == [{"encoding": "utf-8", "errors": "replace"}]
    assert error.llamadas == [{"encoding": "utf-8", "errors": "replace"}]


def test_a_stream_that_cannot_be_reconfigured_does_not_stop_the_program(monkeypatch) -> None:
    """Un flujo sustituido (pytest capturando con StringIO, un pipe cerrado)
    puede no tener `reconfigure` o rechazarlo. No poder ajustar la
    presentación no es motivo para no arrancar."""
    monkeypatch.setattr("sys.stdout", object())
    monkeypatch.setattr("sys.stderr", _FlujoConCodificacion(falla=OSError("flujo cerrado")))

    configurar_salida_utf8()  # no debe lanzar


def test_errors_replace_is_requested_so_a_paid_answer_is_never_lost(monkeypatch) -> None:
    """`errors="replace"` es la segunda red, y la que de verdad importa: si la
    salida acaba en algo que no admite UTF-8, se ve un carácter de
    sustitución en vez de perderse la respuesta entera. Fallar al imprimir lo
    que ya se ha calculado y cobrado es el peor sitio donde fallar."""
    salida = _FlujoConCodificacion()
    monkeypatch.setattr("sys.stdout", salida)
    monkeypatch.setattr("sys.stderr", _FlujoConCodificacion())

    configurar_salida_utf8()

    assert salida.llamadas[0]["errors"] == "replace"


# --- las fuentes se separan en usadas y consultadas --------------------------------


def _fuente(pagina: int, cited: bool, paper_id: str = "p"):
    from src.rag.qa import Source

    return Source(page=pagina, snippet=f"texto de la página {pagina}", paper_id=paper_id, cited=cited)


def test_the_sources_the_answer_uses_come_first_and_apart(capsys) -> None:
    from src.ingest_cli import print_sources

    print_sources([_fuente(3, False), _fuente(6, True), _fuente(7, False)])
    salida = capsys.readouterr().out

    assert "Fuentes:" in salida and "Otros fragmentos consultados" in salida
    usadas, otras = salida.split("Otros fragmentos consultados")
    assert "página 6" in usadas
    assert "página 3" not in usadas and "página 7" not in usadas
    assert "página 3" in otras and "página 7" in otras


def test_when_every_source_is_used_there_is_no_second_list(capsys) -> None:
    from src.ingest_cli import print_sources

    print_sources([_fuente(1, True), _fuente(2, True)])

    assert "Otros fragmentos" not in capsys.readouterr().out


def test_sources_from_several_papers_name_their_paper(capsys) -> None:
    from src.ingest_cli import print_sources

    print_sources([_fuente(1, True, "alfa"), _fuente(2, False, "beta")])
    salida = capsys.readouterr().out

    assert "alfa" in salida and "beta" in salida
