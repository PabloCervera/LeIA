"""Tests del Agente Extractor.

Mismo criterio que test_qa.py: FakeStore/FakeLLM cumpliendo el contrato sin
heredar de nada. Ningún test toca red, API real ni modelo de embeddings.
"""
import json
import re

import pytest

from src.llm.groq_client import GroqAPIError, GroqJSONValidationError
from src.agents.extractor import (
    GROUPS,
    ExtractionResult,
    SourcedItem,
    _first_source,
    run_extractor,
    parse_group,
)
from src.rag.qa import NO_CONTEXT_MESSAGE, Answer, Source
from src.vectorstore.chroma_store import RetrievedChunk

# Una consulta por grupo, no por campo: los 9 campos se resuelven en 3
# llamadas. Ver el comentario de GROUPS en extractor.py.
EXPECTED_QUESTION_COUNT = len(GROUPS)
TODOS_LOS_CAMPOS = tuple(campo for grupo in GROUPS for campo in grupo.fields)


class FakeStore:
    """Devuelve siempre los mismos chunks y registra cada llamada a query."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None):
        self._chunks = chunks if chunks is not None else []
        self.query_calls: list[dict] = []
        self.page_calls: list[tuple] = []

    def query(
        self,
        question: str,
        top_k: int = 5,
        paper_id: str | None = None,
        include_references: bool = False,
    ) -> list[RetrievedChunk]:
        """Registra la llamada, incluido si se pidieron las referencias."""
        self.query_calls.append(
            {
                "question": question,
                "top_k": top_k,
                "paper_id": paper_id,
                "include_references": include_references,
            }
        )
        return self._chunks

    def get_by_pages(self, paper_id: str, pages, include_references: bool = False):
        """El Extractor la usa para ver qué páginas respaldan de verdad el dato."""
        self.page_calls.append((paper_id, tuple(pages)))
        return [c for c in self._chunks if c.page in set(pages)]


class FakeLLM:
    """Contesta con el formato etiquetado que pide el prompt de grupo.

    Lee del propio mensaje qué apartados se le piden y devuelve el mismo valor
    en todos, que es lo que necesita un test para no depender del contenido.
    """

    def __init__(self, answer: str = "respuesta del modelo", respeta_formato: bool = True):
        self._answer = answer
        self._respeta_formato = respeta_formato
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages: list[dict], temperature: float = 0.0, reasoning_effort: str | None = None, json_mode: bool = False) -> str:
        self.chat_calls.append(messages)
        if not self._respeta_formato:
            return self._answer
        claves = re.findall(r'^- "(\w+)"$', messages[-1]["content"], flags=re.MULTILINE)
        if not claves:
            return self._answer
        return json.dumps({campo: self._answer for campo in claves})


def make_retrieved(texts_and_pages: list[tuple[str, int]], paper_id: str = "paper-a") -> list[RetrievedChunk]:
    return [
        RetrievedChunk(text=text, paper_id=paper_id, page=page, score=0.1 * index)
        for index, (text, page) in enumerate(texts_and_pages)
    ]


def make_state(paper_id: str = "paper-a") -> dict:
    return {"paper_id": paper_id, "extraction": None, "evaluation": None, "summary": None}


# --- _first_source -----------------------------------------------------------


def test_first_source_returns_none_when_the_answer_has_no_sources() -> None:
    answer = Answer(question="q", answer=NO_CONTEXT_MESSAGE, sources=[])

    assert _first_source(answer) is None


def test_first_source_uses_the_first_source_because_query_returns_sorted_by_score() -> None:
    answer = Answer(
        question="q",
        answer="texto de la respuesta",
        sources=[Source(page=4, snippet="a"), Source(page=9, snippet="b")],
    )

    item = _first_source(answer)

    assert item == SourcedItem(value="texto de la respuesta", pages=(4,))


def test_first_source_takes_the_page_from_the_chunk_not_from_the_llm_text() -> None:
    """El LLM dice "página 99"; la página buena es la del chunk recuperado."""
    answer = Answer(
        question="q",
        answer="El dataset es X (página 99).",
        sources=[Source(page=2, snippet="a")],
    )

    assert _first_source(answer).page == 2


# --- run_extractor -----------------------------------------------------------


def test_run_extractor_returns_only_the_extraction_key() -> None:
    """Un nodo de LangGraph devuelve solo el trozo de estado que actualiza."""
    store = FakeStore(make_retrieved([("contenido", 1)]))

    update = run_extractor(make_state(), vector_store=store, llm=FakeLLM())

    assert list(update.keys()) == ["extraction"]
    assert isinstance(update["extraction"], ExtractionResult)


def test_run_extractor_makes_one_call_per_group_not_per_field() -> None:
    """De 9 llamadas a 3. Con la cuota del tier gratuito no es un detalle:
    una tanda de evaluación la agotaba."""
    store = FakeStore(make_retrieved([("contenido", 1)]))
    llm = FakeLLM()

    run_extractor(make_state(), vector_store=store, llm=llm)

    assert len(store.query_calls) == EXPECTED_QUESTION_COUNT == 3
    assert len(llm.chat_calls) == 3


def test_run_extractor_forwards_the_paper_id_of_the_state_to_every_query() -> None:
    store = FakeStore(make_retrieved([("contenido", 1)]))

    run_extractor(make_state(paper_id="paper-z"), vector_store=store, llm=FakeLLM())

    assert {call["paper_id"] for call in store.query_calls} == {"paper-z"}


def test_every_field_belongs_to_exactly_one_group() -> None:
    """Un campo en dos grupos se pediría dos veces; en ninguno, jamás."""
    assert len(TODOS_LOS_CAMPOS) == len(set(TODOS_LOS_CAMPOS)) == 9


def test_run_extractor_fills_every_field_when_the_store_has_content() -> None:
    store = FakeStore(make_retrieved([("contenido", 6)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM("un valor"))["extraction"]

    assert extraction.paper_id == "paper-a"
    for field_name in ("research_question", "methodology", "dataset"):
        assert getattr(extraction, field_name) == SourcedItem(value="un valor", pages=(6,))
    assert extraction.metrics == [SourcedItem(value="un valor", pages=(6,))]
    assert extraction.results == [SourcedItem(value="un valor", pages=(6,))]
    assert extraction.hyperparameters == [SourcedItem(value="un valor", pages=(6,))]


def test_run_extractor_without_context_leaves_everything_empty_and_never_calls_the_llm() -> None:
    """Caso real: --analyze sobre un paper_id que no está ingestado. El grafo
    no revienta; degrada a extracción vacía sin gastar una sola llamada al LLM."""
    store = FakeStore(chunks=[])
    llm = FakeLLM()

    extraction = run_extractor(make_state(), vector_store=store, llm=llm)["extraction"]

    for field_name in ("research_question", "methodology", "dataset"):
        assert getattr(extraction, field_name) is None
    assert extraction.metrics == []
    assert extraction.results == []
    assert extraction.hyperparameters == []
    assert llm.chat_calls == []


def test_run_extractor_uses_the_page_of_the_most_relevant_chunk() -> None:
    store = FakeStore(make_retrieved([("mejor", 11), ("peor", 12)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM())["extraction"]

    assert extraction.methodology.page == 11


# --- detección de negativas ---------------------------------------------------
#
# Las cadenas de esta sección son literales de una ejecución real de
# `--analyze` sobre el paper LightDepth: sin esta guarda, el informe marcaba
# CUMPLE (y las listaba como fortalezas) tres campos en los que la extracción
# había fallado, solo porque la negativa del modelo superaba los 40
# caracteres del umbral de rigor.py.

REAL_REFUSALS = [
    "No tengo suficiente información en el contexto proporcionado para determinar cuál"
    " es la pregunta de investigación principal del paper.",
    "No tengo suficiente información." + "\n\n" + "El contexto"
    " proporcionado menciona que el método no requiere estimación de movimiento.",
    "No tengo suficiente información en el contexto proporcionado para determinar si"
    " los resultados se reportan con desviación estándar.",
]

REAL_ANSWERS = [
    "El paper utiliza el dataset **C3VD** y el dataset **EndoMapper**.",
    "Se utilizó una NVIDIA GeForce RTX 3090.",
    "Basado en el contexto proporcionado, el paper reporta MAE, MedAE y RMSE.",
]


def test_a_refused_field_is_not_extracted_even_though_there_are_chunks() -> None:
    """Hay contexto recuperado (y por tanto páginas), pero el modelo dice que
    el paper no lo cuenta: eso es None, no un dato citado."""
    store = FakeStore(make_retrieved([("contenido", 5)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM(REAL_REFUSALS[0]))["extraction"]

    assert extraction.methodology is None
    assert extraction.metrics == []


def test_a_refused_field_never_ends_up_cited_as_a_source() -> None:
    """La consecuencia que importa: no se cita una página como respaldo de
    algo que el paper en realidad no dice."""
    store = FakeStore(make_retrieved([("contenido", 5)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM(REAL_REFUSALS[2]))["extraction"]

    assert all(
        getattr(extraction, name) is None
        for name in ("research_question", "methodology", "dataset")
    )


# --- troceo de la respuesta agrupada ------------------------------------------


def test_a_valid_json_object_is_split_into_its_fields() -> None:
    """El caso normal: el modelo devuelve el objeto pedido."""
    respuesta = json.dumps({"dataset": "Usa C3VD.", "metrics": "MAE 4.37."})

    assert parse_group(respuesta, ("dataset", "metrics")) == {
        "dataset": "Usa C3VD.",
        "metrics": "MAE 4.37.",
    }


def test_a_null_field_means_the_paper_does_not_report_it() -> None:
    """`null` es una ausencia informada, no un fallo: el contrato se cumplió."""
    respuesta = json.dumps({"dataset": "Usa C3VD.", "metrics": None})

    assert parse_group(respuesta, ("dataset", "metrics")) == {"dataset": "Usa C3VD."}


def test_a_missing_key_is_a_validation_failure() -> None:
    """Y esta es la distinción que el troceo en prosa no podía hacer.

    Un campo que falta y un campo a `null` daban antes el mismo resultado --
    informe en blanco. Ahora lo primero es un error visible y lo segundo, dato.
    """
    respuesta = json.dumps({"dataset": "Usa C3VD."})

    assert parse_group(respuesta, ("dataset", "metrics")) is None


def test_text_that_is_not_json_fails_validation() -> None:
    """El fallo de formato que antes se disfrazaba de paper sin información."""
    assert parse_group("Una respuesta sin formato.", ("dataset",)) is None


def test_a_json_array_is_not_accepted() -> None:
    """JSON válido pero de la forma equivocada sigue siendo un fallo."""
    assert parse_group('["dataset"]', ("dataset",)) is None


def test_the_code_fence_the_model_sometimes_adds_is_removed() -> None:
    """El modelo envuelve el JSON en ```json pese a pedírsele que no."""
    respuesta = '```json\n{"dataset": "Usa C3VD."}\n```'

    assert parse_group(respuesta, ("dataset",)) == {"dataset": "Usa C3VD."}


def test_extra_keys_do_not_invalidate_the_rest() -> None:
    """Que el modelo añada algo de más no tira lo que sí trae bien."""
    respuesta = json.dumps({"dataset": "Usa C3VD.", "inventado": "Algo."})

    assert parse_group(respuesta, ("dataset",)) == {"dataset": "Usa C3VD."}


def test_a_blank_field_counts_as_absent() -> None:
    """Una cadena vacía no es un dato, aunque la clave venga."""
    respuesta = json.dumps({"dataset": "   "})

    assert parse_group(respuesta, ("dataset",)) == {}


def test_a_missing_field_is_discarded_by_the_refusal_check() -> None:
    """Al modelo se le pide "No se menciona en el paper." para lo ausente, que
    es justo lo que ya reconoce is_refusal: no hace falta un caso especial."""
    store = FakeStore(make_retrieved([("contenido", 6)]))
    llm = FakeLLM("No se menciona en el paper.")

    extraction = run_extractor(make_state(), vector_store=store, llm=llm)["extraction"]

    assert extraction.dataset is None
    assert extraction.metrics == []


# --- aviso de formato roto ----------------------------------------------------


def test_a_group_the_model_did_not_label_is_recorded_as_unparsed() -> None:
    """Sin esto, un fallo de formato produce un informe entero en "no
    especificado", indistinguible de un paper que no reporta nada."""
    store = FakeStore(make_retrieved([("contenido", 6)]))
    llm = FakeLLM("Una respuesta larga y útil, pero sin ninguna etiqueta.", respeta_formato=False)

    extraction = run_extractor(make_state(), vector_store=store, llm=llm)["extraction"]

    assert set(extraction.unparsed_groups) == {g.name for g in GROUPS}


def test_a_well_formatted_extraction_records_nothing() -> None:
    store = FakeStore(make_retrieved([("contenido", 6)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM("un valor"))["extraction"]

    assert extraction.unparsed_groups == ()


def test_a_refusal_is_not_a_format_failure() -> None:
    """Que el paper no diga nada es información; que el modelo no respete el
    formato es un error. Confundirlos haría el aviso inútil."""
    store = FakeStore(make_retrieved([("contenido", 6)]))
    llm = FakeLLM("No se menciona en el paper.")

    extraction = run_extractor(make_state(), vector_store=store, llm=llm)["extraction"]

    assert extraction.unparsed_groups == ()


def test_an_empty_store_is_not_a_format_failure() -> None:
    """Sin contexto no se llega a llamar al LLM: no hay formato que romper."""
    extraction = run_extractor(make_state(), vector_store=FakeStore([]), llm=FakeLLM())["extraction"]

    assert extraction.unparsed_groups == ()


# --- cuando es la API la que rechaza el JSON ----------------------------------


class FakeLLMQueFallaEnUnGrupo:
    """Falla con `json_validate_failed` solo en la llamada indicada.

    Reproduce lo que pasa de verdad: el grupo `experimentos` pide tres campos
    y gasta más tokens que los otros dos, así que es el único que se sale del
    presupuesto. Los otros dos responden bien en la misma ejecución.
    """

    def __init__(self, fallo_en: int = 1, answer: str = "un valor"):
        self._fallo_en = fallo_en
        self._answer = answer
        self.chat_calls: list[list[dict]] = []

    def chat(self, messages, temperature: float = 0.0, reasoning_effort=None, json_mode: bool = False) -> str:
        indice = len(self.chat_calls)
        self.chat_calls.append(messages)
        if indice == self._fallo_en:
            raise GroqJSONValidationError("La API de Groq falló: json_validate_failed")
        claves = re.findall(r'^- "(\w+)"$', messages[-1]["content"], flags=re.MULTILINE)
        return json.dumps({campo: self._answer for campo in claves})


def test_a_group_rejected_by_the_api_is_recorded_instead_of_aborting() -> None:
    """Es el mismo fallo que un JSON mal formado, solo que detectado por el
    proveedor antes que por nosotros, así que se trata igual.

    Antes subía como GroqAPIError y abortaba el informe entero: un grupo
    pasado de presupuesto dejaba sin análisis a un paper cuyos otros campos se
    habrían extraído sin problema.
    """
    store = FakeStore(make_retrieved([("contenido", 6)]))
    llm = FakeLLMQueFallaEnUnGrupo(fallo_en=1)

    extraction = run_extractor(make_state(), vector_store=store, llm=llm)["extraction"]

    assert extraction.unparsed_groups == (GROUPS[1].name,)


def test_the_other_groups_still_produce_their_data() -> None:
    """La razón de ser del cambio: que el informe salga con lo que sí se pudo
    extraer, en vez de no salir."""
    store = FakeStore(make_retrieved([("contenido", 6)]))
    llm = FakeLLMQueFallaEnUnGrupo(fallo_en=1)

    extraction = run_extractor(make_state(), vector_store=store, llm=llm)["extraction"]

    # Grupo 0 (planteamiento) y grupo 2 (reproducibilidad) sí respondieron.
    assert extraction.research_question is not None
    assert extraction.methodology is not None
    assert extraction.code_availability is not None
    # Y los del grupo que la API rechazó quedan vacíos, no a medias.
    assert extraction.dataset is None
    assert extraction.metrics == []
    assert extraction.results == []


def test_the_three_groups_are_still_attempted_after_one_is_rejected() -> None:
    """Que falle uno no debe cortar los siguientes."""
    store = FakeStore(make_retrieved([("contenido", 6)]))
    llm = FakeLLMQueFallaEnUnGrupo(fallo_en=0)

    run_extractor(make_state(), vector_store=store, llm=llm)

    assert len(llm.chat_calls) == EXPECTED_QUESTION_COUNT


def test_an_api_error_that_is_not_about_json_still_aborts() -> None:
    """Lo que NO se puede hacer es tragárselo todo.

    Un 401 o un 429 agotado afectan a las tres llamadas. Convertirlos en
    "este paper no reporta nada" produciría un informe completo, bien
    formateado y falso -- el fallo silencioso con salida verosímil que ya ha
    mordido tres veces en este proyecto.
    """

    class FakeLLMSinCredenciales:
        def chat(self, messages, temperature: float = 0.0, reasoning_effort=None, json_mode: bool = False) -> str:
            raise GroqAPIError("La API de Groq falló: 401 Invalid API Key")

    store = FakeStore(make_retrieved([("contenido", 6)]))

    with pytest.raises(GroqAPIError):
        run_extractor(make_state(), vector_store=store, llm=FakeLLMSinCredenciales())


def test_the_string_null_counts_as_absent_not_as_data() -> None:
    """El modelo a veces escribe "null" como cadena en vez del literal JSON.

    Encontrado contra la API real, con un paper de QASPER: el esquema lo
    validaba sin objeción -- una cadena es una cadena -- y el informe acababa
    citando `Pregunta: null [pág. 10]` como si fuera contenido del paper.
    Validar la estructura no basta cuando el fallo va dentro de un valor válido.
    """
    respuesta = json.dumps({"research_question": "null", "methodology": "Propone QRNN."})

    assert parse_group(respuesta, ("research_question", "methodology")) == {
        "methodology": "Propone QRNN.",
    }


def test_other_ways_of_writing_an_absence_are_caught_too() -> None:
    """Las variantes habituales de "aquí no hay nada" tampoco son datos."""
    for vacio in ("None", "N/A", "-", "  null  ", "NULL"):
        assert parse_group(json.dumps({"dataset": vacio}), ("dataset",)) == {}, vacio


# --- enlace al código: contexto adicional solo para su grupo ---------------------


def _paginas_del_prompt(llm: "FakeLLM") -> list[str]:
    return [m[-1]["content"] for m in llm.chat_calls]


def test_the_group_with_code_availability_gets_the_repository_link_chunk() -> None:
    """Medido sobre 10 papers: agrupar los cuatro campos de reproducibilidad
    hacía que el enlace solo se recuperara en 3 de 7 casos (43%), porque es
    una nota al pie corta que pierde por similitud frente a párrafos densos.

    El doble reproduce ese caso: la búsqueda semántica NO trae el fragmento del
    enlace, y solo el barrido por páginas puede encontrarlo. (Una primera
    versión de este test devolvía el enlace también en la búsqueda, y pasaba
    con el complemento desactivado: no probaba nada.)"""
    enlace = make_retrieved([("Code: github.com/a/b. Introducción", 1)])

    class StoreQueNoRecuperaElEnlace(FakeStore):
        def get_by_pages(self, paper_id, pages, include_references=False):
            return enlace

    store = StoreQueNoRecuperaElEnlace(make_retrieved([("párrafo largo sobre otra cosa", 6)]))
    llm = FakeLLM("un valor")

    run_extractor(make_state(), vector_store=store, llm=llm)

    grupo_codigo = next(i for i, g in enumerate(GROUPS) if "code_availability" in g.fields)
    assert "github.com/a/b" in _paginas_del_prompt(llm)[grupo_codigo]


def test_the_other_groups_do_not_get_extra_context() -> None:
    """En los demás campos agrupar no perdía recuperación (en cómputo hasta
    ganaba: 100% frente a 89%): no se toca lo que funciona."""
    solo_recuperado = make_retrieved([("párrafo ordinario", 6)])
    extra_oculto = make_retrieved([("Code: github.com/a/b", 1)])

    class StoreConEnlace(FakeStore):
        def get_by_pages(self, paper_id, pages, include_references=False):
            return extra_oculto

    llm = FakeLLM("un valor")
    run_extractor(make_state(), vector_store=StoreConEnlace(solo_recuperado), llm=llm)

    for i, grupo in enumerate(GROUPS):
        tiene = "github.com/a/b" in _paginas_del_prompt(llm)[i]
        assert tiene == ("code_availability" in grupo.fields), grupo.name


def test_without_any_link_the_group_still_works_as_before() -> None:
    store = FakeStore(make_retrieved([("párrafo sin enlaces", 6)]))

    extraction = run_extractor(make_state(), vector_store=store, llm=FakeLLM("un valor"))["extraction"]

    assert extraction.unparsed_groups == ()
    assert extraction.code_availability is not None
