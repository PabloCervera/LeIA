"""API HTTP de LeIA: expone la biblioteca de papers como servicio.
Se apoya en `src/pipeline.py`, igual que la interfaz web, para que la lógica no
viva en tres sitios distintos (CLI, Streamlit y aquí).
"""
from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile

from src.agents.comparator import compare
from src.agents.rigor import ChecklistStatus
from src.analysis_store import NotAnalyzedError, load_extraction
from src.api.models import (
    AnalysisOut,
    AnswerOut,
    AskIn,
    ChecklistItemOut,
    ClaimVerificationOut,
    CompareIn,
    ComparisonOut,
    CriterionRowOut,
    ErrorOut,
    HealthOut,
    IngestOut,
    InjectionFindingOut,
    PaperDetailOut,
    PaperSummaryOut,
    SourceOut,
    SourcedItemOut,
    UsageOut,
)
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingest.parser import ParserError
from src.ingest_cli import slugify
from src.llm.groq_client import GroqAPIError, GroqClient, GroqNotConfiguredError
from src.pipeline import analyze_paper, ingest_pdf, scan_paper_for_injection
from src.rag.qa import answer_question, is_refusal
from src.vectorstore.chroma_store import ChromaStore

DESCRIPCION = """
Interfaz programática sobre un RAG de papers académicos con citas por página.

Las respuestas citan siempre la página de la que sale cada dato, y esa página
se calcula sobre el texto real del PDF -- no sobre lo que el modelo diga que
citó. Un dato sin página verificable no se da por bueno.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Monta el store una sola vez, al arrancar, y lo comparte entre peticiones.

    Es el detalle que decide si esto es usable: construir el ChromaStore carga
    el modelo de embeddings, que tarda segundos. Hacerlo por petición
    multiplicaría ese coste por cada llamada. Es el mismo problema que en la
    interfaz web resuelve `@st.cache_resource`.
    """
    app.state.store = ChromaStore(embedder=SentenceTransformerEmbedder())
    yield


app = FastAPI(
    title="LeIA",
    description=DESCRIPCION,
    version="0.5.0",
    lifespan=lifespan,
    responses={500: {"model": ErrorOut}},
)


def get_store(request: Request) -> ChromaStore:
    """Devuelve el store compartido que se montó al arrancar."""
    return request.app.state.store


def get_llm() -> GroqClient:
    """Devuelve un cliente del LLM, o corta con 503 si no hay API key.

    Un cliente nuevo por petición y no uno compartido: `GroqClient` acumula el
    gasto de tokens, y compartirlo haría que cada respuesta informara del
    consumo de toda la vida del servidor en vez del de esa petición.

    El 503 -- y no un 500 -- es deliberado: falta configuración del servicio, no
    hay nada mal en lo que ha pedido quien llama.
    """
    try:
        return GroqClient()
    except GroqNotConfiguredError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def require_paper(paper_id: str, store: ChromaStore) -> None:
    """Corta con 404 si el paper no está ingestado.

    Mismo criterio fail-fast que `require_ingested` en el CLI: sin esto, un
    identificador mal escrito no da error -- no se recupera nada, los campos
    salen vacíos y la respuesta parece la de un paper sin información.
    """
    if store.count(paper_id) == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No hay ningún paper ingestado con paper_id={paper_id!r}.",
        )


def _is_analyzed(paper_id: str, store: ChromaStore) -> bool:
    """Si el paper tiene una extracción guardada y todavía válida.

    Una extracción de antes de reingestar el paper no vale: describe un texto
    que ya no es el que hay indexado. Se trata como no analizado, que es lo que
    hace también `--compare`.
    """
    try:
        guardada = load_extraction(paper_id)
    except NotAnalyzedError:
        return False
    return not guardada.is_stale(store.count(paper_id))


@app.post(
    "/ask",
    response_model=AnswerOut,
    responses={404: {"model": ErrorOut}, 502: {"model": ErrorOut}, 503: {"model": ErrorOut}},
    tags=["consulta"],
)
def ask(
    peticion: AskIn,
    store: ChromaStore = Depends(get_store),
    llm: GroqClient = Depends(get_llm),
) -> AnswerOut:
    """Responde una pregunta usando solo el contenido de los papers indicados.

    Un único endpoint para los tres casos -- un paper, varios o toda la
    biblioteca -- porque es exactamente lo que acepta `answer_question`.
    Partirlo en dos rutas habría creado dos caminos hacia la misma lógica.

    No es `async def` a propósito: dentro hay trabajo bloqueante (embeddings,
    Chroma y una llamada HTTP a Groq). Declarado así, Starlette lo saca a un
    threadpool; con `async def` bloquearía el bucle de eventos y el servidor
    dejaría de atender al resto mientras tanto.
    """
    if peticion.paper_ids is not None:
        if not peticion.paper_ids:
            raise HTTPException(
                status_code=422,
                detail=(
                    "`paper_ids` no puede ser una lista vacía. Omite el campo "
                    "para preguntar a toda la biblioteca."
                ),
            )
        for paper_id in peticion.paper_ids:
            require_paper(paper_id, store)

    try:
        respuesta = answer_question(
            peticion.question,
            # Se pasa tal cual: `answer_question` ya acepta None (toda la
            # biblioteca) y una lista. Que el contexto abarque varios papers no
            # lo decide este argumento, sino los fragmentos que se recuperen.
            paper_id=peticion.paper_ids,
            store=store,
            llm=llm,
            top_k=peticion.top_k,
            include_references=peticion.include_references,
        )
    except GroqAPIError as error:
        # 502 y no 500: el fallo es del proveedor del modelo, no de este
        # servicio. La distinción importa para quien decide si reintentar.
        raise HTTPException(status_code=502, detail=str(error)) from error

    return AnswerOut(
        question=respuesta.question,
        answer=respuesta.answer,
        sources=[
            SourceOut(paper_id=fuente.paper_id, page=fuente.page, snippet=fuente.snippet)
            for fuente in respuesta.sources
        ],
        is_refusal=is_refusal(respuesta.answer),
        usage=UsageOut(
            calls=llm.usage.calls,
            prompt_tokens=llm.usage.prompt_tokens,
            completion_tokens=llm.usage.completion_tokens,
            total_tokens=llm.usage.total_tokens,
        ),
    )


# Tope de tamaño del PDF que se acepta subir. Un endpoint de subida sin límite
# es una invitación a llenar el disco: es la primera superficie del proyecto
# donde el tamaño de la entrada lo elige quien llama y no quien opera.
MAX_PDF_BYTES = 30 * 1024 * 1024


@app.post(
    "/papers",
    response_model=IngestOut,
    status_code=201,
    responses={413: {"model": ErrorOut}, 422: {"model": ErrorOut}},
    tags=["biblioteca"],
)
def upload_paper(
    file: UploadFile = File(description="El PDF del paper"),
    paper_id: str | None = Form(
        default=None,
        description="Identificador. Si se omite, se deriva del nombre del fichero.",
    ),
    store: ChromaStore = Depends(get_store),
) -> IngestOut:
    """Sube un PDF, lo trocea y lo indexa en la base vectorial.

    Reingestar con un `paper_id` que ya existe reemplaza sus fragmentos en vez
    de duplicarlos: los identificadores de chunk son deterministas.
    """
    contenido = file.file.read()
    if len(contenido) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"El PDF supera el máximo de {MAX_PDF_BYTES // (1024 * 1024)} MB.",
        )
    if not contenido:
        raise HTTPException(status_code=422, detail="El fichero está vacío.")

    resuelto = paper_id or slugify(Path(file.filename or "paper").stem)

    # Se escribe a disco porque el parser trabaja sobre una ruta. El fichero
    # temporal se borra siempre, también si el parseo falla.
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporal:
        temporal.write(contenido)
        ruta = Path(temporal.name)

    try:
        resultado = ingest_pdf(ruta, resuelto, store)
    except ParserError as error:
        # 422 y no 500: el PDF que han mandado no se puede leer, y eso es algo
        # que quien llama puede corregir.
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        ruta.unlink(missing_ok=True)

    return IngestOut(
        paper_id=resuelto,
        title=resultado.paper.title,
        pages=resultado.pages,
        chunks_indexed=resultado.chunks_indexed,
        injection_findings=[_finding_out(h) for h in resultado.injection_findings],
    )


@app.post(
    "/papers/{paper_id}/analyze",
    response_model=AnalysisOut,
    responses={404: {"model": ErrorOut}, 502: {"model": ErrorOut}, 503: {"model": ErrorOut}},
    tags=["consulta"],
)
def analyze(
    paper_id: str,
    store: ChromaStore = Depends(get_store),
    llm: GroqClient = Depends(get_llm),
) -> AnalysisOut:
    """Ejecuta el grafo de agentes y devuelve el informe de reproducibilidad.

    **Responde de forma síncrona y tarda.** Medido contra la API real: entre 7
    y 45 segundos. Esa horquilla no la marca el modelo, sino el límite de 8.000
    tokens por minuto del tier gratuito -- tres análisis seguidos lo agotan y
    los siguientes esperan el reintento. Bajo carga, la cola es de cuota, no de
    cómputo, y por tanto empeora con la concurrencia. Con un proxy delante hay
    que subirle el tiempo de espera (30 s por defecto en muchos) o cortará.

    Se eligió síncrono frente a una cola de trabajos con sondeo: esa alternativa
    añade estado, identificadores de trabajo y limpieza para un problema que a
    esta escala no aprieta. Queda anotado por si el uso lo pide.
    """
    require_paper(paper_id, store)

    try:
        estado = analyze_paper(paper_id, store, llm)
    except GroqAPIError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    extraction = estado["extraction"]
    evaluation = estado["evaluation"]
    summary = estado["summary"]
    verification = estado.get("verification")

    cumplidos = sum(1 for item in evaluation.items if item.status is ChecklistStatus.CUMPLE)

    return AnalysisOut(
        paper_id=paper_id,
        overview=summary.overview,
        strengths=summary.strengths,
        limitations=summary.limitations,
        fields={
            campo: _sourced_out(getattr(extraction, campo))
            for campo in _CAMPOS_UNICOS
        },
        checklist=[
            ChecklistItemOut(
                item=item.item,
                status=item.status.value,
                justification=item.justification,
                pages=list(item.pages),
            )
            for item in evaluation.items
        ],
        score=f"{cumplidos} de {len(evaluation.items)}",
        verification=[
            ClaimVerificationOut(
                item=claim.item,
                status=claim.status.value,
                pages=list(claim.pages),
                justification=claim.justification,
                unsupported=list(claim.unsupported),
            )
            for claim in (verification.claims if verification else [])
        ],
        unparsed_groups=list(extraction.unparsed_groups),
        injection_findings=[
            _finding_out(h) for h in scan_paper_for_injection(paper_id, store)
        ],
        usage=_usage_out(llm),
    )


@app.post(
    "/compare",
    response_model=ComparisonOut,
    responses={404: {"model": ErrorOut}, 409: {"model": ErrorOut}},
    tags=["consulta"],
)
def compare_papers(
    peticion: CompareIn, store: ChromaStore = Depends(get_store)
) -> ComparisonOut:
    """Enfrenta el checklist de reproducibilidad de varios papers.

    No llama al modelo: se apoya en las extracciones ya guardadas. Por eso un
    paper sin analizar da 409 y no se analiza solo -- hacerlo dispararía 3
    llamadas por paper sin que quien pide la comparación lo haya autorizado.
    """
    for paper_id in peticion.paper_ids:
        require_paper(paper_id, store)

    extracciones = []
    for paper_id in peticion.paper_ids:
        try:
            guardada = load_extraction(paper_id)
        except NotAnalyzedError as error:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"El paper {paper_id!r} no está analizado todavía. "
                    f"Llama antes a POST /papers/{paper_id}/analyze."
                ),
            ) from error

        if guardada.is_stale(store.count(paper_id)):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"La extracción de {paper_id!r} es de una versión anterior "
                    f"del paper. Vuelve a analizarlo antes de comparar."
                ),
            )
        extracciones.append(guardada.extraction)

    comparacion = compare(extracciones)

    return ComparisonOut(
        paper_ids=list(comparacion.paper_ids),
        rows=[
            CriterionRowOut(
                item=fila.item,
                statuses={pid: estado.value for pid, estado in fila.statuses.items()},
                pages={pid: list(paginas) for pid, paginas in fila.pages.items()},
                is_distinctive=fila.is_distinctive,
                nobody_meets=fila.nobody_meets,
            )
            for fila in comparacion.rows
        ],
        scores={
            pid: f"{cumplidos} de {total}"
            for pid, (cumplidos, total) in comparacion.scores.items()
        },
        best_documented=comparacion.best_documented(),
    )


# Los campos únicos del informe, en el orden en que se leen. Se listan aquí y no
# se sacan del dataclass para que añadir un campo interno no cambie sin querer
# el contrato de la API.
_CAMPOS_UNICOS = (
    "research_question",
    "methodology",
    "dataset",
    "code_availability",
    "result_variation",
    "compute_infrastructure",
)


def _sourced_out(item) -> SourcedItemOut | None:
    """Convierte un SourcedItem interno al modelo de salida, o None si falta."""
    if item is None:
        return None
    return SourcedItemOut(value=item.value, pages=list(item.pages))


def _finding_out(hallazgo) -> InjectionFindingOut:
    """Convierte un hallazgo de inyección al modelo de salida."""
    return InjectionFindingOut(
        kind=hallazgo.kind, page=hallazgo.page, excerpt=hallazgo.excerpt
    )


def _usage_out(llm) -> UsageOut:
    """El gasto acumulado por el cliente de esta petición."""
    return UsageOut(
        calls=llm.usage.calls,
        prompt_tokens=llm.usage.prompt_tokens,
        completion_tokens=llm.usage.completion_tokens,
        total_tokens=llm.usage.total_tokens,
    )


@app.get("/health", response_model=HealthOut, tags=["servicio"])
def health(store: ChromaStore = Depends(get_store)) -> HealthOut:
    """Dice si el servicio responde, cuántos papers hay y si el LLM está configurado.

    No llama al modelo: una comprobación de salud que gastara cuota sería
    inservible como comprobación de salud.
    """
    try:
        GroqClient()
        configurado = True
    except GroqNotConfiguredError:
        configurado = False

    return HealthOut(status="ok", papers=len(store.list_papers()), llm_configured=configurado)


@app.get("/papers", response_model=list[PaperSummaryOut], tags=["biblioteca"])
def list_papers(store: ChromaStore = Depends(get_store)) -> list[PaperSummaryOut]:
    """Lista los papers ingestados."""
    return [
        PaperSummaryOut(paper_id=paper.paper_id, title=paper.title, pages=paper.pages)
        for paper in store.list_papers()
    ]


@app.get(
    "/papers/{paper_id}",
    response_model=PaperDetailOut,
    responses={404: {"model": ErrorOut}},
    tags=["biblioteca"],
)
def get_paper(paper_id: str, store: ChromaStore = Depends(get_store)) -> PaperDetailOut:
    """Ficha de un paper: lo indexado, si está analizado y si es de fiar."""
    require_paper(paper_id, store)

    resumen = next((p for p in store.list_papers() if p.paper_id == paper_id), None)

    return PaperDetailOut(
        paper_id=paper_id,
        title=resumen.title if resumen else "",
        pages=resumen.pages if resumen else 0,
        chunks=store.count(paper_id),
        analyzed=_is_analyzed(paper_id, store),
        injection_findings=[
            InjectionFindingOut(kind=h.kind, page=h.page, excerpt=h.excerpt)
            for h in scan_paper_for_injection(paper_id, store)
        ],
    )
