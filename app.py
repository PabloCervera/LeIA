"""Interfaz web de LeIA: `streamlit run app.py`. Subir un PDF, preguntar a uno
o a todos los papers, ver el informe de reproducibilidad y comparar varios.
Solo pinta — la lógica vive en `src/`, y esta capa no decide nada por su cuenta.
"""
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

from src.agents.comparator import compare
from src.agents.rigor import ChecklistStatus
from src.analysis_store import NotAnalyzedError, load_extraction
from src.config import ACCESS_PASSWORD
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingest.parser import ParserError
from src.llm.groq_client import GroqClient, GroqError
from src.pipeline import analyze_paper, ingest_pdf, scan_paper_for_injection
from src.rag.qa import answer_question
from src.security.access import is_access_granted
from src.vectorstore.chroma_store import ChromaStore

# Nombre legible de cada criterio, para no enseñar el identificador interno.
ETIQUETAS = {
    "research_question": "Pregunta de investigación",
    "methodology": "Metodología",
    "dataset": "Dataset",
    "code_availability": "Código disponible",
    "result_variation": "Variación de resultados",
    "compute_infrastructure": "Hardware",
    "metrics": "Métricas",
    "results": "Resultados",
    "hyperparameters": "Hiperparámetros",
}

SIMBOLO = {
    ChecklistStatus.CUMPLE: "✅",
    ChecklistStatus.PARCIAL: "🟡",
    ChecklistStatus.NO_CUMPLE: "❌",
    ChecklistStatus.NO_APLICA: "➖",
}


@st.cache_resource
def get_store() -> ChromaStore:
    """Vector store compartido entre recargas.

    Streamlit reejecuta el script entero en cada interacción, y montar el store
    descarga y carga el modelo de embeddings. Sin cachearlo, cada clic tardaría
    varios segundos y la interfaz sería inusable.
    """
    return ChromaStore(embedder=SentenceTransformerEmbedder())


@st.cache_resource
def get_llm() -> GroqClient | None:
    """Cliente de Groq, o None si no hay API key configurada.

    Se devuelve None en vez de propagar el error para que la aplicación siga
    siendo útil sin clave: ingestar y comparar no necesitan LLM.
    """
    try:
        return GroqClient()
    except GroqError:
        return None


def clean_answer(texto: str) -> str:
    """Quita el bloque de fuentes que el modelo redacta por su cuenta.

    Las páginas ya se muestran aparte, sacadas de los chunks reales; repetirlas
    en prosa sobra. Es limpieza de presentación, no se toca lo que se guarda.
    """
    for marca in ("\nFuentes:", "\nFuente:", "\nReferencias:"):
        posicion = texto.find(marca)
        if posicion != -1:
            texto = texto[:posicion]
    return texto.strip()


def cita(paginas) -> str:
    """Etiqueta de las páginas que respaldan un dato."""
    paginas = [p for p in (paginas or ()) if p]
    if not paginas:
        return ""
    return ("pág. " if len(paginas) == 1 else "págs. ") + ", ".join(str(p) for p in paginas)


def papers_ingestados() -> list:
    """Papers indexados, para los selectores. Sin caché: cambia al ingestar."""
    return get_store().list_papers()


def etiqueta_paper(paper) -> str:
    """Cómo se enseña un paper en un desplegable: id y título si lo tiene."""
    return f"{paper.paper_id} — {paper.title}" if paper.title else paper.paper_id


# --------------------------------------------------------------------- pantallas


def pantalla_biblioteca() -> None:
    """Subir un PDF nuevo y ver lo que ya hay."""
    st.subheader("Añadir un paper")

    subido = st.file_uploader("Arrastra un PDF", type="pdf")
    if subido is not None:
        sugerido = Path(subido.name).stem.lower().replace(" ", "-")[:60]
        paper_id = st.text_input("Identificador", value=sugerido)

        if st.button("Ingestar", type="primary", disabled=not paper_id):
            # El PDF llega en memoria y el parser necesita una ruta: se escribe
            # a un temporal y se borra al terminar.
            with NamedTemporaryFile(suffix=".pdf", delete=False) as temporal:
                temporal.write(subido.getbuffer())
                ruta = Path(temporal.name)
            try:
                with st.spinner("Parseando, troceando y calculando embeddings…"):
                    resultado = ingest_pdf(ruta, paper_id, get_store())
                st.success(
                    f"**{resultado.paper.title}**  \n"
                    f"{resultado.pages} páginas · {resultado.chunks_indexed} fragmentos indexados"
                )
                mostrar_aviso_inyeccion(resultado.injection_findings)
            except (FileNotFoundError, ParserError) as error:
                st.error(str(error))
            finally:
                ruta.unlink(missing_ok=True)

    st.divider()
    papers = papers_ingestados()
    st.subheader(f"{len(papers)} papers en la biblioteca")
    if not papers:
        st.info("Todavía no hay ninguno. Sube un PDF para empezar.")
        return

    st.dataframe(
        [
            {
                "Identificador": p.paper_id,
                "Título": p.title or "(sin título)",
                "Páginas": p.pages,
                "Fragmentos": p.chunks,
            }
            for p in papers
        ],
        hide_index=True,
        width='stretch',
    )


def pantalla_preguntar() -> None:
    """Preguntar a uno, a varios o a todos los papers."""
    papers = papers_ingestados()
    if not papers:
        st.info("Ingesta algún paper antes de preguntar.")
        return

    seleccion = st.multiselect(
        "¿A qué papers preguntar?",
        options=[p.paper_id for p in papers],
        format_func=lambda pid: etiqueta_paper(next(p for p in papers if p.paper_id == pid)),
        help="Sin seleccionar ninguno, busca en toda la biblioteca.",
    )
    pregunta = st.text_input("Tu pregunta", placeholder="¿Qué métricas de evaluación se usan?")

    llm = get_llm()
    if llm is None:
        st.error("No hay API key de Groq configurada. Define GROQ_API_KEY en el fichero .env.")
        return

    if not st.button("Preguntar", type="primary", disabled=not pregunta):
        return

    # Una lista vacía significa "toda la biblioteca", no "ningún paper".
    ambito = seleccion or None
    try:
        with st.spinner("Buscando y preguntando al modelo…"):
            respuesta = answer_question(pregunta, paper_id=ambito, store=get_store(), llm=llm)
    except GroqError as error:
        st.error(str(error))
        return

    st.markdown(clean_answer(respuesta.answer))
    st.caption(llm.usage.summary())

    if not respuesta.sources:
        return
    st.divider()
    varios = len({s.paper_id for s in respuesta.sources}) > 1
    usadas = [s for s in respuesta.sources if s.cited]
    otras = [s for s in respuesta.sources if not s.cited]

    def origen(fuente) -> str:
        return f"{fuente.paper_id} · pág. {fuente.page}" if varios else f"Página {fuente.page}"

    st.caption(f"{len(usadas)} fragmentos en los que se apoya la respuesta")
    for fuente in usadas:
        with st.expander(origen(fuente)):
            st.write(fuente.snippet)
    if otras:
        # Se recuperaron y se le dieron al modelo, pero la respuesta no los usa:
        # no se esconden, pero tampoco se mezclan con las fuentes.
        with st.expander(f"Otros {len(otras)} fragmentos consultados, que la respuesta no usa"):
            for fuente in otras:
                st.markdown(f"**{origen(fuente)}** — {fuente.snippet}")


def pantalla_informe() -> None:
    """Ejecutar el análisis de reproducibilidad de un paper y verlo."""
    papers = papers_ingestados()
    if not papers:
        st.info("Ingesta algún paper antes de analizarlo.")
        return

    paper_id = st.selectbox(
        "Paper a analizar",
        options=[p.paper_id for p in papers],
        format_func=lambda pid: etiqueta_paper(next(p for p in papers if p.paper_id == pid)),
    )

    llm = get_llm()
    if llm is None:
        st.error("No hay API key de Groq configurada. Define GROQ_API_KEY en el fichero .env.")
        return

    st.caption("Cuesta 3 llamadas al modelo y tarda algo menos de un minuto.")
    if not st.button("Analizar", type="primary"):
        return

    try:
        with st.spinner("Extrayendo, evaluando el checklist y verificando…"):
            estado = analyze_paper(paper_id, get_store(), llm)
    except GroqError as error:
        st.error(str(error))
        return

    st.caption(llm.usage.summary())
    mostrar_informe(estado, paper_id)


def mostrar_aviso_inyeccion(hallazgos) -> None:
    """Avisa de texto del paper que va dirigido al modelo en vez de al lector.

    Avisa y no bloquea, igual que el CLI: un paper legítimo sobre prompt
    injection contendría estas mismas frases. Quien decide es quien lee.
    """
    if not hallazgos:
        return

    st.warning(
        "Este paper contiene texto que parece dirigido al modelo, no al lector. "
        "Puede ser un intento de manipular el informe."
    )
    with st.expander(f"Ver las {len(hallazgos)} coincidencias"):
        for hallazgo in hallazgos:
            st.markdown(f"- {hallazgo.describe()}")


def mostrar_informe(estado: dict, paper_id: str = "") -> None:
    """Pinta el resultado del grafo de agentes."""
    extraction = estado["extraction"]
    evaluation = estado["evaluation"]

    # Se repite aquí el aviso de la ingesta: el informe es lo que se lee y se
    # guarda, y es al analizar cuando ese texto entra en el contexto del modelo.
    if paper_id:
        mostrar_aviso_inyeccion(scan_paper_for_injection(paper_id, get_store()))

    if extraction.unparsed_groups:
        st.warning(
            f"El modelo no respetó el formato en: {', '.join(extraction.unparsed_groups)}. "
            "Esos campos salen vacíos por un fallo de formato, no porque el paper calle."
        )

    st.subheader("Qué hace el paper")
    for campo in ("research_question", "methodology", "dataset"):
        item = getattr(extraction, campo)
        st.markdown(f"**{ETIQUETAS[campo]}**")
        if item is None:
            st.caption("No especificado en el paper.")
        else:
            texto = clean_answer(item.value)
            st.write(f"El paper indica que no: {texto}" if item.estado == "negado" else texto)
            st.caption(cita(item.pages))

    st.divider()
    cumple = sum(1 for i in evaluation.items if i.status == ChecklistStatus.CUMPLE)
    aplican = sum(1 for i in evaluation.items if i.status != ChecklistStatus.NO_APLICA)
    st.subheader(f"Reproducibilidad: {cumple} de {aplican} criterios")

    for evaluado in evaluation.items:
        etiqueta = ETIQUETAS.get(evaluado.item, evaluado.item)
        with st.expander(f"{SIMBOLO[evaluado.status]}  {etiqueta}"):
            st.write(clean_answer(evaluado.justification))
            if evaluado.pages:
                st.caption(cita(evaluado.pages))

    verification = estado.get("verification")
    if verification is None:
        return
    st.divider()
    dudosos = verification.doubtful
    if verification.is_clean and not dudosos:
        st.success(
            f"Verificación: {len(verification.verified)} de {len(verification.claims)} datos "
            "contrastados contra el texto del paper, sin discrepancias."
        )
        return
    if not verification.is_clean:
        st.error("Hay datos cuyas cifras no aparecen en el paper:")
        for claim in verification.suspicious:
            st.write(f"- **{ETIQUETAS.get(claim.item, claim.item)}**: {claim.justification}")
    if dudosos:
        st.warning(
            "Sin confirmar: aparecen en el paper, pero no se pudo comprobar que sean "
            "lo que el informe dice."
        )
        for claim in dudosos:
            st.write(f"- **{ETIQUETAS.get(claim.item, claim.item)}**: {claim.justification}")


def pantalla_comparar() -> None:
    """Enfrentar el checklist de reproducibilidad de varios papers."""
    papers = papers_ingestados()
    analizados = []
    for paper in papers:
        try:
            analizados.append((paper, load_extraction(paper.paper_id)))
        except NotAnalyzedError:
            continue

    if len(analizados) < 2:
        st.info(
            "Hacen falta al menos dos papers analizados. "
            "Analiza alguno más en la pestaña *Informe*."
        )
        return

    seleccion = st.multiselect(
        "Papers a comparar",
        options=[p.paper_id for p, _ in analizados],
        default=[p.paper_id for p, _ in analizados[:2]],
        format_func=lambda pid: etiqueta_paper(next(p for p, _ in analizados if p.paper_id == pid)),
    )
    if len(seleccion) < 2:
        st.info("Selecciona al menos dos.")
        return

    guardadas = {p.paper_id: guardada for p, guardada in analizados}
    store = get_store()
    for paper_id in seleccion:
        if guardadas[paper_id].is_stale(store.count(paper_id), store.fingerprint(paper_id)):
            st.warning(
                f"'{paper_id}' se reingestó después de analizarlo "
                f"({guardadas[paper_id].analyzed_at}). Vuelve a analizarlo para verlo actualizado."
            )

    comparacion = compare([guardadas[pid].extraction for pid in seleccion])

    st.dataframe(
        [
            {"Criterio": ETIQUETAS.get(row.item, row.item)}
            | {pid: SIMBOLO[row.statuses[pid]] for pid in comparacion.paper_ids}
            for row in comparacion.rows
        ],
        hide_index=True,
        width='stretch',
    )

    columnas = st.columns(len(comparacion.paper_ids))
    for columna, paper_id in zip(columnas, comparacion.paper_ids):
        met, aplican = comparacion.scores[paper_id]
        columna.metric(paper_id, f"{met} de {aplican}")

    if comparacion.distinctive:
        st.markdown("**Solo un paper lo cumple**")
        for row in comparacion.distinctive:
            st.write(f"- {ETIQUETAS.get(row.item, row.item)}: solo **{row.met_by[0]}**")

    if comparacion.shared_gaps:
        campos = ", ".join(ETIQUETAS.get(r.item, r.item) for r in comparacion.shared_gaps)
        st.markdown(f"**No lo cumple ninguno:** {campos}")


def pedir_acceso() -> bool:
    """Pantalla de contraseña, solo si la instancia la exige. True = pasar.

    Va ANTES de montar nada: con la contraseña pendiente no se carga el modelo
    de embeddings ni se toca el store, así que quien no tiene la clave tampoco
    consume memoria ni cuota. El acceso concedido se recuerda en la sesión para
    no volver a pedirlo en cada interacción (Streamlit reejecuta el script
    entero con cada clic).
    """
    if is_access_granted(ACCESS_PASSWORD, None):
        return True
    if st.session_state.get("acceso_concedido"):
        return True

    st.title("LeIA")
    st.caption("Esta instancia es privada. Introduce la contraseña de acceso.")
    intento = st.text_input("Contraseña", type="password")
    if intento:
        if is_access_granted(ACCESS_PASSWORD, intento):
            st.session_state["acceso_concedido"] = True
            st.rerun()
        st.error("Contraseña incorrecta.")
    return False


def main() -> None:
    """Monta la aplicación y reparte en pestañas."""
    st.set_page_config(page_title="LeIA", page_icon="📄", layout="wide")
    if not pedir_acceso():
        return
    st.title("LeIA")
    st.caption(
        "Lector de literatura científica con RAG citado a nivel de página. "
        "Cada respuesta indica en qué fragmentos, de qué paper y de qué página se apoya."
    )

    biblioteca, preguntar, informe, comparar = st.tabs(
        ["Biblioteca", "Preguntar", "Informe", "Comparar"]
    )
    with biblioteca:
        pantalla_biblioteca()
    with preguntar:
        pantalla_preguntar()
    with informe:
        pantalla_informe()
    with comparar:
        pantalla_comparar()


main()
