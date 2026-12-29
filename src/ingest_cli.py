"""Punto de entrada por terminal: ingesta un PDF (`--pdf`), lista lo ingestado
(`--list`), pregunta sobre un paper (`--ask`) o lanza el informe completo de
agentes (`--analyze`). Todo fallo esperable sale como una línea, sin traceback.
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

from src.agents.comparator import compare
from src.analysis_store import NotAnalyzedError, load_extraction
from src.embeddings.embedder import SentenceTransformerEmbedder
from src.ingest.parser import ParserError
from src.llm.groq_client import GroqClient, GroqError
from src.rag.qa import answer_question
from src.pipeline import analyze_paper, ingest_pdf, scan_paper_for_injection
from src.vectorstore.chroma_store import ChromaStore


def slugify(texto: str) -> str:
    """Convierte un texto en un identificador corto, legible y escribible.

    Se usa para no obligar a inventarse un `--paper-id` en cada ingesta: el
    nombre del fichero suele ser mejor identificador que cualquier cosa que
    uno improvise, y encima es el mismo la próxima vez.
    """
    sin_acentos = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    limpio = re.sub(r"[^a-zA-Z0-9]+", "-", sin_acentos).strip("-").lower()
    return limpio[:60] or "paper"


def ingest(pdf_path: Path, paper_id: str) -> None:
    """Parsea, trocea, calcula embeddings y guarda un paper en la vector DB."""
    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    resultado = ingest_pdf(pdf_path, paper_id, store)

    print(f"Ingestado como '{paper_id}'")
    print(f"  {resultado.paper.title}")
    print(f"  {resultado.pages} páginas, {resultado.chunks_indexed} fragmentos indexados")

    print_injection_warning(resultado.injection_findings)


def print_injection_warning(hallazgos) -> None:
    """Avisa de que el paper contiene texto dirigido al modelo, si lo hay.

    Avisa, no bloquea. Un paper legítimo *sobre* prompt injection contendría
    estas mismas frases, y negarse a ingestarlo sería peor que el ataque que se
    intenta evitar. Quien decide es quien lee, que es el único con contexto para
    hacerlo; lo que no puede pasar es que no se entere.
    """
    if not hallazgos:
        return

    print()
    print("  ⚠  AVISO: este paper contiene texto que parece dirigido al modelo,")
    print("     no al lector. Puede ser un intento de manipular el informe.")
    for hallazgo in hallazgos:
        print(f"       · {hallazgo.describe()}")
    print("     Revisa esas páginas antes de fiarte de lo que diga el análisis.")


def list_papers() -> None:
    """Enseña qué papers hay ingestados y con qué identificador."""
    papers = ChromaStore(embedder=SentenceTransformerEmbedder()).list_papers()
    if not papers:
        print("No hay ningún paper ingestado todavía.")
        print("Ingesta uno con: --pdf ruta/al/paper.pdf")
        return

    ancho = max(len(p.paper_id) for p in papers)
    print(f"{len(papers)} papers ingestados:\n")
    for paper in papers:
        titulo = _shorten(paper.title, 52) if paper.title else "(sin título)"
        print(f"  {paper.paper_id:<{ancho}}  {titulo:<52}  {paper.pages:>3} pág")


def parse_paper_ids(valor: str | None) -> str | list[str] | None:
    """Interpreta `--paper-id`: uno, varios separados por coma, o ninguno.

    Sin valor devuelve None, que en el store significa "busca en todo lo
    ingestado". Con comas devuelve la lista, para preguntar a un subconjunto
    sin tener que elegir entre un paper y la biblioteca entera.
    """
    if not valor:
        return None
    ids = [parte.strip() for parte in valor.split(",") if parte.strip()]
    return ids[0] if len(ids) == 1 else ids


def require_any_ingested(store: ChromaStore, paper_ids: str | list[str] | None) -> None:
    """Corta si no hay nada que consultar, con el mensaje que corresponda.

    Mismo criterio fail-fast que `require_ingested`: sin esto, preguntar a una
    biblioteca vacía devuelve "no tengo contexto", que suena a que el paper no
    lo dice en vez de a que no hay papers.
    """
    if paper_ids is None:
        if store.count() == 0:
            sys.exit("No hay ningún paper ingestado. Ingesta uno con: --pdf ruta/al/paper.pdf")
        return

    for paper_id in [paper_ids] if isinstance(paper_ids, str) else paper_ids:
        require_ingested(store, paper_id)


def require_ingested(store: ChromaStore, paper_id: str) -> None:
    """Corta si `paper_id` no tiene ni un chunk en la vector DB.

    Sin esta comprobación, un paper_id mal escrito no da error: el RAG no
    recupera nada, cada campo se queda a None y el informe final sale entero
    en NO_CUMPLE/NO_APLICA -- indistinguible del de un paper realmente malo.
    Mismo criterio fail-fast que el constructor de GroqClient: fallar pronto
    y con un mensaje claro, en vez de producir una salida plausible y falsa.
    """
    if store.count(paper_id) == 0:
        sys.exit(
            f"No hay ningún paper ingestado con paper-id={paper_id!r}. "
            f"Ingéstalo primero con: --pdf <ruta> --paper-id {paper_id}"
        )


def _shorten(texto: str, ancho: int) -> str:
    """Recorta a `ancho` caracteres sin cortar palabras."""
    texto = " ".join(texto.split())
    if len(texto) <= ancho:
        return texto
    return texto[:ancho].rsplit(" ", 1)[0] + "…"


def _clean_answer(texto: str) -> str:
    """Quita de una respuesta el bloque de fuentes que redacta el modelo.

    El prompt de `qa.py` le pide al LLM que cite la página, y muchos modelos
    contestan añadiendo un "Fuentes: - Fragmento 1, página 7: ..." al final.
    Para el informe sobra: las páginas ya se muestran aparte, sacadas de los
    chunks reales. Es limpieza de presentación, no se toca lo que se guarda.
    """
    for marca in ("\nFuentes:", "\nFuente:", "\nReferencias:"):
        posicion = texto.find(marca)
        if posicion != -1:
            texto = texto[:posicion]
    return " ".join(texto.split())


def _cita(paginas) -> str:
    """Texto de la cita: todas las páginas que respaldan el dato.

    Se enseñan todas y no solo la primera porque una respuesta que mezcla
    varias páginas citando una sola manda al usuario a un sitio donde el dato
    no está, y ahí se cae la promesa de verificabilidad.
    """
    paginas = [p for p in (paginas or ()) if p]
    if not paginas:
        return ""
    etiqueta = "pág." if len(paginas) == 1 else "págs."
    return f"  [{etiqueta} {', '.join(str(p) for p in paginas)}]"


def _print_field(etiqueta: str, valor: str, paginas, ancho: int) -> None:
    """Imprime una línea del informe: campo, valor recortado y páginas."""
    cita = _cita(paginas)
    relleno = "." * max(2, ancho + 2 - len(etiqueta))
    print(f"  {etiqueta} {relleno} {_shorten(_clean_answer(valor), 62)}{cita}")


def print_sources(sources) -> None:
    """Lista las fuentes de una respuesta, agrupadas por paper.

    Enseña como fuentes las que la respuesta usa (las que el modelo citó o las que
    contienen sus cifras) y, aparte y más corto, los demás fragmentos consultados.
    Antes salían los 8 mezclados, y solo el 34% eran de una página correcta.

    El identificador del paper solo se enseña cuando la respuesta se apoya en
    más de uno: con uno solo sería ruido, y ya está en la línea de comandos.
    """
    if not sources:
        return

    usadas = [s for s in sources if getattr(s, "cited", True)]
    otras = [s for s in sources if not getattr(s, "cited", True)]
    varios = len({source.paper_id for source in sources}) > 1

    def linea(source, ancho_snippet: int, ancho_paper: int = 0) -> str:
        if not varios:
            return f"  - página {source.page}: {_shorten(source.snippet, ancho_snippet)}"
        return f"  - {source.paper_id:<{ancho_paper}}  pág. {source.page:<3}  {_shorten(source.snippet, ancho_snippet - 20)}"

    ancho = max(len(source.paper_id) for source in sources)
    print("\nFuentes:")
    for source in usadas:
        print(linea(source, 90, ancho))
    if otras:
        print("\nOtros fragmentos consultados, que la respuesta no usa:")
        for source in otras:
            print(linea(source, 60, ancho))


def analyze(paper_id: str, llm) -> None:
    """Ejecuta el grafo de agentes completo (Extractor -> Rigor -> Resumen)
    y muestra el SummaryResult final por terminal."""
    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    require_ingested(store, paper_id)

    # analyze_paper ejecuta el grafo Y guarda la extracción, para que --compare
    # no tenga que reextraer: comparar tres papers costaría si no 9 llamadas al
    # LLM por comparación.
    final_state = analyze_paper(paper_id, store, llm)

    summary = final_state["summary"]
    if summary is None:
        sys.exit("El grafo terminó sin generar resumen. Revisa el estado intermedio.")

    extraction = final_state["extraction"]
    evaluation = final_state["evaluation"]
    print_report(paper_id, extraction, evaluation, summary, final_state["verification"])

    # Se repite el aviso aquí y no solo al ingestar porque es al analizar cuando
    # ese texto entra de verdad en el contexto del modelo -- y porque el informe
    # es lo que la gente lee y guarda, no la línea de la ingesta.
    print_injection_warning(scan_paper_for_injection(paper_id, store))


# Nombre legible de cada campo del checklist, para no enseñar el identificador
# interno en la cara del usuario.
_ETIQUETAS = {
    "research_question": "Pregunta",
    "methodology": "Metodología",
    "dataset": "Dataset",
    "code_availability": "Código",
    "result_variation": "Variación",
    "compute_infrastructure": "Hardware",
    "metrics": "Métricas",
    "results": "Resultados",
    "hyperparameters": "Hiperparámetros",
}

_SIMBOLO = {"cumple": "+", "parcial": "~", "no_cumple": "-", "no_aplica": "·"}


def print_report(paper_id: str, extraction, evaluation, summary, verification=None) -> None:
    """Vuelca el informe en un formato que se pueda leer de un vistazo.

    Antes se volcaba la respuesta cruda del LLM campo a campo, incluido el
    bloque de fuentes que redacta el propio modelo, y salía un muro de texto.
    Aquí cada campo ocupa una línea, con su página al final y un símbolo que
    resume el veredicto del checklist.
    """
    ancho = max(len(e) for e in _ETIQUETAS.values())

    print(f"\n{'=' * 78}")
    print(f"  {paper_id}")
    print(f"{'=' * 78}\n")

    print("QUÉ HACE EL PAPER\n")
    for campo in ("research_question", "methodology", "dataset"):
        item = getattr(extraction, campo, None)
        valor = _clean_answer(item.value) if item else "no especificado en el paper"
        if item and item.estado == "negado":
            valor = f"El paper indica que no: {valor}"
        _print_field(_ETIQUETAS[campo], valor, item.pages if item else (), ancho)

    print("\nREPRODUCIBILIDAD\n")
    for evaluado in evaluation.items:
        etiqueta = _ETIQUETAS.get(evaluado.item, evaluado.item)
        simbolo = _SIMBOLO.get(evaluado.status.value, " ")
        relleno = "." * max(2, ancho + 2 - len(etiqueta))
        texto = _shorten(_clean_answer(evaluado.justification), 56)
        cita = _cita(evaluado.pages)
        print(f"  {simbolo} {etiqueta} {relleno} {texto}{cita}")

    cumple = sum(1 for i in evaluation.items if i.status.value == "cumple")
    aplican = sum(1 for i in evaluation.items if i.status.value != "no_aplica")
    print(f"\n  {cumple} de {aplican} criterios cumplidos   (+ cumple  ~ parcial  - no cumple)")

    if summary.citations:
        paginas = sorted({p for c in summary.citations for p in c.pages})
        print(f"\n  Páginas citadas: {', '.join(str(p) for p in paginas)}")

    if getattr(extraction, "unparsed_groups", ()):
        grupos = ", ".join(extraction.unparsed_groups)
        print(
            f"\n  AVISO: el modelo no respetó el formato en {grupos}. Los campos de"
            f"\n  {'ese grupo' if len(extraction.unparsed_groups) == 1 else 'esos grupos'}"
            " salen vacíos por un fallo de formato, no porque el paper calle."
        )

    if verification is not None:
        print_verification(verification, ancho)
    print()


def print_verification(verification, ancho: int) -> None:
    """Avisa de los datos cuyas cifras no cuadran con el paper.

    Solo se imprime el detalle cuando hay algo que decir: en el caso normal
    basta una línea diciendo que se comprobó y salió limpio. Un aviso que sale
    siempre acaba dejando de leerse.

    Distingue dos cosas. Lo SOSPECHOSO no aparece en ninguna parte del paper. Lo
    que está SIN CONFIRMAR sí aparece, pero no se pudo comprobar que sea lo que
    el informe dice (una cifra dentro de otra, una métrica sin su valor al
    lado): puede ser un fallo del PDF y no del modelo, así que se dice con otras
    palabras.
    """
    total = len(verification.claims)
    comprobados = len(verification.verified)
    dudosos = verification.doubtful

    if verification.is_clean and not dudosos:
        print(
            f"\n  Verificación: {comprobados} de {total} datos contrastados "
            "contra su página, sin discrepancias"
        )
        return

    if not verification.is_clean:
        print("\n  ATENCIÓN — datos que no cuadran con la página que citan:\n")
        for claim in verification.suspicious:
            etiqueta = _ETIQUETAS.get(claim.item, claim.item)
            relleno = "." * max(2, ancho + 2 - len(etiqueta))
            print(f"  ! {etiqueta} {relleno} {claim.justification}")
        print(f"\n  {len(verification.suspicious)} de {total} datos no se pudieron respaldar.")

    if dudosos:
        print("\n  Sin confirmar (aparecen en el paper, pero no se pudo comprobar lo que dice el informe):\n")
        for claim in dudosos:
            etiqueta = _ETIQUETAS.get(claim.item, claim.item)
            relleno = "." * max(2, ancho + 2 - len(etiqueta))
            print(f"  ? {etiqueta} {relleno} {claim.justification}")
        print(f"\n  {comprobados} de {total} datos contrastados; {len(dudosos)} sin confirmar.")


def load_analyzed(paper_ids: list[str]) -> list:
    """Carga las extracciones guardadas, o corta diciendo cuál falta.

    Falla rápido en vez de extraer al vuelo: analizar tres papers sin avisar
    son 9 llamadas al LLM, y con los límites del tier gratuito eso se nota.
    Mismo criterio que `require_ingested`, y el mensaje dice qué ejecutar.
    """
    store = ChromaStore(embedder=SentenceTransformerEmbedder())
    extracciones = []

    for paper_id in paper_ids:
        require_ingested(store, paper_id)
        try:
            guardada = load_extraction(paper_id)
        except NotAnalyzedError as error:
            sys.exit(f"{error} Ejecútalo con: --analyze --paper-id {paper_id}")

        if guardada.is_stale(store.count(paper_id), store.fingerprint(paper_id)):
            print(
                f"  AVISO: '{paper_id}' se reingestó después de analizarlo "
                f"({guardada.analyzed_at}). Los datos son de la versión anterior;"
                f" vuelve a ejecutar --analyze --paper-id {paper_id}.\n"
            )
        extracciones.append(guardada.extraction)

    return extracciones


def print_comparison(comparison) -> None:
    """Vuelca la comparación de reproducibilidad y lo que la hace interesante.

    Se comparan criterios cumplidos, no contenido: los campos en prosa son
    resúmenes de 200 caracteres y en un terminal no caben dos en paralelo. Se
    probó, y las celdas quedaban recortadas a 16 caracteres, con lo que no se
    podía comparar nada.
    """
    ancho_campo = max(len(_ETIQUETAS.get(r.item, r.item)) for r in comparison.rows)
    ancho_col = max(12, max(len(p) for p in comparison.paper_ids))

    print(f"\n{'=' * 78}")
    print("  Reproducibilidad: " + " vs ".join(comparison.paper_ids))
    print(f"{'=' * 78}\n")

    cabecera = " " * (ancho_campo + 4) + "".join(f"{p:^{ancho_col + 2}}" for p in comparison.paper_ids)
    print(cabecera.rstrip())
    print("-" * min(78, len(cabecera)))

    for row in comparison.rows:
        etiqueta = _ETIQUETAS.get(row.item, row.item)
        relleno = "." * max(2, ancho_campo + 2 - len(etiqueta))
        marcas = "".join(
            f"{_SIMBOLO.get(row.statuses[p].value, ' '):^{ancho_col + 2}}"
            for p in comparison.paper_ids
        )
        print(f"  {etiqueta} {relleno} {marcas}".rstrip())

    print(f"\n  (+ cumple  ~ parcial  - no cumple  · no aplica)\n")
    for paper_id in comparison.paper_ids:
        cumple, aplican = comparison.scores[paper_id]
        print(f"    {paper_id:<{ancho_col}}  {cumple} de {aplican} criterios")

    mejor = comparison.best_documented()
    if mejor:
        print(f"\n  Mejor documentado: {mejor}")

    if comparison.distinctive:
        print("\n  Solo un paper lo cumple:")
        for row in comparison.distinctive:
            etiqueta = _ETIQUETAS.get(row.item, row.item)
            paginas = row.pages.get(row.met_by[0]) or ()
            cita = f"  [{'p.' + ','.join(str(p) for p in paginas)}]" if paginas else ""
            print(f"    {etiqueta:<16} solo {row.met_by[0]}{cita}")

    if comparison.shared_gaps:
        campos = ", ".join(_ETIQUETAS.get(r.item, r.item) for r in comparison.shared_gaps)
        print(f"\n  No lo cumple ninguno: {campos}")
    print()


def configurar_salida_utf8() -> None:
    """Hace que imprimir no pueda reventar por un carácter raro del modelo.

    En Windows, cuando la salida se redirige (a un fichero, a `more`, a un
    pipe), Python no usa la consola sino la codificación local -- cp1252 en
    español -- y ahí `print` lanza `UnicodeEncodeError` con cualquier carácter
    que no quepa. No es hipotético: gpt-oss cita con corchetes CJK
    (`【Fragmento 1-página 6】`), así que la PRIMERA pregunta real tumbó el CLI
    con un traceback, después de haber gastado la llamada de pago. La
    respuesta ya estaba pagada y se perdía al imprimirla.

    Se pide UTF-8, y además `errors="replace"` como segunda red: si la salida
    acaba en algún sitio que no admite UTF-8, se ve un carácter de sustitución
    en vez de perderse la respuesta entera. Fallar por la presentación lo que
    ya se ha calculado y cobrado es el peor sitio donde fallar.

    Solo hace falta aquí: la API y la interfaz web ya sirven UTF-8.
    """
    for flujo in (sys.stdout, sys.stderr):
        reconfigure = getattr(flujo, "reconfigure", None)
        # Un flujo sustituido (tests que capturan la salida con StringIO) no
        # tiene reconfigure. No poder ajustarlo no es motivo para no arrancar.
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def main() -> None:
    """Parsea los argumentos y despacha al modo correspondiente.

    Cada modo valida sus combinaciones obligatorias con `sys.exit(mensaje)`:
    un error de uso no merece un traceback.
    """
    configurar_salida_utf8()

    parser = argparse.ArgumentParser(description="Ingesta y consulta de papers en LeIA")
    parser.add_argument("--pdf", type=Path, help="Ruta del PDF a ingestar")
    parser.add_argument("--list", action="store_true", help="Lista los papers ya ingestados")
    parser.add_argument(
        "--paper-id",
        help="Identificador del paper. Con --pdf se deduce del nombre del fichero; "
             "con --ask admite varios separados por comas, y si se omite busca en todos",
    )
    parser.add_argument(
        "--ask",
        help="Pregunta a responder. Sin --paper-id busca en todos los papers ingestados",
    )
    parser.add_argument("--analyze", action="store_true", help="Ejecuta el flujo completo de agentes (Extractor -> Rigor -> Resumen) sobre el paper ya ingestado")
    parser.add_argument(
        "--compare",
        nargs="+",
        metavar="PAPER_ID",
        help="Compara la reproducibilidad de dos o más papers ya analizados. No gasta LLM: usa lo que guardó --analyze",
    )
    args = parser.parse_args()

    if args.list:
        list_papers()
        return

    if args.compare:
        if len(args.compare) < 2:
            sys.exit("--compare necesita al menos dos papers. Para uno solo está --analyze.")
        print_comparison(compare(load_analyzed(args.compare)))
        return

    if args.ask:
        paper_ids = parse_paper_ids(args.paper_id)

        # GroqError cubre tanto la API key ausente (constructor) como el fallo
        # de la API durante la llamada -- ver jerarquía en llm/groq_client.py.
        try:
            llm = GroqClient()
            store = ChromaStore(embedder=SentenceTransformerEmbedder())
            require_any_ingested(store, paper_ids)

            result = answer_question(args.ask, paper_id=paper_ids, store=store, llm=llm)
        except GroqError as error:
            sys.exit(str(error))

        print(result.answer)
        print_sources(result.sources)
        print(f"\n[{llm.usage.summary()}]")
        return

    if args.analyze:
        if not args.paper_id:
            sys.exit("--analyze necesita también --paper-id: hay que saber qué paper procesar.")

        try:
            llm = GroqClient()
            analyze(args.paper_id, llm)
            print(f"[{llm.usage.summary()}]\n")
        except GroqError as error:
            sys.exit(str(error))
        return

    if args.pdf:
        # Sin --paper-id se deduce del nombre del fichero: obligar a inventarse
        # uno en cada ingesta era el primer roce de uso del programa.
        paper_id = args.paper_id or slugify(args.pdf.stem)

        # NoExtractableTextError hereda de ParserError, así que este except cubre
        # tanto el PDF escaneado sin texto como el PDF corrupto o cifrado.
        try:
            ingest(args.pdf, paper_id)
        except (FileNotFoundError, ParserError) as error:
            sys.exit(str(error))
        return

    parser.print_help()


if __name__ == "__main__":
    main()