# LeIA — Estado del proyecto

> Documento de valoración: qué está construido y probado (Sprints 1 y 2, cerrados) y qué queda por delante (Sprints 3-6). Pensado para retomar el trabajo sin tener que releer todo el historial de la sesión.
>
> Es también el único sitio donde vive la memoria del proyecto: decisiones de diseño, bugs reales con su causa raíz (secciones 2.4, 3.5 y 5) y roadmap (sección 4).

---

## 1. Resumen ejecutivo

**Sprint 1 — completo, con tests en verde, probado en producción real (no solo en local/sandbox), y subido a GitHub.**

Pipeline de RAG académico funcionando de extremo a extremo: PDF → parsing → chunking → embeddings → vector DB → pregunta en lenguaje natural → respuesta citada a nivel de página. Todo con tests offline (sin red, sin API key real) salvo la validación manual final, que sí se hizo contra la API real de Groq y con descarga real del modelo de embeddings.

**Sprint 2 — completo, con tests en verde y verificado contra un paper real.** `ExtractionResult`, `EvaluationResult` y `SummaryResult` diseñados y cerrados. Agente Extractor, Agente Rigor y Agente Resumen escritos. Orquestador de LangGraph conectando los tres en secuencia, escrito. `GraphState` actualizado a los tipos reales (ya no `dict`). CLI ampliado con `--analyze`.

Cerrado en la última sesión: los dos supuestos sobre LangGraph confirmados contra la librería real (v1.2.11), `--analyze` verificado de extremo a extremo contra un paper real con la API de Groq de verdad, y **61 tests nuevos** (97 en total, todos offline y en verde). La verificación real destapó **7 bugs nuevos** — entre ellos uno que invertía la conclusión del informe — todos corregidos y documentados en la sección 3.5.

**Sprints 3 a 6 — no iniciados**, solo diseñados a nivel de alcance en el roadmap original.

---

## 2. Sprint 1 — detalle completo

### 2.1 Estructura de ficheros

```
leia/
├── src/
│   ├── ingest/
│   │   ├── parser.py         # Page, Paper, Parser (Protocol), SimplePDFParser
│   │   └── chunker.py        # Chunk, Chunker
│   ├── embeddings/
│   │   └── embedder.py       # Embedder (Protocol), SentenceTransformerEmbedder, FakeEmbedder
│   ├── vectorstore/
│   │   └── chroma_store.py   # RetrievedChunk, ChromaStore
│   ├── llm/
│   │   └── groq_client.py    # GroqNotConfiguredError, GroqClient
│   ├── rag/
│   │   └── qa.py              # Source, Answer, answer_question(), _snippet()
│   ├── config.py               # GROQ_API_KEY, GROQ_MODEL, CHROMA_DIR
│   └── ingest_cli.py            # CLI: modo --pdf (ingesta) y --ask (consulta)
├── test/                        # ojo: `test/` en singular, no `tests/`
│   ├── test_parser.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   ├── test_vectorstore.py
│   ├── test_groq_client.py
│   └── test_qa.py
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

Nota: la carpeta de ingesta se llama `src/ingest/` (no `src/ingestion/`, que era el nombre que se barajó al principio del diseño). Mantener esta consistencia en cualquier documentación futura.

### 2.2 Módulo por módulo

#### `src/ingest/parser.py`
- **`Page`** (`@dataclass`): `page_number: int`, `text: str`.
- **`Paper`** (`@dataclass`): `paper_id: str`, `title: str`, `page_list: list[Page]` (con `field(default_factory=list)` para evitar el bug clásico de listas mutables compartidas como valor por defecto). Propiedad `full_text` (`@property`) que concatena el texto de todas las páginas al vuelo, sin guardarlo como campo aparte — para que nunca pueda desincronizarse de `page_list`.
- **Jerarquía de excepciones**: `ParserError(Exception)` como base, `NoExtractableTextError(ParserError)` para el caso de PDF sin texto extraíble (típico de un escaneado). Vive junto al contrato, no en la implementación concreta, para que quien use cualquier parser futuro (`GrobidParser`, etc.) pueda capturar `except ParserError` sin conocer los detalles internos.
- **`Parser`** (`typing.Protocol`): contrato estructural — cualquier clase con un método `parse(pdf_path, paper_id) -> Paper` "encaja" sin necesidad de herencia.
- **`SimplePDFParser`**: implementación con `pypdf`. Extrae texto página a página, descarta páginas vacías, adivina el título con una heurística (primera línea "razonable" — con longitud mínima configurable vía `MIN_TITLE_LENGTH` para no confundir un número de página suelto con un título).

#### `src/ingest/chunker.py`
- **`Chunk`** (`@dataclass`): `id`, `paper_id`, `text`, `page`, `section`, `chunk_index`.
- **`Chunker`**: trocea el texto de cada página de forma independiente (nunca mezcla contenido de dos páginas en un mismo chunk, para que la cita "página N" sea siempre exacta), con solape configurable entre chunks consecutivos, sin cortar palabras a la mitad. Algoritmo por acumulación de palabras (no por ventana de caracteres), con `_overlap_suffix` calculando cuántas palabras finales del chunk anterior se repiten al principio del siguiente.
- Constructor valida `chunk_overlap < chunk_size`, si no `ValueError`.
- **Caso borde documentado y testeado**: una palabra individual más larga que `chunk_size` (p. ej. una URL o un DOI sin espacios) se convierte en su propio chunk, aunque supere el límite — decisión consciente: prioriza nunca cortar palabras sobre respetar estrictamente el tamaño máximo.

#### `src/embeddings/embedder.py`
- **`Embedder`** (`Protocol`): `dimension: int`, `embed(texts: list[str]) -> list[list[float]]`.
- **`SentenceTransformerEmbedder`**: carga perezosa del modelo (`sentence-transformers`, por defecto `BAAI/bge-small-en-v1.5`) — el import de la librería ocurre dentro del método, no en la cabecera del fichero, para que cualquier código que solo necesite `FakeEmbedder` no tenga que tener `sentence-transformers` instalado.
- **`FakeEmbedder`**: determinista vía hash (`sha256`), sin dependencias ni red, solo para tests. Genera vectores de la dimensión pedida a partir del hash del texto; usa `start = index % len(digest)` (no `index * 4 % len(digest)`) y `chunk.ljust(4, b"\0")` para evitar que el vector repita un patrón cada 8 posiciones — bug real encontrado y corregido durante el desarrollo.

#### `src/vectorstore/chroma_store.py`
- **`RetrievedChunk`** (`@dataclass`): `text`, `paper_id`, `page`, `score`.
- **`ChromaStore`**: wrapper sobre `chromadb`. Los embeddings **nunca** los calcula Chroma internamente — siempre se calculan explícitamente con la abstracción `Embedder` y se le pasan ya hechos, para poder inyectar `FakeEmbedder` en tests sin depender de las `embedding_functions` propias de la librería.
  - `add_chunks(chunks)`: calcula embeddings y hace `upsert` (ids, embeddings, documents=texto, metadatas=paper_id/page/chunk_index/section).
  - `query(question, top_k, paper_id=None)`: recupera los `top_k` más cercanos, con filtro opcional por `paper_id` vía `where`.
  - `count(paper_id=None)`.
  - Import de `chromadb` envuelto en `try/except ImportError` (patrón de dependencia opcional completo, no a medias).
- **Bug real corregido**: `chromadb.EphemeralClient()` comparte estado interno entre instancias del mismo proceso. Fix: cuando `in_memory=True`, el nombre de la colección incluye un sufijo `uuid4().hex` único por instancia; en modo persistente (`in_memory=False`) se mantiene el nombre fijo `COLLECTION_NAME`.

#### `src/config.py`
- `load_dotenv()` al importar el módulo.
- `GROQ_API_KEY`, `GROQ_MODEL` — única fuente de verdad, nada de `os.getenv` disperso por otros módulos.
- `CHROMA_DIR` — añadido tras detectar en producción que `ChromaStore` escribía la base de datos persistida en la raíz del proyecto (`persist_directory` caía en `"."` por defecto). Ahora la ruta de persistencia vive en `config.py` y está en `.gitignore`.

#### `src/llm/groq_client.py`
- **`GroqNotConfiguredError`** (`RuntimeError`).
- **`GroqClient`**: falla en el constructor (no en la primera llamada) si no hay API key configurada — ni por parámetro explícito ni por `config.py`.
- `chat(messages, temperature=0.0, reasoning_effort=None)`: **bug real corregido en producción** — `reasoning_effort` se mandaba siempre por defecto (`"none"`), pero la API de Groq devuelve `400 Bad Request` si el modelo configurado no soporta ese parámetro en absoluto (p. ej. `llama-3.1-8b-instant`). Ahora el parámetro es opcional (`None` por defecto) y solo se incluye en la llamada a la API si se pasa explícitamente — pensado para cuando se use un modelo con razonamiento (tipo Qwen) que sí lo necesite desactivado.
- Devuelve `""` si `response.choices[0].message.content` es `None`.

#### `src/rag/qa.py`
- **`SYSTEM_PROMPT`**: prohíbe explícitamente responder con conocimiento fuera del contexto recuperado; exige decir cuando no hay información suficiente; exige citar página.
- **`NO_CONTEXT_MESSAGE`**.
- **`Source`** (`@dataclass`): `page`, `snippet`. **`Answer`** (`@dataclass`): `question`, `answer`, `sources: list[Source]`.
- **`answer_question(question, paper_id, store, llm, top_k=5)`**: recupera chunks vía `store.query(...)`; si no hay ninguno, devuelve `NO_CONTEXT_MESSAGE` **sin llamar al LLM** (ahorro de coste/latencia en un caso que se sabe de antemano que no puede responder bien); construye el contexto marcando la página de cada fragmento; llama al LLM; construye las fuentes **a partir de los chunks reales recuperados**, no de lo que el LLM diga que citó — así el usuario puede verificar independientemente de si el modelo "citó bien".
- **`_snippet(text, max_len=180)`**: aplana saltos de línea, recorta sin cortar palabras, añade `"…"`.

#### `src/ingest_cli.py`
- `ingest(pdf_path, paper_id)`: parsea → trocea → embebe → indexa, con prints de progreso en cada paso.
- `main()`: `argparse` con `--pdf`, `--paper-id`, `--ask`. Valida combinaciones obligatorias con `sys.exit(mensaje)` (mensaje de una línea, sin traceback). Captura `FileNotFoundError`/`ParserError` en el modo ingesta y `GroqNotConfiguredError` en el modo pregunta, igual con `sys.exit`.
- Probado manualmente end-to-end con dos PDFs reales distintos (incluyendo el paper "NR-SLAM: Non-Rigid Monocular SLAM"), confirmando: descarga del modelo de embeddings en primer uso, persistencia correcta en Chroma, y respuesta de Groq con fuentes citadas correctamente por página.

### 2.3 Tests

Todos offline — ninguno depende de red, API key real, ni modelo de embeddings descargado:

| Fichero | Qué cubre | Técnica clave |
|---|---|---|
| `test_parser.py` | 2 páginas, título heurístico, título explícito, fichero inexistente, PDF sin texto | PDFs generados al vuelo con `fpdf2`, no ficheros fijos en el repo |
| `test_chunker.py` | Rechazo de `overlap >= size`, no mezcla de páginas, solape sin cortar palabras, palabra más larga que `chunk_size` como caso borde documentado | — |
| `test_embedder.py` | Determinismo y forma de `FakeEmbedder`; `SentenceTransformerEmbedder` con modelo inyectado a mano y con carga perezosa interceptando `sys.modules` | `monkeypatch.setitem(sys.modules, "sentence_transformers", ...)` — evita necesitar la librería real instalada |
| `test_vectorstore.py` | Añadir/contar, lista vacía, `top_k`, filtro por `paper_id`, aislamiento entre dos instancias `in_memory=True` | Chroma real en memoria, **sin mockear** — solo se mockea lo externo (red, pago), nunca la lógica propia |
| `test_groq_client.py` | Fallback a config, override explícito, API key vacía o ausente, parámetros por defecto en `chat`, `content=None` | `monkeypatch.setattr(groq_client_module, "Groq", doble)` — sustituye la clase en el propio módulo, no un mock genérico |
| `test_qa.py` | Sin contexto → no llama al LLM, propagación de `top_k`/`paper_id`, construcción del prompt, fuentes por chunk, truncado de snippets | `FakeStore`/`FakeLLM` cumpliendo el contrato sin heredar de nada |

### 2.4 Bugs reales encontrados durante el desarrollo (con valor para entrevista)

> Los 7 del Sprint 2 están en la sección 3.5. El análisis de los patrones que
> se repiten entre las dos tandas está en la sección 5.

1. `page.extract_text()` puede devolver `None`, no solo `""` — `.strip()` sobre `None` revienta antes de que la comprobación de "página vacía" llegue a evaluarse. Fix: `page.extract_text() or ""`.
2. `PdfReader(...)` sin envolver dejaba escapar excepciones nativas de `pypdf`, rompiendo la promesa del contrato `Parser` de que solo hace falta capturar `ParserError`. Fix: `try/except` con `raise ... from e`.
3. `FakeEmbedder` generaba vectores con un patrón repetido cada 8 posiciones (`start = index * 4 % len(digest)`, con digest fijo de 32 bytes → solo 8 posiciones de arranque distintas). Fix: paso de 1 en 1 byte + `ljust` para el resto final.
4. `if chromadb is None` como guarda de importación, pero con `import chromadb` incondicional arriba — código muerto e imposible de alcanzar. Fix: patrón `try/except ImportError` completo.
5. `chromadb.EphemeralClient()` comparte estado interno entre instancias del mismo proceso — contaminaba tests entre sí. Fix: nombre de colección único por instancia en memoria.
6. En producción real: la API de Groq devuelve `400` si se manda `reasoning_effort` a un modelo que no lo soporta (no es "inocuo" como se asumió inicialmente). Fix: parámetro opcional, solo se incluye si se pasa explícitamente.
7. En producción real: `persist_directory` de `ChromaStore` caía por defecto en `"."`, escribiendo la base de datos vectorial en la raíz del repo, mezclada con el código. Fix: `CHROMA_DIR` centralizado en `config.py` + `.gitignore`.

### 2.5 Decisiones de diseño consolidadas

- Cada pieza externa/cambiable (parser, embedder) se abstrae con `typing.Protocol` — el resto del pipeline depende del contrato, no de la implementación concreta.
- Los `dataclass` con campos con nombre se prefieren sobre diccionarios sueltos siempre que la estructura es conocida de antemano (evita errores de tecleo en claves de string que no se detectan hasta tiempo de ejecución).
- Mockear solo lo externo (red, servicios de pago, no determinismo) — nunca la lógica propia del proyecto. Por eso `chroma_store` se prueba contra Chroma real en memoria, mientras que `groq_client` sí se mockea (llamaría a una API de pago real).
- `config.py` como única fuente de verdad para variables de entorno y rutas — ningún otro módulo lee `os.getenv(...)` directamente.
- *Fail-fast*: fallar lo antes posible con un mensaje claro (constructor de `GroqClient`, validaciones del CLI) en vez de dejar que el error aparezca más tarde con menos contexto.

---

## 3. Sprint 2 — completo

### 3.1 Estructura de ficheros (agentes)

```
leia/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── state.py           # GraphState (TypedDict)
│   │   ├── extractor.py       # SourcedItem, ExtractionResult, run_extractor
│   │   ├── rigor.py           # ChecklistStatus, ChecklistItemEvaluation, EvaluationResult, run_rigor
│   │   ├── summarizer.py      # SummaryResult, run_summarizer
│   │   └── orchestrator.py    # build_graph, run(paper_id, store, llm)
│   └── ingest_cli.py           # CLI: --pdf, --ask, --analyze (nuevo)
```

### 3.2 Decisiones cerradas

- Nueva carpeta `src/agents/`, independiente de `src/rag/` — `qa.py` no se toca, los agentes lo reutilizan por debajo.
- Nombres de campo del estado: `extraction` (Extractor), `evaluation` (Rigor — no `rigor_extraction`, para no reutilizar la palabra "extraction" con un significado distinto), `summary` (Resumen). Sin sufijos, consistente entre los tres.
- Todo lo que se necesite después de que el grafo termine de ejecutarse vive en el `State` — `invoke(...)` de LangGraph solo devuelve el `State` final, no hay otro canal de salida.
- `ExtractionResult`, `EvaluationResult` y `SummaryResult` son `@dataclass`, mismo criterio que `Page`/`Paper` del Sprint 1.
- **Página de origen por dato, no por campo**: cada dato extraído es un `SourcedItem(value: str, page: int)` — mismo patrón que `Source` en `qa.py` (la página es la del chunk real recuperado, no lo que "diga" el LLM). Aplica tanto a campos únicos (`SourcedItem | None`) como a listas (`list[SourcedItem]`).
- Import circular entre `state.py` y los tres agentes (cada agente tipa su función de nodo con `GraphState`, pero `state.py` importa los dataclasses de cada agente) resuelto con `TYPE_CHECKING` — el import de `GraphState` en `extractor.py`/`rigor.py`/`summarizer.py` va bajo `if TYPE_CHECKING:`.
- Import de `langgraph.graph` (`StateGraph`, `END`) y `functools.partial` para pasar `store`/`llm` al nodo del Extractor (único nodo que necesita infraestructura externa) sin que LangGraph tenga que soportarlo de forma nativa.

### 3.3 Módulo por módulo (agentes)

#### `src/agents/state.py`

```python
from typing import TypedDict

from src.agents.extractor import ExtractionResult
from src.agents.rigor import EvaluationResult
from src.agents.summarizer import SummaryResult


class GraphState(TypedDict):
    paper_id: str
    extraction: ExtractionResult | None
    evaluation: EvaluationResult | None
    summary: SummaryResult | None
```

#### `src/agents/extractor.py`
- **`SourcedItem`** (`@dataclass`): `value: str`, `page: int`.
- **`ExtractionResult`** (`@dataclass`, vive en este fichero — no se creó `models.py` aparte, criterio YAGNI): `paper_id: str`; campos únicos `research_question`, `methodology`, `dataset`, `code_availability`, `result_variation`, `compute_infrastructure` (todos `SourcedItem | None`, para poder representar "el paper no aplica/no reporta esto" sin ambigüedad — decisión explícita, no todos los papers tienen dataset o son puramente teóricos); campos lista `metrics`, `results`, `hyperparameters` (`list[SourcedItem]`, `default_factory=list`).
- Los 3 campos (`code_availability`, `result_variation`, `compute_infrastructure`, más `hyperparameters` como lista) se añadieron **después** de la primera versión, al diseñar el checklist de `rigor.py` y detectar que la mayoría de ítems del *ML Reproducibility Checklist* real no tenían dónde aterrizar en los 5 campos originales.
- **`run_extractor(state, store, llm) -> dict`**: 9 llamadas a `answer_question(...)` de `qa.py` (una por cada campo — no una llamada agregada; `TODO` marcado sobre el coste/latencia de este enfoque, ~9x una consulta RAG normal). `store`/`llm` no van en `GraphState` a propósito (infraestructura, no datos de dominio).

#### `src/agents/rigor.py`
- **`ChecklistStatus`** (`Enum`): `CUMPLE`, `PARCIAL`, `NO_CUMPLE`, `NO_APLICA`.
- **`ChecklistItemEvaluation`** (`@dataclass`): `item: str`, `status: ChecklistStatus`, `justification: str`, `page: int | None`.
- **`EvaluationResult`** (`@dataclass`): `paper_id: str`, `items: list[ChecklistItemEvaluation]`.
- **Checklist real usado**: subconjunto del *ML Reproducibility Checklist* (Pineau et al., v2.0, NeurIPS) — reducido solo a los ítems verificables leyendo el texto del paper (sin acceso a repositorio de código real): `methodology`, `dataset`, `code_availability`, `result_variation`, `compute_infrastructure`, `metrics`, `results`, `hyperparameters`. Quedan fuera a propósito ítems como "código de entrenamiento/evaluación en sí" o "modelos pre-entrenados descargables", no verificables solo con el PDF.
- **`run_rigor(state) -> dict`**: **función pura**, sin `store`/`llm`, solo lee `state["extraction"]`.
- **Heurística `NO_APLICA` vs `NO_CUMPLE`**: `_has_experiments()` usa "¿hay `metrics` o `results`?" como proxy de "¿el paper tiene componente empírico?". Si no hay experimentos, `code_availability`/`result_variation`/`compute_infrastructure` se marcan `NO_APLICA`; si hay experimentos y el campo está vacío, `NO_CUMPLE`. Es una aproximación, marcada con `TODO` — un `None` en `ExtractionResult` no distingue por sí mismo "no aplica" de "debería estar y no está".
- **Heurística `PARCIAL`**: si hay un `SourcedItem` pero `len(value) < 40` caracteres (constante `_MIN_SUBSTANTIAL_LENGTH`, sin validar contra casos reales), se considera respuesta vaga → `PARCIAL` en vez de `CUMPLE`.
- **Asimetría de diseño documentada**: `metrics`/`results` (como listas) nunca se marcan `NO_APLICA` — si están vacías, esa vacuidad *es* la señal de que no hay experimentos (la misma que usa `_has_experiments`), así que tratarlas como "no aplica respecto a sí mismas" sería circular.

#### `src/agents/summarizer.py`
- **`SummaryResult`** (`@dataclass`): `paper_id: str`, `overview: str`, `strengths: list[str]`, `limitations: list[str]`, `citations: list[SourcedItem]`.
- **`run_summarizer(state) -> dict`**: **función pura, sin LLM** — decisión explícita para evitar que el propio agente de resumen introduzca alucinaciones (ese riesgo se deja documentado para cuando exista el Agente Verificador del Sprint 3). El texto de `overview` es una plantilla fija (`_build_overview`), no prosa redactada — `TODO` anotado: si más adelante se quiere un resumen más natural, la vía es un Agente Resumen v2 con LLM que aborde el problema de alucinación explícitamente, no parchear este.
- `strengths` = ítems con `CUMPLE`; `limitations` = ítems con `PARCIAL` o `NO_CUMPLE`; los `NO_APLICA` se excluyen de ambas listas a propósito (no son ni fortaleza ni carencia).
- `citations` = todos los `SourcedItem` no-`None` de `extraction` (campos únicos + listas), en un único listado plano. Sin deduplicar por página — `TODO` si el listado resulta ruidoso en papers reales.

#### `src/agents/orchestrator.py`
- **`build_graph(store, llm)`**: `StateGraph(GraphState)` con 3 nodos en secuencia `extractor → rigor → summarizer → END`. Solo el nodo `extractor` se envuelve en `functools.partial(run_extractor, store=store, llm=llm)` — `rigor` y `summarizer` son funciones puras, se registran tal cual.
- **`run(paper_id, store, llm) -> GraphState`**: construye el estado inicial (`extraction`/`evaluation`/`summary` en `None`) e invoca el grafo compilado.
- **Los dos supuestos, ya verificados** (quedaban pendientes; `langgraph` ni siquiera estaba instalado en el entorno):
  1. Que la versión de LangGraph invoca cada nodo solo con `state` como argumento posicional — **confirmado** con `langgraph==1.2.11`: `functools.partial` funciona tal cual y el Extractor recibe `store`/`llm`. Fijado por escrito en `test/test_orchestrator.py`, para que una futura versión que rompa el supuesto falle en la suite y no en producción.
  2. Que `store`/`llm` se construyen igual que en el resto del CLI — confirmado.
  3. Extra confirmado: `invoke(...)` devuelve el `State` final completo, y el grafo compilado se puede reutilizar para varios papers.

#### `src/ingest_cli.py` (actualizado)
- Nuevo flag `--analyze` (reutiliza `--paper-id`, mismo criterio que `--ask`): ejecuta `orchestrator.run(...)` y vuelca `summary.overview`, `summary.strengths`, `summary.limitations` y `summary.citations` por terminal.
- Nota de diseño pendiente para más adelante (no bloqueante ahora): cada rama del CLI (`--pdf`/`--ask`/`--analyze`) crea su propio `ChromaStore` — funciona porque el proceso hace una sola cosa y termina, pero si en el Sprint 5 se monta la API con FastAPI (proceso de vida larga, varias requests), ese patrón probablemente cambie a un store compartido a nivel de aplicación.

### 3.4 Lo pendiente, en orden — hecho

1. ~~Verificar `--analyze` contra un paper real ingestado.~~ **Hecho**, ver 3.5.
2. ~~Confirmar los dos supuestos del orquestador.~~ **Hecho**, ver 3.3.
3. ~~Tests de los tres agentes y del grafo completo.~~ **Hecho**, ver 3.6.

### 3.5 Verificación real de `--analyze` (lo que salió)

Paper usado: `prueba.pdf` — *LightDepth: Single-View Depth Self-Supervision from Illumination Decline*, 11 páginas, 75 chunks. API de Groq real, modelo real, embeddings reales.

**Las comprobaciones que pedía el punto 1:**

| Comprobación | Resultado |
|---|---|
| Páginas de `citations` correctas al abrir el PDF | OK — verificado campo a campo: la RTX 3090 está en la pág. 6, C3VD/EndoMapper en la 7, `learning rate`/Adam en la 5 |
| Ningún `NO_APLICA` en `strengths`/`limitations` | OK, y fijado además con un test |
| `overview` coincide con el paper | Solo tras corregir dos bugs — ver abajo |
| `--analyze` con `paper_id` no ingestado | No fallaba: producía un informe completo y falso. Corregido |

**Los 7 bugs que destapó:**

1. **`--analyze` con un `paper_id` inexistente no daba error** — devolvía un informe entero en `NO_CUMPLE`/`NO_APLICA`, indistinguible del de un paper malo de verdad. Fix: guarda `require_ingested()` en el CLI (`store.count(paper_id) == 0` → `sys.exit`), aplicada también a `--ask`.
2. **Los errores de la API de Groq escapaban como traceback** — el bug 2 de la sección 2.4 otra vez, en otra capa. Fix: jerarquía `GroqError` / `GroqNotConfiguredError` / `GroqAPIError` en `groq_client.py`, con `chat()` envolviendo `APIError`. El CLI ya no importa nada de la librería `groq`.
3. **El modelo del `.env` estaba retirado por Groq** (`llama-3.1-8b-instant` devolvía `404`). La configuración caduca sola, sin que nadie la toque.
4. **La cadena de pensamiento del modelo se guardaba como dato del paper** — con un modelo Qwen, los bloques `<think>...</think>` acababan dentro de `SourcedItem.value` y citados con número de página. Una respuesta útil de 172 caracteres venía envuelta en 1699. Fix: `GROQ_REASONING_EFFORT` en `config.py`, emparejado con `GROQ_MODEL`. Es el mismo eje que el bug 6 de la sección 2.4, con el extremo contrario roto: allí se mandaba el parámetro a un modelo que no lo soporta, aquí no se mandaba a uno que lo necesita.
5. **El más importante: el checklist premiaba justo los campos donde la extracción fallaba.** El informe daba 7 `CUMPLE` y 1 `PARCIAL` — un paper casi perfecto — pero tres de esas "fortalezas" eran el modelo diciendo *"No tengo suficiente información..."*. La heurística `len(value) < 40` de `rigor.py` mide longitud, no contenido: una negativa larga puntúa igual que una respuesta buena. Fix: `_is_refusal()` en `extractor.py`, en la frontera `Answer` → `SourcedItem`. Con el fix, el mismo paper pasa a **4 `CUMPLE` reales y 4 `NO_CUMPLE` honestos**.
6. **La suite solo funcionaba con `python -m pytest`** — `pytest` a secas fallaba con `ModuleNotFoundError: No module named 'src'` en los 6 ficheros. No existía `pytest.ini`. Fix: `pytest.ini` con `pythonpath = .`.
7. **El `.env` real se colaba en los tests** de `groq_client` al añadir la variable nueva. Fix: el fixture `configured_env` la fija también.

**Lo que sigue siendo débil y no es un bug** (material para el Sprint 3): con `top_k=5` sobre 75 chunks, el RAG no recupera la sección de método de este paper, así que `methodology` sale `NO_CUMPLE` en un paper que obviamente tiene metodología. No es un fallo del código del Sprint 2, es calidad de recuperación — exactamente lo que deben medir las evals del Sprint 3.

### 3.6 Tests del Sprint 2

61 tests nuevos, **97 en total**, todos offline (sin red, sin API key, sin modelo de embeddings descargado):

| Fichero | Qué cubre |
|---|---|
| `test_extractor.py` (17) | `_first_source` (la página es la del chunk, no la que diga el LLM), una pregunta por campo sin repetir ninguna, propagación del `paper_id`, sin contexto → todo `None` y cero llamadas al LLM, y la detección de negativas con cadenas literales de la ejecución real |
| `test_rigor.py` (15) | `_has_experiments`, los 8 ítems y su orden, `CUMPLE`/`PARCIAL`/`NO_CUMPLE` alrededor del umbral, la heurística `NO_APLICA`, y la asimetría documentada de los campos lista |
| `test_summarizer.py` (11) | Plantilla del `overview` y su texto neutro cuando falta un campo, `strengths` solo `CUMPLE`, `limitations` `PARCIAL`+`NO_CUMPLE`, `NO_APLICA` fuera de las dos listas, `citations` aplanadas y sin deduplicar (comportamiento conocido) |
| `test_orchestrator.py` (7) | El grafo entero con fakes: los dos supuestos de LangGraph, propagación del `paper_id` por las tres etapas, que Rigor no vuelve a consultar el store, y la degradación con store vacío |
| `test_ingest_cli.py` (4) | La guarda `require_ingested`: corta con mensaje accionable y comprueba el paper concreto, no la colección entera |
| `test_groq_client.py` (+4) | Envoltura de `APIError` en `GroqAPIError` conservando la causa, y `reasoning_effort` resolviéndose desde config / constructor / llamada |

Decisión mantenida del Sprint 2: los tests se escribieron al final del sprint completo, no fichero a fichero. **Valoración al cerrarlo**: escribirlos antes de la verificación real no habría encontrado los bugs 8-14 — ninguno es un fallo de lógica pura, todos salieron de ejecutar el sistema de verdad. Lo que sí habría ayudado es el orden inverso al seguido: verificar contra el paper real **antes** de escribir los tests, porque tres de los tests más valiosos (los de negativas del extractor) están escritos con cadenas literales sacadas de esa ejecución.

---

## 4. Sprints 3 a 6 — no iniciados (alcance previsto)

### Sprint 3 — Evaluación y anti-alucinación
- Agente Verificador (`src/agents/verifier.py`): contrasta cada afirmación del resumen final contra el texto fuente real, para detectar alucinaciones antes de que lleguen al usuario.
- `evals/`: subconjunto de **QASPER** (Allen AI, benchmark público de QA sobre papers de NLP) como dataset dorado — en vez de inventar uno a mano.
- Evaluación automatizada con **Ragas** (faithfulness, context precision/recall) integrada en CI: el pipeline falla si la fidelidad cae por debajo de un umbral.
- Nota de contexto real: en las pruebas manuales del Sprint 1 ya apareció un caso candidato a documentar aquí — una fuente citada en una respuesta real resultó ser un fragmento de la lista de referencias bibliográficas del paper, no del cuerpo del texto. Buen primer caso de prueba para el Verificador.

### Sprint 4 — Multi-paper y observabilidad
- Agente Comparador (`src/agents/comparator.py`): tabla comparativa + detección de contradicciones entre 2-5 papers — RAG multi-hop, el salto de dificultad real frente al RAG de documento único que ya existe.
- Observabilidad con **Langfuse** (self-host vía Docker) — tracing de cada llamada a agente/LLM.
- Dashboard de coste: tokens y USD estimado por request, por agente, por modelo.

### Sprint 5 — Guardrails, streaming y despliegue
- Validación estricta de esquema de salida en cada agente (Pydantic).
- Filtro de prompt injection (heurístico + clasificador) — relevante porque el contenido llega desde PDFs, una superficie de entrada no totalmente controlada.
- Streaming de respuestas vía FastAPI + WebSocket.
- `api.py`: endpoints `/ingest`, `/ask`, `/compare`, `/papers/status`.
- Dashboard (Streamlit o Next.js).
- Docker Compose + GitHub Actions (lint + tests + evals en cada PR) + despliegue en Fly.io/Render (free tier).

### Sprint 6 (opcional) — Fine-tuning
- LoRA sobre un modelo pequeño (Qwen2.5-1.5B o Llama-3.2-1B) en Google Colab gratuito, para un clasificador de rigor/reproducibilidad.
- Comparación de métricas (Ragas) entre el LLM genérico vía prompt y el modelo afinado.

---

## 5. Patrones que se repiten en los 14 bugs

Los 14 bugs reales del proyecto están en las secciones **2.4** (los 7 del Sprint 1) y **3.5** (los 7 del Sprint 2). Lo que sigue es la lectura de conjunto, que solo aparece al tener las dos tandas juntas — es la parte con más valor de todo el historial de bugs:

1. **Una abstracción con una fuga es peor que ninguna.** Excepciones de `pypdf` escapando del contrato `Parser` (2.4 #2), errores de la API de Groq escapando del CLI (3.5 #2), y el fixture `configured_env` que aislaba solo parte de la configuración (3.5 #7). El mismo fallo tres veces, en tres capas distintas: la abstracción existía y cubría el caso fácil, dejando escapar el difícil. Quien la usa confía en una promesa que no se cumple.
2. **El fallo silencioso con salida verosímil es el peor modo de fallo.** El `paper_id` inexistente (3.5 #1), la cadena de pensamiento guardada como dato del paper (3.5 #4) y el checklist invertido (3.5 #5): ninguno lanzó una excepción y los tres produjeron informes completos, bien formateados y equivocados. El crash lo ves; el informe falso te lo crees.
3. **Las heurísticas hay que validarlas contra datos reales, no razonarlas.** El umbral de 40 caracteres de `rigor.py` estaba marcado en el propio código como "valor elegido a ojo, sin validar contra casos reales". Al validarlo contra el primer paper real falló — y falló en la peor dirección posible: presentando como fortalezas los campos donde el sistema no había extraído nada.
4. **Lo externo caduca solo.** Un modelo retirado por el proveedor (3.5 #3) y un parámetro cuya corrección depende de qué modelo esté configurado (2.4 #6 y 3.5 #4). Nada de esto lo detecta un test offline; solo ejecutando de verdad. Es el argumento directo para las evals automatizadas del Sprint 3.

**Lectura de conjunto**: los bugs del Sprint 1 eran de código — algo revienta y lo ves. Los del Sprint 2 son de sistema: nada revienta, y la salida está mal. Un pipeline de IA falla, sobre todo, produciendo respuestas con buena pinta.

> Formalizar esto como un `POSTMORTEM.md` aparte (con el formato qué pasó / cómo se detectó / causa raíz / fix por bug) se llegó a hacer y se descartó por ahora: duplicaba lo que ya está en 2.4 y 3.5. Sigue siendo una buena pieza de portfolio para separar más adelante, cuando el proyecto esté cerrado.

---

## 6. Metodología de trabajo seguida hasta ahora

Cada módulo se ha construido con el mismo ciclo: explicación del concepto → el usuario escribe una primera versión → revisión detallada (a veces verificando con código ejecutado, no solo a ojo) → corrección de bugs reales encontrados → tests escritos por el usuario → revisión de los tests. Esto explica por qué el Sprint 1, aunque más lento que generar el código de golpe, ha producido un repositorio con bugs reales ya depurados y entendidos, no solo "código que compila".

**Variación introducida en el Sprint 2**: por el volumen de piezas nuevas a la vez (3 agentes + orquestador + CLI), el ciclo se ajustó a discutir cada decisión de diseño abierta antes de escribir el código (en vez de que el usuario escriba primero una versión propia), y los tests se pospusieron al final del sprint completo en vez de fichero a fichero.

**Valoración al cerrar el Sprint 2** (era el pendiente de esta sección):

- *Discutir el diseño antes de escribir*: compensó. Las decisiones que aguantaron la verificación real son justo las que se discutieron a fondo — `SourcedItem` con página por dato, Rigor y Resumen como funciones puras, `store`/`llm` fuera del `GraphState`. Ninguna se tocó.
- *Posponer los tests al final del sprint*: neutro, no perjudicial. Los 7 bugs del Sprint 2 no eran fallos de lógica pura y ningún test escrito antes los habría cazado — salieron de ejecutar el sistema de verdad.
- *Lo que sí conviene cambiar en el Sprint 3*: **verificar contra un caso real antes de escribir los tests, no después.** Aquí se hizo al revés y hubo que reescribir expectativas; además, los tests más valiosos (los de negativas del extractor) están construidos con cadenas literales de la ejecución real, que no se podían inventar de antemano.
- *Riesgo detectado para el Sprint 3*: la parte que más fallos ocultó fue precisamente la que no tenía forma de medirse (calidad de recuperación y de extracción). El Agente Verificador y las evals con Ragas no son un extra de portfolio: son la respuesta directa a lo que ha fallado aquí.
