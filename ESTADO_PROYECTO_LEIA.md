# LeIA — Estado del proyecto

> Documento de valoración: qué está construido y probado (Sprint 1, cerrado), qué está en curso (Sprint 2), y qué queda por delante (Sprints 3-6). Pensado para retomar el trabajo sin tener que releer todo el historial de la sesión.

---

## 1. Resumen ejecutivo

**Sprint 1 — completo, con tests en verde, probado en producción real (no solo en local/sandbox), y subido a GitHub.**

Pipeline de RAG académico funcionando de extremo a extremo: PDF → parsing → chunking → embeddings → vector DB → pregunta en lenguaje natural → respuesta citada a nivel de página. Todo con tests offline (sin red, sin API key real) salvo la validación manual final, que sí se hizo contra la API real de Groq y con descarga real del modelo de embeddings.

**Sprint 2 — en curso, código de los 3 agentes + orquestador + CLI escrito, sin tests todavía.** `ExtractionResult`, `EvaluationResult` y `SummaryResult` diseñados y cerrados. Agente Extractor, Agente Rigor y Agente Resumen escritos. Orquestador de LangGraph conectando los tres en secuencia, escrito. `GraphState` actualizado a los tipos reales (ya no `dict`). CLI ampliado con `--analyze`. Pendiente: verificar `--analyze` contra un paper real ingestado (ver sección 3.3), y tests de todo lo anterior.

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
├── tests/
│   ├── test_parser.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   ├── test_vectorstore.py
│   ├── test_groq_client.py
│   └── test_qa.py
├── docs/
│   └── ROADMAP.md
├── requirements.txt
├── pytest.ini
├── .env.example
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

## 3. Sprint 2 — estado actual (en curso)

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
- **Dos supuestos sin verificar, pendientes de comprobar contra el proyecto real**:
  1. Que la versión de LangGraph instalada invoca cada nodo solo con `state` como argumento posicional (asunción detrás del uso de `functools.partial`).
  2. Que `store`/`llm` se construyen igual que en el resto del CLI (`ChromaStore(embedder=SentenceTransformerEmbedder())` + `GroqClient()`) — confirmado al escribir `--analyze` en el CLI, ver más abajo.

#### `src/ingest_cli.py` (actualizado)
- Nuevo flag `--analyze` (reutiliza `--paper-id`, mismo criterio que `--ask`): ejecuta `orchestrator.run(...)` y vuelca `summary.overview`, `summary.strengths`, `summary.limitations` y `summary.citations` por terminal.
- Nota de diseño pendiente para más adelante (no bloqueante ahora): cada rama del CLI (`--pdf`/`--ask`/`--analyze`) crea su propio `ChromaStore` — funciona porque el proceso hace una sola cosa y termina, pero si en el Sprint 5 se monta la API con FastAPI (proceso de vida larga, varias requests), ese patrón probablemente cambie a un store compartido a nivel de aplicación.

### 3.4 Lo pendiente, en orden

1. **Verificar `--analyze` contra un paper real ingestado** — comprobar que `overview` coincide con el contenido real del paper, que ningún ítem `NO_APLICA` aparece en `strengths`/`limitations`, y que las páginas citadas en `citations` son correctas al abrir el PDF. Incluye probar el caso límite de `--analyze` con un `paper_id` no ingestado (comportamiento no verificado todavía: ¿falla con excepción sin capturar, o degrada a todo `NO_APLICA`?).
2. Confirmar los dos supuestos sin verificar del orquestador (versión de LangGraph, ver sección 3.3).
3. **Tests** de los tres agentes (con `FakeStore`/`FakeLLM`, mismo patrón que `test_qa.py`) y del grafo completo — decisión tomada de dejarlos para el final del sprint completo, no fichero a fichero como en el Sprint 1.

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

## 5. `POSTMORTEM.md` — pendiente de crear

Mencionado desde el diseño inicial del proyecto como diferenciador de portfolio, pero **todavía no existe como fichero**. Todo el contenido de la sección 2.4 de este documento (los 7 bugs reales) es exactamente el material de partida para ese fichero — vale la pena formalizarlo en algún punto antes de dar el proyecto por terminado, con el formato: qué pasó, cómo se detectó, causa raíz, fix.

---

## 6. Metodología de trabajo seguida hasta ahora

Cada módulo se ha construido con el mismo ciclo: explicación del concepto → el usuario escribe una primera versión → revisión detallada (a veces verificando con código ejecutado, no solo a ojo) → corrección de bugs reales encontrados → tests escritos por el usuario → revisión de los tests. Esto explica por qué el Sprint 1, aunque más lento que generar el código de golpe, ha producido un repositorio con bugs reales ya depurados y entendidos, no solo "código que compila".

**Variación introducida en el Sprint 2**: por el volumen de piezas nuevas a la vez (3 agentes + orquestador + CLI), el ciclo se ajustó a discutir cada decisión de diseño abierta antes de escribir el código (en vez de que el usuario escriba primero una versión propia), y los tests se pospusieron al final del sprint completo en vez de fichero a fichero. Pendiente de valorar, al cerrar el Sprint 2, si este ajuste compensa o si conviene volver al ciclo original del Sprint 1 en el Sprint 3.
