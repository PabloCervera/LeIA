# LeIA

> Un **LE**ctor con **IA**: asistente para revisión de literatura científica, con RAG citado a nivel de página. Segundo proyecto de portfolio, complementario a VigIA.

**Estado actual: Sprints 1 a 4 completos y el 5 a falta del despliegue.** Se usa por terminal, por interfaz web (Streamlit), por API HTTP (FastAPI) y en Docker. Pipeline de RAG funcionando de extremo a extremo — ingesta de un PDF, chunking, embeddings, indexado en una base vectorial y preguntas en lenguaje natural con respuesta basada únicamente en el contenido del paper, citando la página de cada fuente usada. Sobre ese pipeline, el Sprint 2 añade tres agentes orquestados con LangGraph (Extractor, Rigor y Resumen) detrás de `--analyze`: extraen los datos del paper campo a campo, los evalúan contra un subconjunto del *ML Reproducibility Checklist* y producen un informe con las páginas citadas. El Sprint 3 añade la infraestructura de evaluación: un dataset dorado anotado a mano, un runner que puntúa el sistema contra él, una evaluación de solo recuperación que no gasta LLM, y QASPER convertido para medir con cientos de papers en vez de uno. Y añade el **Agente Verificador**, que contrasta cada dato del informe contra la página que dice citar antes de enseñarlo. El Comparador y la observabilidad llegan después — ver [Roadmap](#roadmap).

---

## Qué hace hoy

1. Le das un PDF de un paper académico.
2. Se parsea página a página, se trocea en fragmentos con solape, se calculan sus embeddings y se indexan en una base vectorial (Chroma).
3. Le haces una pregunta en lenguaje natural sobre el paper. El sistema recupera los fragmentos más relevantes, se los pasa a un LLM (Groq) con un prompt que le prohíbe explícitamente responder con conocimiento fuera de ese contexto, y te devuelve la respuesta **junto con la página exacta de cada fragmento usado como fuente** — para poder verificarla sin fiarte a ciegas del modelo.

```bash
python -m src.ingest_cli --pdf attention.pdf --paper-id attention2017
python -m src.ingest_cli --ask "¿Qué arquitectura proponen los autores?" --paper-id attention2017
```

---

## Arquitectura

```mermaid
flowchart TD
    PDF["PDF de un paper"] --> PARSER["SimplePDFParser\npypdf, página a página"]
    PARSER --> PAPER["Paper\n(título + páginas)"]
    PAPER --> CHUNKER["Chunker\ntroceo por página, con solape,\nsin cortar palabras"]
    CHUNKER --> CHUNKS["list[Chunk]"]
    CHUNKS --> EMB["Embedder\n(SentenceTransformer)"]
    EMB --> STORE[("ChromaStore\nvector DB")]

    Q["Pregunta del usuario"] --> QA["answer_question()"]
    STORE --> QA
    QA --> LLM["GroqClient\n(reasoning_effort=none)"]
    LLM --> RESP["Respuesta + fuentes\n(página + fragmento)"]

    CLI["ingest_cli.py"] --> PARSER
    CLI --> QA
```

Todo el flujo de la derecha (`answer_question`) está en `src/rag/qa.py`, y es deliberadamente un RAG directo — sin agentes todavía. Los agentes del Sprint 2 se construirán **encima** de este mismo flujo, no lo sustituyen.

---

## Estructura del repositorio

```
leia/
├── src/
│   ├── ingest/
│   │   ├── parser.py        # SimplePDFParser (pypdf) — modelos Page / Paper
│   │   └── chunker.py       # Chunker — troceo por página con solape
│   ├── embeddings/
│   │   └── embedder.py      # SentenceTransformerEmbedder (real) + FakeEmbedder (tests)
│   ├── vectorstore/
│   │   └── chroma_store.py  # ChromaStore — add_chunks, query, count
│   ├── llm/
│   │   └── groq_client.py   # GroqClient — wrapper de la API de Groq
│   ├── rag/
│   │   └── qa.py             # answer_question() — retrieve + prompt + respuesta citada
│   ├── agents/                # Sprint 2 — grafo Extractor -> Rigor -> Resumen
│   │   ├── state.py          # GraphState (TypedDict)
│   │   ├── extractor.py      # SourcedItem, ExtractionResult — 3 consultas agrupadas
│   │   ├── rigor.py          # Checklist de reproducibilidad (función pura)
│   │   ├── summarizer.py     # Informe final sin LLM (cero riesgo de alucinación)
│   │   ├── evidence.py       # Qué es contrastable y en qué páginas aparece
│   │   ├── verifier.py       # Busca cifras que no estén en el paper (sin LLM)
│   │   ├── comparator.py     # Compara el checklist entre papers (sin LLM)
│   │   └── orchestrator.py   # build_graph() / run() con LangGraph
│   ├── analysis_store.py      # Guarda las extracciones para no reextraer al comparar
│   ├── pipeline.py            # Las operaciones sin presentación, para la interfaz
│   ├── api/main.py            # API HTTP (uvicorn src.api.main:app)
│   ├── api/models.py          # Contrato público: entradas y salidas de la API
│   ├── agents/schemas.py      # Esquema Pydantic que valida lo que extrae el LLM
│   ├── security/injection.py  # Detecta papers que intentan dar órdenes al modelo
│   ├── config.py              # GROQ_API_KEY, GROQ_MODEL, etc. — única fuente de verdad
│   └── ingest_cli.py           # CLI: --pdf, --ask, --analyze
├── evals/                       # Sprint 3 — la vara de medir
│   ├── dataset.py            # Carga y valida los datasets dorados
│   ├── runner.py             # Puntúa el sistema contra ellos (usa LLM)
│   ├── retrieval.py          # Solo recuperación: sin LLM, gratis, determinista
│   ├── qasper.py             # Conversor de QASPER (Allen AI)
│   ├── ragas_eval.py         # Puente con Ragas (opcional)
│   ├── ragas_llm.py          # Ragas puntuando con nuestro Groq, no OpenAI
│   ├── cli.py / qasper_cli.py
│   ├── golden/               # Casos anotados + los generados desde QASPER
│   └── results/              # Informes de cada ejecución, para comparar
├── .github/workflows/           # CI: suite completa + imagen Docker levantada, en cada push y PR
├── test/                        # pytest — todos offline (FakeEmbedder, FakeLLM, FakeStore)
├── app.py                       # Interfaz web (streamlit run app.py)
├── Dockerfile                   # Imagen con el modelo de embeddings dentro
├── docker-compose.yml           # Levanta la web con la base vectorial persistida
├── requirements.txt             # Núcleo: lo que necesita el RAG
├── requirements-evals.txt       # Opcional: solo para las evaluaciones
├── requirements-ui.txt          # Opcional: solo para la interfaz web
├── requirements-api.txt         # Opcional: solo para la API HTTP
├── pytest.ini
├── ESTADO_PROYECTO_LEIA.md      # Estado por sprint, decisiones de diseño y bugs reales
└── README.md
```

---

## Instalación

Las dos formas necesitan un fichero `.env` en la raíz (está en `.gitignore`).
Hay plantilla, así que no hay que escribirlo a mano:

```bash
cp .env.example .env     # Windows: copy .env.example .env
```

Lo único obligatorio es rellenar `GROQ_API_KEY`; el resto tiene valores por
defecto que funcionan.

```bash
GROQ_API_KEY=          # obligatorio — https://console.groq.com/keys
GROQ_MODEL=            # opcional — por defecto openai/gpt-oss-120b
GROQ_REASONING_EFFORT= # depende del modelo, y los casos son incompatibles:
                       #   gpt-oss -> vacío. Razona siempre y rechaza `none`
                       #       con un 400; su razonamiento viaja en un campo
                       #       aparte, así que no contamina la extracción.
                       #   Qwen    -> `none`. Si no, el bloque <think> se
                       #       guarda como si fuera un dato del paper.
                       #   Llama   -> vacío. Devuelven 400 si se manda.
GROQ_MAX_TOKENS=       # opcional — tope de salida por respuesta, 2000 por
                       #   defecto. No lo bajes a la ligera: ver el aviso.
CHROMA_DIR=            # opcional — por defecto data/chroma
EXTRACTIONS_DIR=       # opcional — por defecto data/extractions
```

> **Sobre `GROQ_MAX_TOKENS`.** Con un modelo que razona, los tokens de
> razonamiento se cobran de este mismo presupuesto. Estuvo en 800 —medido con
> un modelo que no razonaba— y eso dejó `--analyze` inservible: el grupo más
> caro del Extractor gasta entre 1.196 y 1.544 tokens, se quedaba sin margen
> antes de emitir el JSON y la API devolvía un `400 json_validate_failed`, un
> error que habla de JSON y manda a mirar el prompt. Quedarse corto no acorta
> la respuesta: la anula entera.

> **Los modelos caducan solos.** Groq retira modelos sin avisar y el síntoma
> es un 404 que no los nombra. Ya pasó con `qwen/qwen3.6-27b`, que era el
> valor por defecto. Para ver los que siguen vivos:
> `python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"`

Una variable definida pero vacía cuenta como no definida y se usa el valor por
defecto. En Docker las rutas de datos no hay que tocarlas: el volumen se monta
justo donde apuntan.

### Con Docker (recomendado)

```bash
docker compose up
```

La interfaz queda en http://localhost:8501 y la API en http://localhost:8000
(su documentación, en `/docs`). Los dos servicios comparten la misma biblioteca:
un paper subido por la API se consulta desde la interfaz y al revés. El modelo de
embeddings ya viene dentro de la imagen, así que el primer arranque no descarga
nada.

El CLI usa la misma imagen, sin levantar el servicio web:

```bash
docker compose run --rm leia python -m src.ingest_cli --list
docker compose run --rm -v "$PWD/papers:/papers" leia \
    python -m src.ingest_cli --pdf /papers/paper.pdf
```

Los papers ingestados viven en un volumen y sobreviven a `docker compose down`.

### En una URL pública

No hay despliegue alojado: se descartó por coste. La app ocupa ~550 MB con el
modelo cargado (pico de ~880 MB ingestando un PDF), lo que descarta los tiers
gratuitos de 512 MB, y los Docker Spaces de Hugging Face y Fly.io son de pago.
Si la expones por tu cuenta (por ejemplo con un túnel desde tu equipo), define
`LEIA_ACCESS_PASSWORD`: sin ella, cualquiera con la URL gasta tu cuota de Groq.

### En local

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Opcional: solo si vas a ejecutar las evaluaciones con Ragas
# pip install -r requirements-evals.txt
```

`SentenceTransformerEmbedder` descarga el modelo de embeddings (open-source, gratuito) la primera vez que se usa — necesita conexión a internet solo en ese momento, no en llamadas posteriores. La imagen de Docker ya lo trae dentro.

## Uso

### Interfaz web

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

Cuatro pestañas: subir papers, preguntar a uno o a todos, ver el informe de
reproducibilidad y comparar varios. Nada se consulta al modelo hasta que pulsas
un botón.

### API HTTP

```bash
pip install -r requirements-api.txt
uvicorn src.api.main:app --reload
```

Documentación interactiva en http://localhost:8000/docs. Siete endpoints:

| | | |
|---|---|---|
| `GET` | `/health` | Estado, papers indexados y si hay API key |
| `GET` | `/papers` | La biblioteca |
| `POST` | `/papers` | Subir un PDF |
| `GET` | `/papers/{id}` | Ficha: fragmentos, si está analizado, avisos |
| `POST` | `/ask` | Preguntar a uno, a varios o a todos |
| `POST` | `/papers/{id}/analyze` | Informe de reproducibilidad |
| `POST` | `/compare` | Tabla comparativa (no consume LLM) |

```bash
curl -X POST localhost:8000/papers -F "file=@paper.pdf" -F "paper_id=mi-paper"

curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question":"¿Qué dataset usa?","paper_ids":["mi-paper"]}'
```

Cada respuesta trae sus fuentes con página y lo que costó en tokens. `/ask`
devuelve además `is_refusal`, para distinguir "el paper no lo dice" de una
respuesta con contenido sin tener que interpretar la prosa.

### Terminal

```bash
# Ingestar un PDF local (el identificador se deduce del nombre del fichero)
python -m src.ingest_cli --pdf ruta/al/paper.pdf

# Ver qué papers hay ingestados y con qué identificador
python -m src.ingest_cli --list

# Preguntar sobre un paper concreto
python -m src.ingest_cli --ask "¿Cuál es la metodología?" --paper-id mi-paper

# Preguntar a TODOS los papers ingestados (cada fuente dice de cuál sale)
python -m src.ingest_cli --ask "¿Qué métricas de evaluación se usan?"

# O a un subconjunto
python -m src.ingest_cli --ask "¿Qué datasets usan?" --paper-id lightdepth,nrslam

# Informe completo de reproducibilidad (Extractor -> Rigor -> Resumen -> Verificador)
python -m src.ingest_cli --analyze --paper-id mi-paper

# Comparar la reproducibilidad de papers ya analizados (no gasta LLM)
python -m src.ingest_cli --compare lightdepth nrslam

# Sin argumentos, muestra la ayuda
python -m src.ingest_cli
```

### Evaluación

```bash
# Evalúa el sistema contra los datasets dorados (gasta cuota de LLM)
python -m evals.cli --top-k 5

# Genera e ingesta un subconjunto de QASPER (no gasta LLM)
python -m evals.qasper_cli --source qasper-dev-v0.3.json --papers 50
```

La evaluación de solo recuperación (`evals/retrieval.py`) mide si el buscador
trae las páginas correctas sin llamar al LLM: es gratis y determinista, así que
permite barrer `top_k`, tamaño de chunk o modelo de embeddings sin gastar cuota.

## Tests

```bash
pytest -v
```

Todos los tests son offline por diseño: ninguno depende de red, de una API key real, ni de tener el modelo de embeddings descargado.

> **Si `pytest` muere con `Windows fatal exception: access violation`**, no es
> el proyecto. El plugin de pytest de `dash` (probado con 2.15.0) rompe el
> backend en Rust de `chromadb`, y la suite se cae en los tres ficheros que
> usan una Chroma de verdad. Se reproduce en cuatro líneas fuera de este
> repositorio. Si lo tienes instalado en el mismo entorno:
>
> ```bash
> pytest -p no:dash
> ```
>
> Es un buen argumento para instalar el proyecto en un entorno virtual limpio
> en vez de sobre el Python global.

- `FakeEmbedder` — vectores deterministas por hash, para probar `chunker` → `chroma_store` sin `sentence-transformers`.
- `FakeLLM` / dobles de `Groq` (interceptando `sys.modules` o sustituyendo la clase `Groq` con `monkeypatch`) — para probar `qa.py` y `groq_client.py` sin llamar a la API real.
- El parser se prueba contra PDFs generados al vuelo con `fpdf2`, no contra ficheros fijos en el repo.
- El vector store se prueba contra una instancia real de Chroma en memoria (`in_memory=True`), no mockeada — solo se sustituye lo que de verdad es externo (red, API de pago), nunca la lógica propia del proyecto.

---

## Decisiones de diseño relevantes

- **Chunking por página, nunca mezclando páginas**: la cita "página N" que ve el usuario es siempre exacta, aunque algún chunk quede algo más corto de lo ideal en el salto de página.
- **Nunca se corta una palabra al trocear**, ni siquiera a costa de que un chunk supere ligeramente `chunk_size` — pasa solo con palabras sueltas más largas que el límite (por ejemplo, una URL o un DOI sin espacios), y está cubierto explícitamente por un test (`test_chunker_keeps_single_overlong_word_as_its_own_chunk`).
- **`Embedder` como `Protocol`, no una clase concreta**: el vector store no sabe qué modelo de embeddings hay detrás. Cambiar de `sentence-transformers` a Ollama o a un modelo en la nube no requiere tocar `chroma_store.py`.
- **`chromadb` no calcula los embeddings por su cuenta**: se calculan explícitamente con la abstracción `Embedder` y se le pasan ya hechos a Chroma — así se puede inyectar `FakeEmbedder` en los tests sin depender de las `embedding_functions` integradas de la librería.
- **Aislamiento de `ChromaStore(in_memory=True)` entre instancias**: `chromadb.EphemeralClient()` comparte estado interno dentro del mismo proceso; cada instancia en memoria usa un nombre de colección con un sufijo `uuid4` único para no contaminarse entre tests. En modo persistente (`in_memory=False`) se usa siempre el mismo nombre fijo, para que distintas ejecuciones del programa reutilicen la misma colección en disco.
- **`config.py` como única fuente de verdad para variables de entorno**: `groq_client.py` importa `GROQ_API_KEY`/`GROQ_MODEL` de ahí en vez de leer `os.getenv(...)` directamente, para no repetir nombres de variables ni valores por defecto en varios sitios.
- **`GroqClient` falla rápido si falta la API key**, en el constructor, no en la primera llamada real a la API — evita que el error aparezca minutos después de arrancar el programa, en mitad de un flujo más largo.
- **`reasoning_effort` se configura junto al modelo, no se fija en el código**: los modelos con razonamiento gastan presupuesto de salida en bloques `<think>` que, en este pipeline, acaban guardados como si fueran contenido del paper; los que no razonan devuelven `400` si el parámetro les llega siquiera. No hay un valor por defecto bueno para los dos, así que vive en `GROQ_REASONING_EFFORT` (`config.py`), emparejado con `GROQ_MODEL`: vacío no manda el parámetro, `none` sí. Los dos extremos rotos aparecieron ejecutando el proyecto de verdad, uno en cada sprint; están documentados en [`ESTADO_PROYECTO_LEIA.md`](ESTADO_PROYECTO_LEIA.md) (secciones 2.4 y 3.5).
- **El prompt de sistema de `qa.py` prohíbe explícitamente responder fuera del contexto recuperado**, y devuelve `NO_CONTEXT_MESSAGE` sin llamar al LLM cuando no hay ningún chunk relevante — evita una llamada cara que se sabe de antemano que no puede responder bien. Es la primera capa de fiabilidad del proyecto; el Agente Verificador del Sprint 3 añadirá una segunda capa (comprobación explícita de que cada frase de una respuesta está respaldada por el texto fuente).
- **La bibliografía se etiqueta, no se borra**: el `Chunker` marca cada fragmento como `body` o `references`, y las búsquedas excluyen las referencias por defecto. Medido, ocupaban el 30% de los fragmentos recuperados y ninguna pregunta sobre el contenido se responde con la lista de referencias; filtrarlas subió el acierto de página del 69% al 77%. Se pueden consultar igualmente con `include_references=True`, que es lo que hace falta para preguntar de dónde sale un dato.
- **Las fuentes devueltas al usuario salen siempre de los chunks recuperados, nunca de lo que "dice" el LLM que citó** — así el usuario puede verificar independientemente de si el modelo referenció bien sus propias fuentes.
- **Se citan las páginas que contienen el dato, no la del fragmento mejor puntuado.** Una respuesta sintetiza varios fragmentos que pueden venir de páginas distintas; citar solo la primera mandaba al usuario a una página donde el dato no estaba. Ahora se comprueba en cuáles aparecen de verdad sus cifras y siglas, y se citan esas.
- **El Verificador no usa LLM, y no comprueba la página citada sino el paper entero.** Preguntarle a un modelo si otro modelo ha alucinado tendría el mismo problema que se quiere resolver. Y contrastar contra la página que el propio sistema eligió *porque* contenía el dato sería circular: la pregunta útil es si la cifra existe en alguna parte del documento. Distingue "no verificable" de "correcto": un verificador que grita sin motivo se acaba ignorando.

## Limitaciones conocidas

- **Agrupar los 9 campos en 3 llamadas cuesta recuperación en los campos
  concretos.** Se midió que agrupar no perdía cobertura, pero se midió sobre un
  solo paper y no generaliza. Contraejemplo medido: en DROID-SLAM el informe
  marca "código no reportado" cuando el enlace
  (`github.com/princeton-vl/droid-slam`) está en la página 1 — el recuperador
  no trae esa página **ni con `top_k=20`**, porque la pregunta del grupo mezcla
  cuatro campos a la vez y el vector resultante no se parece a ninguno. La
  misma pregunta suelta sí la encuentra. Es el coste, no medido hasta ahora, de
  haber pasado de 9 llamadas a 3.
- **El idioma de la respuesta no está fijado**: la misma pregunta sobre el
  mismo paper puede salir en inglés por el CLI y en español por la API. El
  `SYSTEM_PROMPT` no dice nada del idioma, y tocarlo movería la línea base ya
  medida sobre el dataset dorado.
- **El Verificador solo comprueba lo léxico**: cifras y siglas contra la página citada. No valida afirmaciones en prosa — eso es `faithfulness` de Ragas, que está montado (con nuestro propio Groq como juez) pero aún no ejecutado contra papers reales. Y cuando se ejecute, hay que leerlo sabiendo que el juez es el mismo modelo que genera la respuesta: sirve para comparar configuraciones, no como nota absoluta.
- La evaluación existe pero está a medias: hay línea base y experimentos, falta la puntuación semántica con Ragas y el Verificador. Hoy las respuestas se puntúan por página y por palabras clave, lo que detecta una respuesta errónea pero no verifica que sea completa.
- **La calidad del informe depende de la recuperación**: el RAG puede no traer la sección de método y el checklist lo marca como no reportado. Una ausencia puede ser del recuperador y no del paper.
- **La cita solo cubre lo que se puede comprobar léxicamente.** Las páginas que se citan son aquellas cuyo texto contiene las cifras y siglas del dato; una afirmación en prosa, sin nada contrastable, cae al criterio antiguo (el fragmento más relevante) y puede señalar de más.
- **El Agente Rigor decide `CUMPLE` vs `PARCIAL` por longitud de la respuesta**, una heurística sin validar más allá del primer paper real. La solución estable es salida estructurada validada (Sprint 5).
- **Cada operación dice lo que ha costado** en llamadas y tokens, al terminar. El tier gratuito de Groq tiene tres límites distintos: 200.000 tokens al día, 8.000 por minuto y 1.000 de salida por minuto. El cliente reintenta respetando `Retry-After` y acota la salida con `GROQ_MAX_TOKENS`, pero condiciona cuántos experimentos caben en un día y cómo se monta el CI.
- `--analyze` cuesta 3 llamadas al LLM por paper: los 9 campos se agrupan por afinidad en tres consultas. Se comprobó antes de hacerlo que agrupar no pierde recuperación (cobertura de páginas 12/13 en ambos casos).
- `SimplePDFParser` no detecta secciones reales, solo páginas — un `GrobidParser` con estructura real es una posible mejora futura, no implementada en este sprint.
- PDFs escaneados sin texto extraíble no están soportados; haría falta añadir OCR.
- **`--compare` compara reproducibilidad, no contenido.** Dice cuáles de los 8 criterios documenta cada paper, no cuál propone mejor método. La versión que ponía los campos en prosa lado a lado se probó y se retiró: en un terminal no caben dos resúmenes en paralelo.
- **La detección de contradicciones se descartó a conciencia**, no por falta de tiempo: no hay forma de medirla con lo que tenemos, y sería la única pieza del proyecto sin una medida detrás. El motivo completo está en `ESTADO_PROYECTO_LEIA.md`.

## Roadmap

| Sprint | Alcance | Estado |
|---|---|---|
| 1 | Pipeline RAG de extremo a extremo | Completo |
| 2 | Agentes Extractor, Rigor y Resumen con LangGraph | Completo |
| 3 | Agente Verificador, evals con QASPER + Ragas, CI | Completo |
| 4 | Multi-paper y comparación de reproducibilidad | Completo (Langfuse aplazado) |
| 5 | Guardrails (Pydantic, prompt injection), FastAPI, Docker, despliegue | Despliegue alojado descartado por coste (ver sección 15 de `ESTADO`) |
| 6 | Fine-tuning con LoRA (opcional) | No iniciado |

El alcance detallado de cada sprint, las decisiones de diseño y los bugs reales encontrados están en [`ESTADO_PROYECTO_LEIA.md`](ESTADO_PROYECTO_LEIA.md).
