# LeIA

> Un **LE**ctor con **IA**: asistente para revisión de literatura científica, con RAG citado a nivel de página. Segundo proyecto de portfolio, complementario a [VigIA](../vigia).

**Estado actual: Sprint 1 completo.** Pipeline de RAG funcionando de extremo a extremo — ingesta de un PDF, chunking, embeddings, indexado en una base vectorial y preguntas en lenguaje natural con respuesta basada únicamente en el contenido del paper, citando la página de cada fuente usada. Los agentes (Extractor, Rigor, Comparador, Verificador), la evaluación contra QASPER y la observabilidad llegan en los sprints siguientes — ver [Roadmap](#roadmap).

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
│   ├── config.py              # GROQ_API_KEY, GROQ_MODEL, etc. — única fuente de verdad
│   └── ingest_cli.py           # CLI: ingesta end-to-end + modo pregunta
├── tests/                       # pytest — todos offline (FakeEmbedder, FakeLLM, FakeStore)
├── docs/
│   └── ROADMAP.md               # Detalle de los sprints 2-6
├── requirements.txt
├── pytest.ini
├── .env.example
└── README.md
```

---

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # y rellena GROQ_API_KEY
```

`SentenceTransformerEmbedder` descarga el modelo de embeddings (open-source, gratuito) la primera vez que se usa — necesita conexión a internet solo en ese momento, no en llamadas posteriores.

## Uso

```bash
# Ingestar un PDF local
python -m src.ingest_cli --pdf ruta/al/paper.pdf --paper-id mi-paper

# Preguntar sobre un paper ya ingestado
python -m src.ingest_cli --ask "¿Cuál es la metodología?" --paper-id mi-paper

# Sin argumentos, muestra la ayuda
python -m src.ingest_cli
```

## Tests

```bash
pytest -v
```

Todos los tests son offline por diseño: ninguno depende de red, de una API key real, ni de tener el modelo de embeddings descargado.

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
- **`reasoning_effort="none"` por defecto** en `GroqClient.chat`: heredado de VigIA — los modelos con razonamiento gastan presupuesto de salida en bloques `<think>` que degradan una tarea de RAG que solo necesita una respuesta directa. Si el modelo configurado no tiene razonamiento, el parámetro es inocuo.
- **El prompt de sistema de `qa.py` prohíbe explícitamente responder fuera del contexto recuperado**, y devuelve `NO_CONTEXT_MESSAGE` sin llamar al LLM cuando no hay ningún chunk relevante — evita una llamada cara que se sabe de antemano que no puede responder bien. Es la primera capa de fiabilidad del proyecto; el Agente Verificador del Sprint 3 añadirá una segunda capa (comprobación explícita de que cada frase de una respuesta está respaldada por el texto fuente).
- **Las fuentes devueltas al usuario salen siempre de los chunks recuperados, nunca de lo que "dice" el LLM que citó** — así el usuario puede verificar independientemente de si el modelo referenció bien sus propias fuentes.

## Limitaciones conocidas (Sprint 1)

- Sin agentes todavía: es un RAG directo, sin Extractor, Rigor, Comparador ni Verificador — llegan en los Sprints 2-4 (ver [`docs/ROADMAP.md`](docs/ROADMAP.md)).
- Sin evaluación automatizada todavía (Sprint 3, contra un subconjunto de QASPER).
- `SimplePDFParser` no detecta secciones reales, solo páginas — un `GrobidParser` con estructura real es una posible mejora futura, no implementada en este sprint.
- PDFs escaneados sin texto extraíble no están soportados; haría falta añadir OCR.
- Un único paper por consulta — el modo multi-paper (comparación entre varios documentos) llega en el Sprint 4.

## Roadmap

Ver [`docs/ROADMAP.md`](docs/ROADMAP.md) para el detalle completo de los Sprints 2 a 6 (agentes con LangGraph, evaluación con Ragas + QASPER, observabilidad con Langfuse, guardrails, API y despliegue, y fine-tuning opcional con LoRA).
