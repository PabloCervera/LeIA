# LeIA

> Un **LE**ctor con **IA**: asistente para revisión de literatura científica. Le das un PDF, le preguntas, y cada respuesta señala **la página de la que sale**.

LeIA no se limita a contestar: te dice dónde mirar para comprobarlo, y además revisa si el paper documenta lo necesario para reproducirlo.

## Qué hace

1. **Pregunta a un paper, a varios o a toda tu biblioteca.** La respuesta se basa solo en el contenido del PDF y cita la página exacta de cada fuente.
2. **Informe de reproducibilidad** (`--analyze`): extrae metodología, datasets, métricas, resultados e hiperparámetros, y los evalúa contra un subconjunto del *ML Reproducibility Checklist*, con las páginas citadas.
3. **Verificador sin LLM**: contrasta cada cifra y sigla del informe con el texto del paper antes de enseñarla. En DROID-SLAM cazó una métrica (`NRPE`) que el modelo se había inventado.
4. **Comparación** de varios papers ya analizados, sin gastar más llamadas al modelo.

```text
REPRODUCIBILIDAD

  + Metodología ...... The paper proposes a single-view self-supervised…  [págs. 2, 5, 8]
  + Dataset .......... The paper evaluates on a synthetic dataset, C3VD…  [págs. 6, 7]
  - Código ........... No se encontró información en el paper para este ítem.
  + Métricas ......... Depth evaluation uses MAE, MedAE, RMSE, RMSElog…  [pág. 6]

  5 de 8 criterios cumplidos
  Verificación: 5 de 6 datos contrastados contra su página, sin discrepancias
```

## Qué está medido

- **Acierto de página del 85%** sobre un dataset dorado anotado a mano (77% con `top_k=5`; se eligió 8 midiendo).
- Filtrar la bibliografía de la búsqueda subió el acierto de página del 69% al 77%.
- Suite de **429 tests**, todos offline: no necesitan red ni clave.

## Probarlo en 5 minutos

Necesitas [Docker](https://www.docker.com/products/docker-desktop/) y una clave gratuita de Groq: <https://console.groq.com/keys>.

```bash
git clone <url-del-repositorio>
cd LeIA
cp .env.example .env      # en Windows: copy .env.example .env
```

Abre `.env` y pega tu clave en `GROQ_API_KEY=`. El resto de variables tiene valores por defecto que funcionan. Después:

```bash
docker compose up
```

La primera vez construye la imagen (tarda varios minutos: instala `torch` y trae dentro el modelo de embeddings). Cuando termine:

- **Interfaz web:** <http://localhost:8501>. En *Biblioteca* sube un PDF; en *Preguntar* hazle una pregunta; en *Informe* pulsa *Analizar*.
- **API:** <http://localhost:8000/docs>.

Un análisis cuesta unos 8.000 tokens y el tier gratuito de Groq permite 200.000 al día, así que da para probarlo de sobra.

> Si vas a exponer la interfaz fuera de tu equipo, define `LEIA_ACCESS_PASSWORD` en `.env`: pide una contraseña antes de cargar nada. Sin ella, cualquiera con la URL gasta tu cuota de Groq.

### Sin Docker

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-ui.txt
cp .env.example .env             # y rellena GROQ_API_KEY
streamlit run app.py
```

La primera ejecución descarga el modelo de embeddings (~130 MB). Para la API, `pip install -r requirements-api.txt` y `uvicorn src.api.main:app`.

### Desde la terminal

```bash
python -m src.ingest_cli --pdf paper.pdf --paper-id mi-paper
python -m src.ingest_cli --ask "¿Qué datasets usa?" --paper-id mi-paper
python -m src.ingest_cli --analyze --paper-id mi-paper
python -m src.ingest_cli --compare paper-a paper-b
```

Con Docker, antepón `docker compose run --rm leia` a cada comando; para `--pdf`, monta antes la carpeta del PDF:

```bash
docker compose run --rm -v "$PWD:/work" leia python -m src.ingest_cli --pdf /work/paper.pdf
```

## Límites que conviene conocer

- **Depende del tier gratuito de Groq**: tiene topes por minuto y por día, y Groq retira modelos sin avisar (el síntoma es un 404 que no los nombra).
- **Solo PDFs con texto.** Los escaneados no se leen: no hay OCR.
- **El Verificador solo comprueba cifras y siglas**, no afirmaciones en prosa.
- **El informe depende de la recuperación.** Si el buscador no trae la sección adecuada, un dato presente puede salir como "no reportado". Con el enlace al código se corrigió; con otros campos puede pasar.
- Los valores del informe salen en el idioma del paper (normalmente inglés) aunque la interfaz esté en español.

## Más información

Las decisiones de diseño, las mediciones y los bugs encontrados, con su causa raíz, están en [`ESTADO_PROYECTO_LEIA.md`](ESTADO_PROYECTO_LEIA.md).

## Licencia

[MIT](LICENSE).
