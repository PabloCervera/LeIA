# LeIA

[![tests](https://github.com/PabloCervera/LeIA/actions/workflows/tests.yml/badge.svg)](https://github.com/PabloCervera/LeIA/actions/workflows/tests.yml)

> Un **LE**ctor con **IA**: asistente para revisión de literatura científica. Le das un PDF, le preguntas, y la respuesta te dice **en qué fragmentos y páginas se apoya**.

LeIA no se limita a contestar: te dice dónde mirar para comprobarlo, y además revisa si el paper documenta lo necesario para reproducirlo.

## Qué hace

1. **Pregunta a un paper, a varios o a toda tu biblioteca.** La respuesta se basa solo en el contenido del PDF. Enseña como fuentes los fragmentos en los que se apoya (los que el modelo cita o los que contienen sus cifras) y, aparte, los demás que consultó.
2. **Informe de reproducibilidad** (`--analyze`): extrae metodología, datasets, métricas, resultados e hiperparámetros, y los evalúa contra un subconjunto del *ML Reproducibility Checklist*. Cada dato se marca como reportado, negado expresamente por el paper ("el código no se publicará") o ausente; solo lo reportado cuenta como cumplido.
3. **Verificador sin LLM**: contrasta las cifras y siglas del informe con el texto del paper. Marca como *sospechoso* lo que no aparece en ninguna parte y como *dudoso* lo que aparece pero no se puede confirmar (una cifra que solo está dentro de otra, una métrica sin su valor al lado). En DROID-SLAM cazó una métrica (`NRPE`) que el modelo se había inventado.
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

La pestaña *Comparar* enfrenta el checklist de reproducibilidad de varios papers ya analizados (sin gastar llamadas al modelo):

![Comparación de reproducibilidad entre dos papers](docs/img/comparar.jpg)

## Qué está medido

Cada cifra lleva su muestra, un intervalo de confianza del 95% cuando es pequeña, y algo con lo que compararla. "Acierto de recuperación" significa que **alguno** de los 8 fragmentos recuperados es de una sección o página correcta: mide si el buscador trae el sitio adecuado, no si las citas que ves son todas correctas.

| Métrica | Resultado | Referencia | Muestra |
|---|---|---|---|
| Recuperación: alguna sección correcta entre 8 fragmentos | **86,0%** [79–91%] | 79,4% con 5 fragmentos; 63,2% con 3 | 136 preguntas, 50 papers (QASPER; ahí la "página" es una sección) |
| Recuperación: alguna página correcta entre 8 fragmentos | 85% [58–96%] (11 de 13) | ~52% eligiendo páginas al azar | 13 preguntas, **1 paper** de 11 páginas |
| Precisión de las citas: fuentes mostradas que son de una página correcta | 62% (40 de 65) | 38% mostrando los 8 fragmentos (64 de 168) | 21 respuestas, 1 paper |
| Preguntas superadas de extremo a extremo | 12-13 de 16 | el LLM no es determinista: dos ejecuciones dieron 12 y 13 | 16 preguntas, 1 paper |
| Se abstiene cuando el paper no tiene la respuesta | 6 de 9 [35–88%] | las 3 respuestas erróneas citan contenido real del paper, no inventado | 9 preguntas sin respuesta de QASPER |
| Verificador: detecta cifras falsas inyectadas | 78% (42 de 54) | 30% con el Verificador anterior | 54 falsificaciones de 5 tipos sobre 10 informes reales |
| Verificador: avisos sobre datos correctos | 12% (6 de 51) | 2% con el anterior | 51 afirmaciones correctas. De los 6, 2 eran errores reales (una cifra ausente del paper, otra redondeada) y 4 salen de tablas que el PDF no conserva |
| Filtrar la bibliografía de la búsqueda | acierto de página 69% → 77% | — | 13 preguntas, 1 paper |

Lo que no dice la tabla: la muestra con la que se ajustó (1 paper) es pequeña, y los intervalos se solapan: pasar de 11 a 12 casos superados es **una sola pregunta**. El Verificador no detecta, por la naturaleza de la comparación, una cifra equivocada que sí existe en otro sitio del paper (la detecta el 21%, y solo si lleva una sigla al lado). Detalle y limitaciones, en [`ESTADO_PROYECTO_LEIA.md`](ESTADO_PROYECTO_LEIA.md).

Los tests (más de 600) son offline: no necesitan red ni clave. `python -m src.doctor` comprueba contra el proveedor real lo que ellos no pueden ver (que el modelo configurado exista, que el modo JSON funcione). El estado de ambos lo muestra la insignia de CI de arriba.

## Probarlo en 5 minutos

Necesitas [Docker](https://www.docker.com/products/docker-desktop/) y una clave gratuita de Groq: <https://console.groq.com/keys>.

```bash
git clone https://github.com/PabloCervera/LeIA.git
cd LeIA
cp .env.example .env      # en Windows: copy .env.example .env
```

Abre `.env` y pega tu clave en `GROQ_API_KEY=`. El resto de variables tiene valores por defecto que funcionan. Después:

```bash
docker compose up
```

La primera vez construye la imagen (tarda varios minutos: instala `torch` y trae dentro el modelo de embeddings). Cuando termine:

- **Interfaz web:** <http://localhost:8501>. En *Biblioteca* sube un PDF; en *Preguntar* hazle una pregunta; en *Informe* pulsa *Analizar*.
- **API:** <http://localhost:8000/docs>. Ocho endpoints, entre ellos `DELETE /papers/{id}` para borrar un paper y su extracción guardada.

Un análisis cuesta unos 8.000 tokens y el tier gratuito de Groq permite 200.000 al día, así que da para probarlo de sobra.

> Si vas a exponer algo fuera de tu equipo, define `LEIA_ACCESS_PASSWORD` (protege la interfaz) y `LEIA_API_KEY` (protege la API, cabecera `X-API-Key`) en `.env`. Son servicios distintos en puertos distintos, y sin ellas cualquiera con la URL gasta tu cuota de Groq.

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

Para comprobar que tu clave y tu modelo funcionan contra Groq (gasta ~1.400 tokens; `--sin-llm` no gasta ninguno):

```bash
python -m src.doctor
```

Con Docker, antepón `docker compose run --rm leia` a cada comando; para `--pdf`, monta antes la carpeta del PDF:

```bash
docker compose run --rm -v "$PWD:/work" leia python -m src.ingest_cli --pdf /work/paper.pdf
```

## Límites que conviene conocer

- **Depende del tier gratuito de Groq**: tiene topes por minuto y por día, y Groq retira modelos sin avisar (el síntoma es un 404 que no los nombra).
- **Solo PDFs con texto.** Los escaneados no se leen: no hay OCR.
- **El Verificador solo comprueba cifras y siglas**, no afirmaciones en prosa. Y no puede detectar una cifra equivocada que existe en otro sitio del paper, salvo que lleve una sigla al lado. Un aviso *dudoso* puede ser un fallo del PDF y no del modelo (las tablas pegan las cifras o separan los nombres de los valores).
- **El informe depende de la recuperación.** Si el buscador no trae la sección adecuada, un dato presente puede salir como "no reportado". Con el enlace al código se corrigió; con otros campos puede pasar.
- **Las citas se calculan sobre lo que el modelo escribe**: el 62% de las fuentes que se muestran son de una página correcta, no el 100%. Si la respuesta no cita nada ni lleva cifras, se enseñan todos los fragmentos.
- Los valores del informe salen en el idioma del paper (normalmente inglés) aunque la interfaz esté en español.

## Más información

Las decisiones de diseño, las mediciones y los bugs encontrados, con su causa raíz, están en [`ESTADO_PROYECTO_LEIA.md`](ESTADO_PROYECTO_LEIA.md).

## Licencia

[MIT](LICENSE).
