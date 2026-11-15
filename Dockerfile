# Imagen de LeIA: el RAG completo, con el modelo de embeddings ya dentro para
# que el primer arranque no dependa de descargar nada.
FROM python:3.12-slim

# HF_HOME fija dónde queda el modelo de embeddings descargado en el paso de
# abajo. Sin esto, sentence-transformers lo guarda en el home del usuario, y al
# cambiar de usuario o de volumen dejaría de encontrarlo y volvería a bajarlo.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/modelos \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Las dependencias van antes que el código para que editar un .py no invalide
# la capa de instalación, que es la que tarda minutos.
COPY requirements.txt requirements-ui.txt requirements-api.txt ./

# torch se instala aparte y desde el índice de CPU a propósito. En Linux, pip
# resuelve torch a la build con CUDA -- unos 2,5 GB de librerías de GPU que este
# proyecto no usa jamás: los embeddings son de un modelo pequeño y el LLM está
# en la API de Groq. Instalarlo primero hace que sentence-transformers lo
# encuentre ya satisfecho y no arrastre la variante pesada.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt -r requirements-ui.txt -r requirements-api.txt

# El modelo de embeddings se hornea en la imagen. Si no, el primer arranque de
# cada contenedor se va a descargar 130 MB de Hugging Face: lento, y sobre todo
# dependiente de tener red y de que el Hub responda. Una imagen que solo
# funciona con internet no es una imagen reproducible.
#
# Con reintentos porque esa misma dependencia le tocó al build: el Hub sirvió
# los ficheros pequeños y falló al traer los pesos por su backend de ficheros
# grandes (Xet, `us.aws.cdn.hf.co/xorbs/...`), tumbando dos construcciones
# seguidas de una capa que el día antes había funcionado. Tres intentos con
# pausa convierten un corte pasajero en un build algo más lento en vez de en un
# build roto.
RUN for intento in 1 2 3; do \
      python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')" && break; \
      echo "Descarga del modelo fallida (intento $intento de 3); reintentando en 15 s"; \
      sleep 15; \
    done; \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY src/ ./src/
COPY evals/ ./evals/
COPY app.py README.md ./

# Usuario sin privilegios. El directorio de datos se crea y se le cede aquí
# porque `src/config.py` lo crea al importarse: si no pudiera escribir, el
# contenedor fallaría antes de ejecutar una sola línea útil.
RUN useradd --create-home --uid 1000 leia \
 && mkdir -p /app/data \
 && chown -R leia:leia /app/data

# NO hay `USER leia`: el contenedor arranca como root solo para que el
# entrypoint corrija el propietario del volumen y ceda el proceso a `leia`
# (ver docker-entrypoint.sh). Un volumen de Fly.io se monta como root, y sin
# esto Chroma no podría escribir en él. El servicio corre sin privilegios igual.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
ENTRYPOINT ["docker-entrypoint.sh"]

EXPOSE 8501

# La comprobación mira dos cosas, no una. El endpoint de Streamlit solo dice
# que su servidor está en pie: con la aplicación rota por un error de importación
# sigue devolviendo 200, y el contenedor se marcaba `healthy` mientras la página
# enseñaba un traceback. Comprobado en vivo -- así se descubrió el fallo de las
# variables de entorno vacías. Importar `src.pipeline` recorre config, agentes,
# RAG y store, que es donde ese tipo de error aparece.
#
# Va con `runuser -u leia` y no como `python -c` a secas: el contenedor arranca
# como root (ver el entrypoint), y Docker ejecuta el healthcheck con el usuario
# por defecto de la imagen. Importar `src.pipeline` importa `src.config`, que
# crea los directorios de datos con mkdir; hecho como root, los dejaba con
# propietario root y la app no podía abrir Chroma (`unable to open database
# file`). Lo destapó verificar la imagen con un volumen propiedad de root.
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD ["runuser", "-u", "leia", "--", "python", "-c", "import urllib.request, src.pipeline; urllib.request.urlopen('http://localhost:8501/_stcore/health')"]

# Por defecto la interfaz web. La misma imagen sirve la API (ver el servicio
# `api` del compose) y el CLI, sobreescribiendo el comando:
#   docker compose run --rm leia python -m src.ingest_cli --list
#
# --server.maxUploadSize=30: Streamlit admite 200 MB por defecto, y en una
# máquina de 1 GB (la app ya ocupa ~550 MB con el modelo cargado) un PDF así la
# tumba. 30 MB es el mismo tope que la API (MAX_PDF_BYTES en src/api/main.py).
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.maxUploadSize=30"]
