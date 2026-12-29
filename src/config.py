"""Única fuente de verdad para la configuración del proyecto: credenciales,
modelo de LLM y rutas de datos, todas leídas del entorno o del `.env`.
Ningún otro módulo llama a `os.getenv` por su cuenta.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(nombre: str, por_defecto: str = "") -> str:
    """Lee una variable de entorno tratando la cadena vacía como si no estuviera.

    `os.environ.get(nombre, defecto)` solo aplica el defecto cuando la clave no
    existe, y una variable definida a "" sí existe. Eso no es un caso rebuscado:
    es lo normal en contenedores. `docker compose` con `${VAR:-}` entrega cadena
    vacía cuando el anfitrión no define la variable, y ahí `int("")` reventaba al
    importar este módulo -- el CLI entero moría antes de la primera línea útil.

    Encontrado al contenerizar el proyecto. Afectaba a las seis variables, no
    solo a la numérica: con CHROMA_DIR="" la ruta se resolvía a `Path(".")` y la
    base vectorial se habría escrito en el directorio de trabajo sin avisar, que
    es el mismo fallo pero silencioso.

    También se quitan las comillas que envuelvan el valor, porque no todos los
    lectores de `.env` las interpretan igual: `python-dotenv` y el `env_file` de
    `docker compose` sí las quitan, pero `docker run --env-file` no. Con un
    `.env` que escriba GROQ_API_KEY="gsk_...", ese camino entrega la clave con
    las comillas dentro y la autenticación falla con un error que no menciona
    las comillas por ningún lado. Comprobado con los dos comandos.
    """
    valor = (os.environ.get(nombre) or "").strip()
    if len(valor) >= 2 and valor[0] == valor[-1] and valor[0] in ("'", '"'):
        valor = valor[1:-1].strip()
    return valor or por_defecto


GROQ_API_KEY = _env("GROQ_API_KEY") or None
# El valor por defecto caducó una vez (`qwen/qwen3.6-27b`, retirado por Groq
# entre dos sesiones) y quien clonara el repo sin definir GROQ_MODEL se
# encontraba un 404 que no menciona el modelo por ningún lado. Se apunta al
# modelo con el que está verificado el proyecto, pero el defecto sigue siendo
# lo primero que mirar cuando la API empiece a devolver 404 sin haber tocado
# nada: lo externo caduca solo. `--list` de modelos vivos:
#   python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"
GROQ_MODEL = _env("GROQ_MODEL", "openai/gpt-oss-120b")

# Esfuerzo de razonamiento del modelo. Va de la mano de GROQ_MODEL y por eso
# vive aquí, no repartido por los agentes. Los tres casos son incompatibles
# entre sí, y por eso no hay un valor por defecto bueno:
#   - Qwen: hay que mandar "none". Sin él, la cadena de pensamiento
#     (<think>...</think>) viaja dentro de message.content y acaba guardada
#     como si fuera el dato extraído del paper.
#   - Llama (sin razonamiento): la API devuelve 400 si se manda el parámetro
#     siquiera, así que se deja vacío.
#   - gpt-oss: razona siempre y NO acepta "none" -- devuelve
#     `400: reasoning_effort must be one of low, medium, or high`. Su
#     razonamiento viaja en un campo aparte (`message.reasoning`), no dentro
#     del contenido, así que no contamina la extracción y se deja vacío.
#     Lo que sí hace es gastar presupuesto de salida: ver GROQ_MAX_TOKENS.
# Vacío o sin definir -> no se manda el parámetro (ver GroqClient.chat).
GROQ_REASONING_EFFORT = _env("GROQ_REASONING_EFFORT") or None

# Tope de tokens de salida por respuesta. Sin fijarlo, la API asume el máximo
# del modelo y el tier gratuito rechaza la petición entera: mira el tamaño
# *esperado*, no el real. No es un límite que se pueda sortear reintentando.
#
# Estuvo en 800, medido con un modelo que no razonaba. Con uno que sí
# (gpt-oss-120b) ese número dejó `--analyze` inservible, y de la peor manera:
# los tokens de razonamiento cuentan contra este tope, así que el modelo se
# quedaba sin presupuesto ANTES de emitir el JSON, devolvía una generación
# vacía y la API respondía `400 json_validate_failed`. El error no menciona
# los tokens por ningún lado -- habla de JSON, y uno se va a mirar el prompt.
#
# Medido sobre el paper de pruebas, por grupo del Extractor:
#   planteamiento     232 tokens      reproducibilidad  516-636 tokens
#   experimentos      1.196-1.544 tokens   <- el que reventaba
# Con 800, el grupo `experimentos` falla 2 de 2 intentos; con 2.000, los tres
# grupos pasan 6 de 6. El margen sobre 1.544 es deliberado: el gasto depende
# del paper, y quedarse corto no degrada la respuesta, la anula entera.
GROQ_MAX_TOKENS = int(_env("GROQ_MAX_TOKENS", "2000"))

# Contraseña de acceso a la interfaz web. Vacía = interfaz abierta, que es lo
# que se quiere en local. Solo se define al desplegar en una URL pública, donde
# GROQ_API_KEY vive en el servidor y cualquiera que llegue gastaría tu cuota.
# Ver src/security/access.py.
ACCESS_PASSWORD = _env("LEIA_ACCESS_PASSWORD") or None

# Clave de la API HTTP. Vacía = API abierta, que es lo que se quiere en local.
# La contraseña de la interfaz (LEIA_ACCESS_PASSWORD) NO protege la API: son dos
# servicios en dos puertos, y la API gasta la misma cuota de Groq. Cualquiera con
# acceso al puerto 8000 podía lanzar análisis. Se envía en la cabecera
# `X-API-Key`. Ver src/api/main.py.
API_KEY = _env("LEIA_API_KEY") or None

# Raíz del proyecto: src/config.py -> src/ -> raíz
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Carpeta donde Chroma persiste la base de datos vectorial (no se versiona en git).
CHROMA_DIR = Path(_env("CHROMA_DIR") or PROJECT_ROOT / "data" / "chroma")
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Carpeta donde se guarda el resultado del Extractor, para que comparar papers
# no obligue a reextraerlos. Tampoco se versiona: se regenera con --analyze.
EXTRACTIONS_DIR = Path(_env("EXTRACTIONS_DIR") or PROJECT_ROOT / "data" / "extractions")
EXTRACTIONS_DIR.mkdir(parents=True, exist_ok=True)
