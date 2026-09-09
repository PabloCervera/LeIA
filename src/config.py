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
GROQ_MODEL = _env("GROQ_MODEL", "qwen/qwen3.6-27b")

# Esfuerzo de razonamiento por defecto del modelo. Va de la mano de GROQ_MODEL
# y por eso vive aquí, no repartido por los agentes:
#   - Modelo con razonamiento (Qwen): sin "none", la cadena de pensamiento
#     (<think>...</think>) viaja dentro de message.content y acaba guardada
#     como si fuera el dato extraído del paper.
#   - Modelo sin razonamiento (Llama): la API devuelve 400 si se manda el
#     parámetro siquiera, así que aquí se deja vacío.
# Vacío o sin definir -> no se manda el parámetro (ver GroqClient.chat).
GROQ_REASONING_EFFORT = _env("GROQ_REASONING_EFFORT") or None

# Tope de tokens de salida por respuesta. Sin fijarlo, la API asume el máximo
# del modelo (2048) y el tier gratuito rechaza la petición entera: limita a
# 1.000 tokens de salida por minuto y mira el tamaño *esperado*, no el real.
# No es un límite que se pueda sortear reintentando. 800 sobra para responder
# a un campo de un paper; si algún día hiciera falta más, es una variable.
GROQ_MAX_TOKENS = int(_env("GROQ_MAX_TOKENS", "800"))

# Raíz del proyecto: src/config.py -> src/ -> raíz
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Carpeta donde Chroma persiste la base de datos vectorial (no se versiona en git).
CHROMA_DIR = Path(_env("CHROMA_DIR") or PROJECT_ROOT / "data" / "chroma")
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Carpeta donde se guarda el resultado del Extractor, para que comparar papers
# no obligue a reextraerlos. Tampoco se versiona: se regenera con --analyze.
EXTRACTIONS_DIR = Path(_env("EXTRACTIONS_DIR") or PROJECT_ROOT / "data" / "extractions")
EXTRACTIONS_DIR.mkdir(parents=True, exist_ok=True)
