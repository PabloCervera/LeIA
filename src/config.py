"""Única fuente de verdad para la configuración del proyecto: credenciales,
modelo de LLM y rutas de datos, todas leídas del entorno o del `.env`.
Ningún otro módulo llama a `os.getenv` por su cuenta.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b")

# Esfuerzo de razonamiento por defecto del modelo. Va de la mano de GROQ_MODEL
# y por eso vive aquí, no repartido por los agentes:
#   - Modelo con razonamiento (Qwen): sin "none", la cadena de pensamiento
#     (<think>...</think>) viaja dentro de message.content y acaba guardada
#     como si fuera el dato extraído del paper.
#   - Modelo sin razonamiento (Llama): la API devuelve 400 si se manda el
#     parámetro siquiera, así que aquí se deja vacío.
# Vacío o sin definir -> no se manda el parámetro (ver GroqClient.chat).
GROQ_REASONING_EFFORT = os.environ.get("GROQ_REASONING_EFFORT") or None

# Tope de tokens de salida por respuesta. Sin fijarlo, la API asume el máximo
# del modelo (2048) y el tier gratuito rechaza la petición entera: limita a
# 1.000 tokens de salida por minuto y mira el tamaño *esperado*, no el real.
# No es un límite que se pueda sortear reintentando. 800 sobra para responder
# a un campo de un paper; si algún día hiciera falta más, es una variable.
GROQ_MAX_TOKENS = int(os.environ.get("GROQ_MAX_TOKENS", "800"))

# Raíz del proyecto: src/config.py -> src/ -> raíz
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Carpeta donde Chroma persiste la base de datos vectorial (no se versiona en git).
CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", PROJECT_ROOT / "data" / "chroma"))
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Carpeta donde se guarda el resultado del Extractor, para que comparar papers
# no obligue a reextraerlos. Tampoco se versiona: se regenera con --analyze.
EXTRACTIONS_DIR = Path(os.environ.get("EXTRACTIONS_DIR", PROJECT_ROOT / "data" / "extractions"))
EXTRACTIONS_DIR.mkdir(parents=True, exist_ok=True)
