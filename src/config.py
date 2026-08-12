import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.6-27b")

# Raíz del proyecto: src/config.py -> src/ -> raíz
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Carpeta donde Chroma persiste la base de datos vectorial (no se versiona en git).
CHROMA_DIR = Path(os.environ.get("CHROMA_DIR", PROJECT_ROOT / "data" / "chroma"))
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
