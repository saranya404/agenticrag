import os
from dotenv import load_dotenv

load_dotenv()  # reads the .env file into environment variables

from pathlib import Path
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.5-flash-lite")

BASE_DIR = Path(__file__).resolve().parent.parent   # the backend/ folder
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_DIR = BASE_DIR / "data" / "chroma"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))