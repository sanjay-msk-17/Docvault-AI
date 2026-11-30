import os
from pathlib import Path

# Base project directory (D:\GEN AI 2)
BASE_DIR = Path(__file__).resolve().parent

# Storage paths (on D: drive)
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Ollama Models & Connection
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Document Chunking Hyperparameters (Optimized for 3B context & 8GB RAM)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# Retrieval Parameters
RETRIEVER_TOP_K = 4
