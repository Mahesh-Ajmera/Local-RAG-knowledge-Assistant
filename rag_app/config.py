"""Central configuration for the local RAG application."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Read optional environment variables from a .env file.
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(PROJECT_ROOT / "chroma_db")))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "company_knowledge")
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", str(PROJECT_ROOT / "data" / "documents")))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))

# Create required local folders if they do not already exist.
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
