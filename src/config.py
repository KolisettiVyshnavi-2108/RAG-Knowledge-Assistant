
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
VECTORSTORE_DIR = BASE_DIR / "vectorstore_live"

# Document chunking settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval settings
TOP_K = 5

# Cohere configuration
COHERE_EMBED_MODEL = "embed-v4.0"
COHERE_CHAT_MODEL = "command-a-03-2025"
COHERE_RERANK_MODEL = "rerank-v5.0-pro"
