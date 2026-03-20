import os
from pathlib import Path

# Paths
TRANSCRIPTS_DIR = Path(os.environ.get("TRANSCRIPTS_DIR", Path.cwd() / "transcripts"))

# Qdrant
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "transcripts"

# Embedding model
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
EMBEDDING_DIM = 1024

# Chunking
MAX_CHUNK_TOKENS = 1500
OVERLAP_TURNS = 3
TOKEN_ESTIMATE_DIVISOR = 4  # len(text) // 4 ≈ tokens
