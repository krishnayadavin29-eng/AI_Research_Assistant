import hashlib
import os
import re
from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
LLM_MODEL: str = os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite")
LLM_TEMPERATURE: float = 0.2
LLM_MAX_TOKENS: int = 2048

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K_VECTOR: int = 6
TOP_K_BM25: int = 6
TOP_K_FINAL: int = 4          # after re-ranking
HYBRID_ALPHA: float = 0.5     # 0 = BM25 only, 1 = vector only

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR: str = os.path.join(os.path.dirname(__file__), "data", "papers")
# Never attach a new embedding model to vectors from the old unversioned index.
LEGACY_VECTOR_STORE_PATH: str = os.path.join(os.path.dirname(__file__), "data", "faiss_index")


def vector_store_path_for_model(model: str) -> str:
    """Use an isolated sibling directory for each exact embedding model ID."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", model).strip("-")[:80]
    fingerprint = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
    return f"{LEGACY_VECTOR_STORE_PATH}-{slug}-{fingerprint}"


VECTOR_STORE_PATH: str = vector_store_path_for_model(EMBEDDING_MODEL)
