"""Central configuration. Everything is overridable via environment / .env."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).parent


def _e(key, default):
    return os.getenv(key, default)


# Paths
DATA_DIR = Path(_e("DATA_DIR", ROOT / "data" / "pdfs"))
STATE_DIR = Path(_e("STATE_DIR", ROOT / "data" / "state"))
STATE_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH = STATE_DIR / "manifest.json"

# Vector DB
QDRANT_URL = _e("QDRANT_URL", "http://localhost:6333")
QDRANT_PATH = _e("QDRANT_PATH", "")            # if set -> embedded local mode
COLLECTION = _e("COLLECTION", "pdf_chunks")
HNSW_M = int(_e("HNSW_M", "16"))
HNSW_EF_CONSTRUCT = int(_e("HNSW_EF_CONSTRUCT", "128"))
HNSW_EF_SEARCH = int(_e("HNSW_EF_SEARCH", "96"))

# Embeddings
EMBED_MODEL = _e("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = _e("QUERY_PREFIX", "Represent this sentence for searching relevant passages: ")
PASSAGE_PREFIX = _e("PASSAGE_PREFIX", "")
MAX_SEQ_LEN = int(_e("MAX_SEQ_LEN", "512"))
EMBED_BATCH = int(_e("EMBED_BATCH", "32"))
DEVICE = _e("DEVICE", "")                       # "", "cpu", "cuda", "mps"

# Chunking (deterministic)
CHUNK_TOKENS = int(_e("CHUNK_TOKENS", "500"))   # spec: 500-1000. bge-small caps at 512.
CHUNK_OVERLAP = float(_e("CHUNK_OVERLAP", "0.2"))  # spec: 10-30 %
MIN_CHUNK_TOKENS = int(_e("MIN_CHUNK_TOKENS", "25"))

# Extraction / OCR
OCR_ENABLED = _e("OCR_ENABLED", "1") == "1"
OCR_LANG = _e("OCR_LANG", "eng")
OCR_DPI = int(_e("OCR_DPI", "200"))
OCR_EMBEDDED_IMAGES = _e("OCR_EMBEDDED_IMAGES", "1") == "1"
OCR_IMAGE_MIN_FRAC = float(_e("OCR_IMAGE_MIN_FRAC", "0.15"))
MIN_NATIVE_CHARS = int(_e("MIN_NATIVE_CHARS", "40"))   # below this a page is treated as scanned
WORKERS = int(_e("WORKERS", str(max(1, (os.cpu_count() or 2) - 1))))

# Retrieval
RETRIEVE_K = int(_e("RETRIEVE_K", "20"))        # ANN candidates
TOP_K = int(_e("TOP_K", "5"))                   # chunks passed to the LLM
RERANK = _e("RERANK", "1") == "1"
RERANK_MODEL = _e("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_MAX_LEN = int(_e("RERANK_MAX_LEN", "384"))
RERANK_CANDIDATES = int(_e("RERANK_CANDIDATES", "12"))  # rerank only the best N ANN hits (latency)
MIN_VECTOR_SCORE = float(_e("MIN_VECTOR_SCORE", "0.30"))  # below -> "not found in documents"

# LLM (any OpenAI-compatible server: Ollama, vLLM, llama.cpp, Groq, ...)
LLM_BASE_URL = _e("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = _e("LLM_API_KEY", "ollama")
LLM_MODEL = _e("LLM_MODEL", "llama3.2:3b")
LLM_MAX_TOKENS = int(_e("LLM_MAX_TOKENS", "350"))
LLM_TEMPERATURE = float(_e("LLM_TEMPERATURE", "0.0"))
LATENCY_BUDGET_S = 5.0
