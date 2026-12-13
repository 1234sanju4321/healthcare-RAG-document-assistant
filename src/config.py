"""Central configuration. All secrets come from environment variables / .env."""
import logging
import os

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))
# Cosine similarity cut-off (0-1). Chunks below it are treated as "not relevant".
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.25"))
MAX_FILE_MB = 25


def get_groq_api_key() -> str:
    """Read the API key from the environment (never hardcoded)."""
    return os.getenv("GROQ_API_KEY", "").strip()
