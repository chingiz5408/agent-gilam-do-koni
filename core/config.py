import os
from dotenv import load_dotenv

load_dotenv()

# Anthropic
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = os.getenv("MODEL", "claude-opus-4-7")

# Embedding
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-mpnet-base-v2")
EMBEDDING_MODEL_LIGHT = os.getenv("EMBEDDING_MODEL_LIGHT", "all-MiniLM-L6-v2")

# PostgreSQL
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", 5432))
POSTGRES_DB = os.getenv("POSTGRES_DB", "sag_gilam")
POSTGRES_USER = os.getenv("POSTGRES_USER", "agent")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "secret")

# Redis
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))

# STT
STT_URL = os.getenv("STT_URL", "https://service.muxlisa.uz/api/v2/stt")
STT_API_KEY = os.getenv("STT_API_KEY")

# Qdrant
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "products")
FAQ_COLLECTION = os.getenv("FAQ_COLLECTION", "faq")
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", 768))
LIGHT_VECTOR_SIZE = int(os.getenv("LIGHT_VECTOR_SIZE", 384))

# Startup validation
_required_vars = {
    "ANTHROPIC_API_KEY": ANTHROPIC_API_KEY,
    "STT_API_KEY": STT_API_KEY,
}
for name, val in _required_vars.items():
    if not val:
        raise ValueError(f"{name} muhit oʻzgaruvchisi .env faylida koʻrsatilmagan!")
