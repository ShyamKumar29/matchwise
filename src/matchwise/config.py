"""All settings come from environment variables (or a local .env file)."""

import os

from dotenv import load_dotenv

load_dotenv()

# strip(): values pasted into a host's dashboard often carry a trailing newline.
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://matchwise:matchwise@localhost:5433/matchwise").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()

# Groq rate limits are per model, so parsing and matching use different models.
MODEL_PARSE = os.getenv("MODEL_PARSE", "openai/gpt-oss-20b")
MODEL_MATCH = os.getenv("MODEL_MATCH", "openai/gpt-oss-120b")
MODEL_CHAT = os.getenv("MODEL_CHAT", "openai/gpt-oss-120b")

PARSE_LIMIT = int(os.getenv("PARSE_LIMIT", "150"))  # LLM job parses per run (free-tier budget)
MATCHES_PER_DAY = int(os.getenv("MATCHES_PER_DAY", "5"))
CANDIDATES_TO_JUDGE = int(os.getenv("CANDIDATES_TO_JUDGE", "8"))
MIN_FIT = int(os.getenv("MIN_FIT", "6"))  # below this score a job is not sent ("quiet morning")
MAX_JOB_AGE_DAYS = int(os.getenv("MAX_JOB_AGE_DAYS", "60"))
COMPANIES_FILE = os.getenv("COMPANIES_FILE", "companies.csv")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dimensions, runs locally, free
EMBED_CACHE_DIR = os.getenv("EMBED_CACHE_DIR", ".cache/fastembed")

# Webhook mode on a host (Render sets RENDER_EXTERNAL_URL itself); polling mode otherwise.
WEBHOOK_URL = os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL", "")
PORT = int(os.getenv("PORT", "8080"))


def require(name: str, value: str) -> str:
    if not value:
        raise SystemExit(f"Missing {name}. Put it in .env (see .env.example) or in your host's environment.")
    return value
