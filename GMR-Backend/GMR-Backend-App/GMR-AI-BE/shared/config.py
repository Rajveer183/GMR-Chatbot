"""Runtime configuration, read once from the environment / .env file."""

from __future__ import annotations

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # dotenv is optional
    pass


def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- Storage ---------------------------------------------------------------
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
UPLOAD_DIR = os.path.join(OUTPUT_DIR, "uploads")
SESSION_STORE_PATH = os.path.join(OUTPUT_DIR, "chat_sessions.json")

# --- Groq (text-to-speech only) ---------------------------------------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

GROQ_TTS_MODEL = os.environ.get("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english").strip()
GROQ_TTS_VOICE = os.environ.get("GROQ_TTS_VOICE", "hannah").strip()
GROQ_TTS_SPEED = os.environ.get("GROQ_TTS_SPEED", "1.15").strip()

# Master switch for the "Play" (text-to-speech) button. The app never used
# Groq to write answer text or generate SQL -- the summary is a deterministic
# template (backend/agent/narrator.py) and SQL comes from OpenAI
# (backend/agent/sql_planner.py) -- so this only ever gates audio playback,
# never the arithmetic or the wording of an answer.
LLM_ENABLED = _flag("ENABLE_LLM", "1") and bool(GROQ_API_KEY)

# --- Uploads (legacy; the upload endpoint is removed, kept only so nothing
# else that still imports these names breaks during the transition) --------
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(80 * 1024 * 1024)))
ALLOWED_EXTENSIONS = (".xlsx", ".xls", ".xlsm", ".csv")

os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Data folder ingestion --------------------------------------------------
# Excel/CSV files placed here are loaded into DB_PATH automatically at startup.
# This replaces per-session upload as the app's data source.
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DB_PATH = os.path.join(OUTPUT_DIR, "app.db")
INGEST_EXTENSIONS = (".xlsx", ".xls", ".csv")
JOIN_CANDIDATE_OVERLAP_SAMPLE = int(os.environ.get("JOIN_CANDIDATE_OVERLAP_SAMPLE", "300"))

os.makedirs(DATA_DIR, exist_ok=True)

# --- OpenAI (NL2SQL + table/column description generation) -----------------
# One key, two callers: backend/agent/sql_planner.py (writing SQL) and
# backend/ingest/describe.py (drafting schema descriptions at ingest time).
# Mirrors the ENABLE_LLM/GROQ_API_KEY pattern above: the app still works with
# this absent -- single-table questions answer via the deterministic pandas
# fallback, and descriptions fall back to profiler-derived placeholder text.
# Replaces the earlier Gemini transport this app used previously -- same
# two-tier primary/fallback-model shape, same retry contract, different
# provider (see backend/openai_llm.py).
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.4-mini").strip()
# Tried only after OPENAI_MODEL has exhausted every retry (backend/
# openai_llm.py::_send) -- a "model overloaded" 429/503 run on the primary
# model doesn't necessarily mean the whole API is down, just that specific
# model/tier is congested or rate-limited right now. Empty disables the
# fallback tier entirely.
OPENAI_FALLBACK_MODEL = os.environ.get("OPENAI_FALLBACK_MODEL", "gpt-4o-mini").strip()
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_TIMEOUT_SECONDS = float(os.environ.get("OPENAI_TIMEOUT", "60"))
OPENAI_ENABLED = _flag("ENABLE_OPENAI", "1") and bool(OPENAI_API_KEY)
