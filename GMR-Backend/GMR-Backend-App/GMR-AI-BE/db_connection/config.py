"""Central configuration for data connections — all values come from
environment variables.

Loads the ONE .env at the project root (GMR-AI-BE/.env), not a separate one
in this folder -- this connection layer was originally a standalone project
with its own .env/.env.example/requirements.txt; those have been merged into
the main project's single copies of each so there is only ever one place to
edit (see GMR-AI-BE/.env's "GMR DISCOM data lake connection" section and
GMR-AI-BE/requirements.txt's matching section). No secrets or environment-
specific values are hardcoded here.

Scope: connection-layer config only (AWS/S3/Glue/Athena/Postgres/Spark) --
these files only connect, they don't transform, and nothing in backend/ wires
into them yet (see this folder's README.md for status/next steps).
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass


def _require(name: str) -> str:
    """Return an env var or raise a clear error if missing."""
    value = os.getenv(name)
    if value is None:
        raise RuntimeError(
            f"Required environment variable '{name}' is not set. "
            f"Check your .env file."
        )
    return value


# ── AWS ────────────────────────────────────────────────────────────
AWS_REGION            = _require("AWS_REGION")
AWS_ACCESS_KEY_ID     = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

# ── S3 data lake ───────────────────────────────────────────────────
PROJECT_BUCKET    = _require("PROJECT_BUCKET")
PREFIX_BRONZE     = os.getenv("PREFIX_BRONZE", "bronze")
PREFIX_SILVER     = os.getenv("PREFIX_SILVER", "silver")
PREFIX_HES_SILVER = os.getenv("PREFIX_HES_SILVER", "silver/hes_silver")
PREFIX_GOLD       = os.getenv("PREFIX_GOLD", "gold")
PREFIX_HES_GOLD   = os.getenv("PREFIX_HES_GOLD", "gold/hes_gold")
PREFIX_ATHENA     = os.getenv("PREFIX_ATHENA", "athena-results")

# ── Glue databases (Iceberg tables) ────────────────────────────────
GLUE_DB_BRONZE     = _require("GLUE_DB_BRONZE")
GLUE_DB_SILVER     = _require("GLUE_DB_SILVER")
GLUE_DB_HES_SILVER = _require("GLUE_DB_HES_SILVER")
GLUE_DB_GOLD       = _require("GLUE_DB_GOLD")
GLUE_DB_HES_GOLD   = _require("GLUE_DB_HES_GOLD")

# ── PostgreSQL / RDS ───────────────────────────────────────────────
DB_HOST      = os.getenv("DB_HOST")
DB_NAME      = os.getenv("DB_NAME")
DB_USER      = os.getenv("DB_USER", "postgres")
DB_PASSWORD  = os.getenv("DB_PASSWORD")
DATABASE_URL = os.getenv("DATABASE_URL")
