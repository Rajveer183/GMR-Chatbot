# Same Python as the tested local venv (3.11): requirements.txt pins numpy 1.26.4, and on
# 3.13 fastembed needs numpy>=2.1 -- the 3.13 image never resolved its requirements.
FROM python:3.11-slim

# Install build dependencies for any packages needing compilation.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libpq-dev build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir -r requirements.txt -c requirements.lock

# tiktoken's vocabulary, fetched once at BUILD time so token counting never needs the
# internet (without it shared/tokens.py falls back to a rougher count).
ENV TIKTOKEN_CACHE_DIR=/app/tiktoken_cache
RUN python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"

# The retrieval embedding model, downloaded once at BUILD time into /app/models so the
# running server never needs internet access (HF_HUB_OFFLINE=1 below). Must match
# RETRIEVAL_EMBED_MODEL in .env; only this one model (~65 MB) is baked in.
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBED_MODEL}', cache_dir='/app/models')"

COPY . /app

EXPOSE 8000

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
# Where the app looks for the baked-in model (relative to /app), and never download at runtime.
ENV RETRIEVAL_MODEL_DIR=models
ENV HF_HUB_OFFLINE=1
# The schema catalog cache lives in the mounted outputs/ folder, so it survives restarts
# (the first start builds it from Athena/Postgres -- the database must be reachable).
ENV GMR_CATALOG_CACHE_DIR=/app/outputs/catalog_cache

# ONE worker on purpose: chats, temporary chats, the Stop button and the LLM rate limiter
# live in this process's memory. Several workers would overwrite each other's chats.
CMD ["uvicorn", "gmr_agents.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
