"""OpenAI REST transport. Pure I/O -- no prompts and no business logic live
here, mirroring backend/llm.py's own split (that module stays the Groq
client for narration/TTS; this one is OpenAI, used for NL2SQL and for
drafting table/column descriptions at ingestion time).

Same public interface as the Gemini transport it replaces: `available()`,
`chat()`, `chat_json()`, `describe_table()`. Every caller (backend/agent/
sql_planner.py, backend/agent/narrator.py, backend/ingest/describe.py,
backend/agent/graph.py, backend/main.py) was switched to import this
module instead -- nothing downstream needed to change beyond the import
itself.

Every function returns None (or {}) on failure rather than raising, and logs
the real reason. Callers are required to have a deterministic fallback --
an LLM outage degrades what gets shown, never crashes the request. This is
the same contract backend/llm.py already promises; this module keeps it for
a second provider rather than inventing a different one.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import requests

from shared import config
from shared.llm import _extract_json  # same tolerant JSON-from-text parser; no reason to duplicate it

log = logging.getLogger(__name__)

# Same retry posture as the Gemini transport this replaces: a rate limit or
# transient server overload is worth waiting out and asking again, unlike a
# 4xx (bad request, bad auth) which fails the same way every time no matter
# how many times it's retried.
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 4  # the initial try plus 3 retries
_BACKOFF_BASE_SECONDS = 1.0


class _RetryableHTTPError(Exception):
    pass


def available() -> bool:
    return config.OPENAI_ENABLED


def _send_once(payload: dict[str, Any], model: str) -> str | None:
    """One request against `model`. Returns the raw response text, or None --
    and raises only requests.exceptions.Timeout/ConnectionError or
    _RetryableHTTPError, the failure modes worth retrying (see
    _send_with_retry). Everything else (auth error, malformed request, empty
    response) is a None return, not an exception -- retrying those would
    just wait longer to fail the same way."""
    payload = dict(payload, model=model)
    response = requests.post(
        f"{config.OPENAI_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {config.OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=config.OPENAI_TIMEOUT_SECONDS,
    )
    if response.status_code in _RETRYABLE_STATUS_CODES:
        raise _RetryableHTTPError(f"[{response.status_code}] {response.text[:200]}")
    if response.status_code != 200:
        log.warning("OpenAI chat failed [%s]: %s", response.status_code, response.text[:400])
        return None
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        log.warning("OpenAI returned no choices: %s", json.dumps(data)[:400])
        return None
    return choices[0].get("message", {}).get("content")


def _send_with_retry(payload: dict[str, Any], model: str, *, max_attempts: int) -> str | None:
    """Retries `model` up to `max_attempts` times, with exponential backoff
    (1s, 2s, 4s, ...) between attempts, on a timeout, connection error, or
    retryable HTTP status. Backoff (rather than retrying immediately) gives
    a congested or rate-limited API actual time to recover instead of
    hammering it again right away."""
    for attempt in range(1, max_attempts + 1):
        try:
            return _send_once(payload, model)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, _RetryableHTTPError) as exc:
            if attempt == max_attempts:
                log.warning("OpenAI chat failed after %s attempts on model %r: %s", attempt, model, exc)
                return None
            delay = _BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            log.warning(
                "OpenAI chat transient error on model %r (attempt %s/%s) -- retrying in %.1fs: %s",
                model, attempt, max_attempts, delay, exc,
            )
            time.sleep(delay)
            continue
        except Exception as exc:
            log.warning("OpenAI chat error on model %r: %s", model, exc)
            return None
    return None


def _send(prompt: str, *, system: str | None, temperature: float, json_mode: bool) -> str | None:
    """Shared transport for chat()/chat_json(). Tries OPENAI_MODEL first with
    its full retry budget; if that comes back empty for any reason, falls
    back to OPENAI_FALLBACK_MODEL (a smaller retry budget, since this is
    already a last resort) before giving up entirely -- an outage or a
    "model overloaded" run of 429/503s on the primary model doesn't
    necessarily mean the whole API is down, often just that specific model
    is congested or rate-limited right now."""
    if not config.OPENAI_ENABLED:
        return None

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {"messages": messages, "temperature": temperature}
    if json_mode:
        # Requires the word "json" to appear somewhere in the messages --
        # every JSON-mode prompt in this app already asks for a JSON object
        # explicitly, so this is never silently unmet.
        payload["response_format"] = {"type": "json_object"}

    result = _send_with_retry(payload, config.OPENAI_MODEL, max_attempts=_MAX_ATTEMPTS)
    if result is not None:
        return result

    fallback = config.OPENAI_FALLBACK_MODEL
    if not fallback or fallback == config.OPENAI_MODEL:
        return None
    log.warning(
        "OpenAI primary model %r exhausted all retries -- falling back to %r.",
        config.OPENAI_MODEL, fallback,
    )
    return _send_with_retry(payload, fallback, max_attempts=2)


def chat(prompt: str, *, system: str | None = None, temperature: float = 0.2) -> str | None:
    """Single-turn completion, free-form text. Returns the raw text, or None
    on any failure. Used for a reasoning pass that isn't itself the final
    structured plan (see backend/agent/sql_planner.py) -- forcing JSON mode
    on free-form analysis just adds unhelpful structure to something meant
    to be read as prose."""
    return _send(prompt, system=system, temperature=temperature, json_mode=False)


def chat_json(prompt: str, *, system: str | None = None, temperature: float = 0.0) -> Any | None:
    """Single-turn completion constrained to a JSON object. Returns the
    parsed object, or None on any failure (no key configured, network
    error, non-200 response, unparseable output)."""
    text = _send(prompt, system=system, temperature=temperature, json_mode=True)
    return _extract_json(text) if text else None


_DESCRIBE_SYSTEM = (
    "You write short, plain-English descriptions of database tables and "
    "columns for a business audience, given the table's real column names, "
    "roles, and a few sample rows. You always reply with one JSON object."
)


def describe_table(table_name: str, columns: list[dict], sample_rows: list[dict]) -> dict:
    """Returns {"table_description": str, "column_descriptions": {name: str}}.
    Returns {} on failure or when no key is configured -- callers
    (backend/ingest/describe.py) already have a deterministic placeholder to
    fall back on, so this never needs to raise."""
    if not config.OPENAI_ENABLED:
        return {}

    columns_text = "\n".join(
        f'  - {c["column_name"]} (role={c["role"]}, type={c["sql_type"]}): '
        f'header "{c["header_label"]}", samples: {", ".join(str(v) for v in c["sample_values"][:3])}'
        for c in columns
    )
    rows_text = json.dumps(sample_rows[:5], default=str, indent=2)

    prompt = f"""Describe this database table for someone who will write SQL against it.

TABLE: {table_name}

COLUMNS:
{columns_text}

SAMPLE ROWS:
{rows_text}

Reply with ONE JSON object:
{{
  "table_description": "one or two sentences: what does one row represent, what is this table for",
  "column_descriptions": {{
    "<column_name>": "one sentence: what this column means in plain English"
    ... one entry per column listed above
  }}
}}

Be concrete and specific to the actual column names and sample values shown.
Do not invent columns that are not listed. Return only the JSON object."""

    result = chat_json(prompt, system=_DESCRIBE_SYSTEM, temperature=0.1)
    return result if isinstance(result, dict) else {}
