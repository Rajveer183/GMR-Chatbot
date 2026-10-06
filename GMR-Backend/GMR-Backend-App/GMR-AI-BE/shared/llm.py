"""Groq transport -- text-to-speech only.

Groq does not write any answer text in this app (backend/agent/narrator.py's
summary is a deterministic template; backend/agent/sql_planner.py's SQL comes
from OpenAI). Its one remaining job is turning already-decided text into
audio for the "Play" button.

`_extract_json` stays here as a small shared utility (OpenAI's client,
backend/openai_llm.py, imports it to parse its own JSON responses) -- it has
nothing to do with Groq specifically, it just hasn't needed a home of its own
since nothing else currently uses it.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import requests

from shared import config

log = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def available() -> bool:
    return config.LLM_ENABLED


def _extract_json(text: str) -> Any | None:
    """Parse a JSON object out of a model response, tolerating code fences and
    surrounding prose."""
    if not text:
        return None
    candidate = text.strip()
    fenced = _JSON_FENCE_RE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost {...} span.
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            log.warning("LLM returned unparseable JSON: %s", exc)
    return None


def text_to_speech(text: str) -> bytes | None:
    """Synthesize speech for the summary "Play" button. Returns WAV bytes."""
    if not config.GROQ_API_KEY or not text.strip():
        return None

    payload: dict[str, Any] = {
        "model": config.GROQ_TTS_MODEL,
        "input": text.strip()[:4000],
        "voice": config.GROQ_TTS_VOICE,
        "response_format": "wav",
    }
    try:
        payload["speed"] = float(config.GROQ_TTS_SPEED)
    except (TypeError, ValueError):
        pass

    try:
        response = requests.post(
            f"{config.GROQ_BASE_URL}/audio/speech",
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
        if response.status_code != 200:
            log.warning("Groq TTS failed [%s]: %s", response.status_code, response.text[:400])
            return None
        return response.content
    except Exception as exc:
        log.warning("Groq TTS error: %s", exc)
        return None
