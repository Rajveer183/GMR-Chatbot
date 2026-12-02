"""LLM gateway: the one entry point for every LLM call the chatbot makes.

Model choice. Each task names an ordered model list (config.LLM_MODELS_SQL /
LLM_MODELS_ANSWER / _EXPLAIN / _TRIAGE). Groq's free tier gives EACH model its own tokens-per-minute
bucket (8,000), reported on every response in x-ratelimit-* headers. The
gateway remembers those numbers per model and sends a request to the first
model whose bucket can take it right now -- so a burst of questions spreads
over gpt-oss-120b, qwen3.8-27b and gpt-oss-20b, and slow NVIDIA (~25-40s) is
used only when every Groq bucket is spent.

Retries. A failed call is never resent blind to the same model:
  * 429 / 413 / 5xx / timeout / connection error -> the model is cooled down
    (429: for Groq's retry-after) and the NEXT model is tried at once;
  * Groq "json_validate_failed" -> the JSON is recovered from the error's
    failed_generation when possible, else the next model;
  * 401/403/other 4xx -> that provider is skipped for this call.
Every call respects the question's deadline (question_scope()).

Logging. Every attempt is appended to outputs/logs/llm_calls.jsonl (trace id,
task, model, tokens, latency, status, error) and collected on the current
question scope so the per-question record can show which models answered.
Each record also says where it sits in its logical call: `attempt` / `round`,
`skipped` (models passed over BEFORE sending since the previous attempt, with
kind + reason -- cooldown, token_bucket, tpm_limit, rate_window, budget ...),
`failover_from` (the previous sent attempt's model:status), `started_at` (wall
clock the request went out), `queued_ms` (admission wait before it went out) and,
for streamed calls, `ttft_ms` (first text from the provider). Skips are not rows of
their own, so attempt counts and failure rates read from the log are unchanged.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import random
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import requests

from shared import config
from shared import rate_limiter, tokens
from shared.logging_config import append_jsonl

log = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_DURATION_RE = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?")

# A request is never started with less than this much of the question's
# deadline left (it would only be cut off mid-answer).
_MIN_CALL_SECONDS = config.LLM_MIN_CALL_SECONDS


def _rate_limits(provider: str, model: str) -> rate_limiter.Limits:
    return rate_limiter.Limits(rpm=config.LLM_RPM_LIMITS.get(provider, 0), tpm=config.LLM_TPM_LIMITS.get(provider, 0))


# Every LLM request is admitted through this one limiter (see _admit); nothing else
# in the app talks to a provider.
LIMITER = rate_limiter.SlidingWindowLimiter(rate_limiter.MemoryBackend(), config.LLM_RATE_WINDOW_SECONDS,
                                             _rate_limits)
_RESERVATION: contextvars.ContextVar = contextvars.ContextVar("llm_rate_reservation", default=None)
# Wait for a Groq bucket to refill instead of moving on, when it is this close.
_MAX_REFILL_WAIT = config.LLM_MAX_REFILL_WAIT


# Fields a reply must have, complete, for its task. A reply cut off by the model is
# rescued only when every one of them survived intact (a cut-off value is dropped,
# never repaired) -- otherwise it stays "bad_json" and the next model is tried.
_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "triage": ("kind", "question"), "sql": ("sql",), "repair": ("sql",),
    "answer": ("summary",), "explain": ("summary",),
}
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _scan_object(text: str, start: int) -> tuple[int | None, int | None]:
    """From the '{' at `start`: (index of its matching '}', or None if the text ends
    first; index of the last ',' at the object's top level -- the end of the last
    complete member). String contents and escapes are skipped correctly."""
    depth, in_str, esc, last_member_end = 0, False, False, None
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return i, last_member_end
        elif ch == "," and depth == 1:
            last_member_end = i
    return None, last_member_end


_JSON_ESCAPES = set('"\\/bfnrtu')
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _repair_json(text: str) -> str:
    """Near-JSON -> JSON, string-aware: inside strings, raw line breaks / tabs are escaped and an invalid escape
    (Gemini's \\' in "the \\'this month\\' filter") keeps its character; outside strings, a bare key (`parts: []`)
    is quoted. 30 Nov: such replies were 3% of all tokens (since 13 Nov), each thrown away and re-asked of the next
    model. String contents never change meaning -- only how they are written."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                nxt = text[i + 1]
                # \' -> ' ; any other invalid escape keeps its backslash as text (a SQL regex '\d+' must stay \d+)
                out.append(ch + nxt if nxt in _JSON_ESCAPES else ("'" if nxt == "'" else "\\\\" + nxt))
                i += 2
                continue
            if ch == '"':
                in_str = False
            out.append(_CONTROL_ESCAPES.get(ch, ch if ch >= " " else ""))
        elif ch == '"':
            in_str = True
            out.append(ch)
        elif ch == "-" and re.match(r"\s+\"", text[i + 1:]):
            pass  # a YAML-style '- "topics": [' slipped into the object (Gemini lite, 30 Nov): never valid JSON
        elif ch.isalpha() or ch == "_":
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", text[i:])
            word = m.group(0)
            prev = "".join(out).rstrip()[-1:]
            if prev in ("{", ",") and re.match(r"\s*:", text[i + len(word):]):
                out.append(f'"{word}"')
            else:
                out.append(word)
            i += len(word)
            continue
        else:
            out.append(ch)
        i += 1
    return "".join(out)


# Which parse path the last extract_json() needed (monitoring only, llm_calls.jsonl `json_fix`):
# None = strict JSON; else trailing_comma / repaired (_repair_json) / list_unwrapped /
# embedded (one object inside prose) / truncation_salvaged. Never changes what is returned.
_JSON_FIX: ContextVar[str | None] = ContextVar("llm_json_fix", default=None)
_LOADS_HOW: ContextVar[str | None] = ContextVar("llm_loads_how", default=None)


def _loads(candidate: str) -> Any | None:
    for how, attempt in ((None, candidate), ("trailing_comma", _TRAILING_COMMA_RE.sub(r"\1", candidate))):
        try:
            data = json.loads(attempt)
            _LOADS_HOW.set(how)
            return data
        except json.JSONDecodeError:
            continue
    # Only when strict parsing failed: every reply that parses today is read exactly as before.
    try:
        data = json.loads(_TRAILING_COMMA_RE.sub(r"\1", _repair_json(candidate)))
        _LOADS_HOW.set("repaired")
        return data
    except (json.JSONDecodeError, re.error):
        return None


def extract_json(text: str | None, required: tuple[str, ...] | None = None) -> Any | None:
    """Parse a JSON object out of a model response, tolerating code fences,
    <think> blocks, surrounding prose, trailing commas and text after the object.
    With `required`, a reply truncated mid-object is rescued by keeping its complete
    members -- accepted only if every required field is among them."""
    _JSON_FIX.set(None)
    if not text:
        return None
    candidate = _THINK_RE.sub("", text).strip()
    fenced = _JSON_FENCE_RE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    data = _loads(candidate)
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        _JSON_FIX.set("list_unwrapped")
        return data[0]  # '[{...}]' -- the object wrapped in a list (Gemini lite triage, seen Nov)
    if data is not None:
        _JSON_FIX.set(_LOADS_HOW.get())
        return data
    start = candidate.find("{")
    if start == -1:
        return None
    end, last_member_end = _scan_object(candidate, start)
    if end is not None:  # one balanced object followed / preceded by prose
        data = _loads(candidate[start: end + 1])
        if data is not None:
            _JSON_FIX.set("embedded" if _LOADS_HOW.get() is None else f"embedded+{_LOADS_HOW.get()}")
        return data
    if required and last_member_end is not None:
        salvaged = _loads(candidate[start:last_member_end] + "}")
        if isinstance(salvaged, dict) and all(str(salvaged.get(k) or "").strip() for k in required):
            log.info("llm: truncated reply rescued (%d complete fields)", len(salvaged))
            _JSON_FIX.set("truncation_salvaged")
            return salvaged
    return None


def estimate_tokens(text: str, provider: str | None = None) -> int:
    """Expected token count (tiktoken x per-provider factor learned from real usage --
    shared/tokens.py). Without a provider, the general factor is used."""
    return tokens.estimate(text or "", provider) + (8 if text else 0)


# --------------------------------------------------------------------------- #
# Per-question scope: deadline + collected call records
# --------------------------------------------------------------------------- #

@dataclass
class _Scope:
    trace_id: str
    deadline: float
    calls: list[dict] = field(default_factory=list)
    limit_hit: str | None = None       # set when a per-question cost / usage cap stopped a call


_SCOPE: ContextVar[_Scope | None] = ContextVar("llm_scope", default=None)


@contextmanager
def question_scope(trace_id: str, budget_seconds: float):
    scope = _Scope(trace_id=trace_id, deadline=time.monotonic() + budget_seconds)
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


# The Stop button's flag for the current question (set by the streaming endpoint). Checked before every
# attempt and during the all-models-cooling wait, so a stopped question sends no further LLM request; a
# request already in flight finishes (its reply is simply not used).
_CANCEL: ContextVar[threading.Event | None] = ContextVar("llm_cancel", default=None)


@contextmanager
def cancel_on(event: threading.Event | None):
    token = _CANCEL.set(event)
    try:
        yield
    finally:
        _CANCEL.reset(token)


def cancelled() -> bool:
    event = _CANCEL.get()
    return event is not None and event.is_set()


def limit_hit() -> str | None:
    """The cost / usage cap that stopped a call in the current question, if any."""
    scope = _SCOPE.get()
    return scope.limit_hit if scope else None


def remaining_seconds() -> float | None:
    scope = _SCOPE.get()
    return None if scope is None else max(0.0, scope.deadline - time.monotonic())


# --------------------------------------------------------------------------- #
# Live rate-limit state per model
# --------------------------------------------------------------------------- #

@dataclass
class _ModelState:
    limit_tokens: int = config.GROQ_DEFAULT_TPM
    remaining_tokens: int = config.GROQ_DEFAULT_TPM
    tokens_reset_at: float = 0.0       # monotonic time the bucket is full again
    remaining_requests: int = 1000
    requests_reset_at: float = 0.0
    cooldown_until: float = 0.0        # after a 429 / outage
    too_large_tokens: int | None = None  # a request this big was rejected (413)
    consecutive_429: int = 0           # drives exponential backoff when no Retry-After is given
    consecutive_timeouts: int = 0      # a model that keeps timing out is parked for longer

    def available_tokens(self, now: float) -> int:
        return self.limit_tokens if now >= self.tokens_reset_at else self.remaining_tokens


_STATE: dict[str, _ModelState] = {}
_STATE_LOCK = threading.Lock()

# Long rests (daily quota spent, repeated 429s / timeouts) survive a restart: they are kept
# in outputs/llm_cooldowns.json as wall-clock times, so a restarted server does not re-probe
# every exhausted model (each probe costs ~0.4-1.5s, a timeout ~12-25s) on its first questions.
_PARKED_PATH = os.path.join(config.PROJECT_ROOT, "outputs", "llm_cooldowns.json")
_PARKED: dict[str, dict] = {}
# Park lengths, from a replay of two days of llm_calls.jsonl: daily quota 1h (LLM_MAX_DAILY_
# LIMIT_COOLDOWN), 3 rate limits in a row 10 min, 2 timeouts in a row 30 min -- skips ~48% of
# the time lost to failed attempts (~2s/question) while a recovered model is back soon.
_REPEATED_429, _REPEATED_429_PARK = 3, 600
# NVIDIA has no daily cap: its 429s are a per-minute window, so a 10-minute park only shut the last working models
# (10 Nov retest: Gemini / Groq daily quotas spent, both nemotrons parked 600s -> 'all models busy' for 10 minutes).
_REPEATED_429_PARK_BY_PROVIDER = {"nvidia": 60}
_REPEATED_TIMEOUTS, _REPEATED_TIMEOUT_PARK = 2, 1800


def _load_parked() -> None:
    try:
        with open(_PARKED_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return
    now = time.time()
    _PARKED.update({m: v for m, v in (data or {}).items() if isinstance(v, dict) and v.get("until", 0) > now})


def _park(model: str, seconds: float, reason: str, st: _ModelState | None = None) -> None:
    """Rest a model for `seconds` and persist the rest (JSON, wall clock)."""
    st = st or _state(model)
    st.cooldown_until = max(st.cooldown_until, time.monotonic() + seconds)
    now = time.time()
    with _STATE_LOCK:
        _PARKED[model] = {"until": round(now + seconds, 1), "reason": reason[:120]}
        live = {m: v for m, v in _PARKED.items() if v.get("until", 0) > now}
    try:
        os.makedirs(os.path.dirname(_PARKED_PATH), exist_ok=True)
        tmp = f"{_PARKED_PATH}.{os.getpid()}.{threading.get_ident()}.tmp"  # per writer: see knowledge_store._save
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(live, fh, indent=1)
        os.replace(tmp, _PARKED_PATH)
    except OSError:
        log.debug("could not save %s", _PARKED_PATH, exc_info=True)
    log.info("LLM %s parked for %.0f min: %s", model, seconds / 60, reason[:120])


def _key(provider: str, model: str) -> str:
    """Rate-limit state is per provider AND model: the same model id served by two providers
    ('openai/gpt-oss-20b' on Groq and NVIDIA) has two separate quotas -- one shared state let a
    Groq daily-quota park bench the NVIDIA copy too."""
    return f"{provider}:{model}"


def _state(model: str) -> _ModelState:
    """`model` is the _key(provider, model) string."""
    with _STATE_LOCK:
        st = _STATE.get(model)
        if st is None:
            st = _STATE[model] = _ModelState()
            # A rest saved before state was keyed per provider is filed under the bare model id.
            parked = _PARKED.get(model) or _PARKED.get(model.split(":", 1)[-1])
            if parked and parked.get("until", 0) > time.time():
                st.cooldown_until = time.monotonic() + (parked["until"] - time.time())
        return st


_load_parked()


def _parse_duration(text: str | None) -> float | None:
    """'2.925s' / '1m26.4s' / '7.66ms' -> seconds."""
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    m = _DURATION_RE.fullmatch(text.strip())
    if not m or not any(m.groups()):
        return None
    h, mi, s, ms = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000


def _update_from_headers(model: str, headers: Any) -> None:
    now = time.monotonic()
    st = _state(model)
    with _STATE_LOCK:
        try:
            if headers.get("x-ratelimit-limit-tokens"):
                st.limit_tokens = int(headers["x-ratelimit-limit-tokens"])
            if headers.get("x-ratelimit-remaining-tokens") is not None:
                st.remaining_tokens = int(headers["x-ratelimit-remaining-tokens"])
                st.tokens_reset_at = now + (_parse_duration(headers.get("x-ratelimit-reset-tokens")) or 60.0)
            if headers.get("x-ratelimit-remaining-requests") is not None:
                st.remaining_requests = int(headers["x-ratelimit-remaining-requests"])
                st.requests_reset_at = now + (_parse_duration(headers.get("x-ratelimit-reset-requests")) or 60.0)
        except (TypeError, ValueError):
            pass


def model_status() -> list[dict]:
    """Snapshot of every model's live budget (for /api/llm/status)."""
    now = time.monotonic()
    out = []
    for provider, model in dict.fromkeys(config.LLM_MODELS_TRIAGE + config.LLM_MODELS_SQL + config.LLM_MODELS_ANSWER + config.LLM_MODELS_EXPLAIN):
        st = _state(_key(provider, model))
        out.append({
            "provider": provider, "model": model, "enabled": _provider_enabled(provider),
            "tokens_per_minute": st.limit_tokens if provider == "groq" else None,
            "tokens_available_now": st.available_tokens(now) if provider == "groq" else None,
            "cooling_down_seconds": round(max(0.0, st.cooldown_until - now), 1),
        })
    return out


def _provider_enabled(provider: str) -> bool:
    if provider == "groq":
        return bool(config.GROQ_API_KEY) and config.LLM_ENABLED
    if provider == "nvidia":
        return config.NVIDIA_ENABLED
    base, key = config.PROVIDERS.get(provider, ("", ""))
    return bool(base and key)  # an extra OpenAI-compatible provider from .env


# --------------------------------------------------------------------------- #
# Transport
# --------------------------------------------------------------------------- #

@dataclass
class LLMResult:
    data: dict
    model: str
    provider: str
    prompt_tokens: int | None
    completion_tokens: int | None
    ms: float


class _Skip(Exception):
    """This model can't serve the request now -- try the next one. `kind` is set when the
    model was skipped BEFORE anything was sent (cooldown, bucket, budget ...): such skips cost
    no request and have no llm_calls record of their own -- they are listed on the next
    attempt's record (`skipped`). kind None = the request was sent and failed (it was recorded)."""

    def __init__(self, message: str = "", kind: str | None = None):
        super().__init__(message)
        self.kind = kind


# Per-attempt observability (llm_calls.jsonl only; no prompt or reply text): set by chat_json /
# chat_json_stream around each _try_model, filled in by _try_model and read by _record.
_ATTEMPT: ContextVar[dict | None] = ContextVar("llm_attempt", default=None)


def _wall_ms(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1000):03d}"


class _Failover:
    """What happened on the way to each sent attempt of one logical call: the models skipped
    before sending since the previous attempt (with why), the previous sent attempt's outcome,
    and the attempt / round number. Each skip is listed once, on the attempt that followed it."""

    def __init__(self) -> None:
        self.attempt = 0
        self.pending: list[dict] = []
        self.last: str | None = None

    def begin(self, round_: int):
        return _ATTEMPT.set({"attempt": self.attempt + 1, "round": round_ + 1, "skipped": self.pending,
                             "failover_from": self.last})

    def end(self, token, provider: str, model: str, why: Exception | None) -> None:
        att = _ATTEMPT.get() or {}
        _ATTEMPT.reset(token)
        if isinstance(why, _Skip) and why.kind:
            self.pending = [*self.pending, {"provider": provider, "model": model, "kind": why.kind, "reason": str(why)[:120]}]
            return
        if "status" in att:       # the request was sent (and recorded)
            self.attempt += 1
            self.pending = []
            self.last = f"{model}:{att['status']}"
        elif why is not None:     # failed without a record (unexpected error)
            self.pending = [*self.pending, {"provider": provider, "model": model, "kind": "error", "reason": str(why)[:120]}]


def decoding(task: str) -> tuple[float, float, int]:
    """(temperature, top_p, top_k) for a task from LLM_DECODING (deterministic by default)."""
    return config.LLM_DECODING.get(task) or config.LLM_DECODING.get("sql" if task == "repair" else "answer", (0.0, 1.0, 0))


# Decoding parameters a provider rejected (HTTP 400) -- not sent to it again.
_UNSUPPORTED_PARAMS: dict[str, set[str]] = {}
_DECODING: contextvars.ContextVar = contextvars.ContextVar("llm_decoding", default=None)


def _payload(provider: str, model: str, system: str, prompt: str, max_tokens: int, temperature: float,
             effort: str, top_p: float = 1.0, top_k: int = 0) -> dict:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    skip = _UNSUPPORTED_PARAMS.get(provider, set())
    if top_p < 1.0 and "top_p" not in skip:
        payload["top_p"] = top_p
    if top_k > 0 and provider in config.LLM_TOP_K_PROVIDERS and "top_k" not in skip:
        payload["top_k"] = top_k
    if "temperature" in skip:
        payload.pop("temperature", None)
    _DECODING.set({"temperature": payload.get("temperature"), "top_p": payload.get("top_p", 1.0),
                   "top_k": payload.get("top_k")})
    if provider == "groq":
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = effort
        elif "qwen" in model:
            payload["reasoning_format"] = "hidden"
    elif config.PROVIDER_REASONING_EFFORT.get(provider) and "gemma" not in model:
        # (Gemma models on the Gemini API reject any thinking level -- HTTP 400, measured.)
        # Extra provider's thinking level from .env (Gemini lite models reject "none"; "low" measured
        # 9/10 correct at ~2.5s on real SQL prompts).
        payload["reasoning_effort"] = config.PROVIDER_REASONING_EFFORT[provider]
    elif provider == "nvidia":
        # Thinking off (measured on real SQL prompts: 6/6 correct, 2.8s median vs
        # 5/6, 7.5s with thinking on) -- the verified examples carry the reasoning.
        payload["chat_template_kwargs"] = {"enable_thinking": config.NVIDIA_THINKING}
    return payload


# Kept-alive HTTPS connections, one pool per provider. A bare requests.post opened a new TCP + TLS
# connection for every attempt: measured 2 Dec from this machine, fresh vs reused median 398 -> 122 ms
# (Gemini), 540 -> 266 ms (Groq), 314 -> 35 ms (NVIDIA) -- ~275 ms per attempt, ~3.7 attempts per
# question. The request bytes are unchanged. A pool idle longer than _HTTP_IDLE_SECONDS is dropped
# and rebuilt, so a socket the provider (or the VPN's NAT) may have closed is never reused -- a
# stale socket would surface as a ConnectionError, which _try_model treats as a timeout + cooldown.
_HTTP_IDLE_SECONDS = 40.0
_HTTP_POOL_SIZE = 16          # concurrent questions x parallel stages per provider host
_HTTP: dict[str, tuple[requests.Session, float]] = {}
_HTTP_LOCK = threading.Lock()


def _new_session() -> requests.Session:
    from http.cookiejar import DefaultCookiePolicy

    s = requests.Session()
    s.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))  # stateless: threads share only the pool
    adapter = requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=_HTTP_POOL_SIZE)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _session(provider: str) -> requests.Session:
    """The provider's pooled session; rebuilt after an idle gap (see _HTTP_IDLE_SECONDS)."""
    now = time.monotonic()
    with _HTTP_LOCK:
        held = _HTTP.get(provider)
        if held is None or now - held[1] > _HTTP_IDLE_SECONDS:
            if held is not None:
                old = held[0]
                threading.Thread(target=old.close, daemon=True).start()  # in-flight calls keep their sockets
            held = (_new_session(), now)
        _HTTP[provider] = (held[0], now)
        return held[0]


def _send(provider: str, model: str, payload: dict, timeout: float) -> tuple[dict, Any]:
    base, key = config.PROVIDERS[provider]
    resp = _session(provider).post(f"{base}/chat/completions",
                                   headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                                   json=payload, timeout=timeout)
    if provider == "groq":
        _update_from_headers(_key(provider, model), resp.headers)
    return resp.status_code, resp


def _cached_tokens(usage: dict) -> int | None:
    """Prompt tokens the provider served from its prompt (KV) cache, when it reports
    them (OpenAI-style usage.prompt_tokens_details.cached_tokens: NVIDIA, Groq; Gemini's
    OpenAI-compatible endpoint uses the same field). None = not reported."""
    details = (usage or {}).get("prompt_tokens_details") or {}
    value = details.get("cached_tokens") if isinstance(details, dict) else None
    return int(value) if isinstance(value, (int, float)) else None


def estimate_cost(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated USD for one call from LLM_PRICING (model key first, then provider)."""
    p_in, p_out = config.LLM_PRICING.get(f"{provider}:{model}") or config.LLM_PRICING.get(provider) or (0.0, 0.0)
    return round(prompt_tokens * p_in / 1e6 + completion_tokens * p_out / 1e6, 6)


def _record(task: str, provider: str, model: str, status: str, ms: float, *, prompt_tokens=None,
            completion_tokens=None, error: str | None = None, cached_tokens: int | None = None,
            reply: str | None = None, finish: str | None = None, usage: dict | None = None,
            json_fix: str | None = None, retry_after: float | None = None) -> None:
    scope = _SCOPE.get()
    rec = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "trace_id": scope.trace_id if scope else None,
        "task": task, "provider": provider, "model": model, "status": status, "ms": round(ms, 1),
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "cached_tokens": cached_tokens,
        "decoding": _DECODING.get(),
    }
    att = _ATTEMPT.get()
    if att is not None:
        att["status"] = status
        # attempt n of this logical call; queued_ms = admission wait before the request went out
        # (rate-limit slot, Groq bucket refill); ttft_ms = first streamed text (streaming only).
        rec.update({k: att[k] for k in ("attempt", "round", "started_at", "queued_ms", "ttft_ms") if att.get(k) is not None})
        if att.get("skipped"):
            rec["skipped"] = att["skipped"]
        if att.get("failover_from"):
            rec["failover_from"] = att["failover_from"]
    if json_fix:
        rec["json_fix"] = json_fix  # an accepted reply that was not strict JSON (how it was read)
    if error:
        rec["error"] = error[:300]
    if retry_after is not None:
        rec["retry_after"] = round(retry_after, 1)  # the provider's Retry-After on a 5xx (seconds)
    if reply is not None:
        # An unparseable reply in full (30 Nov: the first 200 characters hid the cause of 82% of the bad_json
        # tokens) with why it stopped and the provider's usage (reasoning tokens) -- llm_calls.jsonl only.
        rec["reply"] = reply[:6000]
        rec["finish_reason"] = finish
        rec["usage"] = usage
    if prompt_tokens or completion_tokens:
        rec["cost_usd"] = estimate_cost(provider, model, prompt_tokens or 0, completion_tokens or 0)
    if status.startswith("ok"):
        st = _state(_key(provider, model))
        st.consecutive_429 = st.consecutive_timeouts = 0
    if prompt_tokens or completion_tokens:
        # Replace the limiter's estimate with what the provider actually counted.
        LIMITER.record_actual(_RESERVATION.get(), (prompt_tokens or 0) + (completion_tokens or 0))
    if scope is not None:
        scope.calls.append(rec)
    append_jsonl("llm_calls", rec)
    level = logging.INFO if status == "ok" else logging.WARNING
    log.log(level, "[%s] LLM %-8s %-28s %-14s %6.0fms tokens=%s+%s%s", rec["trace_id"], task, model, status, ms,
            prompt_tokens, completion_tokens, f" error={error[:160]}" if error else "")


def _try_model(task: str, provider: str, model: str, system: str, prompt: str, max_tokens: int,
               temperature: float, effort: str, top_p: float = 1.0, top_k: int = 0) -> LLMResult:
    t_admit = time.perf_counter()
    st, timeout, max_tokens = _admit(provider, model, system, prompt, max_tokens)
    payload = _payload(provider, model, system, prompt, max_tokens, temperature, effort, top_p, top_k)
    t0 = _mark_sent(t_admit)
    try:
        status, resp = _send(provider, model, payload, timeout)
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
        ms = (time.perf_counter() - t0) * 1000
        raise _Skip(_transport_failure(task, provider, model, st, exc, ms, timeout))
    ms = (time.perf_counter() - t0) * 1000

    if status == 200:
        body = resp.json()
        usage = body.get("usage") or {}
        choices = body.get("choices") or []
        content = (choices[0].get("message") or {}).get("content") if choices else None
        data = extract_json(content, _REQUIRED_FIELDS.get(task))
        if not isinstance(data, dict):
            _record(task, provider, model, "empty_reply" if not (content or "").strip() else "bad_json", ms,
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"), error=(content or "")[:200],
                    reply=content or "", finish=choices[0].get("finish_reason") if choices else None, usage=usage)
            raise _Skip("unparseable reply")
        _record(task, provider, model, "ok", ms, prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"), cached_tokens=_cached_tokens(usage),
                json_fix=_JSON_FIX.get())
        tokens.learn(provider, tokens.count(system) + tokens.count(prompt), usage.get("prompt_tokens"))
        return LLMResult(data, model, provider, usage.get("prompt_tokens"), usage.get("completion_tokens"), ms)
    _fail_status(task, provider, model, st, status, resp, ms, system, prompt, max_tokens)


def _mark_sent(t_admit: float) -> float:
    """The request is about to go out: note when (wall clock) and how long admission held it."""
    t0 = time.perf_counter()
    att = _ATTEMPT.get()
    if att is not None:
        att["started_at"] = _wall_ms(time.time())
        att["queued_ms"] = round((t0 - t_admit) * 1000, 1)
    return t0


def _provider_timeout(provider: str) -> float:
    """The configured per-call timeout for a provider (before the question deadline caps it)."""
    if provider == "groq":
        return config.GROQ_CALL_TIMEOUT
    return config.NVIDIA_TIMEOUT_SECONDS if provider == "nvidia" else config.EXTRA_PROVIDER_TIMEOUT


def _transport_failure(task: str, provider: str, model: str, st: _ModelState, exc: Exception, ms: float,
                       timeout: float) -> str:
    """No HTTP reply came back: record it under the stage that failed and return the status.
      connect_timeout / connect_error  the request never reached the provider (TCP / TLS / DNS / reset)
      timeout                          sent, no reply within the provider's full timeout
      deadline_timeout                 sent, but the question's remaining time had cut the timeout short
                                       (2 Dec audit: 25 such, e.g. 'read timeout=6.77' on a 12 s model)
    The first three rest the model exactly as before. A deadline-capped timeout says nothing about the
    model -- it was not given its normal time -- so it no longer cools it down or counts toward the
    30-minute repeated-timeout park."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):  # (a ConnectionError and a Timeout)
        status = "connect_timeout"
    elif isinstance(exc, requests.exceptions.Timeout):
        status = "deadline_timeout" if timeout < _provider_timeout(provider) - 0.05 else "timeout"
    else:
        status = "connect_error"
    if status != "deadline_timeout":
        _timed_out(_key(provider, model), st)
    _record(task, provider, model, status, ms, error=str(exc))
    return status


def _timed_out(model: str, st: _ModelState) -> None:
    """A timeout rests the model LLM_TIMEOUT_COOLDOWN; timing out again right after (no
    success between) parks it like a spent quota -- each timeout costs the question
    12-25s (measured: gemini-3.1-flash-lite 16 timeouts = 200s in two hours)."""
    st.consecutive_timeouts += 1
    if st.consecutive_timeouts >= _REPEATED_TIMEOUTS:
        _park(model, _REPEATED_TIMEOUT_PARK, f"{st.consecutive_timeouts} timeouts in a row", st)
    else:
        st.cooldown_until = time.monotonic() + config.LLM_TIMEOUT_COOLDOWN


def _fail_status(task, provider, model, st, status, resp, ms, system, prompt, max_tokens):
    """Record a non-200 reply, cool the model down when it should rest, raise _Skip
    (or return a recovered LLMResult for Groq's json_validate_failed)."""
    text = resp.text[:600]
    key = _key(provider, model)
    if status == 429:
        full = resp.text or ""
        # Groq sends Retry-After; Gemini puts "retryDelay": "17s" in the body.
        delay = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', full)
        st.consecutive_429 += 1
        LIMITER.record_429(model)
        # Provider's Retry-After / retryDelay wins; otherwise exponential backoff with jitter.
        retry_after = (_parse_duration(resp.headers.get("retry-after"))
                       or (float(delay.group(1)) if delay else None)
                       or rate_limiter.backoff_seconds(st.consecutive_429, config.LLM_RATE_BACKOFF_BASE_SECONDS,
                                                       config.LLM_MAX_RATE_LIMIT_COOLDOWN, random.random()))
        # A daily-quota 429 (Groq "tokens per day", Gemini "...PerDay...") won't clear in
        # minutes. Its Retry-After / retryDelay only says when ONE request would fit (Gemini
        # says ~30s, Groq's rolling day a few minutes), so honouring it re-probed spent models
        # every few minutes (measured: ~0.7s lost per question). Park it for the daily cap
        # instead; so too a model that 429s again and again with no success in between.
        daily = "per day" in full.lower() or "perday" in full.lower()
        _record(task, provider, model, "rate_limited", ms, error=text)
        if daily:
            _park(key, max(retry_after, config.LLM_MAX_DAILY_LIMIT_COOLDOWN), "daily quota spent", st)
        elif st.consecutive_429 >= _REPEATED_429:
            park = _REPEATED_429_PARK_BY_PROVIDER.get(provider, _REPEATED_429_PARK)
            _park(key, max(retry_after, park) if provider not in _REPEATED_429_PARK_BY_PROVIDER else park,
                  f"{st.consecutive_429} rate limits in a row", st)
        else:
            st.cooldown_until = time.monotonic() + min(retry_after, config.LLM_MAX_RATE_LIMIT_COOLDOWN)
        raise _Skip("rate limited")
    if status == 413:
        st.too_large_tokens = estimate_tokens(system, provider) + estimate_tokens(prompt, provider) + max_tokens
        _record(task, provider, model, "too_large", ms, error=text)
        raise _Skip("request too large")
    if status == 400 and "json_validate_failed" in text:
        # The model answered but broke JSON mode; its text is often still usable.
        try:
            failed = resp.json().get("error", {}).get("failed_generation")
        except ValueError:
            failed = None
        data = extract_json(failed)
        if isinstance(data, dict):
            _record(task, provider, model, "ok_recovered", ms, json_fix=_JSON_FIX.get() or "groq_failed_generation")
            return LLMResult(data, model, provider, None, None, ms)
        _record(task, provider, model, "bad_json", ms, error=text, reply=failed or "")
        raise _Skip("invalid JSON")
    if status == 400:
        rejected = [p for p in ("top_k", "top_p", "temperature") if p in text.lower()]
        if rejected:
            _UNSUPPORTED_PARAMS.setdefault(provider, set()).update(rejected)
            log.warning("LLM %s rejects %s -- not sent to %s again", model, rejected, provider)
            _record(task, provider, model, "unsupported_param", ms, error=text)
            raise _Skip(f"unsupported decoding parameter {rejected}")
    retry_after = None
    if status >= 500:
        # A provider's Retry-After on a 5xx is honoured (never shorter than our own rest, capped like a 429).
        # Gemini's "high demand" 503s carry none today, so this is normally the fixed LLM_FAILURE_COOLDOWN.
        retry_after = _parse_duration(resp.headers.get("retry-after"))
        rest = (min(max(retry_after, config.LLM_FAILURE_COOLDOWN), config.LLM_MAX_RATE_LIMIT_COOLDOWN)
                if retry_after else config.LLM_FAILURE_COOLDOWN)
        st.cooldown_until = time.monotonic() + rest
    _record(task, provider, model, f"http_{status}", ms, error=text, retry_after=retry_after)
    if status in (401, 403):
        # Key rejected / not permitted for this model: permanent until the configuration changes, so it is not
        # re-sent on every call (it used to be retried by every question). In memory only -- a restart after
        # fixing the key clears it at once.
        st.cooldown_until = time.monotonic() + config.LLM_MAX_DAILY_LIMIT_COOLDOWN
        log.warning("LLM %s: HTTP %s (auth / permission) -- not used for %.0f min", key, status,
                    config.LLM_MAX_DAILY_LIMIT_COOLDOWN / 60)
    if status in (404, 410):
        # Model retired / unknown to the provider ("reached its end of life"): it will not come
        # back within minutes -- measured 51 wasted attempts in one hour before this.
        _park(key, config.LLM_MAX_DAILY_LIMIT_COOLDOWN, f"HTTP {status}: model gone / not found", st)
    raise _Skip(f"HTTP {status}")


def _admit(provider: str, model: str, system: str, prompt: str, max_tokens: int) -> tuple[_ModelState, float, int]:
    """Can this model take the request now? Returns (state, timeout, max_tokens) or raises _Skip."""
    now = time.monotonic()
    st = _state(_key(provider, model))
    if cancelled():
        raise _Skip("stopped by the user", kind="cancelled")
    left = remaining_seconds()
    if left is not None and left < _MIN_CALL_SECONDS:
        raise _Skip("question time budget spent", kind="budget")
    if st.cooldown_until > now:
        raise _Skip(f"cooling down {st.cooldown_until - now:.1f}s", kind="cooldown")
    # Hard context cap per call: never send more than MAX_CONTEXT_TOKENS (well under every
    # configured model's window); callers budget their prompts far below it.
    if estimate_tokens(system, provider) + estimate_tokens(prompt, provider) + max_tokens > config.MAX_CONTEXT_TOKENS:
        log.error("LLM %s: prompt over MAX_CONTEXT_TOKENS (%d) -- not sent", model, config.MAX_CONTEXT_TOKENS)
        raise _Skip("CONTEXT_LIMIT_EXCEEDED", kind="context_limit")
    scope = _SCOPE.get()
    if scope is not None:
        # Per-question usage caps: a runaway loop cannot keep spending calls / tokens.
        # 429s / 4xx rejections cost nothing (and are routine with long fallback chains): not counted.
        attempts = [c for c in scope.calls if not (c["status"] == "rate_limited" or c["status"].startswith("http_4"))]
        used = sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0) for c in scope.calls)
        if config.QUESTION_MAX_LLM_CALLS and len(attempts) >= config.QUESTION_MAX_LLM_CALLS:
            scope.limit_hit = f"COST_LIMIT_EXCEEDED: {len(attempts)} LLM calls this question"
            raise _Skip(scope.limit_hit, kind="cost_limit")
        if config.QUESTION_MAX_TOKENS and used + estimate_tokens(system, provider) + estimate_tokens(prompt, provider) > config.QUESTION_MAX_TOKENS:
            scope.limit_hit = f"COST_LIMIT_EXCEEDED: ~{used} tokens used this question"
            raise _Skip(scope.limit_hit, kind="cost_limit")
        spent = sum(c.get("cost_usd") or 0 for c in scope.calls)
        next_cost = estimate_cost(provider, model, estimate_tokens(system, provider) + estimate_tokens(prompt, provider), max_tokens)
        if config.QUESTION_MAX_COST_USD and spent + next_cost > config.QUESTION_MAX_COST_USD:
            scope.limit_hit = f"COST_LIMIT_EXCEEDED: ~${spent:.4f} spent this question"
            raise _Skip(scope.limit_hit, kind="cost_limit")

    if provider == "groq":
        # Groq counts prompt + max_tokens against the minute bucket when admitting a request.
        need = estimate_tokens(system, provider) + estimate_tokens(prompt, provider) + max_tokens
        if need > st.limit_tokens or (st.too_large_tokens and need >= st.too_large_tokens):
            raise _Skip(f"request ~{need} tokens exceeds the {st.limit_tokens}/min limit", kind="tpm_limit")
        avail = st.available_tokens(now)
        if avail < need:
            wait = st.tokens_reset_at - now
            if wait <= _MAX_REFILL_WAIT and (left is None or left - wait > _MIN_CALL_SECONDS + 2):
                time.sleep(max(0.0, wait) + 0.1)
            else:
                raise _Skip(f"bucket has ~{avail} of ~{need} tokens (refills in {wait:.1f}s)", kind="token_bucket")
    timeout = _provider_timeout(provider)
    if provider == "nvidia":
        # No per-minute bucket here; with thinking on, reasoning tokens count
        # against max_tokens -- a tight cap cut the JSON off mid-reply (measured).
        max_tokens = max(max_tokens, config.NVIDIA_MIN_MAX_TOKENS)
    # Sliding-window RPM / TPM for this model. Wait briefly for a slot; if none frees up
    # within LLM_RATE_MAX_WAIT_SECONDS (or the question's time budget) move on to the
    # next model instead of sending a request that would only come back 429.
    est = estimate_tokens(system, provider) + estimate_tokens(prompt, provider) + max_tokens
    max_wait = config.LLM_RATE_MAX_WAIT_SECONDS
    if left is not None:
        max_wait = max(0.0, min(max_wait, left - _MIN_CALL_SECONDS - 2))
    try:
        _RESERVATION.set(LIMITER.acquire(provider, model, est, max_wait))
    except rate_limiter.RateLimitTimeout as exc:
        raise _Skip(str(exc), kind="rate_window")
    left = remaining_seconds()
    if left is not None:
        timeout = min(timeout, left)
    return st, timeout, max_tokens


def _wait_for_model(task: str, order: list[tuple[str, str]]) -> bool:
    """Every model was skipped. When the soonest cooling model frees up within
    LLM_BUSY_WAIT_SECONDS (and the question's deadline allows it), sleep until then
    and return True so the caller tries the list once more -- instead of telling the
    user "all models busy" while a model is seconds away (measured: the one working
    model was cooling 6-46s after a timeout, every other one parked for hours)."""
    if config.LLM_BUSY_WAIT_SECONDS <= 0:
        return False
    now = time.monotonic()
    waits = [_state(_key(p, m)).cooldown_until - now for p, m in order if _provider_enabled(p)]
    wait = min((w for w in waits if w > 0), default=None)
    if wait is None or wait > config.LLM_BUSY_WAIT_SECONDS:
        return False
    left = remaining_seconds()
    if left is not None and left - wait < _MIN_CALL_SECONDS + 2:
        return False
    log.info("LLM %s: every model cooling -- waiting %.1fs for the first to free up", task, wait)
    stop = _CANCEL.get()
    if stop is not None:
        return not stop.wait(wait + 0.2)  # Stop pressed during the wait: give up at once
    time.sleep(wait + 0.2)
    return True


def chat_json(task: str, prompt: str, *, system: str, models: list[tuple[str, str]] | None = None,
              max_tokens: int = 800, temperature: float | None = None, effort: str = "low") -> LLMResult | None:
    """Ask the first model that can take this request now; on any failure move
    to the next model. Returns None only when every model failed or was
    unavailable (the caller shows an honest "try again" message)."""
    temp, top_p, top_k = decoding(task)
    temp = temp if temperature is None else temperature
    order = models or {"sql": config.LLM_MODELS_SQL, "repair": config.LLM_MODELS_SQL,
                       "triage": config.LLM_MODELS_TRIAGE, "explain": config.LLM_MODELS_EXPLAIN,
                       }.get(task, config.LLM_MODELS_ANSWER)
    skipped: list[str] = []
    fo = _Failover()
    for round_ in range(2):
        for provider, model in order:
            if not _provider_enabled(provider):
                continue
            token, why = fo.begin(round_), None
            try:
                return _try_model(task, provider, model, system, prompt, max_tokens, temp, effort, top_p, top_k)
            except _Skip as exc:
                why = exc
                if exc.kind == "cancelled":
                    log.info("LLM %s: question stopped by the user -- no further model tried", task)
                    return None
                skipped.append(f"{model}: {exc}")
                continue
            except Exception as exc:  # never let one model's bug kill the question
                why = exc
                log.warning("LLM %s on %s failed unexpectedly: %s", task, model, exc, exc_info=True)
                skipped.append(f"{model}: {exc}")
            finally:
                fo.end(token, provider, model, why)
        if round_ or limit_hit() or not _wait_for_model(task, order):
            break
    log.warning("LLM %s: no model could answer -- %s", task, "; ".join(skipped))
    return None


# --------------------------------------------------------------------------- #
# Streaming (the answer writer): the "summary" string is passed on as it is
# written, so the user sees the answer appear word by word.
# --------------------------------------------------------------------------- #

class _SummaryStream:
    """Incrementally extracts the value of the "summary" key from streamed JSON
    text and hands each newly decoded piece to on_text."""

    _ESC = {"\"": "\"", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}

    def __init__(self, on_text):
        self.on_text = on_text
        self.buf = ""
        self.pos = None      # index in buf where the summary value starts
        self.done = False

    def feed(self, chunk: str) -> None:
        self.buf += chunk
        if self.done:
            return
        if self.pos is None:
            m = re.search(r'"summary"\s*:\s*"', self.buf)
            if not m:
                return
            self.pos = m.end()
        out, i = [], self.pos
        while i < len(self.buf):
            ch = self.buf[i]
            if ch == "\\":
                if i + 1 >= len(self.buf):
                    break
                nxt = self.buf[i + 1]
                if nxt == "u":
                    if i + 6 > len(self.buf):
                        break
                    try:
                        out.append(chr(int(self.buf[i + 2:i + 6], 16)))
                    except ValueError:
                        pass
                    i += 6
                    continue
                out.append(self._ESC.get(nxt, nxt))
                i += 2
                continue
            if ch == '"':
                self.done = True
                i += 1
                break
            out.append(ch)
            i += 1
        self.pos = i
        if out:
            self.on_text("".join(out))


def _try_model_stream(task, provider, model, system, prompt, max_tokens, temperature, effort, on_text,
                      top_p: float = 1.0, top_k: int = 0) -> LLMResult:
    t_admit = time.perf_counter()
    st, timeout, max_tokens = _admit(provider, model, system, prompt, max_tokens)
    payload = {**_payload(provider, model, system, prompt, max_tokens, temperature, effort, top_p, top_k), "stream": True}
    base, key = config.PROVIDERS[provider]
    url = f"{base}/chat/completions"
    t0 = _mark_sent(t_admit)
    att = _ATTEMPT.get()
    stream = _SummaryStream(on_text)
    sent_any = False
    usage: dict = {}
    finish = None
    try:
        with _session(provider).post(url, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                                     json=payload, timeout=timeout, stream=True) as resp:
            if provider == "groq":
                _update_from_headers(_key(provider, model), resp.headers)
            if resp.status_code != 200:
                ms = (time.perf_counter() - t0) * 1000
                return _fail_status(task, provider, model, st, resp.status_code, resp, ms, system, prompt, max_tokens)
            resp.encoding = "utf-8"
            for line in resp.iter_lines(chunk_size=32, decode_unicode=True):  # small reads: pass text on promptly
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                usage = obj.get("usage") or (obj.get("x_groq") or {}).get("usage") or usage
                for choice in obj.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if att is not None and "ttft_ms" not in att:
                            att["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)  # first text from the provider
                        before = stream.pos
                        stream.feed(piece)
                        sent_any = sent_any or stream.pos != before
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
        ms = (time.perf_counter() - t0) * 1000
        status = _transport_failure(task, provider, model, st, exc, ms, timeout)
        if sent_any:
            raise _StreamBroken(f"{status} after text was sent")
        raise _Skip(status)
    ms = (time.perf_counter() - t0) * 1000
    data = extract_json(stream.buf, _REQUIRED_FIELDS.get(task))
    if not isinstance(data, dict):
        _record(task, provider, model, "empty_reply" if not stream.buf.strip() else "bad_json", ms,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"), error=stream.buf[:200], reply=stream.buf,
                finish=finish, usage=usage)
        if sent_any:
            raise _StreamBroken("unparseable reply after text was sent")
        raise _Skip("unparseable reply")
    _record(task, provider, model, "ok", ms, prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"), cached_tokens=_cached_tokens(usage),
            json_fix=_JSON_FIX.get())
    tokens.learn(provider, tokens.count(system) + tokens.count(prompt), usage.get("prompt_tokens"))
    return LLMResult(data, model, provider, usage.get("prompt_tokens"), usage.get("completion_tokens"), ms)


class _StreamBroken(Exception):
    """The stream failed after part of the answer reached the user."""


def chat_json_stream(task: str, prompt: str, *, system: str, on_text, models: list[tuple[str, str]] | None = None,
                     max_tokens: int = 800, temperature: float | None = None, effort: str = "low") -> LLMResult | None:
    """chat_json, but the reply's "summary" text is passed to on_text as it is
    generated. Falls through the model list like chat_json while nothing has
    been sent; once text reached the user, a failure ends the call (None)."""
    temp, top_p, top_k = decoding(task)
    temp = temp if temperature is None else temperature
    order = models or config.LLM_MODELS_ANSWER
    skipped: list[str] = []
    fo = _Failover()
    for round_ in range(2):
        for provider, model in order:
            if not _provider_enabled(provider):
                continue
            token, why = fo.begin(round_), None
            try:
                return _try_model_stream(task, provider, model, system, prompt, max_tokens, temp, effort, on_text, top_p, top_k)
            except _Skip as exc:
                why = exc
                if exc.kind == "cancelled":
                    log.info("LLM %s: question stopped by the user -- no further model tried", task)
                    return None
                skipped.append(f"{model}: {exc}")
            except _StreamBroken as exc:
                why = exc
                log.warning("LLM %s stream on %s broke: %s", task, model, exc)
                return None
            except Exception as exc:
                why = exc
                log.warning("LLM %s stream on %s failed unexpectedly: %s", task, model, exc, exc_info=True)
                skipped.append(f"{model}: {exc}")
            finally:
                fo.end(token, provider, model, why)
        if round_ or limit_hit() or not _wait_for_model(task, order):
            break
    log.warning("LLM %s: no model could stream -- %s", task, "; ".join(skipped))
    return None
