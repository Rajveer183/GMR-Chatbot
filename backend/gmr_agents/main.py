"""The GMR chatbot's FastAPI app.

    POST /api/ai-query   {"question": "...", "session_id": "...", "response_language": "auto"}  ->
      {"agent": "mdm"|"wfm"|null, "domain_routing": {...}, "summary": "...",
       "kpis": [...], "charts": [...], "tables": [...], "insights": [...],
       "warnings": [...], "suggested_followups": [...], "refused": bool,
       "response_language": "auto", "detected_language": "hinglish", "answer_language": "hinglish",
       "session_id": "...", "debug": {"sql": ..., "trace_id": "...", "trace": [...]}}

    POST /api/translate  {"session_id", "trace_id", "target_language"} -> an earlier answer's
                         summary / insights / warnings in another language (language dropdown;
                         no SQL re-run, numbers unchanged -- gmr_agents/language.py)

plus chat sessions, the dataset list, text-to-speech, and the question log:

    GET /api/history            every question asked (newest first; ?q= search, ?session_id=, ?limit/offset)
    GET /api/history/{trace_id} one question's full record + every LLM call it made
    GET /api/llm/status         each model's live free-tier budget
    GET /api/metrics            P50/P95 latency + time to first token, tokens, cost, refusal / repair /
                                cache-hit rates vs the SLO_* targets (?hours=24)

and the learning / proactive layer (from the logs only -- no LLM call, no DB query):

    POST /api/feedback               thumbs up / down (+ reason, comment) on an answer
    GET  /api/feedback?session_id=   that session's votes
    GET  /api/insights/quality       root causes, unanswered questions, recurring failures,
                                     model comparison, auto-generated regression cases
    GET  /api/alerts                 regressions vs the last 7 days, SLO breaches, failing models,
                                     schema changes, stale sources
    GET  /api/insights/digest        daily digest (?format=md); also written to outputs/digests/
    GET  /api/insights/observability agent-wise tokens, stage latency, P99, provider errors, SQL success, every
                                     repair, business categories, measured vs unverified accuracy, trends
                                     (?format=md|html)
    GET  /api/data/freshness        every source table's 'data up to' date
    GET  /api/data/schema-changes    tables / columns added, removed, emptied or shrunk
    GET  /api/sessions/{id}/export   the conversation as Markdown / HTML / JSON

Every answer is written by an LLM (gmr_agents/llm_pipeline.py); debug.trace
has one entry per stage with its timing and the model that ran it.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import copy
import os
import queue
import re
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from shared import config, llm_gateway, redis_client
from shared.logging_config import append_jsonl, configure_logging, new_trace_id
from shared.session_store import SessionStore
from gmr_agents.ops import answer_cache, http_middleware, investigations, prewarm
from gmr_agents.presentation import restyle
from gmr_agents.presentation import reshape
from gmr_agents.presentation import report
from gmr_agents.presentation import feeder_compare
from gmr_agents.resolvers import language, multi_question
from gmr_agents.guards import content_safety
from gmr_agents.llm_pipeline import run_agent
from gmr_agents.supervisor.run import kpi_log, log_text
from gmr_agents.catalog import business_rules
from gmr_agents.catalog.catalog import MAX_CACHE_AGE_SECONDS, get_catalog

configure_logging()
log = logging.getLogger(__name__)

# Chat sessions (the pre-warmer keeps its throwaway sessions in a store of its own).
# GMR_SESSIONS_FILE: a test backend running beside the live one keeps its own file -- two
# processes on one file overwrite each other's sessions (each writes its whole in-memory set).
sessions = SessionStore(os.environ.get("GMR_SESSIONS_FILE") or os.path.join(config.OUTPUT_DIR, "gmr_chat_sessions.json"))


class AIQueryRequest(BaseModel):
    question: str
    prior_questions: list[str] | None = None
    session_id: str | None = None
    via_followup: bool | None = None
    # Language dropdown: 'auto' (default -- answer in the user's own language) or a code from
    # gmr_agents/language.py LANGUAGES ('en', 'hi', 'hinglish', 'ta' ...). Unknown values = 'auto'.
    response_language: str | None = None
    # A clicked follow-up shown in another language: `question` is the translated text the user
    # saw (stored, and sets the answer language); this is the verified English question it
    # stands for, which is what runs. Ignored unless it is one of the verified suggestions.
    canonical_question: str | None = None
    # Stop button: a client-made id the UI can cancel with POST /api/ai-query/cancel (stream only).
    request_id: str | None = None


class SessionCreateRequest(BaseModel):
    session_name: str | None = None
    # Temporary chat: kept in memory only -- not saved to history, listed or searched.
    temporary: bool = False


class SessionPatchRequest(BaseModel):
    """Only the fields sent are changed; folder_id: null takes the chat out of its folder."""
    session_name: str | None = None
    pinned: bool | None = None
    archived: bool | None = None
    folder_id: str | None = None


class FolderRequest(BaseModel):
    name: str


class FolderPatchRequest(BaseModel):
    """Rename and/or pin a folder; fields left out are unchanged."""
    name: str | None = None
    pinned: bool | None = None


class SessionTruncateRequest(BaseModel):
    keep: int


class CancelRequest(BaseModel):
    request_id: str


# --------------------------------------------------------------------------- #
# Stop button: cancelling a streamed answer
# --------------------------------------------------------------------------- #

class QueryCancelled(BaseException):
    """Raised inside a cancelled stream's worker thread (from its emit callback, or just before the
    answer is stored). A BaseException so the pipeline's `except Exception` fallbacks don't turn it
    into an answer: the run unwinds, nothing is stored in the chat, no further LLM calls are made."""


_running: dict[str, threading.Event] = {}  # request_id -> cancel flag, while its stream runs
_running_lock = threading.Lock()
_cancel_flag = threading.local()  # the current worker thread's flag (read by answer_question)


def _check_cancelled() -> None:
    flag = getattr(_cancel_flag, "event", None)
    if flag is not None and flag.is_set():
        raise QueryCancelled()


def _build_response(question: str, state: dict) -> dict:
    plan = state.get("plan") or {}
    return {
        "question": question,
        "agent": state.get("agent"),
        "domain_routing": state.get("routing") or {},
        "summary": state.get("summary", ""),
        "kpis": state.get("kpis") or [],
        "charts": state.get("charts") or [],
        "tables": state.get("tables") or [],
        "insights": state.get("insights") or [],
        "warnings": state.get("warnings") or [],
        "suggested_followups": state.get("followups") or [],
        "citations": state.get("citations") or [],
        "execution": state.get("execution") or {},
        # Investigation (presentation/investigate.py): hypotheses tested, splits reconciled, confidence.
        "investigation": state.get("investigation"),
        "refused": bool(state.get("refused")),
        "response_language": state.get("language_pref") or language.AUTO,
        "detected_language": state.get("detected_language"),
        "answer_language": state.get("answer_language") or "en",  # what the summary is written in
        "debug": {
            "planner_used": plan.get("planner", "none"),
            "data_engine": plan.get("data_engine"),  # "athena" | "postgres" | None
            "sql": plan.get("sql"),
            "extra_sql": plan.get("extra_sql") or [],
            "verification": state.get("verification") or {},
            "grounding": state.get("grounding") or {},
            "trace_id": state.get("trace_id"),
            "resolved_question": state.get("resolved_question"),
            "followup": state.get("followup"),  # "regex" | "llm" | None
            "followup_type": state.get("followup_type"),  # resolvers/conversation_state.py (code, 4 Dec)
            "understood": state.get("understood") or {},
            "trace": state.get("trace") or [],
            "reasoning": plan.get("reasoning"),
            "topics": (state.get("triage") or {}).get("topics") or [],
            "schema_tables": state.get("schema_tables") or [],
            "answer_model": state.get("narration_source"),
            "total_ms": state.get("total_ms"),
            "llm_calls": [
                {k: c.get(k) for k in ("task", "model", "status", "ms", "prompt_tokens", "completion_tokens", "cached_tokens")}
                for c in state.get("llm_calls") or []
            ],
        },
    }


def _turn_context(state: dict, response: dict) -> dict:
    """What a later follow-up needs to know about this answer -- stored on
    the assistant message and read back by SessionStore.recent_turns()."""
    plan = state.get("plan") or {}
    ctx: dict = {
        "domain": state.get("agent"),
        "answer_kind": plan.get("answer_kind"),
        # the next turn keeps this turn's place only on the same topic (validation/scope.py)
        "topics": (state.get("routing") or {}).get("topics") or [],
        "filters": (plan.get("filters") or [])[:8],
        "group_by": [g.get("alias") or g.get("source_column") for g in plan.get("group_by") or [] if isinstance(g, dict)],
        "kpis": [f"{k.get('label')}: {k.get('formatted_value') or k.get('value')}" for k in (response.get("kpis") or [])[:5]],
        "sql": (plan.get("sql") or "")[:2000] or None,
    }
    tables = response.get("tables") or []
    if tables and tables[0].get("columns") and tables[0].get("rows"):
        key_col = tables[0]["columns"][0]
        keys = [str(r.get(key_col)) for r in tables[0]["rows"] if str(r.get(key_col, "")).strip()]
        ctx.update(key_column=key_col, keys=[k for k in keys if k.lower() != "total"][:20])
        # Feeder / DT / meter codes of the first rows, in the order shown, from any column: 'the worst one' next turn
        # is the first of them when the summary named none (triage.carry_named_code; 19 Nov the list's first column
        # was the month, the summary only a caveat, and the follow-up re-ranked and picked another tied feeder).
        from gmr_agents.agents.router.triage import _CODE_RE
        codes = [str(v) for r in tables[0]["rows"][:5] for v in r.values() if _CODE_RE.fullmatch(str(v).strip())]
        ctx["codes"] = list(dict.fromkeys(codes))[:5]
        tie = _tied_top(ctx.get("sql") or "", state.get("result"))
        if tie:
            ctx["tied_top"] = tie
        ranks = _rank_values(state.get("result"))
        if ranks:
            ctx["ranks"] = ranks
            # Every row of the query is in `ranks` (not cut by LIMIT, none filtered out by HAVING): only then can
            # 'which one is highest?' be answered from it (presentation/result_memory.py).
            ctx["complete"] = _complete_result(plan.get("sql") or "", ranks)
    return {k: v for k, v in ctx.items() if v}


def _rank_values(result) -> dict | None:
    """A small result's numbers per item ({column: {item: value}}, Total left out, at most 12 items x 6 columns):
    'the lowest one' next turn is picked from them by code (triage.pick_extreme_one). 3 Dec: 'For the lowest one,
    how many eligible meters are still pending SAT?' was resolved as Agra (94.62%) while Triveni (93.16%) was the
    lowest in the table just shown."""
    import pandas as pd
    df = result.get("result") if isinstance(result, dict) else result
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    labels = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][:6]
    if len(labels) != 1 or not nums:
        return None
    names = df[labels[0]].astype(str).str.strip()
    rows = df[~names.str.lower().isin({"total", "grand total", "all", "", "none", "nan"})]
    if not 2 <= len(rows) <= 12:
        return None
    return {"label": labels[0], "values": {c: {str(r[labels[0]]).strip(): float(r[c]) for _, r in rows.iterrows()
                                               if pd.notna(r[c])} for c in nums}}


def _result_memory(question: str, prior_turns: list[dict]) -> dict | None:
    """presentation/result_memory.answer, never raising: on any failure the pipeline answers as before."""
    if not prior_turns:
        return None
    from gmr_agents.execution import hierarchy
    from gmr_agents.presentation import result_memory
    try:
        return result_memory.answer(question, prior_turns, hierarchy.place_names())
    except Exception:  # noqa: BLE001
        log.exception("result memory failed -- answered by the pipeline")
        return None


def _complete_result(sql: str, ranks: dict) -> bool:
    """The ranked rows are all the rows the measure has: no HAVING, and a LIMIT (if any) larger than the rows
    returned. Extra queries are not involved: `ranks` comes from the main result only."""
    if not sql or re.search(r"\bhaving\b|\b(?:rn|rnk|rank\w*|row_num\w*|dense_rank)\s*<=?\s*\d", sql, re.I):
        return False  # HAVING, or a top-N cut by a window rank in a subquery
    n = max((len(v) for v in (ranks.get("values") or {}).values()), default=0)
    lim = re.search(r"\blimit\s+(\d+)\s*;?\s*$", sql.strip(), re.I)
    return not lim or n < int(lim.group(1))


def _tied_top(sql: str, result) -> dict | None:
    """How many first rows share the value the query ranked by: 'the worst one' next turn is one of them, not THE
    worst. 3 Dec: 'Why did the worst one get worse?' took the first of many Kashi feeders all at average PF 0."""
    import pandas as pd
    df = result.get("result") if isinstance(result, dict) else result
    m = re.search(r"\border\s+by\s+(?:\w+\.)?(\w+)", sql or "", re.I)
    if not isinstance(df, pd.DataFrame) or df.empty or not m or m.group(1) not in df.columns:
        return None
    col = m.group(1)
    vals = pd.to_numeric(df[col], errors="coerce")
    if vals.isna().iloc[0]:
        return None
    n = int((vals.round(6) == round(float(vals.iloc[0]), 6)).sum())
    return {"column": col, "value": float(vals.iloc[0]), "rows": n} if n >= 2 else None


async def _refresh_one_catalog(domain: str) -> None:
    from gmr_agents.ops import schema_watch

    try:
        # In-memory tables only (list_tables() could start a live build on the event loop).
        before = schema_watch.snapshot(getattr(get_catalog(domain), "_tables", None) or [])
        tables = await asyncio.to_thread(get_catalog(domain).refresh)
        log.info("Catalog refresh: %s catalog -- %d table(s).", domain, len(tables))
        # Added / removed tables or columns, type changes, emptied / shrunk tables -> schema_changes.jsonl
        schema_watch.record(domain, before, schema_watch.snapshot(tables))
    except Exception:
        # A transient Athena / Postgres outage must not kill future refreshes;
        # the catalog already in memory keeps serving meanwhile.
        log.exception("Catalog refresh failed for %s -- will retry next cycle.", domain)


async def _refresh_catalogs(domains: list[str]) -> None:
    """Both domains concurrently, each in a background thread: a refresh is a
    blocking Athena / Postgres round-trip that must never stall the event
    loop (no request would be served at all meanwhile)."""
    log.info("Catalog refresh: starting (%s, in background threads).", " + ".join(domains))
    await asyncio.gather(*(_refresh_one_catalog(d) for d in domains))
    log.info("Catalog refresh: cycle complete.")


async def _keep_catalogs_fresh(stale: list[str]) -> None:
    """Refresh any catalog that started from a stale cache right away, then
    both every MAX_CACHE_AGE_SECONDS -- so a server that runs for days still
    answers from metadata at most an hour old."""
    if stale:
        await _refresh_catalogs(stale)
    while True:
        await asyncio.sleep(MAX_CACHE_AGE_SECONDS)
        await _refresh_catalogs(["mdm", "wfm"])


async def _keep_skeleton_fresh() -> None:
    """Rebuild the read-only data skeleton (and the indexes built from it) in the
    background when it is older than DATA_SKELETON_MAX_AGE -- never on a question."""
    from gmr_agents.retrieval import data_skeleton

    while True:
        try:
            if await asyncio.to_thread(data_skeleton.build_if_stale):
                await asyncio.to_thread(business_rules.warm_retrieval)
                log.info("Data skeleton refreshed and re-indexed.")
        except Exception:
            log.exception("data skeleton refresh failed -- will retry")
        await asyncio.sleep(3600)


async def _keep_cache_warm() -> None:
    """Re-warm the answer cache whenever its version changes (gold refresh,
    training edit, new day), in a background thread."""
    await asyncio.sleep(config.PREWARM_START_DELAY)
    while True:
        try:
            version = await asyncio.to_thread(prewarm.due)
            if version:
                log.info("prewarm: cache version changed -- warming common questions")
                stats = await asyncio.to_thread(prewarm.warm, answer_question)
                if stats.get("complete", True):  # stopped on "AI busy": try this version again later
                    prewarm.mark_warmed(version)
        except Exception:
            log.exception("prewarm cycle failed -- will retry")
        await asyncio.sleep(config.PREWARM_CHECK_SECONDS)


async def _keep_digest() -> None:
    """Once a day: outputs/digests/digest_<date>.md + high-severity alerts in the log.
    Reads the logs only (no LLM call, no DB query), in a background thread."""
    from gmr_agents.ops import alerts

    await asyncio.sleep(120)
    while True:
        try:
            path = await asyncio.to_thread(alerts.write_daily_digest)
            if path:
                log.info("Daily digest written: %s", path)
        except Exception:
            log.exception("daily digest failed -- will retry")
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # A new server: put the shipped catalog + knowledge (indexes, vectors, skeleton, schema
    # dictionary) in place first, so nothing below has to be built before the first question.
    from gmr_agents.ops import seed
    seed.install()
    # Start from the cached catalogs whatever their age (a live rebuild takes
    # minutes); a stale one is refreshed in the background straight after.
    stale: list[str] = []
    for domain in ("mdm", "wfm"):
        try:
            if await asyncio.to_thread(get_catalog(domain).warm_start):
                stale.append(domain)
            log.info("Ready: %s catalog -- %d table(s).", domain, len(get_catalog(domain).list_tables()))
        except Exception:
            log.exception("Failed to build %s catalog at startup -- will retry on first request.", domain)
    # Load the local embedding model and build the example/topic search indexes now,
    # so the first question doesn't pay for it.
    try:
        await asyncio.to_thread(business_rules.warm_retrieval)
        log.info("Ready: hybrid retrieval (BM25 + embeddings + rerank) over all knowledge indexes.")
    except Exception:
        log.exception("Retrieval warm-up failed -- it will build on first use.")
    # Orphan place values (blank division / circle with a known child) -> their parent, learnt
    # from the gold data in the background (~15 s); queries run unchanged until it is ready.
    from gmr_agents.execution import hierarchy
    hierarchy.refresh_in_background()
    refresher = asyncio.create_task(_keep_catalogs_fresh(stale))
    skeleton = asyncio.create_task(_keep_skeleton_fresh())
    warmer = asyncio.create_task(_keep_cache_warm()) if config.PREWARM_ENABLED else None
    digester = asyncio.create_task(_keep_digest()) if config.DAILY_DIGEST_ENABLED else None
    log.info("Catalog refresh scheduled every %d seconds%s.", MAX_CACHE_AGE_SECONDS,
             f" (stale now: {', '.join(stale)})" if stale else "")
    log.info("Redis: %s (%s:%s) -- %s", "reachable" if redis_client.available() else "unreachable",
             config.REDIS_HOST, config.REDIS_PORT,
             "session mirror / response cache / rate limit active" if redis_client.available() else
             "falling back to local JSON / in-memory logic everywhere Redis would have been used")
    yield
    refresher.cancel()
    skeleton.cancel()
    if warmer:
        warmer.cancel()
    if digester:
        digester.cancel()


app = FastAPI(title="GMR Agentic Router (MDM/WFM)", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Row-Count", "X-Truncated", "X-Request-ID", "traceparent",
                    "Server-Timing"],
)
http_middleware.install(app)


@app.get("/api/metrics/http")
def http_metrics() -> dict:
    """Per-route HTTP timings (p50 / p95 / max) from the request middleware -- no LLM, no DB."""
    return http_middleware.http_timing_summary()


@app.get("/api/cache/status")
def cache_status() -> dict:
    return {"version": answer_cache.current_version(), "prewarm": prewarm.status()}


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "nl2sql_enabled": config.NVIDIA_ENABLED,
        "mdm_tables": [t.qualified_name for t in get_catalog("mdm").list_tables()],
        "wfm_tables": [t.qualified_name for t in get_catalog("wfm").list_tables()],
    }


class TextToSpeechRequest(BaseModel):
    text: str
    language: str | None = "en"   # the answer's language: picks the voice


async def _speech_or_error(text: str, language: str | None):
    from shared import tts

    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    if not tts.available():
        raise HTTPException(
            status_code=503,
            detail="Text-to-speech is not configured: set TTS_ENGINE / GROQ_API_KEY in backend/.env and restart the backend.",
        )
    result = await tts.speech(text, (language or "en").lower())
    if result is None:
        raise HTTPException(status_code=502, detail="Text-to-speech service failed -- see backend log for details.")
    return result


@app.post("/api/text-to-speech")
async def text_to_speech(req: TextToSpeechRequest) -> Response:
    """The Play button's audio as one file (shared/tts.py). The app streams it instead
    (prepare + stream below) so playback starts at once."""
    media, chunks = await _speech_or_error(req.text, req.language)
    return Response(content=b"".join([c async for c in chunks]), media_type=media)


# Play button streaming: POST the text once, then the <audio> element GETs a URL and starts
# playing on the first bytes (an <audio> src can't POST a body). Tokens live in memory for
# an hour -- one backend process, as deployed.
_SPEECH_TOKENS: "collections.OrderedDict[str, tuple[float, str, str]]" = collections.OrderedDict()
_SPEECH_TOKENS_LOCK = threading.Lock()


@app.post("/api/text-to-speech/prepare")
def prepare_speech(req: TextToSpeechRequest) -> dict:
    import secrets

    if not (req.text or "").strip():
        raise HTTPException(status_code=400, detail="Text must not be empty.")
    token = secrets.token_urlsafe(16)
    now = time.time()
    with _SPEECH_TOKENS_LOCK:
        _SPEECH_TOKENS[token] = (now, req.text, (req.language or "en").lower())
        while _SPEECH_TOKENS and (len(_SPEECH_TOKENS) > 500 or next(iter(_SPEECH_TOKENS.values()))[0] < now - 3600):
            _SPEECH_TOKENS.popitem(last=False)
    return {"url": f"/api/text-to-speech/stream/{token}"}


@app.get("/api/text-to-speech/stream/{token}")
async def stream_speech(token: str) -> StreamingResponse:
    with _SPEECH_TOKENS_LOCK:
        entry = _SPEECH_TOKENS.get(token)
    if entry is None:
        raise HTTPException(status_code=404, detail="This audio link has expired -- press Play again.")
    media, chunks = await _speech_or_error(entry[1], entry[2])
    return StreamingResponse(chunks, media_type=media, headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/speech-to-text")
def speech_to_text(file: UploadFile = File(...)) -> dict:
    """The mic's recorded question as text, in whatever language was spoken (shared/stt.py: local
    IndicConformer for Indian languages, Groq Whisper otherwise / as fallback). Used with Auto-detect,
    where the browser recognizer can't tell the language."""
    from shared import stt

    if not stt.available():
        raise HTTPException(
            status_code=503,
            detail="Speech-to-text is not configured: set GROQ_API_KEY in backend/.env and restart the backend.",
        )
    audio = file.file.read(stt.MAX_BYTES + 1)
    if not audio:
        raise HTTPException(status_code=400, detail="No audio was recorded.")
    if len(audio) > stt.MAX_BYTES:
        raise HTTPException(status_code=413, detail="The recording is too long.")
    result = stt.transcribe(audio, file.filename or "speech.webm", file.content_type or "audio/webm")
    if result is None:
        raise HTTPException(status_code=502, detail="Speech-to-text service failed -- see backend log for details.")
    return result


def _answer_by_trace(store: SessionStore, session_id: str | None, trace_id: str | None = None) -> dict | None:
    """A stored assistant message: the one whose answer has `trace_id`, or the session's latest
    answer. Always the FIRST message carrying that answer -- the original as written, never a
    later re-presentation of it in another language."""
    session = store.get_session(session_id) if session_id else None
    messages = [m for m in (session or {}).get("messages") or []
                if m.get("role") == "assistant" and isinstance(m.get("response"), dict)]
    if not messages:
        return None
    trace_of = lambda m: (m["response"].get("debug") or {}).get("trace_id")
    wanted = trace_id or trace_of(messages[-1])
    return next((m for m in messages if trace_of(m) == wanted), None if trace_id else messages[-1])


def _last_charted_answer(store: SessionStore, session_id: str | None, lookback: int = 3) -> dict | None:
    """The latest of the last `lookback` assistant answers that has a chart or table -- a text-only turn in
    between ('explain this simply') must not hide it. Live 16 Nov: 'show graphs for the same' came right
    after such a turn. The first message carrying that answer, as _answer_by_trace returns it."""
    session = store.get_session(session_id) if session_id else None
    messages = [m for m in (session or {}).get("messages") or []
                if m.get("role") == "assistant" and isinstance(m.get("response"), dict)]
    for m in reversed(messages[-lookback:]):
        r = m["response"]
        if r.get("charts") or r.get("tables"):
            return _answer_by_trace(store, session_id, (r.get("debug") or {}).get("trace_id")) or m
        if r.get("refused") or r.get("error") or (r.get("debug") or {}).get("sql"):
            # A data turn that came back empty / failed / refused: 'the same' means IT, never an older chart
            # shown as if it were this data. None -> the question runs through the pipeline.
            return None
    return None


def _in_language(response: dict, target: str) -> dict:
    """The answer in its target language. The text is usually written there already by the
    pipeline; the translation layer then only adds the labels and follow-up questions in that
    language (one call, cached by content; none for English). A canned / refusal text or a cached
    answer in another language is translated in that same call. An 'AI busy' answer is left as
    is: no model to translate with."""
    if target == "en" and (response.get("answer_language") or "en") == "en":
        return response  # any other target also gets its labels / follow-up questions translated
    if (response.get("debug") or {}).get("answer_model") == "none (AI busy)":
        return response
    return language.translate_response(response, target)


def _switch_language(question: str, previous: dict, target: str, trace_id: str, session_id: str, t0: float) -> tuple[dict, dict]:
    """'Explain this in English' / 'Hindi mein batao': the previous answer re-presented in another
    language by the translation layer -- no SQL, no new numbers. Its debug (trace_id included)
    stays the original's, so table paging still reads the original query."""
    response = language.translate_response(previous["response"], target)
    response["question"] = question
    ms = round((time.perf_counter() - t0) * 1000, 1)
    response["debug"] = {**(response.get("debug") or {}), "language_switch": True, "total_ms": ms}
    log.info("[%s] LANGUAGE SWITCH -> %s (%s) %.0fms", trace_id, target, response["translation"]["status"], ms)
    append_jsonl("questions", {
        "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M:%S"),
        "trace_id": trace_id, "session_id": session_id, "question": question, "kind": "language_switch",
        "source_trace_id": (previous["response"].get("debug") or {}).get("trace_id"),
        "refused": bool(response.get("refused")), "summary": log_text(response.get("summary")),
        "total_ms": ms, "execution": {"latency_ms": ms, "ttft_ms": ms, "db_queries": 0, "termination": "LANGUAGE_SWITCH"}})
    return response, dict(previous.get("context") or {})


_DOWNLOAD_ASK_RE = re.compile(r"\bdownload\w*|\bexport\w*|\bexcel\b|\bxlsx\b|\bcsv\b|\bspreadsheet\b", re.I)
_REPORTS: "collections.OrderedDict[str, dict]" = collections.OrderedDict()   # trace_id -> report tables (downloads)
_REPORTS_KEEP = 50


def _report_answer(question: str, trace_id: str, session_id: str, t0: float, emit=None) -> tuple[dict, dict] | None:
    """The report (presentation/report.py) as a response + turn context, logged like any answer (sql / extra_sql =
    the report's queries, so table paging / download re-run them). None when the report could not be built -- the
    question then goes through the normal pipeline."""
    if emit is not None:
        emit({"type": "status", "message": "Building the report"})
    try:
        built = report.build(question)
    except Exception:
        log.exception("[%s] report failed -- answering through the pipeline", trace_id)
        return None
    ms = round((time.perf_counter() - t0) * 1000, 1)
    tables = built["tables"]
    for i, t in enumerate(tables):
        t["table_index"] = i
    _REPORTS[trace_id] = {"title": built["title"], "tables": tables, "summary": built["summary"],
                          "insights": built["insights"]}
    while len(_REPORTS) > _REPORTS_KEEP:
        _REPORTS.popitem(last=False)
    state = {"summary": built["summary"], "insights": built["insights"], "kpis": built["kpis"], "tables": tables,
             "charts": built["charts"], "agent": "report", "trace_id": trace_id, "total_ms": ms}
    response = _build_response(question, state)
    response["report"] = {"title": built["title"], "period": built["request"]["period"], "trace_id": trace_id}
    r = built["request"]
    context = {"domain": "wfm", "answer_kind": "report", "topics": ["report"],
               "filters": [f"project = {r['project']}"] if r["project"] else [],
               "kpis": [f"{k['label']}: {k['formatted_value']}" for k in built["kpis"]]}
    append_jsonl("questions", {
        "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M:%S"),
        "trace_id": trace_id, "session_id": session_id, "question": question, "kind": "report", "domain": "wfm",
        "sql": built["sql"], "extra_sql": built["extra_sql"], "rows": sum(len(t["rows"]) for t in tables),
        "refused": False, "summary": log_text(built["summary"]), "total_ms": ms, "llm_calls": 0, "tokens": 0,
        "execution": {"latency_ms": ms, "ttft_ms": ms, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
                      "db_queries": len(built["extra_sql"]) + 2, "estimated_cost_usd": 0.0, "termination": "REPORT"}})
    log.info("[%s] REPORT %s in %.0fms", trace_id, built["title"], ms)
    return response, context


def _feeder_compare_answer(question: str, req: dict, trace_id: str, session_id: str, t0: float,
                           emit=None) -> tuple[dict, dict] | None:
    """One consumer vs every feeder of its substation (presentation/feeder_compare.py), built by code, logged like
    any answer (sql / extra_sql = its tables' queries, so paging / download re-run them). None when it could not be
    built -- the question then goes through the normal pipeline."""
    if emit is not None:
        emit({"type": "status", "message": "Comparing the substation's feeders"})
    try:
        built = feeder_compare.build(req)
    except Exception:
        log.exception("[%s] feeder comparison failed -- answering through the pipeline", trace_id)
        return None
    ms = round((time.perf_counter() - t0) * 1000, 1)
    state = {"summary": built["summary"], "insights": built["insights"], "kpis": built["kpis"],
             "tables": built["tables"], "charts": built["charts"], "agent": "mdm", "trace_id": trace_id,
             "total_ms": ms, "plan": {"sql": built["sql"], "extra_sql": built["extra_sql"], "data_engine": "athena",
                                      "planner": "feeder_compare"}}
    response = _build_response(question, state)
    if built.get("panel"):
        response["feeder_compare"] = built["panel"]   # drawn by the frontend's FeederComparePanel
    meter = built.get("meter")
    panel = built.get("panel") or {}
    context = {"domain": "mdm", "answer_kind": "feeder_compare", "topics": ["mdm_autoindexing"],
               "filters": [f"meter_no = '{meter}'"] if meter else [], "meter_no": meter,
               "kpis": [f"{k['label']}: {k['formatted_value']}" for k in built["kpis"]],
               # the month shown + the meter's audited months: 'What about last month?' = the audit month before
               "audit_month": panel.get("month"),
               "audit_months": [m["month"] for m in panel.get("months") or [] if m.get("month")]}
    append_jsonl("questions", {
        "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M:%S"),
        "trace_id": trace_id, "session_id": session_id, "question": question, "kind": "feeder_compare",
        "domain": "mdm", "sql": built["sql"], "extra_sql": built["extra_sql"],
        "rows": sum(len(t["rows"]) for t in built["tables"]), "refused": False, "summary": log_text(built["summary"]),
        "total_ms": ms, "llm_calls": 0, "tokens": 0,
        "execution": {"latency_ms": ms, "ttft_ms": ms, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
                      "db_queries": 1 + len(built["extra_sql"]) + (1 if built.get("sql") else 0),
                      "estimated_cost_usd": 0.0, "termination": "FEEDER_COMPARE"}})
    log.info("[%s] FEEDER COMPARE %s in %.0fms", trace_id, built["title"], ms)
    return response, context


def answer_question(question: str, session_id: str | None, *, store: SessionStore | None = None,
                    prior_questions: list[str] | None = None, via_followup: bool = False, emit=None,
                    response_language: str | None = None, canonical_question: str | None = None) -> dict:
    """One question end to end: session, answer cache, LLM pipeline, response language, storage.
    Shared by /api/ai-query, /api/ai-query/stream and the cache pre-warmer.
    emit(event) -- optional progress events for a streaming client.
    response_language -- the dropdown preference ('auto' / None = the user's own language).
    canonical_question -- a clicked follow-up shown translated: the verified English question
    behind it, which is what runs (answered in the language of `question`)."""
    store = store or sessions
    trace_id = new_trace_id()
    if not session_id or store.get_session(session_id) is None:
        session_id = store.create_session("New Session")["session_id"]
        log.info("[%s] new session created: %s", trace_id, session_id)

    prior = prior_questions or store.recent_questions(session_id)
    prior_turns = store.recent_turns(session_id, config.MEMORY_TURNS)
    pref = language.normalize_preference(response_language)
    log.info("[%s] REQUEST session=%s question=%r language=%s", trace_id, session_id, question, pref)

    # Guardrails first (guards/content_safety.py, code only): hidden commands stripped; SQL code, jailbreaks,
    # prompt-extraction, hate, threats and explicit content refused before any cache, LLM or query; insults
    # removed so the data question in the message still runs.
    question = content_safety.sanitize(question)
    safety = content_safety.check_input(question)
    blocked = safety["action"] == "block"
    if safety["action"] != "allow" or safety["sanitised"]:
        log.warning("[%s] safety: %s %s %s", trace_id, safety["action"], safety["reason"] or "sanitised", safety["hits"])
    neutral = safety["text"] if safety["action"] == "neutralise" else None

    # `asked` is what the user sent and sees; `question` is what runs. They differ only for a
    # translated follow-up chip: the verified question runs (router fast path, checked SQL),
    # answered in the language the chip was shown in.
    asked, run_pref = question, pref
    if neutral:
        question = neutral
    if canonical_question and canonical_question != question and business_rules.is_suggestion(canonical_question):
        question = canonical_question
        if pref == language.AUTO:
            run_pref = language.resolve(asked, pref, None, prior_turns)[0]
        log.info("[%s] follow-up %r runs as the verified %r (%s)", trace_id, asked, question, run_pref)

    t0 = time.perf_counter()
    switch_to = None if blocked else language.pure_switch(asked)
    previous = _answer_by_trace(store, session_id) if switch_to else None
    # 'Make that a bar chart' / 'summarise what we found so far': the previous answer redrawn, or the
    # conversation recapped, by code (presentation/restyle.py) -- no LLM call, no query.
    restyled, recapped, restyle_kind = None, None, "chart_restyle"
    if previous is None and not blocked:
        req = restyle.restyle_request(asked)
        last = _last_charted_answer(store, session_id) if req else None
        restyled = restyle.restyle(last["response"], *req) if last else None
        if restyled is not None:
            restyle_context = dict(last.get("context") or {})
        elif restyle.is_recap(asked):
            recapped = restyle.recap((store.get_session(session_id) or {}).get("messages") or [])
        elif (shape := reshape.request(asked)) is not None:
            # 'Explain in simple words.' / 'Yes or no.' / 'in 3 bullets': the previous answer re-written in that
            # style / format (presentation/reshape.py) -- one LLM call, no query. Live 1 Dec both came back as
            # "which topic?". A rewrite that fails its checks leaves the message to the pipeline, as before.
            last = _answer_by_trace(store, session_id)
            if last is not None:
                lr = last["response"]
                about = (lr.get("debug") or {}).get("reshape_question") or (lr.get("debug") or {}).get(
                    "resolved_question") or lr.get("question") or ""
                restyled = reshape.reshape(lr, str(about), shape)
                if restyled is not None:
                    restyle_context = dict(last.get("context") or {})
                    restyle_kind = "reshape"
        elif config.RESULT_MEMORY and (mem := _result_memory(question, prior_turns)) is not None:
            # 'Which one is highest?' / 'sabse zyada kis zone mein?': read from the figures of the answer just
            # shown (presentation/result_memory.py) -- no LLM call, no query; anything it cannot answer from
            # them (new measure / place / period / breakdown, cut-off result) goes to the pipeline as before.
            restyled = _build_response(question, {
                "summary": mem["summary"], "tables": mem["tables"], "kpis": mem["kpis"], "agent": mem["context"].get("domain"),
                "trace_id": trace_id, "resolved_question": mem["resolved_question"],
                "followup_type": mem["followup_type"], "routing": {"topics": mem["context"].get("topics") or []}})
            log.info("[%s] result memory: %s by %s", trace_id, mem["picked"], mem["column"])
            restyle_context, restyle_kind = mem["context"], "result_memory"
    cached = None if blocked or previous or restyled or recapped else answer_cache.get(question, prior_turns)
    reported = None
    if blocked:
        pass
    elif not (previous or restyled or recapped) and report.is_report(question):
        reported = _report_answer(question, trace_id, session_id, t0, emit)
        cached = None  # a report always reads today's figures
    elif not (previous or restyled or recapped):
        # 'Mapping of meter AL1157377' / 'which feeder is consumer X on': the consumer against every feeder of its
        # substation on the audit's outage evidence (presentation/feeder_compare.py) -- no LLM call.
        compare_req = feeder_compare.request(question, prior_turns)
        if compare_req is not None:
            reported = _feeder_compare_answer(question, compare_req, trace_id, session_id, t0, emit)
            if reported is not None:
                cached = None
    if blocked:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        response = _build_response(question, {"summary": safety["reply"], "refused": True, "trace_id": trace_id,
                                               "total_ms": ms})
        context, state = {}, {}
        target, detected = language.resolve(asked, run_pref, None, prior_turns)
        append_jsonl("questions", {
            "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M:%S"),
            "trace_id": trace_id, "session_id": session_id, "question": question, "kind": "safety_block",
            "safety": {"reason": safety["reason"], "hits": safety["hits"]},
            "refused": True, "summary": log_text(safety["reply"]), "total_ms": ms, "llm_calls": 0, "tokens": 0,
            "execution": {"latency_ms": ms, "ttft_ms": ms, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
                          "db_queries": 0, "estimated_cost_usd": 0.0, "termination": "SAFETY_BLOCKED"}})
    elif restyled is not None or recapped is not None:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if restyled is not None:
            response, context, kind = restyled, restyle_context, restyle_kind
            # The previous answer's trace_id stays (table paging / download re-run its query).
            response["debug"] = {**(response.get("debug") or {}), kind: True, "total_ms": ms}
        else:
            response = _build_response(question, {**recapped, "agent": "memory", "trace_id": trace_id, "total_ms": ms})
            response["debug"]["recap"] = True
            context, kind = {"domain": "memory"}, "recap"
        state = {"resolved_question": (response.get("debug") or {}).get("resolved_question")} \
            if kind == "result_memory" else {}
        target, detected = language.resolve(asked, run_pref, None, prior_turns)
        # result memory: the code-written English answer is translated for a Hindi / Hinglish asker (one call)
        calls = int(kind == "reshape" or (kind == "result_memory" and target != "en"))
        append_jsonl("questions", {
            "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M:%S"),
            "trace_id": trace_id, "session_id": session_id, "question": question, "kind": kind,
            "resolved_question": state.get("resolved_question"),
            "followup_type": (response.get("debug") or {}).get("followup_type"),
            "domain": context.get("domain") if kind == "result_memory" else None,
            "refused": False, "summary": log_text(response.get("summary")), "total_ms": ms,
            "llm_calls": calls,
            "tokens": 0, "execution": {"latency_ms": ms, "ttft_ms": ms, "llm_calls": calls, "input_tokens": 0,
                                       "output_tokens": 0, "db_queries": 0, "estimated_cost_usd": 0.0,
                                       "termination": kind.upper()}})
    elif previous is not None:
        response, context = _switch_language(asked, previous, switch_to, trace_id, session_id, t0)
        state = {}
        target, detected = switch_to, language.resolve(asked, pref, None, prior_turns)[1]
    elif cached is not None:
        # Same question, same data refresh, same training, same day: replay the stored LLM answer.
        response, context = cached["response"], cached["context"]
        replayed_trace = (response.get("debug") or {}).get("trace_id")  # the answer this replays (its log record)
        response["debug"] = {**(response.get("debug") or {}), "trace_id": trace_id, "cached": True,
                             "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
        state = {"resolved_question": (response.get("debug") or {}).get("resolved_question")}
        log.info("[%s] CACHE HIT %.0fms", trace_id, response["debug"]["total_ms"])
        # One record per question, cache hits included, so latency / cache-hit metrics see all
        # traffic (no "sql" field: it never enters the past-question index).
        ms = response["debug"]["total_ms"]
        append_jsonl("questions", {
            "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M:%S"),
            "trace_id": trace_id, "session_id": session_id, "question": question, "cached": True,
            "source_trace_id": replayed_trace, "kpis": kpi_log(response.get("kpis")),
            "refused": bool(response.get("refused")), "summary": log_text(response.get("summary")),
            "total_ms": ms, "llm_calls": 0, "tokens": 0,
            "execution": {"latency_ms": ms, "ttft_ms": ms, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
                          "tool_calls": 0, "db_queries": 0, "estimated_cost_usd": 0.0, "termination": "CACHE_HIT"}})
        # The cache is keyed on the question text, so the replay may be in another language than
        # this request wants (dropdown / explicit request): translated below, never re-queried.
        target, detected = language.resolve(asked, run_pref, response.get("detected_language"), prior_turns)
    elif reported is not None:
        # 'Generate the weekly report' / 'daily report for Kashi': assembled by code from fixed, dashboard-checked
        # queries (presentation/report.py) -- no LLM call.
        response, context = reported
        state = {}
        target, detected = language.resolve(asked, run_pref, None, prior_turns)
    elif investigations.is_recall(question):
        # 'Have we investigated X before / has it improved since?': answered from the investigation
        # store (ops/investigations.py) -- no LLM call; one read-only query only for 'improved since'.
        got = investigations.recall(question)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        state = {"summary": got["summary"], "insights": got["insights"], "tables": got["tables"], "agent": "memory",
                 "trace_id": trace_id, "total_ms": ms}
        response = _build_response(question, state)
        response["related_investigations"] = got["found"]
        context = {"domain": "memory"}
        target, detected = language.resolve(asked, run_pref, None, prior_turns)
        append_jsonl("questions", {
            "at": datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%dT%H:%M:%S"),
            "trace_id": trace_id, "session_id": session_id, "question": question, "cached": False,
            "refused": False, "summary": log_text(got["summary"]), "total_ms": ms, "llm_calls": 0, "tokens": 0,
            "execution": {"latency_ms": ms, "ttft_ms": ms, "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
                          "tool_calls": 0, "db_queries": 0, "estimated_cost_usd": 0.0, "termination": "MEMORY"}})
    else:
        # run_agent never raises: a failure comes back as an error answer, so the
        # session always gets both the question and its (error) reply.
        state = run_agent(question, prior_questions=prior, prior_turns=prior_turns, trace_id=trace_id,
                          session_id=session_id, emit=emit, response_language=run_pref)
        response = _build_response(question, state)
        if response.get("tables") and not response.get("refused") and _DOWNLOAD_ASK_RE.search(question):
            # 'Give me a downloadable report of ...': the table's Download button gives the full rows (CSV / Excel).
            response["summary"] = (str(response.get("summary") or "").rstrip()
                                   + "\n\nThe full table can be downloaded as CSV or Excel with the Download button on the table.")
        if state.get("investigation"):
            # Cross-session memory: earlier investigations of a similar question, then this one is stored.
            response["related_investigations"] = investigations.related(question, exclude=trace_id)
            investigations.record(trace_id=trace_id, session_id=session_id, question=question,
                                  investigation=state["investigation"], plan=state.get("plan") or {},
                                  summary=str(response.get("summary") or ""), insights=response.get("insights") or [])
        context = _turn_context(state, response)
        answer_cache.put(question, prior_turns, state, {"response": copy.deepcopy(response), "context": context})
        # target_language is missing only when the pipeline stopped before triage (AI busy).
        target, detected = (state["target_language"], state.get("detected_language")) if state.get("target_language") \
            else language.resolve(asked, run_pref, None, prior_turns)
        if asked != question:
            detected = language.resolve(asked, pref, None, prior_turns)[1]
    response["question"] = asked
    # Answer-side guardrails (code): no system-prompt text, no unsafe wording, no assistant filler.
    if fixed := content_safety.check_answer(response):
        log.warning("[%s] safety: answer %s", trace_id, fixed)
    # Answers are written in the target language; anything that is not (a canned refusal, a cached
    # answer in another language) goes through the translation layer -- numbers never change.
    if previous is None:  # a language switch already went through the translation layer
        response = _in_language(response, target)
    response.update(response_language=pref, detected_language=detected)
    response.setdefault("answer_language", "en")
    context = {**context, "language": response["answer_language"]}  # an ambiguous next message keeps it
    response["session_id"] = session_id
    # Stopped by the user while it ran: keep it out of the chat (the UI already dropped it).
    _check_cancelled()
    # The triage step's standalone English question (translation / follow-up resolved).
    store.append_message(session_id, role="user", content=asked,
                         normalized=state.get("resolved_question") or question)
    store.append_message(
        session_id, role="assistant", content=response["summary"],
        response=response, via_followup=via_followup, context=context,
    )
    log.info("[%s] RESPONSE stored -> session=%s", trace_id, session_id)
    return response


def answer_message(question: str, session_id: str | None, *, emit=None, canonical_question: str | None = None,
                   **kw) -> dict:
    """A message that holds several questions ('How many installed yesterday? And SAT % by project?') runs as
    one turn per question (resolvers/multi_question.py) and comes back as one combined answer; anything else
    is answer_question unchanged. Each part is stored in the session as its own turn, so a later part can use
    an earlier one as context ('... in Kashi? And by zone?') and the history shows every question."""
    question = content_safety.sanitize(question)
    parts, extra = ([question], []) if canonical_question else multi_question.split(question)
    if len(parts) == 1:
        return answer_question(question, session_id, emit=emit, canonical_question=canonical_question, **kw)
    log.info("multi-question message -> %d parts%s", len(parts), f" (+{len(extra)} not run)" if extra else "")
    answers: list[dict] = []
    done = {"summary": "", "kpis": [], "charts": [], "tables": []}  # what earlier parts already showed
    for i, part in enumerate(parts):
        head = f"**{i + 1}. {part}**\n"
        sub_emit = None
        if emit is not None:
            emit({"type": "status", "message": f"Question {i + 1} of {len(parts)}: {part}"})
            text = {"t": ""}

            def sub_emit(ev, head=head, text=text):
                # The client shows ONE answer: keep earlier parts' text and tables, add this part's.
                kind = ev.get("type")
                if kind in ("summary_delta", "summary_replace"):
                    text["t"] = (text["t"] + ev.get("text", "")) if kind == "summary_delta" else ev.get("text", "")
                    emit({"type": "summary_replace", "text": done["summary"] + head + text["t"]})
                elif kind == "partial":
                    emit({**ev, **{k: done[k] + list(ev.get(k) or []) for k in ("kpis", "charts", "tables")}})
                else:
                    emit(ev)
        # Later parts read the history from the session (it now holds the earlier parts), not the client's list.
        part_kw = kw if i == 0 else {**kw, "prior_questions": None, "via_followup": False}
        r = answer_question(part, session_id, emit=sub_emit, **part_kw)
        session_id = r.get("session_id") or session_id
        answers.append(r)
        done["summary"] += head + str(r.get("summary") or "") + "\n\n"
        for k in ("kpis", "charts", "tables"):
            done[k] = done[k] + list(r.get(k) or [])
    return _combine(question, parts, extra, answers)


def _combine(question: str, parts: list[str], extra: list[str], answers: list[dict]) -> dict:
    """One response from the per-question answers: a summary section per question; KPIs / charts / tables /
    insights / sources in question order (ids prefixed so they stay unique; each table keeps the trace id it
    pages from)."""
    out = copy.deepcopy(answers[0])
    out["question"] = question
    summary = "\n\n".join(f"**{i + 1}. {p}**\n{a.get('summary') or ''}" for i, (p, a) in enumerate(zip(parts, answers)))
    if extra:
        summary += "\n\n" + f"Not answered here (ask separately): {'; '.join(extra)}"
    out["summary"] = summary
    for key in ("kpis", "charts", "tables", "insights", "warnings", "citations"):
        merged, seen = [], set()
        for i, a in enumerate(answers):
            trace = (a.get("debug") or {}).get("trace_id")
            for j, item in enumerate(a.get(key) or []):
                if isinstance(item, dict):
                    item = dict(item)
                    if "id" in item:
                        item["id"] = f"q{i + 1}-{item['id']}"
                    if key == "tables":
                        item.setdefault("trace_id", trace)
                        item.setdefault("table_index", j)
                sig = json.dumps(item, sort_keys=True, default=str) if key != "tables" else id(item)
                if sig not in seen:
                    seen.add(sig)
                    merged.append(item)
        out[key] = merged
    out["suggested_followups"] = list(answers[-1].get("suggested_followups") or [])
    out["suggested_followup_labels"] = answers[-1].get("suggested_followup_labels")
    out["refused"] = all(a.get("refused") for a in answers)
    out["debug"] = {**(answers[0].get("debug") or {}),
                    "parts": [{"question": p, "trace_id": (a.get("debug") or {}).get("trace_id"),
                               "refused": bool(a.get("refused"))} for p, a in zip(parts, answers)],
                    "not_run": extra}
    return out


def _rate_limit_key(req: AIQueryRequest | TranslateRequest, request: Request) -> str:
    """Per-session when a session already exists; a brand-new chat (no
    session_id yet) is keyed by client IP instead, since there is no other
    identity to rate-limit against for its first message."""
    return f"ratelimit:{req.session_id}" if req.session_id else f"ratelimit:ip:{request.client.host if request.client else 'unknown'}"


def _check_rate_limit(req: AIQueryRequest | TranslateRequest, request: Request) -> None:
    """Redis-backed fixed window (REDIS_RATE_LIMIT per REDIS_RATE_WINDOW seconds).
    Bypassed (never blocks) when Redis is unreachable -- requirement: a cache/
    rate-limit layer going down must never take real traffic down with it."""
    allowed = redis_client.rate_limit_allow(_rate_limit_key(req, request), config.REDIS_RATE_LIMIT, config.REDIS_RATE_WINDOW)
    if allowed is False:
        raise HTTPException(status_code=429, detail=f"Too many requests -- limit is {config.REDIS_RATE_LIMIT} per "
                                                     f"{config.REDIS_RATE_WINDOW}s. Please slow down and try again shortly.")


@app.post("/api/ai-query")
def ai_query(req: AIQueryRequest, request: Request) -> dict:
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    _check_rate_limit(req, request)
    with prewarm.live_question():
        return answer_message(question, req.session_id, prior_questions=req.prior_questions,
                               via_followup=bool(req.via_followup), response_language=req.response_language,
                               canonical_question=req.canonical_question)


@app.post("/api/ai-query/cancel")
def cancel_query(req: CancelRequest) -> dict:
    """Stop button: the streamed answer with this request_id stops at its next step and is not
    saved to the chat. Unknown / already finished ids are a no-op."""
    with _running_lock:
        flag = _running.get(req.request_id)
    if flag is not None:
        flag.set()
        log.info("stream %s cancelled by the user", req.request_id)
    return {"cancelled": flag is not None, "request_id": req.request_id}


@app.post("/api/ai-query/stream")
def ai_query_stream(req: AIQueryRequest, request: Request) -> StreamingResponse:
    """Same answer as /api/ai-query, streamed as newline-delimited JSON events:
      {"type": "status", "message": "..."}            pipeline progress
      {"type": "partial", "kpis", "charts", "tables"}  the numbers, once the SQL ran
      {"type": "summary_delta", "text": "..."}         the written answer, piece by piece
      {"type": "done", "response": {...}}              the final response (as /api/ai-query)
      {"type": "error", "message": "..."}"""
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")
    _check_rate_limit(req, request)
    events: queue.Queue = queue.Queue()
    cancel = threading.Event()
    if req.request_id:
        with _running_lock:
            _running[req.request_id] = cancel

    def emit(event: dict) -> None:
        if cancel.is_set():
            raise QueryCancelled()
        events.put(event)

    def work() -> None:
        _cancel_flag.event = cancel
        try:
            with prewarm.live_question(), llm_gateway.cancel_on(cancel):  # Stop also halts LLM failover / waits
                response = answer_message(question, req.session_id, prior_questions=req.prior_questions,
                                           via_followup=bool(req.via_followup), emit=emit,
                                           response_language=req.response_language,
                                           canonical_question=req.canonical_question)
            events.put({"type": "done", "response": response})
        except QueryCancelled:
            log.info("stream %s stopped -- answer not stored", req.request_id)
            events.put({"type": "error", "message": "Stopped."})
        except Exception as exc:  # answer_question already turns pipeline failures into answers
            log.exception("stream request failed")
            events.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            _cancel_flag.event = None
            if req.request_id:
                with _running_lock:
                    _running.pop(req.request_id, None)
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while True:
            event = events.get()
            if event is None:
                return
            yield json.dumps(event, ensure_ascii=False, default=str) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class TranslateRequest(BaseModel):
    session_id: str
    trace_id: str
    target_language: str


@app.post("/api/translate")
def translate_answer(req: TranslateRequest, request: Request) -> dict:
    """An earlier answer's text in another language, for the language dropdown. The stored
    answer -- its original wording and validated numbers -- is translated: no SQL, no new chat
    message, KPI cards / charts / tables untouched. target_language 'auto' returns the original.
    A failed translation is not an error: the original text comes back with
    translation.status 'failed'."""
    _check_rate_limit(req, request)
    message = _answer_by_trace(sessions, req.session_id, req.trace_id)
    if message is None:
        raise HTTPException(status_code=404, detail="That answer is not in this chat any more.")
    original = message["response"]
    target = language.normalize_preference(req.target_language)
    with prewarm.live_question():
        out = original if target == language.AUTO else language.translate_response(original, target)
    return {"trace_id": req.trace_id, "target_language": target,
            "answer_language": out.get("answer_language") or "en",
            "summary": out.get("summary") or "", "insights": out.get("insights") or [],
            "warnings": out.get("warnings") or [],
            # values unchanged; display_* fields / column_labels carry the translated labels
            "kpis": out.get("kpis") or [], "charts": out.get("charts") or [], "tables": out.get("tables") or [],
            "suggested_followups": out.get("suggested_followups") or [],
            "suggested_followup_labels": out.get("suggested_followup_labels"),
            "resolved_question_label": out.get("resolved_question_label"),
            "translation": out.get("translation") or {"target": target, "status": "skipped"}}


# --------------------------------------------------------------------------- #
# Question log (outputs/logs/questions.jsonl, llm_calls.jsonl)
# --------------------------------------------------------------------------- #

def _read_jsonl(name: str, max_lines: int = 20000) -> list[dict]:
    """The newest `max_lines` records of outputs/logs/<name>.jsonl, newest first."""
    path = os.path.join(config.LOG_DIR, f"{name}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        lines = deque(fh, maxlen=max_lines)
    out = []
    for line in reversed(lines):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


@app.get("/api/history")
def history(limit: int = 50, offset: int = 0, q: str | None = None, session_id: str | None = None,
            errors_only: bool = False) -> dict:
    records = _read_jsonl("questions")
    if session_id:
        records = [r for r in records if r.get("session_id") == session_id]
    if q:
        needle = q.lower()
        records = [r for r in records if needle in json.dumps(
            [r.get("question"), r.get("resolved_question"), r.get("summary"), r.get("sql")], default=str).lower()]
    if errors_only:
        records = [r for r in records if r.get("error") or r.get("refused")]
    limit = max(1, min(limit, 500))
    items = [{k: r.get(k) for k in ("at", "trace_id", "session_id", "question", "resolved_question", "kind", "domain",
                                    "topics", "rows", "refused", "error", "total_ms", "models", "llm_calls",
                                    "tokens", "summary")} for r in records[offset: offset + limit]]
    for it in items:  # the log keeps the whole answer since P1-2; this list stays the 500-character preview it was
        if isinstance(it.get("summary"), str):
            it["summary"] = it["summary"][:500]
    return {"total": len(records), "offset": offset, "items": items}


@app.get("/api/history/{trace_id}")
def history_item(trace_id: str) -> dict:
    record = next((r for r in _read_jsonl("questions") if r.get("trace_id") == trace_id), None)
    if record is None:
        raise HTTPException(status_code=404, detail="No question with that trace id in the log.")
    calls = [c for c in _read_jsonl("llm_calls", max_lines=50000) if c.get("trace_id") == trace_id]
    return {**record, "llm_call_log": list(reversed(calls))}


class TablePageRequest(BaseModel):
    trace_id: str
    page: int = 1
    page_size: int = 50
    table_index: int = 0          # 0 = the answer's main table, i = its extra query i
    offset: int | None = None     # explicit first row (overrides page) -- the UI continues after the
                                  # rows the answer itself showed (e.g. a top-5 answer, then rows 6..)


_MAX_PAGE_SIZE = 500          # any rows-per-page the user types, 1.._MAX_PAGE_SIZE
_TOTALS: dict[tuple[str, int], int] = {}     # (trace_id, table) -> total rows, counted once


def _without_limit(sql: str, engine: str) -> str:
    import sqlglot

    dialect = "postgres" if engine == "postgres" else "presto"
    tree = sqlglot.parse_one(sql, dialect=dialect)
    tree.set("limit", None)
    tree.set("offset", None)
    return tree.sql(dialect=dialect)


def _paged_sql(sql: str, engine: str, offset: int, size: int) -> str:
    """The query's own ORDER BY kept, its LIMIT replaced by this page's OFFSET / LIMIT
    (OFFSET before LIMIT is valid in both Postgres and Trino/Athena)."""
    return f"{_without_limit(sql, engine)} OFFSET {int(offset)} LIMIT {int(size)}"


def _answer_sql(trace_id: str, table_index: int) -> tuple[str, str, str | None]:
    """An earlier answer's validated SQL (by trace_id), re-checked by the SQL guard:
    (normalized sql, engine, athena database). Raises 404 / 422 like the table endpoints."""
    from gmr_agents.catalog.catalog import get_catalog
    from gmr_agents.guards import sql_guard

    record = next((r for r in _read_jsonl("questions") if r.get("trace_id") == trace_id), None)
    sqls = ([record.get("sql")] + list(record.get("extra_sql") or [])) if record else []
    if not record or table_index < 0 or table_index >= len(sqls) or not sqls[table_index]:
        raise HTTPException(status_code=404, detail="No table for that answer -- ask the question again.")
    sql = str(sqls[table_index])
    catalog = get_catalog("mdm" if "hes_gold." in sql else "wfm")
    guard = sql_guard.check_sql_safety(sql, catalog)
    if not guard["ok"]:
        raise HTTPException(status_code=422, detail="That answer's query can no longer be validated.")
    base, engine = guard["normalized_sql"], guard["data_engine"]
    first = next((t for t in catalog.list_tables() if f".{t.table_name}" in base), None)
    return base, engine, (first.database if first is not None and engine == "athena" else None)


class TableExportRequest(BaseModel):
    trace_id: str
    table_index: int = 0
    format: str = "csv"                   # csv | xlsx
    labels: list[str] | None = None       # the table's on-screen column headers (same order as the SQL)
    title: str | None = None


EXPORT_MAX_ROWS = 100_000


@app.post("/api/table-export")
def table_export(req: TableExportRequest) -> Response:
    """The full table behind an answer as CSV / Excel: the answer's validated SQL re-checked by the
    SQL guard and re-run read-only without its display LIMIT (capped at EXPORT_MAX_ROWS). Runs only
    when the user clicks Download -- no LLM call, nothing on the question path."""
    import io

    import pandas as pd

    from gmr_agents.execution import executor

    if req.format not in ("csv", "xlsx"):
        raise HTTPException(status_code=422, detail="format must be csv or xlsx.")
    rep = _REPORTS.get(req.trace_id)
    if rep is not None and 0 <= req.table_index < len(rep["tables"]):
        # A report's tables are small and already computed (one is built by code, with no SQL): exactly as shown.
        t = rep["tables"][req.table_index]
        df = pd.DataFrame(t["rows"], columns=t["columns"])
    else:
        base, engine, database = _answer_sql(req.trace_id, req.table_index)
        try:
            df = executor.run_sql(f"{_without_limit(base, engine)} LIMIT {EXPORT_MAX_ROWS}", database, engine)
        except Exception as exc:
            log.warning("table export %s/%s failed: %s", req.trace_id, req.table_index, exc)
            raise HTTPException(status_code=503, detail="The table could not be exported -- please try again.") from None
    if req.labels and len(req.labels) == len(df.columns):
        df.columns = [str(c) for c in req.labels]
    safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in (req.title or "table")).strip()[:60] or "table"
    headers = {"Content-Disposition": f'attachment; filename="{safe}.{req.format}"',
               "X-Row-Count": str(len(df)), "X-Truncated": "1" if len(df) >= EXPORT_MAX_ROWS else "0"}
    if req.format == "csv":
        # BOM so Excel opens Hindi / special characters correctly.
        return Response("﻿" + df.to_csv(index=False), media_type="text/csv; charset=utf-8", headers=headers)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        df.to_excel(xl, index=False, sheet_name="data")
    return Response(buf.getvalue(), headers=headers,
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.get("/api/report-export/{trace_id}")
def report_export(trace_id: str, format: str = "xlsx") -> Response:
    """A whole report (presentation/report.py) as one Excel workbook -- a Summary sheet (summary + actions) and one
    sheet per table -- or one HTML page. From the figures already shown: no query, no LLM call."""
    import html
    import io

    import pandas as pd

    rep = _REPORTS.get(trace_id)
    if rep is None:
        raise HTTPException(status_code=404, detail="That report is no longer in memory -- ask for it again.")
    safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in rep["title"]).strip()[:80] or "report"
    if format == "html":
        parts = [f"<h1>{html.escape(rep['title'])}</h1>",
                 "".join(f"<p>{html.escape(line.replace('**', ''))}</p>" for line in rep["summary"].splitlines()),
                 "<h2>Recommended actions</h2><ul>" + "".join(f"<li>{html.escape(a)}</li>" for a in rep["insights"]) + "</ul>"]
        for t in rep["tables"]:
            parts.append(f"<h2>{html.escape(t['heading'])}</h2>"
                         + pd.DataFrame(t["rows"], columns=t["columns"]).to_html(index=False, na_rep="", border=0))
        page = ("<!doctype html><meta charset='utf-8'><title>" + html.escape(rep["title"]) + "</title><style>body{font-family:"
                "system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1f2937}table{border-collapse:"
                "collapse;margin-bottom:16px;font-size:13px}td,th{border:1px solid #d1d5db;padding:4px 8px;text-align:left}"
                "th{background:#f3f4f6}</style>" + "".join(parts))
        return Response(page, media_type="text/html; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{safe}.html"'})
    if format != "xlsx":
        raise HTTPException(status_code=422, detail="format must be xlsx or html.")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        summary = [line.replace("**", "") for line in rep["summary"].splitlines()] + ["", "Recommended actions:"] \
            + [f"- {a}" for a in rep["insights"]]
        pd.DataFrame({rep["title"]: summary}).to_excel(xl, index=False, sheet_name="Summary")
        used = {"Summary"}
        for t in rep["tables"]:
            name = "".join(ch for ch in t["heading"] if ch not in "[]:*?/\\")[:31] or "Table"
            while name in used:
                name = name[:28] + f"_{len(used)}"
            used.add(name)
            pd.DataFrame(t["rows"], columns=t["columns"]).to_excel(xl, index=False, sheet_name=name)
    return Response(buf.getvalue(), headers={"Content-Disposition": f'attachment; filename="{safe}.xlsx"'},
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.post("/api/table-page")
def table_page(req: TablePageRequest) -> dict:
    """One page of an earlier answer's table, server-side: the answer's already
    validated SQL (looked up by trace_id) is re-checked by the SQL guard and the
    read-only layer and run with OFFSET / LIMIT -- no LLM call, no new SQL, and
    the rows never enter an LLM prompt."""
    from gmr_agents.presentation.blocks import month_cols, raw_cols, table_cell
    from gmr_agents.execution import executor

    if req.page < 1 or not 1 <= req.page_size <= _MAX_PAGE_SIZE:
        raise HTTPException(status_code=422, detail=f"page must be >= 1 and page_size between 1 and {_MAX_PAGE_SIZE}.")
    base, engine, database = _answer_sql(req.trace_id, req.table_index)
    key = (req.trace_id, req.table_index)
    try:
        if key not in _TOTALS:
            # Same total the answer reported: the query without its LIMIT (a 'top 5' answer is page 1
            # of the full ranking; 'Next' continues it).
            _TOTALS[key] = int(executor.run_sql(f"SELECT COUNT(*) AS n FROM ({_without_limit(base, engine)}) AS counted",
                                                database, engine).iloc[0, 0])
        total = _TOTALS[key]
        offset = req.offset if req.offset is not None and req.offset >= 0 else (req.page - 1) * req.page_size
        if offset >= max(total, 1):
            raise HTTPException(status_code=416, detail=f"Page {req.page} is past the last page.")
        df = executor.run_sql(_paged_sql(base, engine, offset, req.page_size), database, engine)
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("table page %s/%s failed: %s", req.trace_id, req.page, exc)
        raise HTTPException(status_code=503, detail="The page could not be loaded -- please try again.") from None
    pages = max(1, -(-total // req.page_size))
    raw, months = raw_cols(df.columns), month_cols(df)
    has_next = offset + len(df) < total
    return {"columns": [str(c) for c in df.columns], "rows": [[table_cell(v, i in raw, i in months) for i, v in enumerate(r)]
                                                         for r in df.itertuples(index=False)],
            "pagination": {"page": req.page, "page_size": req.page_size, "total_count": total, "total_pages": pages,
                           "has_next": has_next, "has_previous": offset > 0, "offset": offset}}


@app.get("/api/llm/status")
def llm_status() -> dict:
    return {"models": llm_gateway.model_status(), "max_repairs": config.LLM_MAX_REPAIRS,
            "question_budget_seconds": config.QUESTION_LLM_BUDGET_SECONDS}


@app.get("/api/metrics")
def service_metrics(hours: float = 24.0) -> dict:
    """P50/P95 latency and time to first token, tokens, cost, LLM / tool / DB work, refusal /
    busy / repair / number-correction rates, cache hit rate and SLO targets (gmr_agents/metrics.py)."""
    from gmr_agents.ops import metrics

    return metrics.compute(max(0.1, min(hours, 24 * 30)))


# --------------------------------------------------------------------------- #
# Feedback, learning, alerts, data health (gmr_agents/ops/learning.py, alerts.py,
# schema_watch.py) -- computed from the logs; no LLM call, no DB query, not on the
# question path.
# --------------------------------------------------------------------------- #

class FeedbackRequest(BaseModel):
    trace_id: str
    rating: str                      # up | down | clear
    session_id: str | None = None
    reason: str | None = None        # see learning.REASONS (downvotes only)
    comment: str | None = None


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest) -> dict:
    from gmr_agents.ops import learning

    try:
        record = learning.record_feedback(req.trace_id, req.rating, session_id=req.session_id,
                                          reason=req.reason, comment=req.comment)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"ok": True, "trace_id": record["trace_id"], "rating": record["rating"]}


@app.get("/api/feedback")
def session_feedback(session_id: str) -> dict:
    """{trace_id: 'up'|'down'} for one session -- the thumbs state after a reload."""
    from gmr_agents.ops import learning

    return {"session_id": session_id, "votes": learning.session_votes(session_id)}


@app.get("/api/insights/quality")
def quality_insights(hours: float = 168.0) -> dict:
    """Root causes, frequently unanswered questions, recurring failures, model comparison,
    feedback and auto-generated regression cases (gmr_agents/ops/learning.py)."""
    from gmr_agents.ops import learning

    return learning.compute(max(1.0, min(hours, 24 * 30)))


@app.get("/api/alerts")
def current_alerts(hours: float = 24.0) -> dict:
    """Quality / latency regressions vs the previous 7 days, SLO breaches, failing models,
    new failure patterns, low satisfaction, schema changes, stale sources."""
    from gmr_agents.ops import alerts

    d = alerts.compute(max(1.0, min(hours, 24 * 7)))
    return {k: v for k, v in d.items() if not k.startswith("_")}


@app.get("/api/insights/observability")
def observability_report(hours: float = 168.0, format: str = "json"):
    """Production observability (gmr_agents/ops/observability.py): agent-wise tokens, stage latency, P99,
    provider errors, SQL success, every repair, business categories, measured vs unverified accuracy,
    trends and window-over-window changes. Logs only -- never fails a chat request."""
    from gmr_agents.ops import observability

    try:
        rep = observability.compute(max(1.0, min(hours, 24 * 60)))
    except Exception as exc:
        log.exception("observability report failed")
        return JSONResponse({"error": f"observability report unavailable ({type(exc).__name__})"}, status_code=503)
    if format == "md":
        return Response(observability.to_markdown(rep), media_type="text/markdown; charset=utf-8")
    if format == "html":
        return Response(observability.to_html(rep), media_type="text/html; charset=utf-8")
    return rep


@app.get("/api/investigations")
def list_investigations(limit: int = 50, q: str | None = None) -> dict:
    """Recorded investigations (newest first), or those similar to `q` (cross-session memory)."""
    if q:
        return {"items": investigations.related(q, limit=max(1, min(limit, 20)), min_sim=0.2)}
    return {"items": investigations.recent(max(1, min(limit, 500)))}


@app.post("/api/investigations/{inv_id}/recheck")
def recheck_investigation(inv_id: str) -> dict:
    """Decision-impact tracking: re-run the investigation's query read-only and compare the lead
    and the total now with when it was investigated. No LLM call."""
    got = investigations.recheck(inv_id)
    if not got.get("ok") and got.get("error") == "investigation not found":
        raise HTTPException(status_code=404, detail="investigation not found")
    got.pop("record", None) if got.get("ok") else None
    return got


@app.get("/api/insights/digest")
def insights_digest(hours: float = 24.0, format: str = "json"):
    """The daily digest: headline numbers, alerts, most-asked topics, why answers failed."""
    from gmr_agents.ops import alerts

    d = alerts.digest(max(1.0, min(hours, 24 * 7)))
    if format == "md":
        return Response(alerts.to_markdown(d), media_type="text/markdown; charset=utf-8")
    return d


@app.get("/api/data/schema-changes")
def schema_changes(hours: float = 168.0) -> dict:
    from gmr_agents.ops import schema_watch

    return {"changes": schema_watch.recent(max(1.0, min(hours, 24 * 90)))}


@app.get("/api/data/freshness")
def data_freshness() -> dict:
    """Every source table's 'data up to' date and whether it is behind (from the data skeleton)."""
    from gmr_agents.ops import alerts

    items = alerts.stale_sources()
    return {"tables": sorted(items, key=lambda i: (not i["stale"], i["table"])),
            "stale": sum(1 for i in items if i["stale"])}


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #

@app.get("/api/sessions/{session_id}/export")
def export_session(session_id: str, format: str = "md", include_sql: bool = False,
                   trace_id: str | None = None) -> Response:
    """The whole conversation as Markdown, a printable HTML page or JSON -- from the stored
    answers (no query re-run, no LLM call). With trace_id: just that one question and answer
    (the answer card's Export button)."""
    from gmr_agents.ops import export

    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    name = session.get("session_name") or "chat"
    if trace_id:
        session = export.single_turn(session, trace_id)
        if session is None:
            raise HTTPException(status_code=404, detail="That answer is not in this chat any more.")
        name = f"{name[:50]}-answer"
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)[:60] or "chat"
    if format == "html":
        body, media, ext = export.to_html(session, include_sql), "text/html; charset=utf-8", "html"
    elif format == "json":
        body, media, ext = export.to_json(session), "application/json", "json"
    else:
        body, media, ext = export.to_markdown(session, include_sql), "text/markdown; charset=utf-8", "md"
    return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{safe}.{ext}"'})

@app.get("/api/sessions")
def list_sessions() -> list[dict]:
    return sessions.list_sessions()


@app.get("/api/sessions/search")
def search_sessions(q: str = "", limit: int = 50) -> list[dict]:
    """Full-text search over every chat's title, questions and answers (all words must match),
    archived chats included; each hit carries a snippet of the matching message."""
    return sessions.search(q, max(1, min(limit, 200)))


@app.get("/api/folders")
def list_folders() -> list[dict]:
    return sessions.list_folders()


@app.post("/api/folders")
def create_folder(req: FolderRequest) -> dict:
    return sessions.create_folder(req.name)


@app.patch("/api/folders/{folder_id}")
def update_folder(folder_id: str, req: FolderPatchRequest) -> dict:
    folder = sessions.update_folder(folder_id, req.name, req.pinned)
    if folder is None:
        raise HTTPException(status_code=404, detail="Folder not found.")
    return folder


@app.delete("/api/folders/{folder_id}")
def delete_folder(folder_id: str) -> dict:
    """Deletes only the folder; its chats move back to the main list."""
    if not sessions.delete_folder(folder_id):
        raise HTTPException(status_code=404, detail="Folder not found.")
    return {"deleted": True, "folder_id": folder_id}


@app.post("/api/sessions")
def create_session(req: SessionCreateRequest) -> dict:
    return sessions.create_session(req.session_name or "New Session", temporary=req.temporary)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.patch("/api/sessions/{session_id}")
def patch_session(session_id: str, req: SessionPatchRequest) -> dict:
    changes = {k: getattr(req, k) for k in ("pinned", "archived", "folder_id") if k in req.model_fields_set}
    if any(changes.get(k) is None for k in ("pinned", "archived") if k in changes):
        raise HTTPException(status_code=400, detail="pinned/archived must be true or false.")
    try:
        updated = sessions.patch_session(session_id, req.session_name, **changes)
    except KeyError:
        raise HTTPException(status_code=404, detail="Folder not found.")
    if updated is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return updated


@app.post("/api/sessions/{session_id}/truncate")
def truncate_session(session_id: str, req: SessionTruncateRequest) -> dict:
    """Edit-and-resubmit: keep the first `keep` messages and drop the rest, so the
    question asked again replaces the old answer (and later turns) in the chat and its memory."""
    if req.keep < 0:
        raise HTTPException(status_code=400, detail="keep must be >= 0.")
    session = sessions.truncate_messages(session_id, req.keep)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    if not sessions.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


# --------------------------------------------------------------------------- #
# Datasets -- synthesized from the live MDM/WFM catalog, not an ingested file.
# There is no upload/reset here: "dataset" just means "a table this app can
# currently query," refreshed from Athena/Postgres via schema/catalog.py.
# --------------------------------------------------------------------------- #

@app.get("/api/datasets")
def list_datasets() -> dict:
    datasets = []
    for domain in ("mdm", "wfm"):
        for t in get_catalog(domain).list_tables():
            datasets.append({
                "dataset_id": t.qualified_name,
                "display_name": t.table_name,
                "domain": domain,
                "row_count": t.row_count,
                "loaded_at": None,
                "is_default": False,
            })
    return {"datasets": datasets}
