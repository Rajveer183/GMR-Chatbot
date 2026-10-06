"""GMR agentic layer -- standalone FastAPI app (separate process/port from
backend/main.py's existing SQLite/CSV agent; see README.md for why).

    POST /api/ai-query   {"question": "..."}  ->
      {"agent": "mdm"|"wfm"|null, "domain_routing": {...}, "summary": "...",
       "kpis": [...], "charts": [...], "tables": [...], "insights": [...],
       "warnings": [...], "suggested_followups": [...], "refused": bool,
       "debug": {"trace_id": "...", "trace": [...]}}

Same debug.trace shape as backend/main.py's own /api/ai-query response
(one entry per pipeline stage, with its own timing) -- see gmr_agents/
graph.py::run_agent for what populates it.
"""

from __future__ import annotations

import asyncio
import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from shared import config
from shared.logging_config import configure_logging, new_trace_id
from shared.session_store import SessionStore
from gmr_agents.graph import run_agent
from gmr_agents.schema_catalog import MAX_CACHE_AGE_SECONDS, get_catalog

configure_logging()
log = logging.getLogger(__name__)

app = FastAPI(title="GMR Agentic Router (MDM/WFM)", version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# Own storage file, separate from backend/main.py's chat_sessions.json -- the
# two apps' chat histories are unrelated and must never mix.
sessions = SessionStore(os.path.join(config.OUTPUT_DIR, "gmr_chat_sessions.json"))


class AIQueryRequest(BaseModel):
    question: str
    prior_questions: list[str] | None = None
    session_id: str | None = None
    via_followup: bool | None = None


class SessionCreateRequest(BaseModel):
    session_name: str | None = None


class SessionPatchRequest(BaseModel):
    session_name: str | None = None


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
        "refused": bool(state.get("refused")),
        "debug": {
            "planner_used": plan.get("planner", "none"),
            "data_engine": plan.get("data_engine"),  # "athena" | "postgres" | None
            "sql": plan.get("sql"),
            "verification": state.get("verification") or {},
            "trace_id": state.get("trace_id"),
            "trace": state.get("trace") or [],
        },
    }


async def _refresh_one_catalog(domain: str) -> None:
    try:
        tables = await asyncio.to_thread(get_catalog(domain).refresh)
        log.info("Periodic catalog refresh: %s catalog -- %d table(s).", domain, len(tables))
    except Exception:
        # Confirmed live, not hypothetical: a transient Athena/Postgres
        # connectivity issue happened during this exact project's build.
        # One bad cycle must not kill every future one -- log and let the
        # loop's own `while True` try again next interval, still serving
        # whatever the catalog already has in memory in the meantime.
        log.exception("Periodic catalog refresh failed for %s -- will retry next cycle.", domain)


async def _periodic_catalog_refresh() -> None:
    """Keeps the in-memory catalog from exceeding MAX_CACHE_AGE_SECONDS old
    even if this process runs for days without ever restarting.
    schema_catalog.py's own staleness check (see MAX_CACHE_AGE_SECONDS'
    docstring) only ever runs ONCE per process -- the first time
    list_tables() is called after startup -- so a long-lived server that's
    never restarted would otherwise keep serving whatever it loaded at
    that first call, forever. This loop is what makes "stays fresh within
    an hour" true regardless of restarts, not just true the next time the
    process happens to restart anyway.

    Runs refresh() in a background thread (asyncio.to_thread) -- refresh()
    is a real, blocking multi-minute Athena/Postgres round-trip per
    domain, and awaiting it directly on the event loop would freeze the
    ENTIRE server (no requests served AT ALL, not just slow ones) for the
    whole duration. Both domains refresh concurrently, each in its own
    try/except, so one domain's failure doesn't block or cancel the
    other's."""
    while True:
        await asyncio.sleep(MAX_CACHE_AGE_SECONDS)
        log.info("Periodic catalog refresh: starting (mdm + wfm, in background threads).")
        await asyncio.gather(_refresh_one_catalog("mdm"), _refresh_one_catalog("wfm"))
        log.info("Periodic catalog refresh: cycle complete.")


@app.on_event("startup")
async def _startup() -> None:
    for domain in ("mdm", "wfm"):
        try:
            tables = get_catalog(domain).list_tables()
            log.info("Ready: %s catalog -- %d table(s).", domain, len(tables))
        except Exception:
            log.exception("Failed to build %s catalog at startup -- will retry on first request.", domain)
    asyncio.create_task(_periodic_catalog_refresh())
    log.info("Periodic catalog refresh scheduled every %d seconds.", MAX_CACHE_AGE_SECONDS)


@app.get("/api/health")
def health() -> dict:
    from shared import openai_llm
    return {
        "status": "ok",
        "nl2sql_enabled": openai_llm.available(),
        "mdm_tables": [t.qualified_name for t in get_catalog("mdm").list_tables()],
        "wfm_tables": [t.qualified_name for t in get_catalog("wfm").list_tables()],
    }


@app.post("/api/ai-query")
def ai_query(req: AIQueryRequest) -> dict:
    trace_id = new_trace_id()
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    session_id = req.session_id
    if not session_id or sessions.get_session(session_id) is None:
        session_id = sessions.create_session("New Session")["session_id"]
        log.info("[%s] new session created: %s", trace_id, session_id)

    prior = req.prior_questions or sessions.recent_questions(session_id)
    sessions.append_message(session_id, role="user", content=question)
    log.info("[%s] REQUEST session=%s question=%r", trace_id, session_id, question)

    state = run_agent(question, prior_questions=prior, trace_id=trace_id)
    response = _build_response(question, state)
    response["session_id"] = session_id

    sessions.append_message(
        session_id, role="assistant", content=response["summary"],
        response=response, via_followup=req.via_followup,
    )
    log.info("[%s] RESPONSE stored -> session=%s", trace_id, session_id)
    return response


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #

@app.get("/api/sessions")
def list_sessions() -> list[dict]:
    return sessions.list_sessions()


@app.post("/api/sessions")
def create_session(req: SessionCreateRequest) -> dict:
    return sessions.create_session(req.session_name or "New Session")


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = sessions.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.patch("/api/sessions/{session_id}")
def patch_session(session_id: str, req: SessionPatchRequest) -> dict:
    updated = sessions.patch_session(session_id, req.session_name)
    if updated is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return updated


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    if not sessions.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "session_id": session_id}


# --------------------------------------------------------------------------- #
# Datasets -- synthesized from the live MDM/WFM catalog, not an ingested file.
# There is no upload/reset here: "dataset" just means "a table this app can
# currently query," refreshed from Athena/Postgres via schema_catalog.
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
