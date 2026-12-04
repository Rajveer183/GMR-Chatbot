"""Router agent node: understand (code router, else the triage LLM) and reply
(chit-chat / out of scope). Prompt and parsing: agents/router/triage.py.

Moved from gmr_agents/graph/nodes.py unchanged (llm_pipeline helpers are now called on
their own modules).
"""

from __future__ import annotations
from typing import Any
from langchain_core.runnables import RunnableConfig
from shared import config as settings
from gmr_agents.resolvers import language
from gmr_agents.supervisor import context
from gmr_agents.supervisor.state import AgentState
from gmr_agents.agents import common as C
from gmr_agents.agents.router import triage as RT
from gmr_agents.agents.router import ambiguous as AMB
from gmr_agents.agents.knowledge import glossary as GL
from gmr_agents.agents.common import _step
from gmr_agents.agents.followups import _followup_options
from gmr_agents.supervisor.steps import _tick
import time


# --------------------------------------------------------------------------- #
# understand -- controller, first decision: what kind of request is this?
# --------------------------------------------------------------------------- #

def understand_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Who controls it: the LLM (triage call) decides kind / topics / tables /
    resolved follow-up question; a near-exact wording of a verified example is
    routed by code without an LLM call (RT._route). Before both, a plain
    definition question ('What is block load?') is answered from the glossary by
    code (agents/knowledge/glossary.py) and the graph ends (route 'answered')."""
    ctx = context.get(config)
    ps = ctx.pipeline_state
    prior = state.get("prior_turns") or []
    C._emit(ps, "status", message="Understanding your question")
    ps["memory_turns"] = prior
    if (entry := GL.match(state["question"], prior)) is not None:
        return _glossary_answer(state, ps, prior, entry)
    if (reply := AMB.match(state["question"], prior)) is not None:
        return _clarify_answer(state, ps, prior, reply)
    label = _followup_label(state["question"], prior)
    if label:
        ps["followup_type"], ps["followup_cues"] = label["type"], label["cues"]
    if label and label["type"] == "CLARIFICATION" and settings.FOLLOWUP_CLARIFY:
        # 'Break it down by circle' / 'isme pending kitne hain' with no earlier data turn in this chat (a new chat,
        # or a session that expired): nothing to resolve 'it' against -- asked back by code, no triage, no SQL.
        return _clarify_answer(state, ps, prior, _NO_CONTEXT_REPLY, outcome="follow-up with no earlier answer")
    triage = RT._route(ps, prior)
    if triage is None:
        triage = RT._triage(ps, prior)
    if triage is None:
        C._finish(ps, C._BUSY, refused=True, source="none (AI busy)")
        return {"route": "busy", "status": "busy", "refused": True, "step_count": _tick(state)}
    RT.fix_question(ps, triage, prior)  # place scope + the user's own category words, by code
    # Response language by code (gmr_agents/language.py): explicit request > dropdown > the
    # message's own language. Routing, SQL and checks only ever see the English question.
    triage["language"], ps["detected_language"] = language.resolve(
        state["question"], ps.get("language_pref") or language.AUTO, triage.get("language"), prior)
    ps["target_language"] = triage["language"]
    ps["triage"] = triage
    ps["routing"] = {"domain": triage["domain"], "topics": triage["topics"], "tables": triage["tables"],
                     "source": triage["source"]}
    if triage["question"] and triage["question"] != state["question"]:
        ps["resolved_question"] = triage["question"]
    if triage["followup"]:
        ps["followup"] = "llm"
    if label:
        # Read by the planner (how to adapt the previous SQL) and the dropped-filter check -- follow-ups only.
        triage["followup_type"] = label["type"]
    route = triage["kind"] if triage["kind"] in ("explain", "chitchat", "out_of_scope") else "data"
    return {"route": route, "triage": triage,
            "attempt": 0, "status": "running", "step_count": _tick(state)}


def _glossary_answer(state: AgentState, ps: dict, prior: list[dict], entry: dict) -> dict[str, Any]:
    """A plain 'what is <term>?' answered from catalog/data/glossary.yaml by code (agents/knowledge/glossary.py):
    no triage call, no explain call. Logged as kind 'explain' with source 'glossary'."""
    t0 = time.perf_counter()
    written = GL.answer(ps, entry, _followup_options)
    triage = {"kind": "explain", "question": state["question"], "followup": False, "domain": entry.get("domain") or "",
              "parts": [], "examples": [], "assumption": "", "topics": [], "tables": [], "reply": "",
              "source": "glossary", "glossary_term": entry["id"]}
    triage["language"], ps["detected_language"] = language.resolve(
        state["question"], ps.get("language_pref") or language.AUTO, None, prior)
    ps["target_language"] = triage["language"]
    ps["triage"] = triage
    ps["routing"] = {"domain": triage["domain"], "topics": [], "tables": [], "source": "glossary"}
    ps["answer_language"] = "en"  # written in English; main._in_language translates for another target
    _step(ps, "glossary", t0, term=entry["id"])
    C._finish(ps, written["summary"], refused=False, source="glossary", followups=written["followups"],
              insights=written["insights"], agent=triage["domain"] or None)
    return {"route": "answered", "triage": triage, "attempt": 0, "status": "answered", "step_count": _tick(state)}


_NO_CONTEXT_REPLY = ("This looks like a follow-up, but there is no earlier answer in this chat to continue (it may be a "
                     "new chat, or an earlier one that has expired). Which figure do you mean -- for example "
                     "installation progress, eligible meters pending SAT, open O&M complaints, meter stock or feeder "
                     "loss -- and for which project (Agra, Kashi or Triveni)?")


def _followup_label(question: str, prior: list[dict]) -> dict | None:
    """The follow-up type by code (resolvers/conversation_state.py), kept on the pipeline state for the log and the
    response debug. No trace step: the label alone changes no answer. None when switched off or on any failure."""
    if not settings.FOLLOWUP_STATE:
        return None
    from gmr_agents.execution import hierarchy
    from gmr_agents.resolvers import conversation_state
    try:
        return conversation_state.classify(question, prior, hierarchy.place_names())  # no wait: names once loaded
    except Exception:  # noqa: BLE001 -- a hint only; never stops a question
        return None


def _clarify_answer(state: AgentState, ps: dict, prior: list[dict], reply: str,
                    outcome: str = "asked which meters 'lagging' means") -> dict[str, Any]:
    """Wording with no agreed meaning ('show lagging meters', agents/router/ambiguous.py) asked back by code: no
    triage call, no SQL. Logged as kind 'chitchat' with source 'clarify', like triage.clarify_vague."""
    t0 = time.perf_counter()
    triage = {"kind": "chitchat", "question": state["question"], "followup": False, "domain": "",
              "parts": [], "examples": [], "assumption": "", "topics": [], "tables": [], "reply": reply,
              "source": "clarify"}
    triage["language"], ps["detected_language"] = language.resolve(
        state["question"], ps.get("language_pref") or language.AUTO, None, prior)
    ps["target_language"] = triage["language"]
    ps["triage"] = triage
    ps["routing"] = {"domain": "", "topics": [], "tables": [], "source": "clarify"}
    ps["answer_language"] = "en"  # written in English; main._in_language translates for another target
    _step(ps, "clarify", t0, outcome=outcome)
    C._finish(ps, reply, refused=False, source="clarify")
    return {"route": "answered", "triage": triage, "attempt": 0, "status": "answered", "step_count": _tick(state)}


def reply_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
    """Who controls it: application code returns the reply the triage LLM wrote."""
    triage = state["triage"]
    ps = context.get(config).pipeline_state
    C._finish(ps, triage["reply"] or "How can I help with GMR's meter programme data?",
              refused=triage["kind"] == "out_of_scope", source=triage["source"])
    # The triage LLM was asked for REPLY LANGUAGE (explicit / dropdown) or the user's own language,
    # but does not always comply: record what the reply really is in. A mismatch -- and the canned
    # English fallback -- is translated afterwards (main._in_language).
    ps["answer_language"] = language.written_in(triage["reply"], triage["language"]) if triage["reply"] else "en"
    return {"status": "refused" if triage["kind"] == "out_of_scope" else "answered", "step_count": _tick(state)}
