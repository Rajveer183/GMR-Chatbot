"""LangGraph orchestration for the GMR agents.

    classify -> route_domain -> plan -> execute -> verify -> shape -> narrate
        |             |             |
        v             v             v
    chitchat      refuse        refuse (unanswerable / clarify / unverified)
                  (unclear)

Mirrors backend/agent/graph.py's own shape exactly, with one new node
(route_domain) inserted before plan -- the MDM-vs-WFM decision -- and one
new terminal edge (route_domain -> refuse, for "unclear" -- which also
covers a genuinely dual-domain question, since there is no "both" domain
value by explicit instruction -- NEVER silently forced into a single
domain; see gmr_agents/router.py).

shape/narrate/classify/chitchat are imported directly from backend/agent/ --
verified reusable unchanged (see gmr_agents/README.md): they only ever read
the generic plan/result_bundle dict shapes gmr_agents/athena_executor.py
already produces in the exact same shape backend/agent/sql_executor.py
does, and backend.profiler.SchemaProfile, which gmr_agents/athena_executor.py
also builds compatibly. Only plan/execute/verify are domain-engine-specific
here, dispatching through gmr_agents/agents.py's MDMAgent/WFMAgent -- each a
thin, domain-bound wrapper around sql_planner.py + athena_executor.py +
athena_verifier.py, bound to whichever domain route_domain picked (see
agents.py's own docstring for why this is a structural wrapper, not a
behavior change).
"""

from __future__ import annotations

import logging
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from shared.agent import narrator, shape as shape_mod, smalltalk
from shared.logging_config import new_trace_id
from gmr_agents import router
from gmr_agents.agents import get_agent

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    question: str
    prior_questions: list[str]
    trace_id: str
    smalltalk: str | None
    domain: str  # "mdm" | "wfm" | "unclear"
    routing: dict
    plan: dict
    result: dict
    verification: dict
    shape: Any
    fact_sheet: dict
    trace: list[dict]
    summary: str
    insights: list[str]
    followups: list[str]
    kpis: list[dict]
    charts: list[dict]
    tables: list[dict]
    warnings: list[str]
    refused: bool
    narration_source: str
    # Shared across node_execute and node_verify: this whole pipeline gets
    # exactly ONE retry total, not one retry per stage -- whichever stage
    # fails first spends the single retry; if the retried result STILL
    # fails later (e.g. execute's retry fixes the zero-rows problem but the
    # retried query then fails verification), that failure is accepted
    # as final rather than triggering a second round-trip.
    retry_used: bool
    agent: str | None  # "mdm" | "wfm" | None (refused/chitchat)


def _log_step(state: AgentState, name: str, t0: float, **detail: Any) -> list[dict]:
    ms = round((time.perf_counter() - t0) * 1000, 1)
    tid = state.get("trace_id", "")
    detail_str = " ".join(f"{k}={v}" for k, v in detail.items() if v is not None)
    log.info("[%s] %-12s %6.1fms  %s", tid, name, ms, detail_str)
    trace = list(state.get("trace") or [])
    trace.append({"step": name, "ms": ms, **detail})
    return trace


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #

def node_classify(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    kind = smalltalk.classify(state["question"])
    trace = _log_step(state, "classify", t0, smalltalk=kind)
    return {"smalltalk": kind, "trace": trace}


_CHITCHAT_EXAMPLES = [
    "Which zone has the highest total theft risk score?",
    "How many complaints are there in the VARANASI II zone?",
    "Which agency completed the most meter installations on 2026-06-01?",
]


def node_chitchat(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    kind = state["smalltalk"]
    # backend/agent/smalltalk.py's "greeting"/"help" replies are written for
    # its own spreadsheet-upload app ("Upload a spreadsheet and ask me
    # questions about it..."), which is simply wrong here -- there is no
    # upload flow, and passing it an empty dataset list (there being no
    # equivalent concept here) always selects exactly that wrong branch. Its
    # other replies ("thanks"/"farewell"/"ack") only ever say generic "your
    # data" phrasing, so those stay shared/reused as-is.
    if kind == "greeting":
        summary = (
            "Hello! Ask me anything about GMR's live meter data (theft/loss, voltage quality, "
            "billing) or field operations (complaints, installations, technician activity)."
        )
        followups = list(_CHITCHAT_EXAMPLES)
    elif kind == "help":
        summary = (
            "I answer questions about Meter Data Management (theft/loss, voltage quality, billing) "
            "and Workforce Management (complaints, installations, technician/agency activity) -- "
            "totals, rankings, breakdowns and lookups, from live data. Try one of these:"
        )
        followups = list(_CHITCHAT_EXAMPLES)
    else:
        summary, followups = smalltalk.respond(kind, [])
    trace = _log_step(state, "chitchat", t0, kind=kind)
    return {
        "plan": {"answer_kind": kind, "planner": "smalltalk"}, "summary": summary,
        "insights": [], "followups": followups, "kpis": [], "charts": [], "tables": [],
        "warnings": [], "refused": False, "narration_source": "smalltalk", "agent": None, "trace": trace,
    }


def node_route_domain(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    decision = router.classify_intent(
        state["question"], state.get("prior_questions") or [], trace_id=state.get("trace_id", ""),
    )
    trace = _log_step(
        state, "route_domain", t0, domain=decision["domain"], source=decision["signal_source"],
        confidence=decision["confidence"],
    )
    return {"domain": decision["domain"], "routing": decision, "trace": trace}


def node_plan(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    domain = state["domain"]
    agent = get_agent(domain)
    plan = agent.plan(state["question"], prior_questions=state.get("prior_questions") or [])
    reasoning = plan.get("reasoning")
    trace = _log_step(
        state, "plan", t0, domain=domain, kind=plan.get("answer_kind"), tables=plan.get("tables"),
        metrics=[m.get("alias") for m in plan.get("metrics") or []],
        reasoning=(reasoning[:200] + "...") if reasoning and len(reasoning) > 200 else reasoning,
    )
    return {"plan": plan, "trace": trace}


def node_execute(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    domain = state["domain"]
    agent = get_agent(domain)
    plan = state["plan"]
    result = agent.execute(plan)

    # Same zero-scope-rows retry as backend/agent/graph.py::node_execute --
    # a filter matching zero rows in THIS domain's tables is not reliable
    # evidence the real answer is zero (a table can easily cover only some
    # of a value's real occurrences). But NOT when execute_sql's own
    # "execution_error" flag says the query never actually ran at all (a
    # connectivity failure or a genuine execution error) -- scope_rows is
    # 0 there too, but retrying with a different SQL plan can only fail
    # the exact same way again (confirmed live: a Postgres connection
    # timeout burned a second ~20s LLM round-trip for nothing before this
    # check existed, retrying an unrelated plan against a database that
    # was simply unreachable).
    retry_used = bool(state.get("retry_used"))
    if (
        not retry_used and result.get("scope_rows") == 0 and not result.get("execution_error")
        and plan.get("metrics") and plan.get("sql")
    ):
        retry_hint = (
            "Your previous query matched ZERO rows. Before concluding the answer is genuinely "
            "zero: check whether a filter's literal text value has a small spelling difference "
            "from the real stored value (retry with SQL LIKE on the single most distinctive word "
            "in the value, not the whole phrase), and whether a different table/join in this "
            "domain's schema covers this value more completely than the one you used."
        )
        retried_plan = agent.plan(
            state["question"], state.get("prior_questions") or [], retry_hint=retry_hint,
        )
        retry_used = True  # spent here whether or not it actually helps -- see node_verify
        if retried_plan.get("sql"):
            retried_result = agent.execute(retried_plan)
            if retried_result.get("scope_rows"):
                plan, result = retried_plan, retried_result

    headline = result.get("headline")
    trace = _log_step(
        state, "execute", t0, scope_rows=result.get("scope_rows"), group_count=result.get("group_count"),
        headline=f"{headline['label']}={headline['value']}" if headline else None,
    )
    return {"plan": plan, "result": result, "trace": trace, "retry_used": retry_used}


def node_verify(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    domain = state["domain"]
    agent = get_agent(domain)
    plan, result = state["plan"], state["result"]
    verification = agent.verify(plan, result)

    # Shares the SAME one-retry budget as node_execute's own zero-rows
    # retry above -- if that already fired for this request, this stage
    # accepts whatever verification says rather than spending a second
    # round-trip. See AgentState.retry_used's own docstring for why.
    retry_used = bool(state.get("retry_used"))
    if not retry_used and not verification.get("verified", True) and verification.get("note"):
        retried_plan = agent.plan(
            state["question"], state.get("prior_questions") or [],
            retry_hint=(
                f"Your previous answer failed an independent double-check: {verification['note']} "
                f"Reconsider which table, column, or join actually answers this question and "
                f"write a genuinely different query -- do not just repeat the same SQL."
            ),
        )
        retry_used = True
        if retried_plan.get("sql"):
            retried_result = agent.execute(retried_plan)
            retried_verification = agent.verify(retried_plan, retried_result)
            if retried_verification.get("verified", True):
                plan, result, verification = retried_plan, retried_result, retried_verification

    trace = _log_step(state, "verify", t0, verified=verification.get("verified"), recomputed=verification.get("recomputed"))
    if not verification.get("verified", True):
        log.warning("[%s] verification FAILED: %s", state.get("trace_id", ""), verification.get("note"))
    return {"plan": plan, "result": result, "verification": verification, "trace": trace, "retry_used": retry_used}


def node_shape(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    domain = state["domain"]
    agent = get_agent(domain)
    plan, result = state["plan"], state["result"]
    profile = agent.build_profile(plan)
    dataset_name = ", ".join(plan.get("tables") or [])

    decided = shape_mod.decide_shape(plan, result)
    fact_sheet = shape_mod.build_fact_sheet(state["question"], plan, result, profile, dataset_name=dataset_name)
    blocks = shape_mod.build_blocks(plan, result, decided, profile, page=1, page_size=20)
    trace = _log_step(
        state, "shape", t0, reason=decided.reason,
        kpi=len(blocks["kpis"]), chart=len(blocks["charts"]), table=len(blocks["tables"]),
    )
    return {
        "shape": decided, "fact_sheet": fact_sheet, "kpis": blocks["kpis"], "charts": blocks["charts"],
        "tables": blocks["tables"], "agent": domain, "trace": trace,
    }


def node_narrate(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    decided = state["shape"]
    written = narrator.narrate(state["question"], state["fact_sheet"], state["plan"], style=decided.narration, datasets=[])
    warnings = list(state.get("warnings") or [])
    warnings.extend(state["plan"].get("warnings") or [])
    warnings.extend(state["result"].get("warnings") or [])
    trace = _log_step(state, "narrate", t0, source=written["source"])
    return {
        "summary": written["summary"], "insights": list(written["insights"]), "followups": written["followups"],
        "warnings": warnings, "refused": False, "narration_source": written["source"], "trace": trace,
    }


def node_refuse(state: AgentState) -> AgentState:
    t0 = time.perf_counter()
    plan = state.get("plan") or {}
    verification = state.get("verification") or {}
    domain = state.get("domain")

    if domain == "unclear":
        # Also the outcome for a genuinely dual-domain question -- there is
        # no "both" domain value (removed by explicit instruction); the
        # router's own "reason" says so when that's why it landed here.
        routing = state.get("routing") or {}
        reason = routing.get("reason") or "This question doesn't clearly belong to one domain."
        # router.py's own zero-keyword-signal reason already ends with its
        # own "try naming..." guidance -- appending this node's static
        # suffix unconditionally produced a visibly duplicated "Try
        # naming..." sentence pair for that path (seen directly in an eval
        # report). Only add it when the reason doesn't already give that
        # guidance itself.
        summary = f"I'm not confident whether this is an MDM (meter data) or WFM (field service) question. {reason}"
        if "try naming" not in reason.lower():
            summary += (
                " Try naming a specific concept -- theft/voltage/billing/device status for MDM, "
                "or complaints/installations/asset records for WFM."
            )
        trace = _log_step(state, "refuse", t0, domain=domain, reason=reason[:80])
        return {
            "summary": summary, "insights": [], "followups": [], "kpis": [], "charts": [], "tables": [],
            "warnings": [], "refused": True, "narration_source": "refusal", "agent": None, "trace": trace,
        }

    reason = (plan.get("reason") or "").strip()
    from_verification = False
    if not reason and verification.get("note"):
        reason, from_verification = verification["note"], True
    if not reason:
        reason = "This question could not be answered from this domain's tables."

    if from_verification:
        summary = (
            f"I can't show a confident answer here -- a second, independent check computed a "
            f"different number than the first one. {reason} Try naming a specific table or column."
        )
    else:
        summary = f"{reason} Try rephrasing the question, or naming a specific column or table."

    trace = _log_step(state, "refuse", t0, domain=domain, reason=reason[:80])
    return {
        "summary": summary, "insights": [], "followups": [], "kpis": [], "charts": [], "tables": [],
        "warnings": list(plan.get("warnings") or []), "refused": True, "narration_source": "refusal",
        "agent": domain, "trace": trace,
    }


# --------------------------------------------------------------------------- #
# Edges
# --------------------------------------------------------------------------- #

def after_classify(state: AgentState) -> str:
    return "chitchat" if state.get("smalltalk") else "route_domain"


def after_route_domain(state: AgentState) -> str:
    return "plan" if state.get("domain") in ("mdm", "wfm") else "refuse"


def after_plan(state: AgentState) -> str:
    kind = (state.get("plan") or {}).get("answer_kind")
    return "refuse" if kind in {"unanswerable", "clarify"} else "execute"


def after_verify(state: AgentState) -> str:
    return "shape" if (state.get("verification") or {}).get("verified", True) else "refuse"


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("classify", node_classify)
    graph.add_node("chitchat", node_chitchat)
    graph.add_node("route_domain", node_route_domain)
    graph.add_node("plan", node_plan)
    graph.add_node("execute", node_execute)
    graph.add_node("verify", node_verify)
    graph.add_node("shape", node_shape)
    graph.add_node("narrate", node_narrate)
    graph.add_node("refuse", node_refuse)

    graph.set_entry_point("classify")
    graph.add_conditional_edges("classify", after_classify, {"chitchat": "chitchat", "route_domain": "route_domain"})
    graph.add_edge("chitchat", END)
    graph.add_conditional_edges("route_domain", after_route_domain, {"plan": "plan", "refuse": "refuse"})
    graph.add_conditional_edges("plan", after_plan, {"execute": "execute", "refuse": "refuse"})
    graph.add_edge("execute", "verify")
    graph.add_conditional_edges("verify", after_verify, {"shape": "shape", "refuse": "refuse"})
    graph.add_edge("shape", "narrate")
    graph.add_edge("narrate", END)
    graph.add_edge("refuse", END)
    return graph.compile()


COMPILED_GRAPH = build_graph()


def run_agent(question: str, *, prior_questions: list[str] | None = None, trace_id: str | None = None) -> AgentState:
    tid = trace_id or new_trace_id()
    log.info("[%s] QUERY  %r", tid, question)
    t0 = time.perf_counter()
    initial: AgentState = {
        "question": question, "prior_questions": prior_questions or [], "trace_id": tid,
        "warnings": [], "trace": [],
    }
    final_state = COMPILED_GRAPH.invoke(initial)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info(
        "[%s] DONE   %6.1fms total  agent=%s refused=%s  summary=%r",
        tid, total_ms, final_state.get("agent"), final_state.get("refused"), (final_state.get("summary") or "")[:80],
    )
    return final_state
