"""Builds and runs the agent graph.

Who controls it: LangGraph -- this file wires nodes and conditional edges, compiles
the graph with a checkpointer, and enforces the recursion limit; run_graph() is
the entry point called by llm_pipeline.run_agent.

Checkpointing -- OFF (2 Dec 2026)
    Nothing read the checkpoints back (no get_state / resume / interrupt), every question
    starts from a fresh state, conversation history is the session store's job, and
    "where did a question stop" is already in outputs/logs/questions.jsonl (trace, graph
    status, errors, termination). The InMemorySaver only grew without bound (every node of
    every question, never pruned) and serialized state after each node.
    To turn it back on (e.g. for human-in-the-loop interrupts, crash resume or several
    workers sharing a run): pass a saver to build_graph below -- InMemorySaver for local
    debugging, or a database-backed saver (langgraph-checkpoint-postgres' PostgresSaver on
    the existing RDS) with pruning. Nodes, routing and the None-reset reducers in state.py
    already work with a checkpointer; nothing else changes.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from gmr_agents.agents.knowledge import agent as knowledge
from gmr_agents.agents.narrator import agent as narrator
from gmr_agents.agents.router import agent as router
from gmr_agents.agents.sql_writer import agent as sql_writer
from gmr_agents.supervisor import context, routing, termination
from gmr_agents.supervisor.state import AgentState
from gmr_agents.guards import limits


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("understand", router.understand_node)
    g.add_node("controller", sql_writer.controller_node)
    g.add_node("validate", sql_writer.validate_node)
    g.add_node("execute", sql_writer.execute_node)
    g.add_node("answer", narrator.answer_node)
    g.add_node("reply", router.reply_node)
    g.add_node("explain", knowledge.explain_node)
    g.add_node("give_up", termination.give_up_node)
    g.add_node("step_limit", termination.step_limit_node)

    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", routing.after_understand,
                            {"controller": "controller", "explain": "explain", "reply": "reply", "__end__": END})
    g.add_conditional_edges("controller", routing.after_controller,
                            {"validate": "validate", "answer": "answer", "give_up": "give_up",
                             "step_limit": "step_limit", "__end__": END})
    g.add_conditional_edges("validate", routing.after_validate,
                            {"execute": "execute", "controller": "controller", "give_up": "give_up",
                             "step_limit": "step_limit"})
    g.add_conditional_edges("execute", routing.after_execute,
                            {"controller": "controller", "give_up": "give_up", "step_limit": "step_limit"})
    g.add_conditional_edges("give_up", routing.after_give_up, {"answer": "answer", "__end__": END})
    g.add_conditional_edges("step_limit", routing.after_step_limit, {"answer": "answer", "__end__": END})
    g.add_edge("answer", END)
    g.add_edge("reply", END)
    g.add_edge("explain", END)
    return g.compile(checkpointer=checkpointer)


CHECKPOINTER = None                     # off -- see "Checkpointing" in the module docstring
GRAPH = build_graph(CHECKPOINTER)


def run_graph(pipeline_state: dict[str, Any], prior_turns: list[dict] | None, session_id: str | None) -> dict[str, Any]:
    """Run one question through the graph. Fills `pipeline_state` (the dict
    run_agent returns) and returns the final graph state."""
    tid = pipeline_state["trace_id"]
    context.open_run(tid, pipeline_state)
    config = {"configurable": {"thread_id": session_id or tid, "trace_id": tid},
              "recursion_limit": limits.RECURSION_LIMIT}
    initial: AgentState = {
        "question": pipeline_state["question"], "session_id": session_id, "trace_id": tid,
        "prior_turns": _compact_turns(prior_turns), "step_count": 0, "attempt": 0, "status": "running",
        "tool_call": None, "validated": None, "last_error": None, "has_result": False, "has_fallback": False,
        "entities_checked": False, "zero_rows_retried": False, "implausible_retried": False, "route": "data",
        "triage": {}, "summary": "", "insights": [], "followups": [], "refused": False,
        # None = reset (see state.py reducers): the thread's checkpoint holds the last question's lists
        "tool_calls": None, "errors": None, "executed": None,
    }
    try:
        final = GRAPH.invoke(initial, config)
    finally:
        context.close_run(tid)
    pipeline_state["graph"] = {"status": final.get("status"), "steps": final.get("step_count"),
                               "loop_detected": routing.repeated_error(final),
                               "attempts": final.get("attempt"), "errors": [e.get("kind") for e in final.get("errors") or []]}
    return final


def _compact_turns(prior_turns: list[dict] | None) -> list[dict]:
    """Session memory goes into the checkpointed state, so keep it JSON-safe."""
    keep = ("question", "resolved_question", "summary", "context", "kind")
    return [{k: t.get(k) for k in keep if k in t} for t in (prior_turns or [])]
