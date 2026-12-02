"""P0-2 (2 Dec 2026): 'show lagging meters' has no agreed business meaning, so it is asked back by code
(agents/router/ambiguous.py) -- no LLM call, no SQL. Explicit SAT / installation / PF questions keep their path.

Sources checked for a definition (none defines a meter-level 'lagging'): glossary.yaml, kpi_definitions.yaml,
semantic_layer.yaml, table_metadata.yaml; business_rules.yaml only has 'lagging place = lowest % SAT vs MI' (a
ranking of projects / zones) and 'lagging pf' (power factor). Offline: no LLM, no database.
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gmr_agents.agents.router import ambiguous as AMB  # noqa: E402
from gmr_agents.agents.router import triage as RT  # noqa: E402
from gmr_agents.catalog import business_rules  # noqa: E402

PRIOR = [{"question": "What is the SAT rate by project?", "summary": "Kashi is lowest at 85.95%.", "kind": "data"}]

AMBIGUOUS = [
    "Show lagging meters.",
    "show lagging meters",
    "Which meters are lagging?",
    "List the laggard meters in Kashi",
    "Kashi mein pichhde meter dikhao",
    "पिछड़े मीटर दिखाओ",
]

EXPLICIT = [
    "Show SAT pending meters.",
    "Show eligible pending SAT meters.",
    "Show meters pending installation.",
    "How many meters are pending SAT?",
    "Which project is lagging on SAT?",         # a place ranking: 'lagging' = lowest % SAT vs MI (sat_progress)
    "Which zone is lagging in installation?",
    "Show lagging PF meters",                   # the power-factor sense (mdm_power_factor 'lagging pf')
    "Which meters have lagging power factor?",
    "Meters with lagging reactive energy",
    "Which one is lagging?",                    # 19 Nov follow-up wording: no 'meters', left to the pipeline
    "Is meter AL1620978 lagging?",              # one named meter
    "Kashi mein kitne meter lag gaye?",          # Hinglish 'lag gaye' = installed
]


@pytest.mark.parametrize("question", AMBIGUOUS)
def test_ambiguous_wording_is_asked_back(question):
    assert AMB.match(question) == AMB.REPLY


@pytest.mark.parametrize("question", EXPLICIT)
def test_explicit_wording_is_left_to_the_pipeline(question):
    assert AMB.match(question) is None


def test_reply_offers_only_grounded_meter_sets_and_no_internals():
    r = AMB.REPLY
    for option in ("Low power factor", "eligible meters still pending SAT", "supplied but not yet installed",
                   "not communicating"):
        assert option in r
    assert len(r) < 300
    for internal in ("SQL", "table", "topic", "triage", "agent", "router", "gold_", "hes_"):
        assert internal not in r


def test_mid_conversation_back_reference_follows_the_context():
    assert AMB.match("Which meters are lagging there?", PRIOR) is None
    assert AMB.match("Show me those lagging meters", PRIOR) is None
    # Self-contained wording is still ambiguous mid-conversation.
    assert AMB.match("Show lagging meters", PRIOR) == AMB.REPLY


def test_no_verified_question_is_caught():
    out = []
    for ex in business_rules.examples():
        q = ex.get("q")
        out.extend(str(x) for x in (q if isinstance(q, list) else [q]) if x)
        out.extend(str(x) for x in (ex.get("suggest") or []) if isinstance(x, str))
    assert len(out) > 100
    assert [q for q in out if AMB.match(q)] == []


# --------------------------------------------------------------------------- explicit SAT routing unchanged
def _routed(question):
    t = RT._route({"question": question, "trace": [], "trace_id": "t"}, None)
    return t, (business_rules.examples()[int(t["examples"][0][1:])] if t and t.get("examples") else None)


@pytest.mark.parametrize("question", ["Show SAT pending meters.", "How many meters are pending SAT?"])
def test_plain_pending_sat_keeps_the_whole_and_parts_example(question):
    """Installed-not-SAT (whole) and eligible pending (part) stay separate: the routed example carries both."""
    t, ex = _routed(question)
    assert t is not None and "sat_progress" in t["topics"]
    sql = str(ex["sql"])
    assert "gold_mi_sat_invoice_snapshot" in sql and "gold_non_sat_ageing_snapshot" in sql


# --------------------------------------------------------------------------- end to end
def test_lagging_meters_end_to_end_uses_no_llm_and_no_sql(monkeypatch):
    from shared import llm_gateway
    from gmr_agents import llm_pipeline as P

    calls = []

    def no_llm(task, *_a, **_kw):
        calls.append(task)
        raise AssertionError(f"LLM called for an ambiguous question: {task}")

    monkeypatch.setattr(llm_gateway, "chat_json", no_llm)
    monkeypatch.setattr(llm_gateway, "chat_json_stream", no_llm)
    state = P.run_agent("Show lagging meters")
    assert calls == [] and state["llm_calls"] == []
    assert state["summary"] == AMB.REPLY
    assert state["refused"] is False
    assert state["triage"]["kind"] == "chitchat" and state["triage"]["source"] == "clarify"
    assert [s["step"] for s in state["trace"]] == ["clarify"]
    assert not state.get("sql") and not state.get("tables")


@pytest.mark.parametrize("question", ["Show eligible pending SAT meters.", "Show meters pending installation."])
def test_explicit_questions_still_reach_triage(monkeypatch, question):
    from shared import llm_gateway
    from gmr_agents import llm_pipeline as P

    calls = []

    def busy(task, *_a, **_kw):
        calls.append(task)
        return None  # no model -> the pipeline's own 'AI busy' answer

    monkeypatch.setattr(llm_gateway, "chat_json", busy)
    monkeypatch.setattr(llm_gateway, "chat_json_stream", busy)
    state = P.run_agent(question)
    assert "clarify" not in [s["step"] for s in state["trace"]]
    assert calls and calls[0] == "triage"
