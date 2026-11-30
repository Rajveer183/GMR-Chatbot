"""Glossary (agents/knowledge/glossary.py + catalog/data/glossary.yaml), 30 Nov 2026.

A plain definition question is answered by code with no LLM call; every other question must reach the normal pipeline
exactly as before. Offline: no LLM, no database.
"""

from __future__ import annotations

import json
import os
import re
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gmr_agents.agents.knowledge import glossary as GL  # noqa: E402
from gmr_agents.catalog import business_rules  # noqa: E402

PRIOR = [{"question": "How many meters were installed in Kashi?", "summary": "1,234 meters.", "kind": "data"}]


# --------------------------------------------------------------------------- data file
def test_every_entry_is_complete_and_aliases_are_unique():
    with open(GL._PATH, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    terms = raw["terms"]
    owner: dict[str, str] = {}
    for tid, t in terms.items():
        assert t.get("kind") in ("concept", "metric"), tid
        assert str(t.get("term") or "").strip() and len(str(t.get("definition") or "")) > 30, tid
        assert t.get("source") in ("gmr", "standard", "gmr+standard"), tid
        assert t.get("domain") in (None, "wfm", "mdm"), tid
        for r in t.get("related") or []:
            assert r in terms, f"{tid}: related '{r}' is not an entry"
        for a in [tid.replace("_", " "), t["term"], *(t.get("aliases") or [])]:
            key = GL._norm(a)
            assert owner.get(key, tid) == tid, f"alias '{a}' names both {owner.get(key)} and {tid}"
            owner[key] = tid


def test_no_internals_in_definitions():
    """The UI never shows SQL / table names (no-internals rule)."""
    for tid, t in GL.terms().items():
        text = str(t["definition"])
        assert not re.search(r"\b(?:SELECT|SUM\(|COUNT\(|gold_|hes_gold|hes_silver|gmr_wfm_silver|public\.)", text), tid


# --------------------------------------------------------------------------- definition questions are caught
@pytest.mark.parametrize("question, term", [
    ("What is Block Load?", "block_load"),
    ("what is blockload", "block_load"),
    ("what is block-load data?", "block_load"),
    ("What is blok load?", "block_load"),                      # one typo
    ("Explain block load", "block_load"),
    ("What is MDMS?", "mdm"),
    ("what is mdm", "mdm"),
    ("Explain SAT?", "sat"),
    ("Explain SAT", "sat"),
    ("What does SAT mean?", "sat"),
    ("SAT full form", "sat"),
    ("full form of SAT", "sat"),
    ("What is site acceptence test?", "sat"),                  # typo
    ("What does DTR mean?", "dtr"),
    ("what is a DTR", "dtr"),
    ("What does DT stand for?", "dtr"),
    ("What is HES?", "hes"),
    ("what is head end system", "hes"),
    ("What is WFM?", "wfm"),
    ("What is PMPM billing?", "pmpm"),
    ("PMPM kya hai", "pmpm"),
    ("SAT ka matlab kya hai", "sat"),
    ("Define feeder", "feeder"),
    ("What is a feeder?", "feeder"),
    ("what is gmr", "gmr"),
    ("What is the difference between MDM and WFM?", "mdm_vs_wfm"),
    ("mdm vs wfm", None),                                      # no definition wording: normal pipeline
    ("What is AT&C loss?", None),                              # a metric: 'what is' may ask for the value
    ("What does AT&C loss mean?", "atc_loss"),
    ("Define SAIDI", "saidi_saifi"),
    ("What does SAIDI stand for?", "saidi_saifi"),
    ("what does eligible MI mean", "eligible_mi"),
    ("What does eligible MI for SAT mean?", "eligible_mi"),
    ("What is meant by defect rate?", "defect_rate"),
    ("What does defect rate mean?", "defect_rate"),
    ("What do Confirmed, Reassign, Review and No data mean?", "mapping_verdicts"),
    ("What is MI and CI in the mapping audit?", "mi_ci"),
    ("What does voltage unbalance index mean?", "vui"),
    ("What is the definition of SAT percentage?", "sat_percentage"),
    ("please tell me: what is HES", "hes"),
    ("Can you explain what is meant by power factor?", None),  # 'explain what is meant by' -- left to the pipeline
    ("What is power factor?", "power_factor"),
    ("what is kVAh", "kvah"),
    ("What is an LTCT meter?", "ltct"),
    ("What is O&M?", "om"),
    ("what is never comm", "never_comm"),
    ("What does outage match mean?", "outage_match"),
])
def test_definition_questions(question, term):
    hit = GL.match(question)
    assert (hit and hit["id"]) == term, question


# --------------------------------------------------------------------------- everything else reaches the pipeline
@pytest.mark.parametrize("question", [
    "What is block load for Kashi last month?",                # mixed: place + period
    "What is the block load of meter AL1151970 on 2 August?",
    "What is SAT in Kashi?",
    "What is the SAT % in Agra?",
    "What is the SAT percentage?",                             # metric value
    "What is the defect rate?",
    "What is the defect rate of HPL?",
    "What is the total MI?",
    "What is total SAT?",
    "What is the remaining stock?",
    "What is the receivables overdue?",
    "What is the feeder loss in Agra?",
    "What is SAIDI?",                                          # metric: 'what is' can ask for the value
    "What is SAIDI for Agra last month?",
    "What is the utilization rate?",
    "What is the current stage of meter AL1151970?",
    "What is MI progress this month?",
    "How is defect rate calculated?",
    "How is the SAT percentage calculated on the dashboard?",
    "Why is SAT 13 so much lower than the others?",
    "Which OEM has the highest defect rate?",
    "How many DTRs were installed yesterday?",
    "Explain the defect rate KPI",
    "Explain the revenue not realized ageing KPI",
    "Explain Kashi's SAT trend",
    "What is SAT and how many meters are SAT done in Kashi?",
    "What is 12% of 4,214,678?",
    "What is the current status?",
    "What are the feeders with the highest loss in Agra?",
    "What are the top 10 DTs by loading?",
    "SAT",                                                     # a bare term is not a definition ask
    "block load",
    "MD",
    "Draft a message about SAT to the Agra project head",
    "What is the difference between % DT loading and % DT peak loading?",
    "What is the difference between eligible SAT and completed SAT?",
    "Compare MDM and WFM meter counts",
    "what is the md of consumer 1234567",
    "Show block load data coverage",
    "What explains the feeders with the highest loss in Agra?",
    "SAT ke baare mein Hindi mein explain karo",
    "Explain Confirmed, Reassign and Review for Kashi feeders",
])
def test_non_definition_questions_are_left_alone(question):
    assert GL.match(question) is None, question


def test_mid_conversation_the_points_at_the_previous_answer():
    # 'What is the PF?' right after an answer is about that answer's figure -- the pipeline sees the conversation.
    assert GL.match("What is the PF?", PRIOR) is None
    assert GL.match("What is the PF?")["id"] == "power_factor"
    # Unambiguous wording still answers from the glossary mid-conversation.
    assert GL.match("What does PF mean?", PRIOR)["id"] == "power_factor"
    assert GL.match("What is SAT?", PRIOR)["id"] == "sat"


def test_switch_off(monkeypatch):
    monkeypatch.setenv("GLOSSARY_ENABLED", "0")
    assert GL.match("What is block load?") is None


def test_broken_file_falls_back_to_pipeline(monkeypatch, tmp_path):
    bad = tmp_path / "glossary.yaml"
    bad.write_text("terms: [unclosed", encoding="utf-8")
    monkeypatch.setattr(GL, "_PATH", str(bad))
    monkeypatch.setattr(GL, "_loaded", None)
    assert GL.match("What is block load?") is None
    monkeypatch.setattr(GL, "_loaded", None)  # the real file is reloaded by the next test


# --------------------------------------------------------------------------- the verified question banks
def _verified_questions() -> list[str]:
    out = []
    for ex in business_rules.examples():
        q = ex.get("q")
        out.extend(str(x) for x in (q if isinstance(q, list) else [q]) if x)
    path = os.path.join(ROOT, "gmr_agents", "catalog", "data", "past_questions.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        rows = data if isinstance(data, list) else list(data.values()) if isinstance(data, dict) else []
        out.extend(str(r.get("question") or "") for r in rows if isinstance(r, dict))
    return [q for q in out if q.strip()]


def test_no_verified_data_question_is_caught():
    """Every verified example / shipped past question has checked SQL: none may be answered by the glossary."""
    questions = _verified_questions()
    assert len(questions) > 100
    caught = [q for q in questions if GL.match(q)]
    assert caught == []


# --------------------------------------------------------------------------- end to end: no LLM call
def test_definition_question_end_to_end_uses_no_llm(monkeypatch):
    from shared import llm_gateway
    from gmr_agents import llm_pipeline as P

    calls = []

    def no_llm(task, *_a, **_kw):
        calls.append(task)
        raise AssertionError(f"LLM called for a glossary question: {task}")

    monkeypatch.setattr(llm_gateway, "chat_json", no_llm)
    monkeypatch.setattr(llm_gateway, "chat_json_stream", no_llm)
    state = P.run_agent("What is Block Load?")
    assert calls == [] and state["llm_calls"] == []
    assert state["summary"].startswith("Block load") and "half-hour" in state["summary"]
    assert state["refused"] is False and state["triage"]["kind"] == "explain"
    assert not any("Related terms" in i for i in state["insights"])  # not shown (user, 30 Nov)
    assert state["triage"]["source"] == "glossary"
    assert [s["step"] for s in state["trace"]] == ["glossary"]
    assert state["execution"]["termination"] != "ERROR"


def test_data_question_still_goes_to_the_pipeline(monkeypatch):
    """A mixed question reaches the normal understand step (triage), exactly as before."""
    from shared import llm_gateway
    from gmr_agents import llm_pipeline as P

    calls = []

    def busy(task, *_a, **_kw):
        calls.append(task)
        return None  # no model available -> the pipeline's own 'AI busy' answer

    monkeypatch.setattr(llm_gateway, "chat_json", busy)
    monkeypatch.setattr(llm_gateway, "chat_json_stream", busy)
    state = P.run_agent("What is block load for Kashi last month?")
    assert "glossary" not in [s["step"] for s in state["trace"]]
    assert calls and calls[0] == "triage"
