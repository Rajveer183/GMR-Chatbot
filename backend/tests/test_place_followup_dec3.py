"""A bare place after a data answer is that question for the place (3 Dec live: outages, then 'agra')."""

from gmr_agents.agents.router import triage


def _state(q):
    return {"question": q, "steps": [], "trace_id": "t", "trace": []}


PRIOR = [{"question": "Number of outages in Avira", "context": {"domain": "mdm"}}]


def _fake(seen):
    def fake(state, prior):
        seen["q"] = state["question"]
        return {"kind": "data", "question": "Number of outages in the Agra project", "domain": "mdm",
                "topics": ["mdm_reliability"], "tables": [], "examples": [], "assumption": ""}
    return fake


def test_bare_place_rescued_from_chitchat(monkeypatch):
    for msg in ("agra", "Agra?", "and kashi", "what about triveni?", "agra mein"):
        seen = {}
        monkeypatch.setattr(triage, "_triage", _fake(seen))
        t = {"kind": "chitchat", "question": msg, "reply": "Which metric?", "followup": False}
        assert triage.rescue_place_followup(_state(msg), t, PRIOR), msg
        assert t["kind"] == "data" and t["reply"] == "" and t["followup"]
        assert "Number of outages in Avira" in seen["q"]


def test_left_alone(monkeypatch):
    called = []
    monkeypatch.setattr(triage, "_triage", lambda s, p: called.append(1))
    chit = lambda q: {"kind": "chitchat", "question": q, "reply": "..."}
    assert not triage.rescue_place_followup(_state("agra"), chit("agra"), [])                 # first message
    assert not triage.rescue_place_followup(_state("thanks"), chit("thanks"), PRIOR)          # no place
    assert not triage.rescue_place_followup(_state("weather in agra"), chit("weather in agra"), PRIOR)  # more words
    assert not triage.rescue_place_followup(_state("agra"), {"kind": "data", "question": "x"}, PRIOR)   # not chitchat
    assert not called
