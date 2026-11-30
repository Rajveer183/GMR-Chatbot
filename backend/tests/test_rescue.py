"""30 Nov: rescue re-plan (agents/sql_writer/rescue.py) -- semantic layer + domain drivers, used only on the path
that would otherwise refuse. Offline: no LLM, no database."""
import re

import yaml

from gmr_agents.agents.sql_writer import rescue
from gmr_agents.supervisor import routing

_META = "gmr_agents/catalog/data/table_metadata.yaml"


def _allowlist() -> set[str]:
    with open(_META, encoding="utf-8") as fh:
        meta = yaml.safe_load(fh)
    names = set(meta.get("wfm_postgres_tables") or [])
    for key in ("mdm_tables", "wfm_tables"):
        for tables in (meta.get(key) or {}).values():
            names.update(tables or [])
    return {n.lower() for n in names}


def test_every_metric_table_is_a_trained_table():
    allowed = _allowlist()
    for key, m in rescue.metrics().items():
        refs = re.findall(r"(?:public|hes_gold|hes_silver|gmr_wfm_silver)\.(\w+)", f"{m['table']} {m['measure']} {m.get('date', '')}")
        assert refs, key
        for t in refs:
            assert t.lower() in allowed, f"{key}: {t} is not in table_metadata.yaml"


def test_every_driver_points_at_a_metric():
    ids = set(rescue.metrics())
    for key, m in rescue.measures().items():
        for d in m.get("drivers") or []:
            assert d[0] in ids, f"{key}: driver {d[0]} is not a semantic-layer metric"


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("RESCUE_ENABLED", raising=False)
    assert not rescue.enabled()
    state = {"question": "Which zones have the highest installs per technician but the lowest SAT completion?",
             "triage": {"source": "llm", "tables": []}}
    assert not routing.rescue_due(state)


def test_routing_unchanged_when_off(monkeypatch):
    monkeypatch.delenv("RESCUE_ENABLED", raising=False)
    err = {"kind": "validation", "message": "column x does not exist", "sql": "SELECT x FROM t"}
    state = {"attempt": 99, "step_count": 1, "last_error": err, "errors": [err], "triage": {}}
    assert routing._retry_or_give_up(state) == "give_up"


def test_rescue_due_once_when_on(monkeypatch):
    monkeypatch.setenv("RESCUE_ENABLED", "1")
    q = "Which zones have the highest installs per technician but the lowest SAT completion?"
    state = {"question": q, "triage": {"source": "llm", "tables": []}}
    assert routing.rescue_due(state)
    assert not routing.rescue_due({**state, "rescued": True})
    assert not routing.rescue_due({**state, "triage": {"source": "router"}})
    assert not routing.rescue_due({**state, "status": "busy"})


def test_combo_question_gets_both_metrics():
    q = "Which zones have the highest installs per technician but the lowest SAT completion?"
    keys = rescue.pick_metrics(q)
    assert "mi_productivity" in keys and "sat_progress" in keys


def test_why_question_gets_drivers_and_open_question_falls_back_to_overall():
    block = rescue.section("Why is stock piling up in the Varanasi warehouse?", {"tables": []})
    assert "DRIVERS TO TEST" in block and "unused_stock_age" in block
    assert rescue.pick_drivers("What is going wrong in Kashi right now?")[0][0] == "overall"
    assert rescue.pick_drivers("How many meters were installed yesterday?") == []


def test_scope_opens_the_other_system_when_metrics_span_both():
    # live 30 Nov: routed to MDM only, the WFM install table was rejected by the safety check
    tables, other = rescue.plan_scope("Which OEM's meters have the most tamper alerts per 1,000 installed?",
                                      {"domain": "mdm", "tables": ["tamper_alerts"]})
    assert other == "wfm" and "gold_mi_installation_month_agg" in tables
    _t, other = rescue.plan_scope("Rank divisions by open O&M tickets per 1,000 installed meters.", {"domain": "wfm"})
    assert other is None


def test_no_match_no_block():
    assert rescue.section("hello there", {"tables": []}) == ""
