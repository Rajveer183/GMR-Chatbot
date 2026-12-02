"""P1-2 structured answer evidence in questions.jsonl (gmr_agents/ops/answer_evidence.py, supervisor/run.py) and
the benchmark reading it (eval/benchmark) -- offline: no LLM, no DB.

The SAT composition is the business-approved rule in business_rules.yaml (R16):
installed_not_sat = eligible_pending_sat + not_yet_due."""

import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "benchmark"))

import grade as G  # noqa: E402
import metrics as M  # noqa: E402
from gmr_agents.ops import answer_evidence as AE  # noqa: E402
from gmr_agents.presentation import blocks as BL  # noqa: E402
from gmr_agents.supervisor import run as RUN  # noqa: E402
from shared import config  # noqa: E402

COMPS = [{"whole": "installed_not_sat", "parts": {"eligible_pending_sat": "eligible", "not_yet_due": "not due"},
          "tables": ["gold_mi_sat_invoice_snapshot", "gold_non_sat_ageing_snapshot"], "meaning": "pending SAT"}]
SAT_SQL = ("SELECT zone, installed_not_sat, eligible_pending_sat, not_yet_due FROM public.gold_mi_sat_invoice_snapshot s "
           "JOIN public.gold_non_sat_ageing_snapshot n ON true GROUP BY ROLLUP(zone)")
SAT_DF = pd.DataFrame({"zone": ["Agra", "Kashi", "Total"], "installed_not_sat": [300000, 289691, 589691],
                       "eligible_pending_sat": [130000, 133249, 263249], "not_yet_due": [170000, 156442, 326442]})


def _plan(sql=SAT_SQL, metrics=(), labels=None, **kw):
    return {"sql": sql, "metrics": [{"alias": a} for a in metrics], "labels": labels or {}, "display": {},
            "chart": {}, "question": "q", **kw}


def _state(df, plan, **kw):
    blocks = BL._blocks(plan, {"result": df})
    st = {"trace_id": "t1", "plan": plan, "result": {"result": df}, "row_count": len(df), "kpis": blocks["kpis"],
          "kpi_meta": blocks["kpi_meta"], "insights": ["Kashi leads."], "refused": False}
    st.update(kw)
    return st


# ----------------------------------------------------------------------------- 1. more than six tiles

def test_1_more_than_six_tiles_all_kept():
    cols = {f"m{i}": [i * 10] for i in range(9)}
    df = pd.DataFrame(cols)
    plan = _plan(sql="SELECT 1", metrics=list(cols))
    ev = AE.build(_state(df, plan), compositions=[])
    assert len(ev["kpi_tiles"]) == 9
    assert [t["column"] for t in ev["kpi_tiles"]] == list(cols)
    assert len(RUN.kpi_log(_state(df, plan)["kpis"])) == 9


# ----------------------------------------------------------------------------- 2. column + label persistence

def test_2_tile_column_label_and_metric_id_from_composition():
    ev = AE.build(_state(SAT_DF, _plan()), compositions=COMPS)
    tiles = {t["column"]: t for t in ev["kpi_tiles"]}
    assert set(tiles) == {"installed_not_sat", "eligible_pending_sat", "not_yet_due"}
    t = tiles["eligible_pending_sat"]
    assert t["label"] == "Overall Eligible Pending Sat" and t["value"] == 263249
    assert t["source"] == "total_row" and t["grouping"] == {"zone": "Total"}
    assert t["metric_id"] == "eligible_pending_sat" and t["role"] == "part"
    assert tiles["installed_not_sat"]["role"] == "whole"


def test_2b_no_metric_id_without_authoritative_mapping():
    # same columns, but the SQL does not read the composition's tables -> no id is invented
    plan = _plan(sql="SELECT zone, installed_not_sat FROM public.some_other_table")
    ev = AE.build(_state(SAT_DF, plan), compositions=COMPS)
    assert all("metric_id" not in t for t in ev["kpi_tiles"])
    assert all("metric_id" not in f for f in ev["figures"])


def test_2c_ui_tiles_unchanged():
    out = BL._blocks(_plan(), {"result": SAT_DF})
    assert all(set(k) == {"label", "value", "formatted_value", "unit"} for k in out["kpis"])
    assert len(out["kpi_meta"]) == len(out["kpis"])


# ----------------------------------------------------------------------------- 3 / 4. figures, overall vs component

def test_3_multiple_headline_figures_from_total_row():
    ev = AE.build(_state(SAT_DF, _plan(labels={"installed_not_sat": "Installed not SAT"})), compositions=COMPS)
    figs = {f["column"]: f for f in ev["figures"]}
    assert figs["installed_not_sat"]["value"] == 589691 and figs["installed_not_sat"]["label"] == "Installed not SAT"
    assert figs["not_yet_due"]["value"] == 326442
    assert all(f["row_basis"] == "total_row" and f["grouping"] == {"zone": "Total"} for f in figs.values())


def test_4_overall_and_component_scope():
    ev = AE.build(_state(SAT_DF, _plan()), compositions=COMPS)
    figs = {f["column"]: f for f in ev["figures"]}
    assert figs["installed_not_sat"]["scope"] == "overall"
    assert figs["eligible_pending_sat"]["scope"] == "component"
    assert figs["not_yet_due"]["scope"] == "component"
    rel = [r for r in ev["relations"] if r["kind"] == "declared_composition"]
    assert rel and rel[0]["whole"] == "installed_not_sat"


def test_4b_composition_not_claimed_when_arithmetic_fails():
    bad = SAT_DF.copy()
    bad.loc[0, "not_yet_due"] = 1   # parts no longer add up on one row
    ev = AE.build(_state(bad, _plan()), compositions=COMPS)
    assert not [r for r in ev["relations"] if r["kind"] == "declared_composition"]
    assert all(f["scope"] == "overall" for f in ev["figures"])


def test_4c_total_column_relation_single_row():
    df = pd.DataFrame({"consumer": [9011], "dtr": [200], "feeder": [54], "total": [9265]})
    ev = AE.build(_state(df, _plan(sql="SELECT 1")), compositions=[])
    rel = [r for r in ev["relations"] if r["kind"] == "total_column"]
    assert rel == [{"kind": "total_column", "whole": "total", "parts": ["consumer", "dtr", "feeder"],
                    "checked": "every row"}]
    figs = {f["column"]: f for f in ev["figures"]}
    assert figs["total"]["scope"] == "overall" and figs["consumer"]["scope"] == "component"


# ----------------------------------------------------------------------------- 5. missing column metadata

def test_5_misaligned_meta_drops_column_not_tile():
    st = _state(SAT_DF, _plan())
    st["kpi_meta"] = st["kpi_meta"][:1]   # e.g. a later step replaced the tiles
    ev = AE.build(st, compositions=COMPS)
    assert len(ev["kpi_tiles"]) == 3 and all("column" not in t for t in ev["kpi_tiles"])
    st.pop("kpi_meta")
    assert all("column" not in t for t in AE.build(st, compositions=COMPS)["kpi_tiles"])


# ----------------------------------------------------------------------------- 6. missing / null values

def test_6_null_values_are_recorded_as_missing():
    df = pd.DataFrame({"a": [None], "b": [float("nan")], "c": [5]}, dtype="float64")
    plan = _plan(sql="SELECT 1", metrics=["a", "c"])
    ev = AE.build(_state(df, plan), compositions=[])
    tiles = {t["column"]: t for t in ev["kpi_tiles"]}
    assert tiles["a"]["value"] is None          # the UI tile shows 0 / '' -- the evidence says missing
    assert tiles["c"]["value"] == 5
    assert ev["result"]["rows"] == [{"a": None, "b": None, "c": 5.0}]
    json.dumps(ev)                               # NaN never reaches the JSON line
    assert M.parse_tiles(ev["kpi_tiles"], ["c"])[0]["label"] == "C"
    assert len(M.parse_tiles(ev["kpi_tiles"], [])) == 1   # the missing one is not graded as 0


# ----------------------------------------------------------------------------- 7. large answers

def test_7a_summary_cap_is_configurable(monkeypatch):
    text = "x" * 5000
    assert RUN.log_text(text) == text                      # default 8000 > the old 500
    monkeypatch.setattr(config, "LOG_SUMMARY_MAX_CHARS", 100)
    assert len(RUN.log_text(text)) == 100
    monkeypatch.setattr(config, "LOG_SUMMARY_MAX_CHARS", 0)
    assert RUN.log_text(text) == text


def test_7b_many_rows_bounded_total_kept_incomplete():
    n = config.LOG_RESULT_MAX_ROWS + 40
    df = pd.DataFrame({"zone": [f"z{i}" for i in range(n)] + ["Total"], "v": list(range(n)) + [sum(range(n))]})
    ev = AE.build(_state(df, _plan(sql="SELECT 1")), compositions=[])
    res = ev["result"]
    assert len(res["rows"]) == config.LOG_RESULT_MAX_ROWS + 1 and res["rows"][-1]["zone"] == "Total"
    assert res["complete"] is False and res["row_count"] == n + 1
    assert M.logged_frames({"result": res}) == (None, [])  # grader re-runs instead


def test_7c_byte_cap_drops_rows_keeps_figures(monkeypatch):
    monkeypatch.setattr(config, "LOG_EVIDENCE_MAX_BYTES", 1500)
    df = pd.DataFrame({"zone": [f"zone-{i:03d}-" + "y" * 40 for i in range(50)] + ["Total"], "v": list(range(51))})
    ev = AE.build(_state(df, _plan(sql="SELECT 1")), compositions=[])
    assert ev["result"]["rows"] == [] and ev["result"]["complete"] is False
    assert ev["figures"] and len(json.dumps(ev)) <= 1500


def test_7d_person_columns_never_logged():
    df = pd.DataFrame({"meter_no": ["AL1"], "consumer_name": ["A Person"], "mobile_no": ["99999"],
                       "zone_name": ["Agra"], "feeder_name": ["F1"], "kwh": [3.5]})
    res = AE.result(df)
    assert set(res["columns"]) == {"meter_no", "zone_name", "feeder_name", "kwh"}
    assert set(res["dropped_columns"]) == {"consumer_name", "mobile_no"} and res["complete"] is False


# ----------------------------------------------------------------------------- 8 / 10. legacy + new records in the grader

def _item(q="What is the SAT pending count by zone?"):
    return {"id": "t", "category": "sat_supply", "tier": "simple", "q": q, "truth": {"status": "none"}, "expect": {}}


GOOD = ("A total of 589,691 meters are pending SAT. This comprises 263,249 eligible meters pending SAT and "
        "326,442 meters not yet due for SAT.")


def _new_rec(summary=GOOD, at="2026-11-20T10:00:00"):
    ev = AE.build(_state(SAT_DF, _plan()), compositions=COMPS)
    return {"kind": "data", "refused": False, "termination": "COMPLETED", "steps": [], "sql": SAT_SQL,
            "question": _item()["q"], "summary": summary, "at": at, "kpis": RUN.kpi_log(_state(SAT_DF, _plan())["kpis"]),
            **json.loads(json.dumps(ev, default=str))}


def test_8_legacy_record_grades_as_before():
    old = {k: v for k, v in _new_rec().items() if k not in ("kpi_tiles", "figures", "relations", "result",
                                                               "extra_results", "evidence_v", "insights")}
    assert M.logged_frames(old) == (None, [])
    assert M.logged_tiles(old) == old["kpis"]
    d = G.grade_item(_item(), old, live=None, ref=None, same_day=False, compositions=COMPS)
    assert d["unsupported"]["result"] == "unverified"       # nothing to check against without a re-run
    pre = {k: v for k, v in old.items() if k != "kpis"}       # before R19: no tiles at all
    d = G.grade_item(_item(), pre, live=None, ref=None, same_day=True, compositions=COMPS)
    assert d["tile_consistency"]["result"] in ("unverified", "n/a")


def test_10_new_record_graded_on_its_own_evidence_on_a_later_day():
    rec = _new_rec()
    logged = M.logged_frames(rec)
    assert logged[0] is not None
    d = G.grade_item(_item(), rec, live=None, ref=None, same_day=False, compositions=COMPS, logged=logged)
    assert d["unsupported"]["result"] == "pass"              # not 'stale': the evidence is the answer's own
    assert d["metric_label"]["result"] == "pass" and "answer's own result" in d["metric_label"]["why"]
    assert d["tile_consistency"]["result"] == "pass"
    assert d["composition"]["result"] == "pass"
    # the same record re-run against moved data on a later day would only have been 'stale'
    d2 = G.grade_item(_item(), rec, live=([], []), ref=None, same_day=False, compositions=COMPS)
    assert d2["unsupported"]["result"] == "stale"


def test_10b_logged_evidence_catches_a_mislabel():
    bad = "263,249 meters are pending SAT."   # the eligible part under the whole's name
    rec = _new_rec(summary=bad)
    rec["kpi_tiles"] = [t for t in rec["kpi_tiles"] if t["column"] == "eligible_pending_sat"]
    d = G.grade_item(_item(), rec, live=None, ref=None, same_day=False, compositions=COMPS,
                     logged=M.logged_frames(rec))
    assert d["metric_label"]["result"] == "fail"


def test_10c_structured_tile_metric_comes_from_column():
    tiles = [{"label": "Pending (all)", "column": "installed_not_sat", "value": 589691.0, "formatted_value": "589,691"}]
    got = M.parse_tiles(tiles, M.metric_ids(COMPS))
    assert got[0]["metric"] == "installed_not_sat" and got[0]["value"] == 589691


# ----------------------------------------------------------------------------- 9. logging never fails the request

def test_9a_build_failure_returns_empty(monkeypatch):
    monkeypatch.setattr(AE, "tiles", lambda *a, **k: 1 / 0)
    assert AE.build(_state(SAT_DF, _plan()), compositions=COMPS) == {}


def test_9b_run_agent_answers_and_logs_when_evidence_fails(monkeypatch):
    import gmr_agents.supervisor.graph as GR
    from gmr_agents.ops import answer_evidence

    def fake_graph(state, prior_turns, session_id):
        state.update(_state(SAT_DF, _plan()), summary="ok", agent="wfm")

    written = []
    monkeypatch.setattr(GR, "run_graph", fake_graph)
    monkeypatch.setattr(answer_evidence, "build", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(RUN, "append_jsonl", lambda name, rec: written.append(rec))
    state = RUN.run_agent("q", trace_id="t9")
    assert state["summary"] == "ok" and not state.get("refused")
    assert written and "kpi_tiles" not in written[0] and written[0]["kpis"]


def test_9c_run_agent_record_carries_evidence(monkeypatch):
    import gmr_agents.supervisor.graph as GR

    def fake_graph(state, prior_turns, session_id):
        state.update(_state(SAT_DF, _plan()), summary="y" * 900, agent="wfm")

    written = []
    monkeypatch.setattr(GR, "run_graph", fake_graph)
    monkeypatch.setattr(RUN, "append_jsonl", lambda name, rec: written.append(rec))
    RUN.run_agent("q", trace_id="t10")
    rec = json.loads(json.dumps(written[0], default=str))
    assert len(rec["summary"]) == 900 and rec["evidence_v"] == 1 and rec["evidence_ms"] >= 0
    assert {t["column"] for t in rec["kpi_tiles"]} == {"installed_not_sat", "eligible_pending_sat", "not_yet_due"}
    assert rec["result"]["complete"] is True and rec["insights"] == ["Kashi leads."]


def test_refused_answer_keeps_no_result_rows():
    ev = AE.build(_state(SAT_DF, _plan(), refused=True), compositions=COMPS)
    assert "result" not in ev and "figures" not in ev


@pytest.mark.parametrize("cap", [0])
def test_rows_off(monkeypatch, cap):
    monkeypatch.setattr(config, "LOG_RESULT_MAX_ROWS", cap)
    res = AE.result(SAT_DF)
    assert res["rows"] == [] and res["complete"] is False
