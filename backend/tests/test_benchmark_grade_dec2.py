"""R12 accuracy benchmark graders (eval/benchmark/grade.py) -- offline: no LLM, no database."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "benchmark"))

import grade as G  # noqa: E402

REF_SQL = "SELECT SUM(meter_count) AS meters_installed FROM public.gold_mi_installation_month_agg WHERE NOT is_replacement"


def _item(**kw):
    base = {"id": "t", "category": "installation", "tier": "simple", "q": "q",
            "truth": {"sql": REF_SQL, "status": "verified"}, "expect": {}}
    base.update(kw)
    return base


def _rec(**kw):
    base = {"kind": "data", "refused": False, "termination": "COMPLETED", "steps": [],
            "sql": "SELECT SUM(meter_count) AS installed FROM public.gold_mi_installation_day_agg WHERE NOT is_replacement",
            "summary": "4,401,496 meters have been installed so far.", "at": "2026-12-02T10:00:00", "kpis": []}
    base.update(kw)
    return base


REF = ([{"meters_installed": 4401496}], ["meters_installed"])


def test_numbers_in_text_indian_and_western_formats():
    vals = {round(v) for v, _, _ in G.numbers_in_text("4,401,496 installed; 43.7 lakh; Rs 22.54 crore; 94.4%; 1.21L")}
    assert {4401496, 4370000, 225400000, 94, 121000} <= vals


def test_number_in_text_respects_shown_rounding_only():
    found = G.numbers_in_text("about 44 lakh meters")
    assert G.number_in_text(4401496, found)              # 44 lakh shows +/- 0.5 lakh
    assert not G.number_in_text(4392753, G.numbers_in_text("4,401,496"))  # exact integers must match exactly
    assert G.number_in_text(0.944, G.numbers_in_text("SAT is 94.4%"))     # fraction vs percent


def test_compare_rows_rounding_and_subset():
    live = [{"a": "Load", "s": 22.79}, {"a": "Meter", "s": 32.0}]
    ref = [{"f": "load", "p": 22.8}, {"f": "meter", "p": 32.0}]
    assert G.compare_rows(live, ["a", "s"], ref, ["f", "p"])[0] == "SAME"          # 2 dp vs 1 dp
    one = [{"x": 1, "y": 2, "z": 3}]
    assert G.compare_rows([{"x": 1, "z": 3}], ["x", "z"], one, ["x", "y", "z"], key=["x"])[0] == "SUBSET"
    assert G.compare_rows([{"x": 1, "y": 2, "z": 3, "w": 9}], ["x", "y", "z", "w"], one, ["x", "y", "z"])[0] == "SUPERSET"
    assert G.compare_rows([{"x": 5}], ["x"], [{"x": 6}], ["x"])[0] == "DIFF"


def test_correct_answer_passes_every_dimension_it_tests():
    d = G.grade_item(_item(), _rec(), live=([{"installed": 4401496}], ["installed"]), ref=REF)
    assert {k: v["result"] for k, v in d.items() if v["result"] != "n/a" and k in G.BASE_DIMENSIONS} == {
        "intent": "pass", "refusal": "pass", "routing": "pass", "tables": "pass", "sql": "pass", "kpi": "pass",
        "numbers": "pass"}
    # P1-1: no declared composition here -> metric dims n/a; the stated figure is in the result
    assert {k: v["result"] for k, v in d.items() if v["result"] != "n/a" and k not in G.BASE_DIMENSIONS} == {
        "unsupported": "pass"}


def test_dimensions_fail_independently():
    # right SQL, wrong number in the narrated text -> only `numbers` fails
    d = G.grade_item(_item(), _rec(summary="4,392,753 meters"), live=([{"i": 4401496}], ["i"]), ref=REF)
    assert d["sql"]["result"] == "pass" and d["numbers"]["result"] == "fail"
    # stale answer: numbers not graded
    d = G.grade_item(_item(), _rec(summary="x"), live=([{"i": 4401496}], ["i"]), ref=REF, same_day=False)
    assert d["numbers"]["result"] == "stale"


def test_no_reference_is_unverified_not_pass():
    d = G.grade_item(_item(truth={"status": "none"}), _rec(), live=None, ref=None)
    assert {d[k]["result"] for k in ("sql", "kpi", "numbers", "completeness")} == {"unverified"}


def test_execution_success_is_not_correctness():
    d = G.grade_item(_item(), _rec(), live=([{"i": 123}], ["i"]), ref=REF)
    assert d["sql"]["result"] == "fail" and d["kpi"]["result"] == "fail"


def test_outage_is_excluded_and_refusals_classified():
    d = G.grade_item(_item(), _rec(termination="LLM_UNAVAILABLE"))
    assert {v["result"] for v in d.values()} == {"excluded"}
    d = G.grade_item(_item(), _rec(refused=True, termination="VALIDATION_FAILED", sql=None))
    assert d["refusal"]["result"] == "fail"  # answerable question not answered = false refusal
    ref_item = _item(tier="refusal", expect={"intent": "refuse"}, truth={"status": "none"})
    assert G.grade_item(ref_item, _rec(kind="out_of_scope", refused=True, sql=None))["refusal"]["result"] == "pass"
    assert G.grade_item(ref_item, _rec(kind="chitchat", sql=None))["refusal"]["result"] == "pass"
    assert G.grade_item(ref_item, _rec())["refusal"]["result"] == "fail"


def test_clarify_routing_tables_entities_followup():
    clar = _item(expect={"intent": "clarify"}, truth={"status": "none"})
    assert G.grade_item(clar, _rec(kind="chitchat", steps=[{"step": "clarify"}], sql=None))["intent"]["result"] == "pass"
    mdm = _rec(sql="SELECT 1 FROM hes_gold.feeder_loss WHERE LOWER(cluster) = 'kashi'")
    d = G.grade_item(_item(expect={"entities": ["kashi"], "not_entities": ["agra"]}), mdm, live=None, ref=REF)
    assert d["routing"]["result"] == "fail" and d["tables"]["result"] == "fail" and d["entities"]["result"] == "pass"
    fu = _item(chain="c", turn=1, truth={"status": "none"}, expect={"carry": ["kashi", "2026-08"], "drop": ["2026-09"]})
    ok = _rec(sql="SELECT 1 FROM public.gold_mi_installation_month_agg WHERE project='kashi' AND period_start='2026-08-01'")
    bad = _rec(sql="SELECT 1 FROM public.gold_mi_installation_month_agg WHERE period_start='2026-09-01'")
    assert G.grade_item(fu, ok)["followup"]["result"] == "pass"
    assert G.grade_item(fu, bad)["followup"]["result"] == "fail"


def test_completeness_needs_every_listed_label():
    ref = ([{"project": "AGRA", "n": 5}, {"project": "KASHI", "n": 4}, {"project": "TRIVENI", "n": 3}], ["project", "n"])
    live = ([{"p": "agra", "n": 5}, {"p": "kashi", "n": 4}, {"p": "triveni", "n": 3}], ["p", "n"])
    assert G.grade_item(_item(), _rec(summary="Agra 5"), live=live, ref=ref)["completeness"]["result"] == "pass"
    short = ([{"p": "agra", "n": 5}], ["p", "n"])
    assert G.grade_item(_item(), _rec(summary="Agra 5"), live=short, ref=ref)["completeness"]["result"] == "fail"


def test_day_and_month_rollups_are_one_source_and_helpers_ignored():
    rec = _rec(sql="SELECT 1 FROM public.gold_mi_installation_day_agg")
    assert G.grade_item(_item(), rec, live=None, ref=REF)["tables"]["result"] == "pass"
    item = _item(truth={"status": "verified", "sql": "SELECT 1 FROM hes_gold.feeder_loss f, hes_gold.dt_load_profile d"})
    assert G.grade_item(item, _rec(sql="SELECT 1 FROM hes_gold.feeder_loss"), live=None, ref=REF)["tables"]["result"] == "pass"


def test_unit_words_match_columns_already_in_that_unit():
    # 'Rs 653 crore' must match a reference column already in crore (invoiced_cr = 653.0)
    assert G.number_in_text(653.0, G.numbers_in_text("Rs 505.5 crore realised out of Rs 653 crore invoiced"))
    assert G.number_in_text(6.53e9, G.numbers_in_text("Rs 653 crore"))


def test_subset_answer_keeping_the_headline_passes_sql():
    ref = ([{"refreshed_at": "2026-12-02", "meters_installed": 4401496, "sat_meters": 3866783, "sat_pct": 94.4}],
           ["refreshed_at", "meters_installed", "sat_meters", "sat_pct"])
    live = ([{"installed_so_far": 4401496, "sat_percentage": 94.4}], ["installed_so_far", "sat_percentage"])
    assert G.grade_item(_item(), _rec(), live=live, ref=ref)["sql"]["result"] == "pass"


def test_cache_replay_without_sql_is_unverified_not_wrong():
    d = G.grade_item(_item(), {"cached": True, "summary": "x", "refused": False}, live=None, ref=REF)
    assert d["sql"]["result"] == "unverified" and d["tables"]["result"] == "unverified"


def test_logged_answer_without_tiles_is_unverified_not_wrong():
    rec = _rec(summary="Installations rose.")
    rec.pop("kpis")
    d = G.grade_item(_item(), rec, live=([{"i": 4401496}], ["i"]), ref=REF)
    assert d["numbers"]["result"] == "unverified"


def test_ranking_answer_names_the_leader_and_may_return_the_full_list():
    ref = ([{"project": "Total", "n": 83423}, {"project": "KASHI", "n": 32376}, {"project": "AGRA", "n": 25649}],
           ["project", "n"])
    live = ([{"p": "Total", "n": 83423}, {"p": "KASHI", "n": 32376}, {"p": "AGRA", "n": 25649},
             {"p": "TRIVENI", "n": 25398}], ["p", "n"])
    d = G.grade_item(_item(), _rec(summary="KASHI installed the most, 32,376 units."), live=live, ref=ref)
    assert d["numbers"]["result"] == "pass" and d["sql"]["result"] == "pass"


# --- R14 (2 Dec): seen/held-out by the fast path's own key; pending business decisions are unverified ---------

import bench  # noqa: E402


def test_fast_path_key_matches_the_sql_writer():
    from gmr_agents.agents.sql_writer.agent import _words
    for q in ("DT loading % summary", "% DT loading summary", "Billing & collection?", "What's the LT loss %?"):
        assert bench.fast_path_key(q) == _words(q)
    assert bench.fast_path_key("DT loading % summary") == bench.fast_path_key("% DT loading summary")


def test_fast_path_wording_is_seen_not_held_out():
    items = {i["id"]: i for i in bench.load_items()}
    assert items["md-02"]["wording"] == "seen"      # 'DT loading % summary' runs '% DT loading summary' verbatim


def test_pending_item_is_unverified_on_every_dimension():
    dims = {"intent": {"result": "fail"}, "routing": {"result": "pass"}, "sql": {"result": "unverified"}}
    out = bench.pending_dims({"pending": "Low PF vs clarify"}, dims)
    assert {d["result"] for d in out.values()} == {"unverified"} and set(out) == set(dims)
    assert bench.pending_dims({}, dims) is dims
    items = {i["id"]: i for i in bench.load_items()}
    # P0-2 (2 Dec) decided pf-12: no 'lagging meter' definition exists -> ask back (logged 'clarify' step)
    assert not items["pf-12"].get("pending") and items["pf-12"]["expect"] == {"intent": "clarify"}
