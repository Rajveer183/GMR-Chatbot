"""3 Dec hard follow-up test (15 Qs, UI folder 'Follow-up hard test 3 Dec'): offline checks for each fix."""
import pandas as pd

from gmr_agents import main
from gmr_agents.agents.router import triage
from gmr_agents.checks import entity_check, wording_check
from gmr_agents.execution import hierarchy


def _state(q):
    return {"question": q, "steps": [], "trace_id": "t", "trace": []}


# --- 'How does that compare with Kashi and Agra?' keeps the earlier project ------------------------------------------
def test_compare_keeps_the_earlier_place():
    hierarchy.wait_first_load()
    t = {"kind": "data", "question": "What is the SAT percentage against eligible meters for Kashi and Agra?"}
    prior = [{"question": "What is the SAT percentage against eligible meters for Triveni?", "context": {"domain": "wfm"}}]
    assert triage.keep_comparison(_state("How does that compare with Kashi and Agra?"), t, prior)
    assert "Triveni" in t["question"] and "Kashi" in t["question"] and "Agra" in t["question"]
    # Already there: nothing to add.
    t2 = {"kind": "data", "question": "SAT % for Triveni, Kashi and Agra"}
    assert not triage._keep_compared_place(_state("How does that compare with Kashi and Agra?"), t2, prior[0])


# --- 'Were these same feeders also below 0.8 in July?' = an overlap with the previous list ---------------------------
def test_same_set_carries_the_previous_filter():
    sql = ("SELECT data_date AS data_month, feeder_code FROM hes_gold.lpf2_low_power_factor_meters WHERE data_date = "
           "DATE '2026-08-01' AND category = 'feeder' AND avg_pf < 0.8 ORDER BY avg_pf ASC LIMIT 500")
    prior = [{"question": "Which feeders in Kashi had average power factor below 0.8 in August?",
              "context": {"domain": "mdm", "sql": sql, "keys": ["Aug 2026", "Aug 2026", "Aug 2026"]}}]
    t = {"kind": "data", "question": "Which of those 318 feeders in Kashi had average power factor below 0.8 in July 2026?"}
    assert triage.keep_same_set(_state("Were these same feeders also below 0.8 in July?"), t, prior)
    assert "DATE '2026-08-01'" in t["question"] and "Yes/No" in t["question"]
    for q in ("Which feeders had PF below 0.8 in July?", "Show the same for July"):
        assert not triage.keep_same_set(_state(q), {"kind": "data", "question": q}, prior), q


# --- 'Why did the worst one get worse?': tie named, the two months compared -------------------------------------------
def test_tied_top_and_change_periods():
    df = pd.DataFrame({"feeder_code": ["40433221343INP", "42623311040SUB", "42601124049COL"], "avg_pf": [0.0, 0.0, 0.004]})
    tie = main._tied_top("SELECT feeder_code, avg_pf FROM t ORDER BY avg_pf ASC LIMIT 500", {"result": df})
    assert tie == {"column": "avg_pf", "value": 0.0, "rows": 2}
    assert main._tied_top("SELECT feeder_code, avg_pf FROM t ORDER BY avg_pf", df.iloc[1:]) is None

    prior = [{"question": "Which feeders in Kashi had average power factor below 0.8 in August?",
              "resolved_question": "Which feeders in Kashi had average power factor below 0.8 in August 2026?",
              "context": {"domain": "mdm"}},
             {"question": "Were these same feeders also below 0.8 in July?",
              "resolved_question": "Which of those feeders had average power factor below 0.8 in July 2026?",
              "context": {"domain": "mdm", "codes": ["40433221343INP"], "tied_top": tie}}]
    t = {"kind": "data", "question": "Why did the feeder with the lowest average power factor in Kashi become worse?"}
    assert triage.carry_named_code(_state("Why did the worst one get worse?"), t, prior)
    assert "40433221343INP" in t["question"] and "first of 2 rows tied" in t["question"]
    assert triage.carry_change_periods(_state("Why did the worst one get worse?"), t, prior)
    assert "from July 2026 to August 2026" in t["question"]
    # Its own period, or only one month in the conversation: unchanged.
    assert not triage.carry_change_periods(_state("Why did it drop in July?"), dict(t), prior)
    assert not triage.carry_change_periods(_state("Why did it get worse?"), dict(t), prior[:1])


# --- warehouse run-out uses that warehouse's own pace ----------------------------------------------------------------
def test_warehouse_run_out_needs_its_own_pace():
    q = "At the current installation pace, when will the warehouse with the lowest stock run out?"
    bad = ("WITH w AS (SELECT warehouse, SUM(stock_count) AS stock FROM public.gold_inventory_unutilized_stock_snapshot "
           "GROUP BY warehouse), p AS (SELECT SUM(meter_count) / 30.0 AS pace FROM public.gold_mi_installation_day_agg "
           "WHERE has_meter_serial) SELECT w.warehouse, w.stock / p.pace AS days_left FROM w CROSS JOIN p")
    good = ("WITH m AS (SELECT warehouse, SUM(stock_consumed_count) AS used FROM public.gold_meter_inventory_event_day_agg "
            "GROUP BY 1) SELECT warehouse, used FROM m")
    assert any("OWN pace" in p for p in entity_check.check(q, [bad]))
    assert not any("OWN pace" in p for p in entity_check.check(q, [good]))
    assert not any("OWN pace" in p for p in entity_check.check("When will the stock run out?", [bad]))


# --- raw age keys are shown as bands ---------------------------------------------------------------------------------
def test_raw_age_keys_relabelled():
    df = pd.DataFrame({"age_bucket": ["Total", "age_60_plus", "age_31_60"], "open_tickets": [34789, 28390, 6399]})
    out = hierarchy.relabel_bands(df)
    assert out["age_bucket"].tolist() == ["Total", "60+ days", "31-60 days"]
    mixed = pd.DataFrame({"zone": ["ETAH", "age_60_plus"], "n": [1, 2]})
    assert hierarchy.relabel_bands(mixed) is mixed


# --- a HAVING that kept no group is 'none met it', not 'no data' ------------------------------------------------------
def test_no_group_passed_line():
    sql = ("SELECT CASE WHEN GROUPING(zone) = 1 THEN 'Total' ELSE UPPER(zone) END AS zone, SUM(meter_count) AS n "
           "FROM t GROUP BY ROLLUP (zone) HAVING GROUPING(zone) = 1 OR SUM(meter_count) < 1000 ORDER BY 1 LIMIT 10")
    line = wording_check.no_group_passed(sql, pd.DataFrame({"zone": ["Total"], "n": [30480]}))
    assert "no zone met" in line and "SUM(meter_count) < 1000" in line
    assert wording_check.no_group_passed(sql, pd.DataFrame({"zone": ["Total", "X"], "n": [30480, 5]})) == ""
    assert wording_check.no_group_passed(sql.replace("HAVING", "--"), pd.DataFrame({"zone": ["Total"], "n": [1]})) == ""


# --- 'For the lowest one' = the lowest item of the previous table, picked by code -------------------------------------
def test_extreme_one_picked_from_previous_numbers():
    df = pd.DataFrame({"project": ["Total", "AGRA", "KASHI", "TRIVENI"], "total_mi": [4460977, 1698557, 1431492, 1330928],
                       "sat_pct_vs_mi": [86.68, 87.80, 85.83, 86.16], "sat_pct_vs_eligible": [94.40, 94.62, 95.32, 93.16]})
    ranks = main._rank_values({"result": df})
    assert set(ranks["values"]["sat_pct_vs_eligible"]) == {"AGRA", "KASHI", "TRIVENI"}
    prior = [{"question": "How does that compare with Kashi and Agra?", "context": {"domain": "wfm", "ranks": ranks},
              "resolved_question": "What is the SAT percentage against eligible meters for Kashi and Agra -- compared "
                                   "with Triveni"}]
    t = {"kind": "data", "question": "How many eligible meters are still pending SAT for Agra?"}
    assert triage.pick_extreme_one(_state("For the lowest one, how many eligible meters are still pending SAT?"), t, prior)
    assert "for Triveni" in t["question"] and "Agra" not in t["question"]
    assert "sat_pct_vs_eligible: TRIVENI = 93.16" in t["question"]
    # 'highest' -> Kashi; no ranks stored -> unchanged.
    t2 = {"kind": "data", "question": "Pending SAT for the highest project"}
    assert triage.pick_extreme_one(_state("And the highest one?"), t2, prior) and "KASHI = 95.32" in t2["question"]
    assert not triage.pick_extreme_one(_state("For the lowest one?"), dict(t), [{"question": "x", "context": {"domain": "wfm"}}])


# --- Yes/No columns are counted over every row -------------------------------------------------------------------------
def test_flag_counts_cover_every_row():
    from gmr_agents.presentation import analyst
    df = pd.DataFrame({"feeder_code": [f"F{i}" for i in range(10)], "august_avg_pf": [0.1] * 10,
                       "also_below_in_july": ["Yes"] * 3 + ["No"] * 6 + [None]})
    facts = analyst.result_facts(df)
    assert "also_below_in_july: 3 Yes, 6 No, of 10 rows (1 blank)" in facts
