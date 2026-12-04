"""Follow-up suite 2 fixes (4 Dec 2026, live run 'Follow-up suite s2-baseline'): offline, no LLM, no DB."""

import pandas as pd

from gmr_agents.agents.router import triage as RT
from gmr_agents.checks import concise, followup_filters as F
from gmr_agents.presentation import breakdown, result_memory as RM

SAT_TOP5 = {"question": "Top 5 zones by eligible pending SAT meters",
            "context": {"domain": "wfm", "complete": False, "ranks": {"label": "zone", "values": {
                "eligible_pending_sat_meters": {"PRAYAGRAJ II": 69295, "MIRZAPUR": 49757, "VARANASI II": 47044,
                                                "AZAMGARH": 37610, "ETAH": 37545}}}}}
WEEKS = {"question": "Same for the last 30 days, week wise",
         "resolved_question": "How many meters installed week wise in the last 30 days in Kashi",
         "context": {"domain": "wfm", "complete": True, "ranks": {"label": "week_start", "values": {
             "consumer": {"01-11-26": 4400, "08-11-26": 4800, "15-11-26": 7000, "22-11-26": 9300},
             "total": {"01-11-26": 4453, "08-11-26": 4895, "15-11-26": 7038, "22-11-26": 9353}}}}}
DEFECTS = {"question": "Defect rate by OEM", "context": {"domain": "wfm", "complete": True, "ranks": {
    "label": "oem", "values": {"defect_rate_pct": {"HPL": 1.47, "SEIPL": 1.2, "GENUS": 0.8}}}}}


def _first(q, turn):
    r = RM.answer(q, [turn], {})
    return r and r["summary"].split("\n")[0]


def test_ordinal_picks_row_as_shown_even_when_limit_cut():
    assert _first("What about the second one?", SAT_TOP5).startswith("MIRZAPUR is second")
    assert _first("and the 3rd zone?", SAT_TOP5).startswith("VARANASI II is third")
    assert _first("दूसरा वाला?", SAT_TOP5).startswith("MIRZAPUR")
    r = RM.answer("What about the second one?", [SAT_TOP5], {})
    assert r["context"]["singled_out"] == "MIRZAPUR"


def test_ordinal_past_the_rows_or_other_level_goes_to_pipeline():
    assert RM.answer("the 9th one?", [SAT_TOP5], {}) is None
    assert RM.answer("the second project?", [SAT_TOP5], {}) is None


def test_highest_still_needs_complete_result():
    assert RM.answer("which is highest?", [SAT_TOP5], {}) is None


def test_best_worst_follow_measure_direction():
    assert _first("Which week was the best?", WEEKS).startswith("22-11-26 has the highest total")
    assert _first("Which week was the worst?", WEEKS).startswith("01-11-26 has the lowest total")
    assert _first("Which OEM is best?", DEFECTS).startswith("GENUS has the lowest")
    assert RM.answer("Which OEM is most reliable?", [DEFECTS], {}) is None
    assert RM.answer("Which OEM performs better?", [DEFECTS], {}) is None


def test_inline_numbered_list_laid_out():
    raw = ("Top 5 zones by eligible pending SAT meters: 1. PRAYAGRAJ II – 69,295 meters, 2. MIRZAPUR – 49,757 "
           "meters, 3. VARANASI II – 47,044 meters, 4. AZAMGARH – 37,610 meters, 5. ETAH – 37,545 meters.")
    df = pd.DataFrame({"zone": ["PRAYAGRAJ II", "MIRZAPUR", "VARANASI II", "AZAMGARH", "ETAH"],
                       "eligible_pending_sat_meters": [69295, 49757, 47044, 37610, 37545]})
    out = breakdown.lay_out(raw, df, {}, None, "Top 5 zones by eligible pending SAT meters")
    assert ": 1." not in out and ", 2." not in out
    assert "• MIRZAPUR – 49,757" in out
    laid = concise.layout(raw)
    assert laid.split("\n")[:3] == ["Top 5 zones by eligible pending SAT meters:", "1. PRAYAGRAJ II – 69,295 meters",
                                    "2. MIRZAPUR – 49,757 meters"]
    assert concise.unnumber_inline("1. A\n2. B\n3. C") == "1. A\n2. B\n3. C"
    assert concise.unnumber_inline("PF fell from 1. 2 to 0.9") == "PF fell from 1. 2 to 0.9"


def test_dropped_date_filter_flagged_when_only_selected():
    prev = ("SELECT wk, SUM(meter_count) FROM (SELECT date_trunc('month', period_start) AS wk, meter_count FROM "
            "public.gold_mi_installation_day_agg WHERE LOWER(project) = 'kashi' AND period_start BETWEEN "
            "CURRENT_DATE - 30 AND CURRENT_DATE - 1) t GROUP BY wk")
    new = ("SELECT wk, SUM(meter_count) AS total FROM (SELECT date_trunc('month', period_start) AS wk, meter_count "
           "FROM public.gold_mi_installation_day_agg WHERE LOWER(project) = 'kashi') t GROUP BY wk ORDER BY total "
           "DESC LIMIT 1")
    assert any("period_start" in p for p in F.dropped(prev, new, "CONTINUE", "Which week was the best?"))
    assert F.dropped(prev, prev, "CONTINUE", "Which week was the best?") == []


def test_measure_stems_match():
    assert RT._stems({"installed"}) & RT._stems({"installations"})
    assert RT._stems({"installs"}) & RT._stems({"installed"})


def _carry(question, resolved, latest_q, ftype="CONTINUE"):
    state = {"question": question, "followup_type": ftype, "trace": [], "trace_id": "t"}
    tri = {"kind": "data", "question": resolved, "followup": False}
    RT.carry_period(state, tri, [{"question": latest_q, "context": {"domain": "wfm"}}])
    return tri["question"]


def test_period_carried_into_continue(monkeypatch):
    monkeypatch.setattr(RT.config, "FOLLOWUP_STATE", True)
    q = _carry("Which week was the best?", "Which week had the highest meter installations in Kashi",
               "How many meters installed week wise in the last 30 days in Kashi")
    assert "in the last 30 days" in q
    q = _carry("Break it down by zone", "Installations in Kashi by zone", "Installations in Kashi this month",
               "DRILL_DOWN")
    assert "this month" in q


def test_period_not_carried_when_named_or_new_topic(monkeypatch):
    monkeypatch.setattr(RT.config, "FOLLOWUP_STATE", True)
    base = "How many meters installed week wise in the last 30 days in Kashi"
    assert _carry("No, the month before that", "Installs in Kashi two months ago", base) == \
        "Installs in Kashi two months ago"
    assert _carry("Which week ever was the best?", "Best week of installations in Kashi", base) == \
        "Best week of installations in Kashi"
    assert _carry("Show SAT pending", "Show SAT pending", base, "NEW_TOPIC") == "Show SAT pending"
    assert _carry("by zone", "Installs in Kashi by zone in the last 7 days", base) == \
        "Installs in Kashi by zone in the last 7 days"


# ---- suite 3 (hard chains) fixes -------------------------------------------------------------------------------

from gmr_agents.checks import wording_check as W  # noqa: E402
from gmr_agents.guards import sql_autofix as AF  # noqa: E402

NAMES = {"agra": "zone", "prayagraj i": "zone", "prayagraj ii": "zone", "kashi": "project", "varanasi i": "zone"}


def test_place_like_inside_other_place_matched_at_word_start():
    sql = "SELECT 1 FROM t WHERE LOWER(project) = 'agra' OR LOWER(warehouse) LIKE '%agra%'"
    out = AF.place_substring_like(sql, NAMES)
    assert "LIKE '%agra%'" not in out and "LIKE 'agra%'" in out and "ESCAPE" in out
    assert AF.place_substring_like("SELECT 1 FROM t WHERE LOWER(zone) LIKE '%kashi%'", NAMES).endswith("'%kashi%'")
    assert AF.place_substring_like("SELECT 1 FROM t WHERE x LIKE '%prayagraj%'", NAMES).endswith("'%prayagraj%'")


def test_known_assumption_dropped_on_followup():
    state = {"question": "Sorry, I meant Triveni", "trace": [], "trace_id": "t"}
    tri = {"kind": "data", "question": "How many meters were installed in Triveni last month?", "followup": True,
           "assumption": "installed meters"}
    prior = [{"question": "How many meters were installed in Kashi last month?", "context": {"domain": "wfm"}}]
    assert RT.drop_known_assumption(state, tri, prior) and tri["assumption"] == ""
    tri = {"kind": "data", "question": "Open complaints in Triveni", "followup": True,
           "assumption": "open O&M complaints older than 30 days"}
    assert not RT.drop_known_assumption(state, tri, prior)


def test_period_not_carried_into_other_table_or_why(monkeypatch):
    monkeypatch.setattr(RT.config, "FOLLOWUP_STATE", True)
    state = {"question": "Triveni mein RF ke kitne meter hain", "followup_type": "CONTINUE", "trace": [],
             "trace_id": "t"}
    tri = {"kind": "data", "question": "How many RF meters are there in Triveni?", "followup": False,
           "tables": ["gold_meter_inventory_event_day_agg"]}
    prior = [{"question": "Installs in October 2026", "context": {
        "domain": "wfm", "sql": "SELECT SUM(meter_count) FROM public.gold_mi_installation_month_agg"}}]
    assert not RT.carry_period(state, tri, prior)
    state = {**state, "question": "What is the reason?"}
    tri = {**tri, "question": "Why are installs low?", "tables": ["gold_mi_installation_month_agg"]}
    assert not RT.carry_period(state, tri, prior)


def test_not_available_claim_for_unread_topic_reworded():
    text = "SAT progress, receivables, and detailed installation trends are not available in the current data."
    out = W.not_queried(text, ["gold_mi_installation_day_agg", "gold_inventory_unutilized_stock_snapshot"])
    assert "not included in this answer" in out
    assert W.not_queried("Lot numbers are not available in the current data.", []).startswith("Lot numbers are not")
    kept = "SAT progress is not available in the current data."
    assert W.not_queried(kept, ["gold_mi_sat_invoice_snapshot"]) == kept


from gmr_agents.checks import entity_check as EC, number_check as NC  # noqa: E402

ZONE_CAT = pd.DataFrame({"zone": ["Total", "VARANASI II", "VARANASI II", "AZAMGARH", "AZAMGARH"],
                         "category": ["Total", "CONSUMER", "DTR", "CONSUMER", "DTR"],
                         "eligible_pending_sat": [84544, 41163, 5834, 31114, 6433]})


def test_headline_table_flagged_for_a_place():
    low = "select total_meter_installations from public.gold_dashboard_stats_snapshot"
    assert EC._placeless_table_problems("Headline stats for Agra", "Show me everything about Agra", low)
    assert EC._placeless_table_problems("Headline stats", "", low) == []


def test_category_subtotal_over_zones_is_supported():
    allowed = NC.allowed_values([ZONE_CAT], "")
    assert not NC.unsupported("CONSUMER for 72,277 (VARANASI II 41,163, AZAMGARH 31,114).", allowed)
    assert NC.unsupported("CONSUMER for 72,999.", allowed)


def test_cut_never_leaves_half_a_bracket():
    allowed = NC.allowed_values([ZONE_CAT], "")
    text = ("Category-wise, CONSUMER for 72,999 (VARANASI II 41,163, AZAMGARH 31,114), DTR for 12,267 "
            "(VARANASI II 5,834, AZAMGARH 6,433) and 15,000 more.")
    out, left = NC.repair(text, allowed, [ZONE_CAT])
    assert not left and out.count("(") == out.count(")")
    assert "DTR for 12,267 (VARANASI II 5,834, AZAMGARH 6,433)" in out
