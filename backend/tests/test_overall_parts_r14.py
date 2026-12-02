"""R14 (2 Dec): one-row 'overall + FILTERed parts' results get a code-computed OVERALL vs PARTS fact.

Live 2 Dec 11:44 'Hidden outage pockets' ran the card's verified SQL (meters_flagged 709,842 + four per-check
counts) and the answer headlined hidden_power_events (113,002). Offline: no LLM, no database."""

import pandas as pd

from gmr_agents.catalog import business_rules
from gmr_agents.presentation.analyst import overall_and_parts

HIDDEN = next(e for e in business_rules.examples() if (e.get("q") or [""])[0] == "Hidden outage pockets")["sql"]
HIDDEN_ROW = pd.DataFrame([{"data_month": "2026-07-01", "meters_flagged": 709842, "outages_not_recorded": 536596,
                            "hidden_power_events": 113002, "unreported_data_gaps": 685, "energy_vi_mismatch": 97049}])


def test_hidden_outage_card_names_the_overall_and_overlap():
    line = overall_and_parts(HIDDEN, HIDDEN_ROW)
    assert "meters_flagged is the overall figure" in line
    assert "hidden_power_events" in line and "OVERLAP" in line
    assert "747" not in line and "709" not in line  # no new number for the number check to trip on


SAT_SQL = ("SELECT SUM(meter_count) AS total_mi, SUM(meter_count) FILTER (WHERE sat_stage IS NOT NULL) AS sat_done, "
           "SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS not_sat FROM public.gold_mi_sat_invoice_snapshot")


def test_exact_split_is_said_so():
    df = pd.DataFrame([{"total_mi": 100, "sat_done": 70, "not_sat": 30}])
    line = overall_and_parts(SAT_SQL, df)
    assert "total_mi is the overall figure" in line and "split it exactly" in line and "OVERLAP" not in line


def test_partial_cover_is_said_so():
    df = pd.DataFrame([{"total_mi": 100, "sat_done": 50, "not_sat": 20}])
    assert "cover only part" in overall_and_parts(SAT_SQL, df)


def test_left_alone_when_not_that_shape():
    two_rows = pd.concat([HIDDEN_ROW, HIDDEN_ROW])
    assert overall_and_parts(HIDDEN, two_rows) == ""                       # result_facts' job
    assert overall_and_parts(HIDDEN + " GROUP BY 1", HIDDEN_ROW) == ""      # grouped
    one_part = "SELECT COUNT(*) AS n, COUNT(*) FILTER (WHERE x = 1) AS a FROM public.t"
    assert overall_and_parts(one_part, pd.DataFrame([{"n": 5, "a": 2}])) == ""
    avg = "SELECT AVG(v) AS m, AVG(v) FILTER (WHERE x = 1) AS a, AVG(v) FILTER (WHERE x = 2) AS b FROM public.t"
    assert overall_and_parts(avg, pd.DataFrame([{"m": 5, "a": 2, "b": 3}])) == ""   # averages are not parts
    assert overall_and_parts("not sql at all ((", HIDDEN_ROW) == ""
    assert overall_and_parts(None, HIDDEN_ROW) == "" and overall_and_parts(HIDDEN, None) == ""
