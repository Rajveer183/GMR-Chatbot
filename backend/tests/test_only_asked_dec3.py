"""Summary and insights hold what the question asked; the other columns stay in the table (user, 3 Dec)."""

import pandas as pd

from gmr_agents.checks import concise
from gmr_agents.presentation import breakdown as b

SAT = pd.DataFrame({"zone": ["Total", "ETAH", "FIROZABAD", "AGRA"],
                    "installed_not_sat": [129921.0, 62694.0, 40377.0, 26850.0],
                    "eligible_pending_sat": [70429.0, 37545.0, 19725.0, 13159.0],
                    "not_yet_due": [59492.0, 25149.0, 20652.0, 13691.0]})
OEM = pd.DataFrame({"oem": ["Total", "HPL", "AEW"], "total_defective": [41043.0, 73.0, 40970.0],
                    "installed": [3128913.0, 3951.0, 3124962.0], "defect_rate_pct": [1.31, 1.47, 0.96]})
TICKETS = pd.DataFrame({"zone": ["ETAH", "ALIGARH", "AGRA"], "open_tickets": [82184.0, 53326.0, 41810.0],
                        "age_0_7": [14718.0, 7761.0, 5000.0]})


def test_unasked_split_clause_and_insight_go():
    s = ("In the Agra project, there are 129,921 installed meters not yet cleared SAT, comprising 70,429 eligible "
         "pending SAT meters and 59,492 not-yet-due meters.")
    ins = ["ETAH has the highest eligible pending SAT count at 37,545.", "ETAH holds 48.3% of the total."]
    out, kept = b.trim_unasked(s, ins, SAT, "Installed meters not yet SAT in Agra zone-wise")
    assert out == "In the Agra project, there are 129,921 installed meters not yet cleared SAT."
    assert kept == ["ETAH holds 48.3% of the total."]


def test_split_asked_keeps_everything():
    s = "Total 129,921, of which 70,429 are eligible pending."
    for q in ("Installed not SAT zone-wise in detail", "not SAT zone-wise with eligible pending and not yet due split"):
        assert b.trim_unasked(s, [], SAT, q) == (s, [])


def test_named_measure_only_in_bullets():
    head, rows = b.rows(OEM, {}, None, "Defect rate by OEM")
    assert rows == ["• HPL – 1.47%", "• AEW – 0.96%"]
    _, rows = b.rows(TICKETS, {}, None, "Open complaints by zone in Agra")
    assert rows[0] == "• ETAH – 82,184"


def test_nothing_named_keeps_all_columns():
    assert b.column_scores(OEM, "how are the OEMs doing") is None
    _, rows = b.rows(OEM, {}, None, "how are the OEMs doing")
    assert rows[0].startswith("• HPL – 73 total defective")


def test_unasked_insight_dropped_for_ticket_ageing():
    ins = ["ETAH also has the most 0-7 day tickets (14,718).", "ETAH holds 46.5% of open complaints."]
    _, kept = b.trim_unasked("Agra has 177,320 open complaints.", ins, TICKETS, "Open complaints by zone in Agra")
    assert kept == ["ETAH holds 46.5% of open complaints."]


def test_glued_lead_after_one_block_bulleting():
    raw = ("Installed not SAT total 207,207, of which 96,372 are eligible pending and 110,835 are not yet due. "
           "Zone‑wise: ETAH 62,694 (eligible 37,545, not yet due 25,149). "
           "FIROZABAD 40,377 (eligible 19,725, not yet due 20,652). "
           "ALIGARH 39,617 (eligible 12,831, not yet due 26,786).")
    lines = concise.layout(raw).split("\n")
    assert lines[1:4] == ["", "Zone‑wise:", "• ETAH 62,694 (eligible 37,545, not yet due 25,149)."]
