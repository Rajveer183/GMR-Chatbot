"""Breakdown answers: the writer's headline + one bullet per result row, built by code (user, 3 Dec)."""

import re

import pandas as pd

from gmr_agents.checks import wording_check
from gmr_agents.presentation import breakdown as b

STOCK = pd.DataFrame({"warehouse": ["Total", "Agra_HW", "Prayagraj_HW", "GHAZIPUR_SWH"],
                      "total_stock": [58839.0, 34485.0, 23666.0, 688.0]})
SAT = pd.DataFrame({"zone": ["Total", "ETAH", "FIROZABAD", "AGRA"],
                    "installed_not_sat": [129921.0, 62694.0, 40377.0, 26850.0],
                    "eligible_pending_sat": [70429.0, 37545.0, 19725.0, 13159.0],
                    "not_yet_due": [59492.0, 25149.0, 20652.0, 13691.0]})


def test_prose_answer_gets_one_bullet_per_row():
    s = ("Total stock is 58,839 meters, led by Agra_HW with 34,485 meters and followed by Prayagraj_HW with "
         "23,666 meters. GHAZIPUR_SWH holds the lowest stock with 688 meters.")
    assert b.lay_out(s, STOCK, {}, None, "Meter stock by warehouse").split("\n") == [
        "Total stock is 58,839 meters, led by Agra_HW with 34,485 meters and followed by Prayagraj_HW with 23,666 meters.",
        "", "By warehouse:", "• Agra_HW – 34,485", "• Prayagraj_HW – 23,666", "• GHAZIPUR_SWH – 688"]


def test_whole_and_parts_in_brackets():
    out = b.lay_out("Installed meters not yet SAT total 129,921.", SAT, {}, None, "SAT pending zone-wise in detail")
    assert "• ETAH – 62,694 (37,545 eligible pending SAT, 25,149 not yet due)" in out.split("\n")
    named = b.lay_out("Total 129,921.", SAT, {}, None, "eligible pending vs not yet due zone-wise")
    assert "• ETAH – 62,694 (37,545 eligible pending SAT, 25,149 not yet due)" in named.split("\n")


def test_parts_left_to_table_when_not_asked():
    """User, 3 Dec: summary shows only what was asked; the split stays in the table below the answer."""
    out = b.lay_out("Installed meters not yet SAT total 129,921.", SAT, {}, None, "SAT pending zone-wise")
    assert out.split("\n") == ["Installed meters not yet SAT total 129,921.", "", "By zone:",
                               "• ETAH – 62,694", "• FIROZABAD – 40,377", "• AGRA – 26,850"]


def test_pct_column_and_labels():
    df = pd.DataFrame({"zone": ["Total", "A", "B"], "total_supplies": [3.0, 2.0, 1.0],
                       "utilization_rate_pct": [97.5, 99.3, 96.43]})
    out = b.lay_out("Utilization is 97.50%.", df, {"total_supplies": "Supplies"}, None, "utilization zone wise")
    assert "• A – 99.30%" in out.split("\n")                  # only the measure the question names (3 Dec)
    out = b.lay_out("Utilization is 97.50%.", df, {"total_supplies": "Supplies"}, None, "how are zones doing")
    assert "• A – 2 supplies, 99.30% utilization rate" in out


def test_month_labels_and_partial_span():
    df = pd.DataFrame({"month": ["2026-11-01", "2026-12-01"], "meters_installed": [30480.0, 3923.0]})
    out = b.lay_out("Installs were 34,403 over the period.", df, {}, {"2026-12": "1-2 Dec"}, "installs month wise")
    assert out.split("\n")[1:] == ["", "By month:", "• Nov 2026 – 30,480", "• Dec 2026 (1-2 Dec) – 3,923"]


def test_left_alone():
    s = "AEW has the most, 50,844."
    assert b.lay_out(s, STOCK, {}, None, "Which warehouse has the most stock?") == s         # one item asked
    assert b.lay_out("Top:\n• A – 1\n• B – 2", STOCK, {}, None, "stock") == "Top:\n• A – 1\n• B – 2"  # bullets
    two_text = pd.DataFrame({"zone": ["A", "B"], "project": ["X", "Y"], "n": [1.0, 2.0]})
    assert b.lay_out("Stock is 3.", two_text, {}, None, "stock") == "Stock is 3."
    many = pd.DataFrame({"zone": [f"Z{i}" for i in range(20)], "n": [float(i) for i in range(20)]})
    assert b.lay_out("Stock is 190.", many, {}, None, "stock") == "Stock is 190."


def test_every_result_figure_kept():
    s = "Total stock is 58,839 meters. Agra_HW holds 34,485 (58.6% of all), a reason to move stock."
    out = b.lay_out(s, STOCK, {}, None, "stock by warehouse")
    figs = lambda t: set(re.findall(r"\d[\d,]*", t))
    assert {"58,839", "34,485"} <= figs(out)


def test_self_talk_sentence_dropped():
    s = ("Triveni averaged 2.85. PRAYAGRAJ II led with 11,382 installations and 3.09 [Wait, PRAYAGRAJ II has 2.9] "
         "productivity. MIRZAPUR was lowest at 2.56.")
    assert wording_check.drop_self_talk(s) == "Triveni averaged 2.85. MIRZAPUR was lowest at 2.56."
    assert wording_check.drop_self_talk("Kashi led (actual figure 3.4).") == "Kashi led (actual figure 3.4)."


OEM = pd.DataFrame({"oem": ["HPL", "SEIPL", "AEW", "CAP"], "defect_rate_pct": [1.47, 1.2, 0.96, 0.32]})


def test_list_headline_cut_before_first_name():
    out = b.lay_out("Defect rate OEM-wise (so far): HPL 1.47%, SEIPL 1.20%, AEW 0.96%, CAP 0.32%.", OEM, {}, None,
                    "Defect rate by OEM").split("\n")
    assert out[:2] == ["Defect rate OEM-wise (so far):", "• HPL – 1.47%"]


def test_dangling_lead_in_keeps_headline():
    s = "Defect rate ranged from a high of 1.47% in HPL to 0.32% in CAP, with SEIPL 1.20% and AEW 0.96%."
    out = b.lay_out(s, OEM, {}, None, "Defect rate by OEM").split("\n")
    assert out[0] == s and out[1:3] == ["", "By OEM:"]


def test_split_bracket_rejoined():
    df = pd.DataFrame({"category": ["CONSUMER", "DT"], "installs": [23348.0, 925.0]})
    s = ("Agra recorded 24,273 installations last month (01 Nov 2026 .. 30 Nov 2026). "
         "Consumer led with 23,348 units (96.2%), while DT had 925 units (3.8%).")
    out = b.lay_out(s, df, {}, None, "Installations category wise in Agra last month").split("\n")
    assert out[0] == "Agra recorded 24,273 installations last month (01 Nov 2026 .. 30 Nov 2026)."
    assert out[1:5] == ["", "By category:", "• CONSUMER – 23,348", "• DT – 925"]
