"""3 Dec: the Agra project has a zone named AGRA. 'SAT pending meters zone-wise in Agra' was answered with the AGRA
zone row (26,850) as the project's figure (Total 207,207); 8 logged answers since October made the same slip. The
writer now gets a FACTS line saying which row is the zone and which figure is the project."""
import pandas as pd

from gmr_agents.presentation.analyst import place_name_clash

SQL = ("SELECT zone, SUM(x) AS installed_not_sat FROM t WHERE LOWER(project) = 'agra' GROUP BY ROLLUP (zone)")


def _df(rows):
    return pd.DataFrame(rows, columns=["zone", "installed_not_sat"])


def test_zone_row_named_like_project_gets_fact_with_total():
    df = _df([["Total", 207207.0], ["ETAH", 62694.0], ["AGRA", 26850.0]])
    f = place_name_clash(SQL, df)
    assert "'AGRA' in the zone column is the Agra ZONE" in f
    assert "Total row (installed_not_sat = 207,207)" in f


def test_without_total_row_no_sum_claim():
    df = pd.DataFrame([["MATHURA", 82.88], ["AGRA", 89.12]], columns=["zone", "lumpsum_invoice_pct"])
    f = place_name_clash("SELECT zone, x FROM t WHERE LOWER(project) = 'agra' GROUP BY zone", df)
    assert "No row here is the Agra project as a whole" in f and "sum over" not in f
    assert "'Agra project', never 'Agra zone'" in f


def test_silent_otherwise():
    df = _df([["Total", 207207.0], ["AGRA", 26850.0]])
    assert place_name_clash("SELECT zone, x FROM t GROUP BY zone", df) == ""              # no project filter
    assert place_name_clash(SQL, _df([["Total", 1.0], ["ETAH", 1.0]])) == ""             # no AGRA row
    kashi = "SELECT zone, x FROM t WHERE LOWER(project) = 'kashi' GROUP BY zone"
    assert place_name_clash(kashi, _df([["VARANASI I", 1.0]])) == ""                     # no clash in Kashi
    other = pd.DataFrame([["AGRA", 1.0]], columns=["project", "n"])                       # project-wise list
    assert place_name_clash(SQL, other) == ""
    assert place_name_clash(None, df) == "" and place_name_clash(SQL, None) == ""
