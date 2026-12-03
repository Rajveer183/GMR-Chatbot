"""P2-3, 3 Dec: place-wise pending-SAT lists are sorted by the metric the question asks for
(approved: installed_not_sat = eligible_pending_sat + not_yet_due). sql_autofix.sat_sort_by_asked_metric swaps only
the top-level ORDER BY key; filters, counts and the select list stay byte-identical."""
from gmr_agents.guards import sql_autofix as F

ZONE_SQL = """WITH u AS (SELECT zone, not_sat, pending FROM x)
SELECT CASE WHEN GROUPING(u.zone) = 1 THEN 'Total' ELSE u.zone END AS zone,
       SUM(u.not_sat) AS installed_not_sat, SUM(u.pending) AS eligible_pending_sat,
       SUM(u.not_sat) - SUM(u.pending) AS not_yet_due
FROM u
GROUP BY ROLLUP (u.zone)
ORDER BY GROUPING(u.zone) DESC, {key}"""


def _sql(key):
    return ZONE_SQL.format(key=key)


def test_unqualified_zone_list_sorted_by_whole():
    out = F.sat_sort_by_asked_metric("What is the SAT pending count by zone?", _sql("eligible_pending_sat DESC"))
    assert out == _sql("installed_not_sat DESC")
    out = F.sat_sort_by_asked_metric("SAT pending meters project-wise", _sql("not_yet_due DESC"))
    assert out == _sql("installed_not_sat DESC")


def test_qualified_wordings_sorted_by_their_part():
    q = "Show eligible pending SAT meters by zone"
    assert F.sat_sort_by_asked_metric(q, _sql("installed_not_sat DESC")) == _sql("eligible_pending_sat DESC")
    assert F.sat_sort_by_asked_metric(q, _sql("eligible_pending_sat DESC")) == _sql("eligible_pending_sat DESC")
    q = "SAT pending meters not yet due, zone-wise"
    assert F.sat_sort_by_asked_metric(q, _sql("installed_not_sat DESC")) == _sql("not_yet_due DESC")


def test_direction_qualifier_and_limit_kept():
    sql = _sql("u.eligible_pending_sat ASC NULLS LAST") + "\nLIMIT 50"
    out = F.sat_sort_by_asked_metric("SAT pending by zone", sql)
    assert out == _sql("installed_not_sat ASC NULLS LAST") + "\nLIMIT 50"


def test_left_alone():
    q = "What is the SAT pending count by zone?"
    for key in ("u.zone", "installed_not_sat DESC", "installed_not_sat DESC, eligible_pending_sat DESC",
                "pending_pct_of_mi DESC"):
        assert F.sat_sort_by_asked_metric(q, _sql(key)) == _sql(key), key
    # the asked column is not an output of the SELECT -> nothing to sort by
    only_part = "SELECT zone, SUM(p) AS eligible_pending_sat FROM t GROUP BY zone ORDER BY eligible_pending_sat DESC"
    assert F.sat_sort_by_asked_metric(q, only_part) == only_part
    # ORDER BY inside a subquery only
    inner = ("SELECT * FROM (SELECT zone, SUM(a) AS installed_not_sat, SUM(b) AS eligible_pending_sat FROM t "
             "GROUP BY zone ORDER BY eligible_pending_sat DESC) s")
    assert F.sat_sort_by_asked_metric(q, inner) == inner
    # not a pending-SAT count question (ageing / tickets / one meter)
    for other in ("SAT pending ageing bands by zone", "SAT pending tickets by zone", "Is AL1159584 pending SAT?",
                  "Installs by zone"):
        assert F.sat_sort_by_asked_metric(other, _sql("eligible_pending_sat DESC")) == _sql("eligible_pending_sat DESC")


def test_fix_chain_applies_it():
    out = F.fix("What is the SAT pending count by zone?", _sql("eligible_pending_sat DESC"))
    assert out.endswith("installed_not_sat DESC")
