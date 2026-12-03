"""3 Dec (repair reduction, point 3): a plain pending-SAT count that reads only one figure is rebuilt by code into
the approved whole + split (installed_not_sat = eligible_pending_sat + not_yet_due) instead of a ~7.7k-token LLM
repair. Since 30 Nov, 9 of 19 first-attempt failures still failing under current code were this rule, all the shapes
below (failed SQL from the logs). Run 3 Dec: overall 594,194 = 263,249 + 330,945; Kashi 202,851 = 75,072 + 127,779."""
from gmr_agents.checks import entity_check as E
from gmr_agents.guards import sql_autofix as F

SPLIT = "a count of meters without / pending SAT needs the total AND its split"


def _split_flagged(q, sql):
    return any(p.startswith(SPLIT) for p in E.check(q, [sql]))


def test_overall_eligible_only_rebuilt():
    q = "How many meters are pending SAT?"
    bad = "SELECT SUM(meter_count) AS pending_sat_total FROM public.gold_non_sat_ageing_snapshot"
    assert _split_flagged(q, bad)
    new = F.sat_split_rebuild(q, bad)
    assert "installed_not_sat_total" in new and "of_which_eligible_pending_sat" in new and "of_which_not_yet_due" in new
    assert not _split_flagged(q, new) and E.check(q, [new]) == []


def test_whole_only_from_mi_snapshot_rebuilt():
    q = "How many meters are pending SAT?"
    bad = "SELECT SUM(meter_count) AS meters_pending_sat FROM public.gold_mi_sat_invoice_snapshot WHERE sat_stage IS NULL"
    new = F.sat_split_rebuild(q, bad)
    assert new != bad and E.check(q, [new]) == []
    assert new.rstrip().endswith("FROM public.gold_mi_sat_invoice_snapshot")  # stage filter only in the FILTERs
    assert "total_mi" in new


def test_place_filter_copied_to_both_snapshots():
    q = "How many meters in Kashi are not SAT?"
    bad = "SELECT SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot WHERE LOWER(project) = 'kashi'"
    new = F.sat_split_rebuild(q, bad)
    assert new.count("LOWER(project) = 'kashi'") == 3  # MI snapshot + the eligible subquery twice
    assert E.check(q, [new]) == []


def test_rollup_by_project_rebuilt_like_verified_example():
    q = "SAT pending meters project-wise"
    bad = ("SELECT CASE WHEN GROUPING(project) = 1 THEN 'Total' ELSE UPPER(project) END AS project, "
           "SUM(meter_count) AS eligible_pending_sat, "
           "COALESCE(SUM(meter_count) FILTER (WHERE age_key = 'age_91_120'), 0) AS pending_91_120_days "
           "FROM public.gold_non_sat_ageing_snapshot GROUP BY ROLLUP (project) "
           "ORDER BY GROUPING(project) DESC, eligible_pending_sat DESC")
    new = F.sat_split_rebuild(q, bad)
    assert "GROUP BY ROLLUP (u.project)" in new
    assert new.rstrip().endswith("ORDER BY GROUPING(u.project) DESC, installed_not_sat DESC")
    assert "age_key" not in new and E.check(q, [new]) == []


def test_plain_group_by_zone_with_filter_and_limit():
    q = "SAT pending meters zone-wise in Agra"
    bad = ("SELECT zone, SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot "
           "WHERE LOWER(project) = 'agra' GROUP BY zone ORDER BY 2 DESC LIMIT 50")
    new = F.sat_split_rebuild(q, bad)
    assert "GROUP BY u.zone" in new and "ROLLUP" not in new and new.endswith("LIMIT 50")
    assert new.count("LOWER(project) = 'agra'") == 2


def test_left_alone():
    one = "SELECT SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot"
    # a part was named
    for q in ("How many eligible meters in Agra are still pending SAT?", "SAT pending meters not yet due"):
        assert F.sat_split_rebuild(q, one) == one, q
    # not a pending-SAT count (ageing bands / tickets / one meter / other topic)
    for q in ("SAT pending ageing bands", "SAT pending tickets in Agra", "Installs in Agra"):
        assert F.sat_split_rebuild(q, one) == one, q
    q = "How many meters are pending SAT?"
    # shapes the code does not fully understand stay with the repair
    for sql in (
        "WITH x AS (SELECT * FROM public.gold_non_sat_ageing_snapshot) SELECT SUM(meter_count) FROM x",
        "SELECT SUM(a.meter_count) FROM public.gold_non_sat_ageing_snapshot a JOIN public.dim_x d ON d.k = a.k",
        "SELECT SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot WHERE age_key = 'age_120_plus'",
        "SELECT SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot WHERE project = 'agra' OR zone = 'etah'",
        "SELECT COUNT(*) FROM public.gold_non_sat_ageing_snapshot",
        "SELECT zone, project, SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot GROUP BY zone, project",
    ):
        assert F.sat_split_rebuild(q, sql) == sql, sql
    # already split -> the rule does not fire -> untouched
    good = F.sat_split_rebuild(q, one)
    assert F.sat_split_rebuild(q, good) == good


def test_fix_chain_applies_it():
    q = "How many meters are pending SAT?"
    one = "SELECT SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot"
    assert F.fix(q, one) == F.sat_split_rebuild(q, one) != one
