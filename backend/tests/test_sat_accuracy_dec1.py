"""1 Dec: two wrong SAT answers and two small checks found in the R7 audit.

* 'How many meters are pending SAT?' -> SUM(meter_count) AS installed_not_sat with no sat_stage filter = every
  installed meter (4,452,028). sql_autofix.not_sat_unfiltered adds FILTER (WHERE sat_stage IS NULL).
* 'SAT pending meters project-wise' -> two ROW-LEVEL subqueries (MI-vs-SAT and Non-SAT snapshots) FULL OUTER JOINed
  on project and summed: 307,407,050 not SAT, negative not-yet-due. entity_check flags the fan-out.
* MAX(month_date) ... GROUP BY month_date HAVING ... = one row per month: sql_autofix.default_month_one_value moves
  the grouped query into a derived table (= TECHNICAL_DEFAULT_MONTH), so the check passes with no repair.
* 'SAT 1 to SAT 4' answered with sat_stage BETWEEN 1 AND 4 is no longer flagged as missing SAT-1 / SAT-4."""

import pytest

from gmr_agents.checks import entity_check as ec
from gmr_agents.guards import sql_autofix as af

# ------------------------------------------------------------------ unfiltered not-SAT total

PENDING_ALL_MI = ("SELECT SUM(meter_count) AS installed_not_sat, SUM(meter_count) FILTER (WHERE sat_stage IS NULL AND "
                  "is_sat_eligible) AS eligible_pending_sat, (SELECT SUM(meter_count) FROM "
                  "public.gold_non_sat_ageing_snapshot) AS ageing_snapshot_eligible_pending_sat "
                  "FROM public.gold_mi_sat_invoice_snapshot\nLIMIT 10000")


def test_unfiltered_not_sat_total_gets_the_filter():
    out = af.not_sat_unfiltered(PENDING_ALL_MI)
    assert out.startswith("SELECT SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS installed_not_sat, ")
    assert out.count("FILTER") == 2          # the eligible column was already filtered: untouched
    assert "(SELECT SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot)" in out


def test_qualified_and_eligible_alias():
    sql = "SELECT SUM(s.meter_count) AS eligible_pending FROM public.gold_mi_sat_invoice_snapshot s"
    assert af.not_sat_unfiltered(sql) == ("SELECT SUM(s.meter_count) FILTER (WHERE s.sat_stage IS NULL AND "
                                          "s.is_sat_eligible) AS eligible_pending FROM public.gold_mi_sat_invoice_snapshot s")


@pytest.mark.parametrize("sql", [
    # the Non-SAT card's own total is right as written
    "SELECT SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot",
    # already scoped by WHERE
    "SELECT SUM(meter_count) AS not_sat FROM public.gold_mi_sat_invoice_snapshot WHERE sat_stage IS NULL",
    # a total MI alias is not a not-SAT figure
    "SELECT SUM(meter_count) AS total_mi FROM public.gold_mi_sat_invoice_snapshot",
    # already filtered
    "SELECT SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS installed_not_sat FROM public.gold_mi_sat_invoice_snapshot",
    # a subquery over the Non-SAT card inside an MI-snapshot query
    "SELECT SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS a, (SELECT SUM(meter_count) AS pending FROM "
    "public.gold_non_sat_ageing_snapshot) AS b FROM public.gold_mi_sat_invoice_snapshot",
])
def test_not_sat_left_alone(sql):
    assert af.not_sat_unfiltered(sql) == sql


# ------------------------------------------------------------------ row-level JOIN fan-out

ROW_JOIN = """SELECT CASE WHEN GROUPING(COALESCE(i.project, n.project)) = 1 THEN 'Total' ELSE UPPER(COALESCE(i.project, n.project)) END AS project,
       SUM(i.installed_not_sat) AS installed_not_sat,
       SUM(n.eligible_pending_sat) AS eligible_pending_sat,
       SUM(i.installed_not_sat) - SUM(n.eligible_pending_sat) AS not_yet_due
FROM (SELECT LOWER(project) AS project, CASE WHEN sat_stage IS NULL THEN meter_count ELSE 0 END AS installed_not_sat FROM public.gold_mi_sat_invoice_snapshot) i
FULL OUTER JOIN (SELECT LOWER(project) AS project, meter_count AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot) n ON i.project = n.project
GROUP BY ROLLUP (COALESCE(i.project, n.project))"""

GROUPED_JOIN = """SELECT i.project, i.installed_not_sat, n.eligible_pending_sat
FROM (SELECT LOWER(project) AS project, SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS installed_not_sat
      FROM public.gold_mi_sat_invoice_snapshot GROUP BY 1) i
JOIN (SELECT LOWER(project) AS project, SUM(meter_count) AS eligible_pending_sat
      FROM public.gold_non_sat_ageing_snapshot GROUP BY 1) n ON i.project = n.project"""

UNION_FORM = """SELECT u.project, SUM(u.not_sat) AS installed_not_sat, SUM(u.pending) AS eligible_pending_sat
FROM (SELECT LOWER(project) AS project, CASE WHEN sat_stage IS NULL THEN meter_count ELSE 0 END AS not_sat, 0 AS pending
      FROM public.gold_mi_sat_invoice_snapshot
      UNION ALL SELECT LOWER(project), 0, meter_count FROM public.gold_non_sat_ageing_snapshot) u
GROUP BY u.project"""


def test_row_level_join_flagged():
    assert any("row-level subqueries" in p for p in ec._fanout_problems(ROW_JOIN))


@pytest.mark.parametrize("sql", [GROUPED_JOIN, UNION_FORM])
def test_aggregated_or_union_not_flagged(sql):
    assert not any("row-level subqueries" in p for p in ec._fanout_problems(sql))


# ------------------------------------------------------------------ default month as one value

GROUPED_DEFAULT = """WITH latest_month AS (
  SELECT MAX(month_date) AS md
  FROM hes_gold.dt_load_profile
  WHERE month_date >= DATE '2026-06-01'
  GROUP BY month_date
  HAVING COUNT(DISTINCT data_date) >= 10
)
SELECT circle, ROUND(SUM(vdi_mean * live_blocks) / NULLIF(SUM(live_blocks), 0), 2) AS avg_vdi_pct
FROM hes_gold.voltage_deviation_index
WHERE data_date = (SELECT md FROM latest_month) AND circle IS NOT NULL
GROUP BY circle"""

ONE_VALUE = "the default month must be one value"


def test_default_month_rewritten_and_check_passes():
    q = "Which circle has the worst voltage deviation?"
    assert any(ONE_VALUE in p for p in ec.check(q, [GROUPED_DEFAULT]))
    out = af.default_month_one_value(GROUPED_DEFAULT)
    assert ("SELECT MAX(month_date) AS md\n  FROM (SELECT month_date FROM hes_gold.dt_load_profile\n  WHERE month_date >= "
            "DATE '2026-06-01'\n  GROUP BY month_date\n  HAVING COUNT(DISTINCT data_date) >= 10) c\n)") in out
    assert not any(ONE_VALUE in p for p in ec.check(q, [out]))
    assert af.default_month_one_value(out) == out          # idempotent


@pytest.mark.parametrize("sql", [
    f"SELECT x FROM t WHERE data_date = {ec.TECHNICAL_DEFAULT_MONTH}",
    # grouped by something else / ordered: not the default-month form, left to the check and the repair
    "SELECT MAX(month_date) FROM hes_gold.dt_load_profile GROUP BY zone",
    "SELECT MAX(month_date) AS m FROM hes_gold.dt_load_profile GROUP BY month_date HAVING COUNT(DISTINCT data_date) >= 10 "
    "ORDER BY 1 DESC",
])
def test_default_month_left_alone(sql):
    assert af.default_month_one_value(sql) == sql


# ------------------------------------------------------------------ SAT-# BETWEEN

def _stage_flags(q, sql):
    return [p for p in ec.check(q, [sql]) if "never selects sat_stage" in p]


def test_sat_range_between_not_flagged():
    sql = ("SELECT 'SAT-' || sat_stage AS sat_stage, SUM(meter_count) AS meters FROM public.gold_mi_sat_invoice_snapshot "
           "WHERE LOWER(project) = 'triveni' AND sat_stage BETWEEN 1 AND 4 GROUP BY sat_stage ORDER BY sat_stage")
    assert _stage_flags("SAT 1 to SAT 4 meters in Triveni", sql) == []


def test_sat_outside_range_still_flagged():
    sql = ("SELECT SUM(meter_count) AS meters FROM public.gold_mi_sat_invoice_snapshot "
           "WHERE sat_stage BETWEEN 1 AND 4")
    assert len(_stage_flags("SAT 1 to SAT 6 meters", sql)) == 1
