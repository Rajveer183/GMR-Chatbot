"""26 Nov: repair rounds that were false alarms (latency + tokens), SQL fixes moved into code, and two accuracy
checks found by new live questions."""
from gmr_agents.agents.sql_writer.planner import _clean_sql
from gmr_agents.checks.entity_check import check

_NON_COMM = "Never / Non-comm"
_RANK = "ranking ranks real places only"


def _has(problems, text):
    return any(text in p for p in problems)


def test_tickets_opened_on_detail_snapshot_is_not_a_non_comm_question():
    sql = ("SELECT zone, SUM(ticket_count) AS opened FROM public.gold_om_open_ticket_detail_snapshot "
           "WHERE raised_month = DATE '2026-10-01' GROUP BY zone ORDER BY opened DESC")
    assert not _has(check("Which zone had the most O&M tickets opened last month?", [sql]), _NON_COMM)


def test_non_comm_question_still_needs_the_two_types():
    sql = "SELECT SUM(ticket_count) AS t FROM public.gold_om_open_ticket_detail_snapshot WHERE LOWER(project) = 'kashi'"
    assert _has(check("How many never comm tickets are open in Kashi?", [sql]), _NON_COMM)


def test_daily_rate_what_if_still_needs_the_daily_series():
    # The backlog what-if code (stats._clearance_lines) needs the rate as a dated series: the check stays.
    sql = ("SELECT SUM(meter_count) / 30.0 AS avg_daily FROM public.gold_mi_installation_day_agg "
           "WHERE period_start >= CURRENT_DATE - 30")
    assert _has(check("What if daily installations increase by 15%?", [sql]), "daily breakdown")


def test_place_ranking_skips_unmapped():
    q = "Which 5 divisions in Agra have the lowest SAT percentage against installed meters?"
    sql = ("SELECT CASE WHEN GROUPING(division) = 1 THEN 'Total' WHEN division IS NULL OR division = '' THEN 'Unmapped' "
           "ELSE UPPER(division) END AS division, SUM(meter_count) AS total_mi, ROUND(COALESCE(SUM(meter_count) FILTER "
           "(WHERE sat_stage IS NOT NULL), 0) * 100.0 / NULLIF(SUM(meter_count), 0), 2) AS sat_pct "
           "FROM public.gold_mi_sat_invoice_snapshot WHERE LOWER(project) = 'agra' GROUP BY ROLLUP (division) "
           "ORDER BY GROUPING(division) DESC, sat_pct ASC LIMIT 6")
    assert _has(check(q, [sql]), _RANK)
    fixed = sql.replace("WHERE LOWER(project) = 'agra'", "WHERE LOWER(project) = 'agra' AND NULLIF(TRIM(division), '') IS NOT NULL")
    assert not _has(check(q, [fixed]), _RANK)


def test_top_place_subquery_then_breakdown_is_not_a_ranking():
    sql = ("WITH top_zone AS (SELECT zone FROM public.gold_mi_installation_month_agg GROUP BY zone "
           "ORDER BY SUM(meter_count) DESC LIMIT 1) SELECT CASE WHEN GROUPING(circle) = 1 THEN 'Total' WHEN circle IS NULL "
           "OR circle = '' THEN 'Unmapped' ELSE UPPER(circle) END AS circle, SUM(meter_count) AS installs "
           "FROM public.gold_mi_installation_month_agg WHERE LOWER(zone) = (SELECT LOWER(zone) FROM top_zone) "
           "GROUP BY ROLLUP (circle) ORDER BY GROUPING(circle) DESC, installs DESC")
    assert not _has(check("Break down the top zone's installations by circle", [sql]), _RANK)


def test_athena_casts_rewritten_in_code():
    out = _clean_sql("SELECT SUM(x)::double / NULLIF(COUNT(*), 0) AS r, a::numeric(10,2) AS p, 'a::int' AS s "
                     "FROM hes_gold.tamper_events")
    assert "::" not in out.replace("'a::int'", "")
    assert "CAST(SUM(x) AS DOUBLE)" in out and "CAST(a AS DOUBLE)" in out and "'a::int'" in out


def test_postgres_casts_untouched():
    sql = "SELECT SUM(x)::numeric AS n FROM public.gold_mi_sat_invoice_snapshot"
    assert _clean_sql(sql) == sql


def test_athena_rollup_label_renamed_in_code():
    out = _clean_sql("SELECT CASE WHEN GROUPING(zone) = 1 THEN 'Total' ELSE COALESCE(zone, 'Unmapped') END AS zone, "
                     "COUNT(DISTINCT meter_no) AS n FROM hes_gold.tamper_events GROUP BY ROLLUP (zone) "
                     "ORDER BY GROUPING(zone) DESC, n DESC")
    assert "END AS zone_name" in out and "GROUPING(zone) DESC" in out
