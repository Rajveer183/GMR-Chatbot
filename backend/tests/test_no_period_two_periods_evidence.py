"""No-period date leak on change questions: the exemption needs TWO PERIODS SHOWN BY THE SQL, not two date literals.

1 Dec: the first exemption (change wording + two distinct date literals) also let through one window's own two bounds
(`>= '2026-10-01' AND < '2026-11-01'` = one month), dates on unrelated columns and reversed windows. _two_periods
reads the SQL: two `=` pins / two separate closed windows on one date column, or one closed window bucketed by
month (or coarser) on that column and crossing a bucket boundary."""

import pytest

from gmr_agents.checks import entity_check as ec

LEAK = "but the question names no period"
T = "public.gold_om_open_ticket_detail_snapshot"
I = "public.gold_installation_detail"


def _leak(question, sql, asked=None):
    return any(LEAK in p for p in ec.check(question, [sql], asked=asked))


# ---- the logged audit SQL (traces 901e8df0 / 37eaaa5e, 30 Nov): Nov vs Oct FILTER pins on raised_month ----------
AUDIT_SQL = (
    "SELECT CASE WHEN GROUPING(zone) = 1 THEN 'Total' WHEN zone IS NULL OR zone = '' THEN 'Unmapped' ELSE UPPER(zone) "
    "END AS zone, SUM(ticket_count) FILTER (WHERE raised_month = DATE '2026-11-01') AS november_tickets, "
    "SUM(ticket_count) FILTER (WHERE raised_month = DATE '2026-10-01') AS october_tickets, "
    "SUM(ticket_count) FILTER (WHERE raised_month = DATE '2026-11-01') - SUM(ticket_count) FILTER "
    "(WHERE raised_month = DATE '2026-10-01') AS difference FROM public.gold_om_open_ticket_detail_snapshot "
    "WHERE LOWER(project) = 'agra' GROUP BY ROLLUP (zone) ORDER BY GROUPING(zone) DESC, november_tickets DESC")

# ---- positive: two periods shown by the SQL ----------------------------------------------------------------------
TWO_WINDOWS_PG = (f"SELECT zone, COUNT(*) FILTER (WHERE raised_date >= '2026-10-01' AND raised_date < '2026-11-01') "
                  f"AS oct, COUNT(*) FILTER (WHERE raised_date >= '2026-11-01' AND raised_date < '2026-12-01') AS nov "
                  f"FROM {T} GROUP BY zone")
TWO_WINDOWS_ATHENA = ("SELECT COUNT(DISTINCT meter_no) FILTER (WHERE data_date >= DATE '2026-09-01' AND data_date < "
                      "DATE '2026-10-01') AS sep, COUNT(DISTINCT meter_no) FILTER (WHERE data_date >= DATE '2026-10-01' "
                      "AND data_date < DATE '2026-11-01') AS oct FROM hes_silver_x.some_daily")
TWO_BETWEEN = (f"SELECT SUM(CASE WHEN install_date BETWEEN '2026-09-01' AND '2026-09-30' THEN 1 END) AS sep, "
               f"SUM(CASE WHEN install_date BETWEEN '2026-10-01' AND '2026-10-31' THEN 1 END) AS oct FROM {I}")
REVERSED_BOUNDS = (f"SELECT COUNT(*) FILTER (WHERE raised_date < '2026-11-01' AND raised_date >= '2026-10-01') AS oct, "
                   f"COUNT(*) FILTER (WHERE raised_date < '2026-12-01' AND raised_date >= '2026-11-01') AS nov FROM {T}")
MONTHLY_TREND = (f"SELECT date_trunc('month', raised_date)::date AS month, COUNT(*) FROM {T} "
                 f"WHERE raised_date >= '2026-06-01' AND raised_date < '2026-12-01' GROUP BY 1 ORDER BY 1")
MONTH_COL_TREND = (f"SELECT raised_month, SUM(ticket_count) FROM {T} WHERE raised_month >= DATE '2026-08-01' "
                   f"AND raised_month <= DATE '2026-11-01' GROUP BY raised_month ORDER BY raised_month")


@pytest.mark.parametrize("question, sql", [
    ("What is driving the increase in open O&M tickets in Agra?", AUDIT_SQL),       # the logged audit case
    ("How did open tickets change?", TWO_WINDOWS_PG),                                # current vs previous month
    ("Why did installations increase?", TWO_BETWEEN),
    ("Has meter communication dropped?", TWO_WINDOWS_ATHENA),
    ("Has the open ticket count dropped?", REVERSED_BOUNDS),
    ("Open tickets trend in Agra", MONTHLY_TREND),
    ("How have open tickets evolved over time?", MONTH_COL_TREND),
])
def test_two_periods_in_sql_suppress_the_leak(question, sql):
    assert ec._two_periods(sql.lower())
    assert not _leak(question, sql)


# ---- negative: the check must still fire ---------------------------------------------------------------------------
ONE_WINDOW = f"SELECT zone, COUNT(*) FROM {T} WHERE raised_date >= '2026-10-01' AND raised_date < '2026-11-01' GROUP BY zone"
ONE_BETWEEN = f"SELECT COUNT(*) FROM {I} WHERE install_date BETWEEN '2026-10-01' AND '2026-10-31'"
ONE_PIN = f"SELECT zone, SUM(ticket_count) FROM {T} WHERE raised_month = DATE '2026-11-01' GROUP BY zone"
OPEN_BOUNDS = f"SELECT COUNT(*) FROM {T} WHERE raised_date >= '2026-10-01' OR raised_date >= '2026-11-01'"
UNRELATED_COLS = (f"SELECT COUNT(*) FROM {T} WHERE raised_date = '2026-10-15' AND closed_date = '2026-11-20'")
EMPTY_WINDOWS = (f"SELECT COUNT(*) FILTER (WHERE raised_date >= '2026-11-01' AND raised_date < '2026-10-01') AS a, "
                 f"COUNT(*) FILTER (WHERE raised_date >= '2026-12-01' AND raised_date < '2026-11-01') AS b FROM {T}")
OVERLAPPING = (f"SELECT COUNT(*) FILTER (WHERE raised_date >= '2026-10-01' AND raised_date <= '2026-11-01') AS a, "
               f"COUNT(*) FILTER (WHERE raised_date >= '2026-11-01' AND raised_date <= '2026-12-01') AS b FROM {T}")
SPLIT_BOUNDS = (f"SELECT COUNT(*) FROM {T} WHERE raised_date >= '2026-10-01' AND zone = 'X' "
                f"AND raised_date < '2026-12-01'")
DAILY_IN_ONE_MONTH = (f"SELECT raised_date, COUNT(*) FROM {T} WHERE raised_date >= '2026-10-01' "
                      f"AND raised_date < '2026-11-01' GROUP BY raised_date")
WINDOW_NOT_GROUPED = (f"SELECT zone, COUNT(*) FROM {T} WHERE raised_date >= '2026-06-01' AND raised_date < '2026-12-01' "
                      f"GROUP BY zone ORDER BY raised_date")
QUARTER_IN_ONE_QUARTER = (f"SELECT date_trunc('quarter', raised_date), COUNT(*) FROM {T} WHERE raised_date >= "
                          f"'2026-10-01' AND raised_date < '2026-12-01' GROUP BY 1")


@pytest.mark.parametrize("sql", [ONE_WINDOW, ONE_BETWEEN, ONE_PIN, OPEN_BOUNDS, UNRELATED_COLS, EMPTY_WINDOWS,
                                 OVERLAPPING, SPLIT_BOUNDS, DAILY_IN_ONE_MONTH, WINDOW_NOT_GROUPED,
                                 QUARTER_IN_ONE_QUARTER])
def test_change_wording_without_two_sql_periods_still_fires(sql):
    assert not ec._two_periods(sql.lower())
    assert _leak("What is driving the increase in open tickets?", sql)


@pytest.mark.parametrize("question", [
    "Which zone has more installations?",          # 'more' is not change wording: all-time rule applies
    "Open O&M tickets in Agra by zone",
])
def test_two_periods_without_change_wording_still_fire(question):
    assert _leak(question, AUDIT_SQL)
    assert _leak(question, TWO_WINDOWS_PG)


def test_no_date_filter_is_never_a_leak():
    assert not _leak("What is driving the increase in open tickets?", f"SELECT zone, COUNT(*) FROM {T} GROUP BY zone")


def test_named_period_is_not_this_check():
    # A named period never reaches the no-period rule, with or without two SQL periods.
    assert not _leak("Open tickets in November 2026 vs October 2026", ONE_WINDOW)
