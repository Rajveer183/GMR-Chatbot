"""1 Dec: the five false-alarm groups still open after the 30 Nov / 1 Dec audits, each with its true positive kept.

1. daily-rate what-if: KEPT (the audit called it a false alarm, but the what-if code needs the daily series);
2. a named / ranked technician ('with technician "X"', 'sabse aalsi kon') is not the team figure;
3. change wording on technical cards ('why has outage frequency increased') accepts a month series;
4. 'If the trend continues' in the user's words counts even when the rewrite dropped it;
5. pattern / forecast / anomaly install questions are not 'all time'."""

from gmr_agents.checks import entity_check as ec

DM = ec.TECHNICAL_DEFAULT_MONTH
INST = ("SELECT SUM(meter_count) / COUNT(DISTINCT period_start) AS per_day FROM public.gold_mi_installation_day_agg "
        "WHERE period_start >= CURRENT_DATE - 30 AND NOT is_replacement")


def _has(problems, text):
    return any(text in p for p in problems)


# ---- 1. daily-rate what-if ------------------------------------------------------------------------------------
DAILY = "asks for a daily breakdown"


def test_daily_rate_what_if_keeps_the_daily_series():
    # Not a false alarm after all: stats._clearance_lines needs the dated daily rows for days-to-clear.
    assert _has(ec.check("What if daily installations increase by 15%?", [INST]), DAILY)
    assert _has(ec.check("Show daily installations in Kashi for November", [INST]), DAILY)


# ---- 2. named / ranked technician -----------------------------------------------------------------------------
TEAM = "team figure"
PROD = ("SELECT technician_name, SUM(complaint_count) * 1.0 / NULLIF(COUNT(DISTINCT (technician_name, period_start)), 0) "
        "AS p FROM public.gold_om_technician_productivity_day_agg WHERE category = 'ALL' {w} GROUP BY technician_name")


def test_named_technician_not_team_figure():
    sql = PROD.format(w="AND technician_name ILIKE '%manish%'")
    assert not _has(ec.check("Open tickets with technician VI MANISH", [sql]), TEAM)
    assert not _has(ec.check("O&M productivity of technician ABHAY in September", [sql]), TEAM)


def test_hinglish_ranking_not_team_figure():
    sql = PROD.format(w="AND technician_name ILIKE '%rajveer%'")
    assert not _has(ec.check("Which Rajveer technician is the laziest?", [PROD.format(w="")],
                             asked="nhi inn sab rajveero mein sab sabse jyada aalsi kon hai"), TEAM)
    assert not _has(ec.check("productivity", [sql], asked="sabse aalsi kon hai"), TEAM)


def test_place_productivity_still_team_figure():
    assert _has(ec.check("O&M productivity in Agra in October", [PROD.format(w="")]), TEAM)


# ---- 3 + 4. technical cards: change wording / trend in the user's own words ----------------------------------
PIN = "pin one month"
ONE = "one month was asked"
SERIES = ("SELECT data_date, SUM(events) AS outages FROM hes_gold.reliability_indices WHERE data_date >= DATE '2026-06-01' "
          "AND zone IN ('varanasi i', 'varanasi ii') GROUP BY data_date ORDER BY data_date")
ALL_SUM = "SELECT SUM(events) AS outages FROM hes_gold.reliability_indices WHERE zone IN ('varanasi i', 'varanasi ii')"
DEF_ONLY = (f"SELECT SUM(events) FROM hes_gold.reliability_indices WHERE data_date = {DM}")


def test_change_wording_accepts_month_series():
    for q in ("Why has the outage frequency increased in Varanasi?", "Is it getting worse?",
              "How stable are the outage figures month to month?"):
        probs = ec.check(q, [SERIES])
        assert not _has(probs, PIN) and not _has(probs, ONE), (q, probs)


def test_change_wording_still_blocks_sum_over_months():
    assert _has(ec.check("Why has the outage frequency increased in Varanasi?", [ALL_SUM]), PIN)


def test_default_month_subquery_is_not_a_series():
    # the default-month subquery's own GROUP BY month_date must not count as a series
    sql = (f"SELECT SUM(events) FROM hes_gold.reliability_indices WHERE zone = 'agra' AND EXISTS ({DM.strip('()')})")
    assert _has(ec.check("Why has outage frequency increased?", [sql]), PIN)


def test_no_change_wording_still_pins():
    assert _has(ec.check("Outage frequency in Varanasi", [ALL_SUM]), PIN)
    assert _has(ec.check("Outage frequency in Varanasi", [SERIES]), ONE)


def test_trend_in_user_words_counts():
    q = "How many meters will have low power factor in September 2026?"
    asked = "If the trend continues, how many meters will have low power factor in September 2026?"
    assert _has(ec.check(q, [SERIES]), ONE)
    assert not _has(ec.check(q, [SERIES], asked=asked), ONE)


def test_default_month_pin_untouched():
    assert not _has(ec.check("Outage frequency in Varanasi", [DEF_ONLY]), PIN)


# ---- 5. install all-time ---------------------------------------------------------------------------------------
ALLTIME = "installed meters with no date = ALL TIME"
RECENT = ("SELECT period_start, SUM(meter_count) FROM public.gold_mi_installation_day_agg "
          "WHERE period_start >= CURRENT_DATE - 90 GROUP BY period_start")


def test_install_over_time_wording_not_all_time():
    for q in ("Is there a weekday or seasonal pattern in installations?",
              "Which divisions are contributing most to the increase in pending installations?",
              "Forecast installations given limited stock and technicians",
              "Display when KPI anomalies started and when they returned to normal"):
        assert not _has(ec.check(q, [RECENT]), ALLTIME), q


def test_install_no_period_still_all_time():
    assert _has(ec.check("Kashi installed meters", [RECENT]), ALLTIME)
