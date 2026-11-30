"""Fix B (30 Nov repair audit): the generic 'last month = previous calendar month' check must leave HES tables with their
own month rules alone -- the DT load profile (the data month before the default month) and the mapping audit (the
audit month before the latest, _mapping_problems). Live: June / July pins on those tables were sent back for October
and the answers said 'no data for last month'. WFM, tamper and the current-month branch keep their behaviour."""

from datetime import date
from unittest import mock

import pytest

from gmr_agents.checks import entity_check as ec

TODAY = date(2026, 11, 30)
PINS_OTHER = "(the previous calendar month), but the SQL pins other months"
CURRENT_FIRST_DAY = "'last month' is the previous calendar month -- "
MAPPING_RULE = "the mapping audit is a monthly run"
DEFAULT_MONTH = ec.TECHNICAL_DEFAULT_MONTH


def _problems(question, sql):
    with mock.patch.object(ec, "_ist_today", return_value=TODAY):
        return ec.check(question, [sql])


def _has(problems, text):
    return any(text in p for p in problems)


# --------------------------------------------------------------------------- #
# No longer sent back for the calendar month
# --------------------------------------------------------------------------- #

DT_LOAD = ("SELECT data_date, ROUND(SUM(sum_load_kva), 2) AS total_load_kva, SUM(dts) AS total_dts "
           "FROM hes_gold.dt_load_profile WHERE month_date = {month} AND LOWER(cluster) = 'kashi' "
           "GROUP BY data_date ORDER BY data_date")


@pytest.mark.parametrize("month", ["DATE '2026-06-01'", "DATE '2026-07-01'", DEFAULT_MONTH])
def test_dt_load_profile_last_month_keeps_its_data_month(month):
    problems = _problems("What is the DT load (kVA) in Kashi last month?", DT_LOAD.format(month=month))
    assert not _has(problems, PINS_OTHER)


@pytest.mark.parametrize("table", ["mapping_audit_summary", "mapping_audit_feeder", "mapping_audit"])
@pytest.mark.parametrize("question", ["Show the mapping audit verdicts for last month",
                                      "Mapping audit REASSIGN consumers in the previous month"])
def test_mapping_audit_last_month_is_the_audit_month_before_the_latest(table, question):
    sql = f"SELECT verdict, COUNT(*) AS consumers FROM hes_gold.{table} WHERE data_date = DATE '2026-07-01' GROUP BY verdict"
    problems = _problems(question, sql)
    assert not _has(problems, PINS_OTHER)
    assert not _has(problems, MAPPING_RULE)


def test_mapping_audit_last_month_via_subquery_is_clean():
    sql = ("SELECT verdict, SUM(consumers) FROM hes_gold.mapping_audit_summary WHERE data_date = (SELECT MAX(data_date) "
           "FROM hes_gold.mapping_audit_summary WHERE data_date < DATE '2026-08-01') GROUP BY verdict")
    assert not _has(_problems("Show the mapping audit verdicts for last month", sql), PINS_OTHER)


# --------------------------------------------------------------------------- #
# Unchanged behaviour
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("pin", ["data_date = DATE '2026-10-01'",
                                 "data_date = CAST(date_format(date_add('month', -1, current_date), '%Y-%m-01') AS date)"])
def test_mapping_audit_calendar_month_still_flagged_by_its_own_rule(pin):
    sql = f"SELECT verdict, COUNT(*) FROM hes_gold.mapping_audit_summary WHERE {pin} GROUP BY verdict"
    assert _has(_problems("Show the mapping audit verdicts for last month", sql), MAPPING_RULE)


INSTALLS = ("SELECT SUM(meter_count) AS installed FROM public.gold_mi_installation_month_agg WHERE has_meter_serial "
            "AND progress_category IS NOT NULL AND NOT is_replacement AND {where}")


@pytest.mark.parametrize("where", ["period_start = DATE '2026-09-01'",
                                   "period_start IN (DATE '2026-08-01', DATE '2026-09-01')"])
def test_wfm_last_month_other_month_still_flagged(where):
    assert _has(_problems("How many meters were installed in Triveni last month?", INSTALLS.format(where=where)),
                PINS_OTHER)


def test_wfm_last_month_current_month_still_flagged():
    problems = _problems("How many meters were installed last month?",
                         INSTALLS.format(where="period_start = DATE '2026-11-01'"))
    assert _has(problems, CURRENT_FIRST_DAY)


def test_wfm_last_month_right_month_clean():
    problems = _problems("How many meters were installed last month?",
                         INSTALLS.format(where="period_start = DATE '2026-10-01'"))
    assert not _has(problems, PINS_OTHER) and not _has(problems, CURRENT_FIRST_DAY)


@pytest.mark.parametrize("where, expected", [
    ("is_replacement AND period_start >= DATE '2026-11-01'", CURRENT_FIRST_DAY),
    ("is_replacement AND period_start = DATE '2026-09-01'", PINS_OTHER),
])
def test_decommissioned_last_month_unchanged(where, expected):
    sql = f"SELECT SUM(meter_count) FROM public.gold_mi_installation_month_agg WHERE {where}"
    assert _has(_problems("How many meters were decommissioned last month?", sql), expected)


TAMPER = ("SELECT tamper_type, SUM(alerts) AS alerts FROM hes_gold.tamper_alerts WHERE data_date = DATE '{month}' "
          "AND LOWER(cluster) = 'kashi' GROUP BY tamper_type")


def test_tamper_last_month_unchanged():
    # Tamper data is calendar-current (October complete): it is not one of the own-month HES tables.
    assert _has(_problems("Tamper alerts in Kashi last month by type", TAMPER.format(month="2026-09-01")), PINS_OTHER)
    assert not _has(_problems("Tamper alerts in Kashi last month by type", TAMPER.format(month="2026-10-01")), PINS_OTHER)


def test_hes_current_month_branch_unchanged():
    # The current-month branch does not depend on the HES test: pinning November on the DT load profile still fires.
    assert _has(_problems("What is the DT load (kVA) in Kashi last month?", DT_LOAD.format(month="DATE '2026-11-01'")),
                CURRENT_FIRST_DAY)


def test_exemption_scope_is_narrow():
    assert set(ec._OWN_MONTH_HES_TABLES) == {"dt_load_profile", *ec._MAPPING_TABLES}
    assert not any(t.startswith("tamper") or t.startswith("dim_meter") for t in ec._OWN_MONTH_HES_TABLES)
