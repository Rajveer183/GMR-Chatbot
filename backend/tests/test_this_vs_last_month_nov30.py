"""Fix A (30 Nov repair audit): the generic 'last month' check's current-month branch flagged 'this month vs last
month' SQL that pinned both the current month and the previous month -- the current month's first day is exactly
what such a question needs. Exempt only that pattern; current-only, current + an unrelated month, plain 'last month'
pinned to the current month and the other month checks keep firing. Months come from _ist_today (patched here)."""

from datetime import date, timedelta
from unittest import mock

import pytest

from gmr_agents.checks import entity_check as ec

CURRENT_FIRST_DAY = "'last month' is the previous calendar month -- "
PINS_OTHER = "(the previous calendar month), but the SQL pins other months"

AGG = ("SELECT period_start, SUM(meter_count) FROM public.gold_mi_installation_month_agg "
       "WHERE has_meter_serial AND NOT is_replacement AND {where} GROUP BY 1")


def _months(today):
    """(current month first day, previous month first day, the month before that) as ISO dates."""
    cur = today.replace(day=1)
    prev = (cur - timedelta(days=1)).replace(day=1)
    older = (prev - timedelta(days=1)).replace(day=1)
    return cur.isoformat(), prev.isoformat(), older.isoformat()


def _problems(question, sql, today, asked=None):
    with mock.patch.object(ec, "_ist_today", return_value=today):
        return ec.check(question, [sql], asked=asked)


def _has(problems, text):
    return any(text in p for p in problems)


def _in(*days):
    return "period_start IN (" + ", ".join(f"DATE '{d}'" for d in days) + ")"


TODAYS = [date(2026, 11, 30), date(2026, 11, 1), date(2027, 1, 15), date(2026, 12, 31), date(2027, 3, 1)]
THIS_VS_LAST = ["Compare installations this month vs last month",
                "Why are installations in Triveni lower this month than last month?",
                "Installations in the current month versus the previous month"]


# --------------------------------------------------------------------------- #
# Exempted: both months covered
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("today", TODAYS)
@pytest.mark.parametrize("question", THIS_VS_LAST)
def test_this_vs_last_with_both_months_is_clean(today, question):
    cur, prev, _ = _months(today)
    problems = _problems(question, AGG.format(where=_in(prev, cur)), today)
    assert not _has(problems, CURRENT_FIRST_DAY)
    assert not _has(problems, PINS_OTHER)


@pytest.mark.parametrize("today", TODAYS)
def test_this_vs_last_with_range_bounds_is_clean(today):
    cur, prev, _ = _months(today)
    sql = AGG.format(where=f"period_start >= DATE '{prev}' AND period_start <= DATE '{cur}'")
    assert not _has(_problems(THIS_VS_LAST[0], sql, today), CURRENT_FIRST_DAY)


def test_this_month_named_only_in_the_users_own_message_counts():
    today = date(2026, 11, 30)
    cur, prev, _ = _months(today)
    problems = _problems("Compare installations with last month", AGG.format(where=_in(prev, cur)), today,
                         asked="installations is mahine vs pichhle mahine")
    assert not _has(problems, CURRENT_FIRST_DAY)


# --------------------------------------------------------------------------- #
# Still flagged
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("today", TODAYS)
def test_this_vs_last_with_only_the_current_month_fires(today):
    cur, _, _ = _months(today)
    problems = _problems(THIS_VS_LAST[0], AGG.format(where=f"period_start = DATE '{cur}'"), today)
    assert _has(problems, CURRENT_FIRST_DAY)


@pytest.mark.parametrize("today", TODAYS)
def test_this_vs_last_with_current_plus_an_older_month_fires(today):
    cur, _, older = _months(today)
    problems = _problems(THIS_VS_LAST[0], AGG.format(where=_in(older, cur)), today)
    assert _has(problems, CURRENT_FIRST_DAY)


@pytest.mark.parametrize("today", TODAYS)
def test_last_month_alone_pinned_to_the_current_month_fires(today):
    cur, prev, _ = _months(today)
    q = "How many meters were installed last month?"
    assert _has(_problems(q, AGG.format(where=f"period_start = DATE '{cur}'"), today), CURRENT_FIRST_DAY)
    # Even with the previous month also pinned: no this-month comparison was asked.
    assert _has(_problems(q, AGG.format(where=_in(prev, cur)), today), CURRENT_FIRST_DAY)


@pytest.mark.parametrize("today", TODAYS)
def test_decommissioned_last_month_pinned_to_the_current_month_fires(today):
    cur, _, _ = _months(today)
    sql = ("SELECT SUM(meter_count) FROM public.gold_mi_installation_month_agg "
           f"WHERE is_replacement AND period_start >= DATE '{cur}'")
    assert _has(_problems("How many meters were decommissioned last month?", sql, today), CURRENT_FIRST_DAY)


@pytest.mark.parametrize("today", TODAYS)
def test_last_month_pinned_to_an_older_month_still_fires(today):
    _, _, older = _months(today)
    problems = _problems("How many meters were installed last month?",
                         AGG.format(where=f"period_start = DATE '{older}'"), today)
    assert _has(problems, PINS_OTHER)


# --------------------------------------------------------------------------- #
# Year boundary: the previous month of January is December of the year before
# --------------------------------------------------------------------------- #

def test_january_compares_with_december_of_the_previous_year():
    today = date(2027, 1, 15)
    clean = _problems(THIS_VS_LAST[0], AGG.format(where=_in("2026-12-01", "2027-01-01")), today)
    assert not _has(clean, CURRENT_FIRST_DAY)
    # December of the SAME year is not the previous month.
    wrong_year = _problems(THIS_VS_LAST[0], AGG.format(where=_in("2027-12-01", "2027-01-01")), today)
    assert _has(wrong_year, CURRENT_FIRST_DAY)


def test_december_compares_with_november():
    today = date(2026, 12, 31)
    assert not _has(_problems(THIS_VS_LAST[0], AGG.format(where=_in("2026-11-01", "2026-12-01")), today),
                    CURRENT_FIRST_DAY)
    assert _has(_problems(THIS_VS_LAST[0], AGG.format(where=_in("2026-10-01", "2026-12-01")), today),
                CURRENT_FIRST_DAY)


def test_the_same_pins_fire_once_the_month_moves_on():
    # Oct + Nov is this-vs-last in November, but not in December (current month not pinned there: no branch-1;
    # previous month = November is pinned, so the 'pins other months' branch stays quiet too).
    sql = AGG.format(where=_in("2026-10-01", "2026-11-01"))
    assert not _has(_problems(THIS_VS_LAST[0], sql, date(2026, 11, 30)), CURRENT_FIRST_DAY)
    jan = _problems(THIS_VS_LAST[0], sql, date(2027, 1, 10))
    assert _has(jan, PINS_OTHER)
