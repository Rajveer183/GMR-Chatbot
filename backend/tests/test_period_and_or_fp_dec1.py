"""1 Dec (entity/guard FP audit), two more false alarms:
- 'Are DTs or feeders worse on power factor?' was told 'one figure, not a category-wise breakdown' -- an 'X or Y'
  comparison needs one row per side.
- 'since Diwali' / 'latest week' / 'weekly report' name a period the query encoder misses, so the no-period check
  demanded removing the date (the Diwali repair then answered all time). Festival dates are checked instead: the
  SQL must pin a date near the festival's real date (the model once used Diwali 2025 in Nov 2026)."""

from datetime import date
from unittest import mock

import pytest

from gmr_agents.checks import entity_check as ec

ONE_FIGURE = "the question asks for one figure"
LEAK = "but the question names no period"

PF_BY_CATEGORY = ("SELECT category, SUM(unique_meter_count) AS low_pf_meters FROM hes_gold.lpf2_low_power_factor "
                  "WHERE data_date = DATE '2026-07-01' AND severity NOT IN ('Normal', 'NoData') "
                  "AND category IN ('dt_meter', 'feeder') GROUP BY category")

INSTALLS_SINCE = ("SELECT SUM(meter_count) AS meters FROM public.gold_mi_installation_day_agg "
                  "WHERE has_meter_serial AND NOT is_replacement AND period_start >= DATE '{d}'")
INSTALLS_WEEK = ("SELECT period_start, SUM(meter_count) FROM public.gold_mi_installation_day_agg "
                 "WHERE has_meter_serial AND NOT is_replacement AND period_start >= DATE '2026-11-23' "
                 "AND period_start < DATE '2026-11-30' GROUP BY 1")

TODAY = date(2026, 12, 1)


def _problems(question, sql, asked=None):
    with mock.patch.object(ec, "_ist_today", return_value=TODAY), \
            mock.patch("gmr_agents.resolvers.festivals._ist_today", return_value=TODAY):
        return ec.check(question, [sql], asked=asked)


def _has(problems, text):
    return any(text in p for p in problems)


# --- 'X or Y' comparisons --------------------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "Are DTs or feeders worse on power factor?",
    "DT meters or feeder meters: which have more low PF?",
    "Is low PF higher for consumers or DTs?",
    "Are feeders better or worse than DTs on power factor?",
])
def test_x_or_y_comparison_keeps_the_split(question):
    assert not _has(_problems(question, PF_BY_CATEGORY), ONE_FIGURE)


@pytest.mark.parametrize("question", [
    "How many meters have low power factor?",
    "Total low PF meters in Agra",
    "Is low PF a problem in Agra or not?",   # 'or' alone, no two categories, no comparative
])
def test_plain_count_still_asks_for_one_figure(question):
    assert _has(_problems(question, PF_BY_CATEGORY), ONE_FIGURE)


# --- periods the encoder misses ---------------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "Installations in the latest week",
    "Installations over the past 10 days",
    "Weekly report for Kashi",
    "Write a CXO weekly summary with three risks and three actions.",
    "Installations month to date",
    "Installations MTD",
])
def test_named_periods_are_not_a_leak(question):
    assert not _has(_problems(question, INSTALLS_WEEK), LEAK)


def test_no_period_still_fires():
    assert _has(_problems("How many meters were installed?", INSTALLS_WEEK), LEAK)


# --- festivals --------------------------------------------------------------------------------------------------

def test_since_diwali_right_date_passes():
    ps = _problems("How many meters were installed since Diwali?", INSTALLS_SINCE.format(d="2026-11-08"))
    assert not _has(ps, LEAK) and not _has(ps, "Diwali is")


def test_since_diwali_wrong_year_is_caught():
    ps = _problems("How many meters were installed since Diwali?", INSTALLS_SINCE.format(d="2025-10-20"))
    assert not _has(ps, LEAK)
    hits = [p for p in ps if "Diwali is 2026-11-08" in p]
    assert len(hits) == 1 and hits[0].count("Diwali is") == 1


def test_festival_week_window_passes():
    ps = _problems("Installations in Diwali week", INSTALLS_SINCE.format(d="2026-11-05"))
    assert not _has(ps, "Diwali is")


def test_festival_in_asked_words_counted_once():
    ps = _problems("How many meters were installed since Diwali (Diwali = 08 Nov 2026; use this date)?",
                   INSTALLS_SINCE.format(d="2025-10-20"), asked="since diwali kitne meter lage")
    assert sum(p.count("Diwali is") for p in ps) == 1


def test_no_festival_no_festival_problem():
    assert not _has(_problems("Installations yesterday", INSTALLS_SINCE.format(d="2026-11-30")), " is 20")


def test_impossible_date_does_not_crash():
    _problems("How many meters were installed since Diwali?", INSTALLS_SINCE.format(d="2026-02-30"))
