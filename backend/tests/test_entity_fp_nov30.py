"""R6 (30 Nov audit): two entity_mismatch false positives fixed narrowly, true positives kept.

A. 'first 12 hours' is a time window, not a request for LIMIT 12 ('top 5 days' still is 5 items).
B. 'low PF for 3 or more months' spans months per meter: it must not be told to pin one month
   (the per-meter months rule and the plain one-month pin keep firing)."""

import pytest

from gmr_agents.checks import entity_check as ec

NO_LIMIT_SQL = "SELECT meter_no, voltage FROM hes_silver.block_usage WHERE data_date = DATE '2026-08-02' AND meter_no = 'X1' ORDER BY 2"


def _limit_problems(question, sql=NO_LIMIT_SQL):
    return [p for p in ec.check(question, [sql]) if "items but the SQL has no LIMIT" in p]


# --------------------------------------------------------------------------- #
# A. first N <time unit>
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("question", [
    "Find the meters in first 12 hours from midnight to noon with voltage below 140",
    "How many meters reported in the first 3 days of July?",
    "Installations in the first 7 weeks of the project",
    "SAT progress in the first 6 months",
    "Readings in the first 30 minutes after midnight",
    "Outages in the first 2 hrs of the day",
])
def test_first_n_time_window_is_not_a_limit(question):
    assert _limit_problems(question) == []


@pytest.mark.parametrize("question, n", [
    ("Show the first 12 consumers on this feeder", 12),
    ("List the first 5 meters installed in Agra", 5),
    ("Top 5 days by consumption", 5),          # days as ranked items: unchanged
    ("Worst 3 days for outages in July", 3),
    ("Top 10 feeders by loss", 10),
])
def test_genuine_first_or_top_n_still_needs_limit(question, n):
    assert _limit_problems(question) == [f"the question asks for {n} items but the SQL has no LIMIT {n}"]
    assert _limit_problems(question, NO_LIMIT_SQL + f" LIMIT {n}") == []


def test_percentile_exemption_unchanged():
    assert _limit_problems("Which circles are in the top 10 percentile for open complaints?") == []


# --------------------------------------------------------------------------- #
# B. persistence wording vs the one-month pin
# --------------------------------------------------------------------------- #

PERSIST_SQL = ("SELECT COUNT(*) AS meters FROM (SELECT meter_no FROM hes_gold.lpf2_low_power_factor_meters "
               "WHERE severity NOT IN ('Normal', 'NoData') AND ageing_days >= 3 GROUP BY meter_no "
               "HAVING COUNT(DISTINCT data_date) >= 3) t")
UNPINNED_SQL = ("SELECT zone, SUM(unique_meter_count) AS meters FROM hes_gold.lpf2_low_power_factor "
                "WHERE severity NOT IN ('Normal', 'NoData') GROUP BY zone")
PINNED_SQL = UNPINNED_SQL.replace("GROUP BY", "AND data_date = DATE '2026-07-01' GROUP BY")


def _pin_problems(question, sql):
    return [p for p in ec._technical_problems(question, [sql]) if "pin one month" in p]


@pytest.mark.parametrize("question", [
    "Meters with low PF for 3 or more months",
    "Meters with low power factor for 3+ months",
    "Low PF meters for three consecutive months",
    "Meters with low power factor over several months",
    "How many meters stayed at low PF across multiple months?",
    "Meters with 3 consecutive months of low PF",
])
def test_persistence_wording_is_not_pinned(question):
    assert _pin_problems(question, PERSIST_SQL) == []


@pytest.mark.parametrize("question", [
    "Low PF meters zone-wise",
    "How many meters have low power factor?",
    "Low PF meters in the last 3 days",        # a number + unit, but no month span
])
def test_single_month_pin_still_fires(question):
    assert len(_pin_problems(question, UNPINNED_SQL)) == 1
    assert _pin_problems(question, PINNED_SQL) == []


def test_per_meter_months_rule_still_fires():
    # HAVING on the zone groups tests the zone, not each meter: a true positive the fix must keep.
    sql = ("SELECT zone, COUNT(DISTINCT meter_no) AS meters FROM hes_gold.lpf2_low_power_factor_meters "
           "WHERE severity NOT IN ('Normal', 'NoData') GROUP BY zone HAVING COUNT(DISTINCT data_date) >= 3")
    problems = ec.check("Which zone has the most meters with low PF for 3 or more months?", [sql])
    assert any("'for N+ months' is per meter" in p for p in problems)
    assert not any("pin one month" in p for p in problems)


# --------------------------------------------------------------------------- #
# Non-comm rule (fixed 26 Nov, a8b068f6): unaffected
# --------------------------------------------------------------------------- #

OPEN_SQL = ("SELECT complaint_status, SUM(ticket_count) AS n FROM public.gold_om_open_ticket_detail_snapshot "
            "GROUP BY complaint_status")


def test_non_comm_rule_unchanged():
    assert not any("Never / Non-comm" in p for p in ec.check("Open tickets status wise", [OPEN_SQL]))
    assert any("Never / Non-comm" in p for p in ec.check("How many never comm and non-comm tickets are open?", [OPEN_SQL]))
