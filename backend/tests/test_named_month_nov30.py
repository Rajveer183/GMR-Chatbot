"""A HES month the user NAMES (30 Nov): allowed when the table holds it, 'not loaded yet' when it does not;
'last month' still means the dashboard default month. Coverage comes from a stubbed data skeleton."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gmr_agents.checks import entity_check as E  # noqa: E402

OUTAGE_OCT = ("SELECT feeder_code, outage_count FROM hes_gold.outage_ranking WHERE data_date = DATE '2026-10-01' "
              "AND LOWER(cluster) = 'kashi' AND category = 'feeder' ORDER BY outage_count DESC LIMIT 10")
VIOLATION_OCT = "SELECT COUNT(DISTINCT meter_no) FROM hes_gold.load_violation WHERE data_date = DATE '2026-10-01'"


@pytest.fixture(autouse=True)
def skeleton(monkeypatch):
    from gmr_agents.retrieval import data_skeleton

    monkeypatch.setattr(data_skeleton, "load", lambda: {
        "built_at": "2026-11-30T04:34:12+00:00",
        "tables": [{"table": "outage_ranking", "dates": {"data_date": ["2026-06-01", "2026-10-01"]}},
                   {"table": "load_violation", "dates": {"data_date": ["2026-06-01", "2026-08-01"]}}]})


def _month(question, sql):
    return [p for p in E._card_problems_nov10(question, [sql]) if "HES data runs" in p or "names" in p]


def test_named_month_the_table_holds_is_allowed():
    assert _month("Feeders with maximum outages in October in Kashi", OUTAGE_OCT) == []
    assert _month("feeders with most outages in oct in kashi", OUTAGE_OCT) == []


def test_named_month_not_loaded_is_said_not_swapped():
    (p,) = _month("How many meters installed in October 2026 had a load violation?", VIOLATION_OCT)
    assert "October" in p and "load_violation (data up to 1 Aug 2026)" in p and "never answer another month" in p


def test_unnamed_month_keeps_the_default_month_rule():
    (p,) = _month("feeders with max outages last month in kashi", OUTAGE_OCT)
    assert p.startswith("HES data runs June-August 2026")


def test_unknown_coverage_keeps_the_default_month_rule(monkeypatch):
    from gmr_agents.retrieval import data_skeleton

    monkeypatch.setattr(data_skeleton, "load", lambda: {})
    (p,) = _month("Feeders with maximum outages in October in Kashi", OUTAGE_OCT)
    assert p.startswith("HES data runs June-August 2026")
