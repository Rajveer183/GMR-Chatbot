"""1 Dec (R7 token audit): 'ELIGIBLE pending SAT' asks for one figure -- the Non-SAT Ageing card
(gold_non_sat_ageing_snapshot). The 'pending SAT needs the total AND its split' rule still demanded the
installed-not-SAT total + split, the repair could not satisfy it and kept the SQL: 9 of 12 kept repairs for this rule
since 10 Nov were wasted calls of this shape. Plain 'pending SAT' (705 vs 364 ambiguity) still needs the split."""

import pytest

from gmr_agents.checks import entity_check as ec

SPLIT = "pending SAT needs the total AND its split"

NONSAT_BY_ZONE = ("SELECT CASE WHEN GROUPING(ns.zone) = 1 THEN 'Total' ELSE UPPER(ns.zone) END AS zone, "
                  "SUM(ns.meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot ns "
                  "WHERE LOWER(ns.project) = '{p}' GROUP BY ROLLUP (ns.zone) ORDER BY GROUPING(ns.zone) DESC, ns.zone")
NONSAT_TOTAL = "SELECT SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot"
INVOICE_ONLY = ("SELECT UPPER(project) AS project, SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS not_sat "
                "FROM public.gold_mi_sat_invoice_snapshot GROUP BY project")


def _split(q, sql, asked=None):
    return any(SPLIT in p for p in ec.check(q, [sql], asked=asked))


@pytest.mark.parametrize("q", [
    "Show the number of eligible meters pending SAT in Agra, zone-wise",
    "Show eligible pending SAT meters by zone for the Triveni project",
    "Show each zone's share of the total eligible pending SAT meters",
    "Show the evidence for Agra's eligible pending SAT meters",
    "how many eligible non-SAT meters in Kashi by zone",
])
def test_eligible_pending_from_non_sat_card_passes(q):
    assert not _split(q, NONSAT_BY_ZONE.format(p="agra"))


def test_eligible_in_users_own_words_counts():
    # triage dropped the word; the user's message has it
    assert not _split("Show pending SAT meters by zone in Agra", NONSAT_BY_ZONE.format(p="agra"),
                      asked="eligible pending SAT zone wise for Agra")


@pytest.mark.parametrize("q", [
    "How many meters are pending SAT?",
    "Show pending SAT by zone in Kashi",
    "Eligible SAT vs pending SAT for Kashi",          # two figures, 'eligible' does not qualify 'pending'
    "SAT pending meters project-wise",
])
def test_plain_pending_sat_still_needs_split(q):
    assert _split(q, NONSAT_TOTAL)


def test_eligible_pending_on_another_table_still_fires():
    # 'eligible' only exempts the Non-SAT card itself; installed-not-SAT is not the eligible figure
    assert _split("Show eligible pending SAT by project", INVOICE_ONLY)
