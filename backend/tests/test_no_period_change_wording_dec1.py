"""1 Dec (entity/guard FP audit): the 'no period -> remove that date filter' check fired on change questions
('What is driving the increase in open O&M tickets in Agra?') whose SQL compares two pinned months -- the comparison
is what the question asks for. Exempt only change wording + two or more distinct pinned dates; one pinned date, or
two dates with no change wording, keep firing."""

import pytest

from gmr_agents.checks import entity_check as ec

LEAK = "but the question names no period"

TWO_MONTHS = ("SELECT zone, SUM(ticket_count) FILTER (WHERE raised_month = DATE '2026-11-01') AS nov, "
              "SUM(ticket_count) FILTER (WHERE raised_month = DATE '2026-10-01') AS oct "
              "FROM public.gold_om_open_ticket_detail_snapshot WHERE LOWER(project) = 'agra' GROUP BY zone")
ONE_MONTH = ("SELECT zone, SUM(ticket_count) FROM public.gold_om_open_ticket_detail_snapshot "
             "WHERE LOWER(project) = 'agra' AND raised_month = DATE '2026-11-01' GROUP BY zone")
SAME_DATE_TWICE = ("SELECT zone, SUM(ticket_count) FILTER (WHERE raised_month = DATE '2026-11-01') AS a, "
                   "COUNT(*) FILTER (WHERE raised_month = DATE '2026-11-01') AS b "
                   "FROM public.gold_om_open_ticket_detail_snapshot GROUP BY zone")


def _leak(question, sql, asked=None):
    return any(LEAK in p for p in ec.check(question, [sql], asked=asked))


@pytest.mark.parametrize("question", [
    "What is driving the increase in open O&M tickets in Agra?",
    "What could explain the rise in defective meters?",
    "How has the number of open tickets evolved over time?",
    "Why are open tickets rising in Agra?",
    "Has the open ticket count dropped?",
    "Is the ticket backlog getting worse?",
    "Open tickets trend in Agra",
    "How did open tickets change?",
])
def test_change_wording_with_two_periods_is_not_a_leak(question):
    assert not _leak(question, TWO_MONTHS)


def test_change_wording_in_asked_words_counts():
    # The resolved question can lose the wording; the user's own words still carry it.
    assert not _leak("Open O&M tickets in Agra by zone", TWO_MONTHS, asked="tickets kyun badh rahe hain agra mein")


@pytest.mark.parametrize("question", [
    "What is driving the increase in open O&M tickets in Agra?",
    "How has the number of open tickets evolved over time?",
])
def test_change_wording_with_one_period_still_fires(question):
    assert _leak(question, ONE_MONTH)


def test_same_date_repeated_is_one_period():
    assert _leak("What is driving the increase in open O&M tickets?", SAME_DATE_TWICE)


@pytest.mark.parametrize("question", [
    "Open O&M tickets in Agra by zone",
    "How many open tickets does Agra have?",
    "Which zone has the most open tickets?",
])
def test_two_periods_without_change_wording_still_fires(question):
    assert _leak(question, TWO_MONTHS)


def test_named_period_untouched():
    # A named month is not a no-period question at all: neither SQL is flagged by this check.
    assert not _leak("Increase in open tickets in November 2026 vs October 2026", TWO_MONTHS)
    assert not _leak("Open tickets in November 2026", ONE_MONTH)
