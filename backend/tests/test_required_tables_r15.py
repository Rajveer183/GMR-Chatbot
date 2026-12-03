"""R15: tables the entity check will demand are in the planner's first schema (entity_check.required_tables)."""
import os
import shutil

import pytest

from gmr_agents.checks import entity_check as E
from gmr_agents.agents.sql_writer import planner as PL
from gmr_agents.catalog.catalog import get_catalog
from gmr_agents.retrieval import knowledge_store

SPLIT = list(E.SAT_SPLIT_TABLES)


@pytest.fixture(autouse=True, scope="module")
def _private_knowledge_store(tmp_path_factory):
    """_plan_prompt retrieves past questions. Under tests LOG_DIR is outputs/logs/test, so the 'questions'
    index is rebuilt from the test log (fewer rows) and retrieval saved it over the SHARED
    outputs/knowledge.json (2,060 -> 1,894 rows). Point the store at a private copy for this module:
    same stored vectors to start from, every write lands in the temp copy."""
    real = knowledge_store.PATH
    private = str(tmp_path_factory.mktemp("knowledge") / os.path.basename(real))
    if os.path.exists(real):
        shutil.copyfile(real, private)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(knowledge_store, "PATH", private)
        yield
    knowledge_store._CACHE.pop(private, None)


def test_plain_pending_sat_needs_both_tables():
    for q in ("How many meters are pending SAT?", "How many meters in Kashi are not SAT?",
              "SAT pending meters project-wise", "meters without SAT in Agra"):
        assert E.required_tables(q) == SPLIT, q


def test_exempt_wordings_need_nothing_extra():
    for q in ("Show eligible pending SAT meters in Kashi",       # the ageing card itself
              "pending SAT ageing bands for Triveni",                      # ageing question
              "open tickets of SAT pending meters",                        # O&M tickets
              "Is meter AL1157377 pending SAT?",                           # one meter
              "How many meters were installed yesterday?"):
        assert E.required_tables(q) == [], q


def test_check_unchanged_by_refactor():
    # the split rule still fires on an ageing-only SQL and is satisfied by the verified total+split shape
    q = "How many meters are pending SAT?"
    bad = E.check(q, ["SELECT SUM(meter_count) AS eligible_pending_sat FROM public.gold_non_sat_ageing_snapshot"])
    assert any("total AND its split" in p for p in bad)
    good = E.check(q, ["SELECT SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS installed_not_sat_total, "
                       "(SELECT SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot) AS of_which_eligible_pending_sat "
                       "FROM public.gold_mi_sat_invoice_snapshot"])
    assert not any("total AND its split" in p for p in good)


def _triage(question, tables, topics=("non_sat_ageing",)):
    return {"question": question, "parts": [], "topics": list(topics), "tables": list(tables), "source": "llm",
            "examples": [], "domain": "wfm"}


def test_plan_prompt_adds_the_missing_split_table():
    q = "How many meters in Kashi are not SAT?"
    _, used = PL._plan_prompt(_triage(q, ["gold_non_sat_ageing_snapshot"]), get_catalog("wfm"), None)
    assert set(SPLIT) <= {u.lower() for u in used}


def test_plan_prompt_unchanged_for_other_questions():
    q = "Show eligible pending SAT meters in Kashi"
    _, used = PL._plan_prompt(_triage(q, ["gold_non_sat_ageing_snapshot"]), get_catalog("wfm"), None)
    assert "gold_mi_sat_invoice_snapshot" not in {u.lower() for u in used}
