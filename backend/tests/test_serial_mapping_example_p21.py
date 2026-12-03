"""P2-1, 3 Dec: a plain 'which feeder / DTR is meter X on' is a meter-master lookup, not the mapping audit.

10 Nov: 'Which feeder is meter AL1228741 on?' fuzzy-matched the mapping-audit example (0.853, router threshold
0.85) because that example listed 'which feeder is meter AL1157377 on' among its wordings. Measured 3 Dec: the
master (dim_meter + dim_meter_replaced) holds every meter; the audit's latest month holds 4,162,914 of 4,520,948
current meters, its declared feeder differs from the master for ~118k, and AL1228741 (a replaced meter) is not in
it at all. The lookup wordings now sit on the master example; audit / reassignment wordings stay on the audit one."""
import os
import shutil

import pytest

from gmr_agents.catalog import business_rules
from gmr_agents.retrieval import knowledge, knowledge_store

ROUTE_AT = 10.85  # near-exact fuzzy-match marker (10 + ROUTER_MIN_RATIO)


@pytest.fixture(autouse=True, scope="module")
def _private_knowledge_store(tmp_path_factory):
    real = knowledge_store.PATH
    private = str(tmp_path_factory.mktemp("knowledge") / os.path.basename(real))
    if os.path.exists(real):
        shutil.copyfile(real, private)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(knowledge_store, "PATH", private)
        yield
    knowledge_store._CACHE.pop(private, None)


def _example(question):
    hits = knowledge.search("examples", question, 1)
    ex = business_rules.examples()[int(hits[0][0])]
    return ex, hits[0][1]


def _is_master(ex):
    sql = str(ex.get("sql") or "")
    return "hes_gold.dim_meter " in sql + " " and "dim_meter_replaced" in sql and "mapping_audit" not in sql


def _is_audit(ex):
    return "hes_gold.mapping_audit" in str(ex.get("sql") or "")


def test_lookup_wordings_live_on_the_master_example():
    for ex in business_rules.examples():
        words = [str(w).lower() for w in (ex.get("q") if isinstance(ex.get("q"), list) else [ex.get("q")])]
        if any(w.startswith("which feeder is meter") or w.startswith("which feeder is consumer")
               or w.startswith("substation of consumer") or w.startswith("which dtr is meter") for w in words):
            assert _is_master(ex), words[0]


@pytest.mark.parametrize("q", ["Which feeder is meter AL1228741 on?", "which feeder is consumer AL1157049 on?",
                               "Which DTR is meter AL1228741 connected to?"])
def test_simple_lookups_route_to_master(q):
    ex, score = _example(q)
    assert score >= ROUTE_AT, (q, score)
    assert _is_master(ex), ex["q"][0]


@pytest.mark.parametrize("q", ["Is meter AL1157377 mapped correctly?", "Show mapping audit for meter AL1157377",
                               "Was meter AL0500252 reassigned?", "Why was meter AL4712235 reassigned to another feeder?",
                               "AI based and index based feeder of consumer AL1157377"])
def test_audit_questions_keep_the_audit_example(q):
    ex, _ = _example(q)
    assert _is_audit(ex), (q, ex["q"][0])
