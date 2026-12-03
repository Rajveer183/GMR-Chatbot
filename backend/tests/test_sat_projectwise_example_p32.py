"""P3-2, 3 Dec: the top repeat repair in 7 days was the pending-SAT split rule. 'SAT pending meters / count
project-wise' was asked 6 times since 18 Nov; each routed to the 'worst project' example (0.873 / 0.889, below the
0.95 verified-SQL fallback), whose wordings included 'SAT pending project-wise' though its SQL ranks the eligible
rate, and each spent one LLM repair (~7.7k tokens). The project-wise list now has its own verified example (the SQL
the repair converged on, sorted by the whole); run 3 Dec: Total 594,194 = 263,249 + 330,945 = the overall figure."""
from gmr_agents.catalog import business_rules
from gmr_agents.checks import entity_check as E


def _by_first(wording):
    return next(e for e in business_rules.examples() if (e.get("q") or [""])[0] == wording)


def test_projectwise_example_passes_the_split_rule_and_sorts_by_whole():
    ex = _by_first("SAT pending count project-wise")
    sql = ex["sql"]
    for q in ex["q"]:
        assert E.check(q, [sql]) == [], q
    assert "installed_not_sat" in sql and "eligible_pending_sat" in sql and "not_yet_due" in sql
    assert sql.rstrip().endswith("ORDER BY GROUPING(u.project) DESC, installed_not_sat DESC")
    assert set(E.required_tables(ex["q"][0])) == set(E.SAT_SPLIT_TABLES)


def test_worst_example_keeps_only_ranking_wordings():
    ex = _by_first("Which project is worst on pending SAT?")
    assert "SAT pending project-wise" not in ex["q"]
    assert "pending_pct_of_mi DESC" in ex["sql"]


def test_each_wording_on_one_example_only():
    seen = {}
    for i, e in enumerate(business_rules.examples()):
        for w in e.get("q") or []:
            k = " ".join(str(w).lower().split())
            if k in ("sat pending count project-wise", "sat pending meters project-wise", "sat pending project-wise",
                     "pending sat by project"):
                assert k not in seen, (k, seen.get(k), i)
                seen[k] = i
    assert len(seen) == 4
