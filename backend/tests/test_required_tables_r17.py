"""R17: one-meter master lookups get dim_meter_replaced in the planner's first schema (entity_check.required_tables)."""
from gmr_agents.checks import entity_check as E
from gmr_agents.agents.sql_writer import planner as PL
from gmr_agents.catalog.catalog import get_catalog


def test_serial_with_dim_meter_adds_replaced():
    for q in ("Details of consumer AL1157049", "which feeder is consumer AL1157049 on?", "AL1595117 check about this"):
        assert E.required_tables(q, ["dim_meter"]) == ["dim_meter_replaced"], q


def test_needs_both_serial_and_dim_meter():
    assert E.required_tables("Details of consumer AL1157049", ["daily_usage"]) == []   # readings, no master row
    assert E.required_tables("How many DT meters are in Kashi?", ["dim_meter"]) == []  # no serial
    assert E.required_tables("Details of consumer AL1157049") == []                    # old one-argument call


def test_r15_split_unchanged_with_tables_argument():
    q = "How many meters in Kashi are not SAT?"
    assert E.required_tables(q, ["gold_non_sat_ageing_snapshot"]) == list(E.SAT_SPLIT_TABLES)
    assert E.required_tables(q) == list(E.SAT_SPLIT_TABLES)


def test_check_rule_unchanged():
    q = "Details of consumer AL1157049"
    bad = E.check(q, ["SELECT * FROM hes_gold.dim_meter WHERE meter_no = 'AL1157049'"])
    assert any("dim_meter_replaced" in p for p in bad)
    good = E.check(q, ["SELECT meter_no, 'current meter' AS found_in FROM hes_gold.dim_meter WHERE meter_no = 'AL1157049' "
                       "UNION ALL SELECT meter_no, 'replaced meter' FROM hes_gold.dim_meter_replaced WHERE meter_no = 'AL1157049'"])
    assert not any("dim_meter_replaced" in p for p in good)


def _triage(question, tables, topics=("mdm_meter_master",)):
    return {"question": question, "parts": [], "topics": list(topics), "tables": list(tables), "source": "llm",
            "examples": [], "domain": "mdm"}


def test_plan_prompt_adds_replaced_table():
    q = "Details of consumer AL1157049"
    _, used = PL._plan_prompt(_triage(q, ["dim_meter"]), get_catalog("mdm"), None)
    assert {"dim_meter", "dim_meter_replaced"} <= {u.lower() for u in used}


def test_plan_prompt_unchanged_without_serial():
    q = "How many DT meters are in Kashi?"
    _, used = PL._plan_prompt(_triage(q, ["dim_meter"]), get_catalog("mdm"), None)
    assert "dim_meter_replaced" not in {u.lower() for u in used}
