"""P1-4, 3 Dec: 'consumers on DT meter X' and the one-meter master rule (dim_meter UNION ALL dim_meter_replaced).

Measured 3 Dec: 6,899 replaced DT meters have a letters+digits serial (3,662 with consumers) and every replaced DT
row keeps its dtr_code (10,725/10,725 equal to the replacement's), so a dim_meter-only code lookup answers 'no
consumers' for an old DT serial. The rule is kept; the verified DT examples now resolve the code from both tables
and the repair message names that fix for the code-lookup shape."""
import re

import yaml

from gmr_agents.checks import entity_check as E
from gmr_agents.catalog.catalog import get_catalog  # noqa: F401  (loads the catalog like the other entity tests)

DT_Q = "Which consumers on DT meter AL1602143 violated their sanctioned load?"
OLD_LOOKUP = "(SELECT MAX(dtr_code) FROM hes_gold.dim_meter WHERE meter_no = 'AL1602143')"
NEW_LOOKUP = ("(SELECT MAX(dtr_code) FROM (SELECT dtr_code FROM hes_gold.dim_meter WHERE meter_no = 'AL1602143' "
              "UNION ALL SELECT dtr_code FROM hes_gold.dim_meter_replaced WHERE meter_no = 'AL1602143') m)")


def _sql(lookup):
    return ("SELECT data_date AS data_month, meter_no, md_kw FROM hes_gold.load_violation "
            f"WHERE data_date = DATE '2026-07-01' AND dtr_code = {lookup} ORDER BY md_kw DESC LIMIT 200")


def _replaced(problems):
    return [p for p in problems if "dim_meter_replaced" in p]


def test_dt_lookup_dim_meter_only_gets_code_message():
    probs = _replaced(E.check(DT_Q, [_sql(OLD_LOOKUP)]))
    assert len(probs) == 1
    assert probs[0].startswith("the serial's dtr_code")
    assert "UNION ALL SELECT dtr_code FROM hes_gold.dim_meter_replaced" in probs[0]


def test_dt_lookup_both_tables_passes():
    assert _replaced(E.check(DT_Q, [_sql(NEW_LOOKUP)])) == []
    q = "consumers on DT meter AL1602143"
    sql = ("SELECT COUNT(*) AS consumer_meters FROM hes_gold.dim_meter c WHERE c.meter_type = 'CONSUMER' "
           f"AND c.dtr_code = {NEW_LOOKUP}")
    assert _replaced(E.check(q, [sql])) == []


def test_feeder_code_lookup_gets_code_message():
    q = "consumers on the feeder of meter AL1602143"
    sql = ("SELECT COUNT(*) FROM hes_gold.dim_meter c WHERE c.feeder_code = "
           "(SELECT MAX(feeder_code) FROM hes_gold.dim_meter WHERE meter_no = 'AL1602143')")
    probs = _replaced(E.check(q, [sql]))
    assert len(probs) == 1 and probs[0].startswith("the serial's feeder_code")


def test_genuine_master_lookups_keep_master_message():
    cases = {
        "Which meter replaced serial number AL1228741?": "SELECT meter_no, feeder_code FROM hes_gold.dim_meter WHERE meter_no = 'AL1228741'",
        "Show replacement history for meter AL1228741": "SELECT * FROM hes_gold.dim_meter WHERE meter_no = 'AL1228741'",
        "Show details for meter serial number AL1157049": "SELECT * FROM hes_gold.dim_meter WHERE meter_no = 'AL1157049'",
        "Which feeder is meter AL1228741 connected to?": "SELECT feeder_code, feeder_name FROM hes_gold.dim_meter WHERE meter_no = 'AL1228741'",
    }
    for q, sql in cases.items():
        probs = _replaced(E.check(q, [sql]))
        assert len(probs) == 1, q
        assert probs[0].startswith("one meter's master row"), q


def test_required_tables_unchanged_for_all_wordings():
    for q in ("Consumers on DT meter AL1602143", DT_Q, "Which meter replaced serial number AL1228741?",
              "Show replacement history for meter AL1228741", "Show details for meter serial number AL1157049",
              "Which feeder is meter AL1228741 connected to?"):
        assert E.required_tables(q, ["dim_meter"]) == ["dim_meter_replaced"], q
    # no serial -> nothing added (a DTR by code is not a meter serial)
    assert E.required_tables("Consumers connected to DTR CHI/CHE/DT087", ["dim_meter"]) == []


def test_lookup_regex_shape():
    assert E._SERIAL_CODE_LOOKUP_RE.search(OLD_LOOKUP.lower())
    assert E._SERIAL_CODE_LOOKUP_RE.search("(select dtr_code from hes_gold.dim_meter d where d.meter_no = 'al1602143')")
    assert not E._SERIAL_CODE_LOOKUP_RE.search("select * from hes_gold.dim_meter where meter_no = 'al1602143'")
    assert not E._SERIAL_CODE_LOOKUP_RE.search("(select max(zone) from hes_gold.dim_meter where meter_no = 'al1602143')")


def test_dt_examples_pass_the_rule():
    with open("gmr_agents/catalog/data/examples.yaml", encoding="utf-8") as f:
        items = yaml.safe_load(f)
    items = items.get("examples", items) if isinstance(items, dict) else items
    hits = 0
    for it in items:
        qs = it.get("q") or []
        sql = it.get("sql") or ""
        if "AL1602143" not in sql:
            continue
        hits += 1
        assert "dim_meter_replaced" in sql
        assert _replaced(E.check(qs[0], [sql])) == [], qs[0]
    assert hits == 2
    assert not re.search(re.escape(OLD_LOOKUP), open("gmr_agents/catalog/data/examples.yaml", encoding="utf-8").read())
