"""11 Nov 2026: questions naming both systems plan on both catalogs."""
from gmr_agents.agents.sql_writer import cross_domain as XD
from gmr_agents.catalog.catalog import get_catalog


def test_detects_questions_that_need_both_systems():
    t = {"domain": "wfm", "kind": "data", "topics": ["om_non_comm"], "tables": []}
    assert XD.cross_domain("Do zones with more non-comm O&M tickets show more meters stopped communicating in MDM?", t) == "mdm"
    assert XD.cross_domain("How many meters were installed in Agra?", t) is None
    assert XD.cross_domain("Feeder loss by circle", {"domain": "mdm", "kind": "data", "topics": ["mdm_energy_loss"]}) is None
    # Routed by a verified example's wording: never widened.
    assert XD.cross_domain("non-comm tickets vs voltage", {**t, "source": "router"}) is None


def test_widen_adds_other_topic_and_tables():
    t = {"domain": "wfm", "kind": "data", "topics": ["om_non_comm"], "tables": ["gold_om_open_ticket_detail_snapshot"]}
    w = XD.widen("meters stopped communicating in MDM vs non-comm tickets", t, "mdm")
    assert w["cross_domain"] == "mdm" and w["topics"][0] == "om_non_comm" and len(w["topics"]) >= 2
    assert len(w["tables"]) > 1


def test_combined_catalog_resolves_both():
    both = get_catalog("all")
    names = {t.table_name for t in both.list_tables()}
    wfm = {t.table_name for t in get_catalog("wfm").list_tables()}
    mdm = {t.table_name for t in get_catalog("mdm").list_tables()}
    assert wfm <= names and mdm <= names


def test_line_up_matches_places_across_results():
    import pandas as pd
    from gmr_agents.presentation import stats
    w = pd.DataFrame({"project": ["agra", "kashi"], "wfm_installed": [100, 200]})
    h = pd.DataFrame({"project": ["AGRA", "KASHI", "NOT PLACED"], "hes_meters": [90, 210, 5]})
    out = stats.line_up(w, [h])
    assert "- AGRA: wfm_installed 100" in out and "difference -10" in out
    assert "NOT PLACED" in out and "only in one result" in out


# 25 Nov: 'number of non net meter exporting which are sat done' went to the Reverse Flow card (MDM) and the SAT part
# was dropped / refused as 'different database engines, cannot be joined'.
def test_mdm_card_with_sat_status_is_cross_domain():
    from gmr_agents.agents.sql_writer import cross_domain as XD
    q = "number of non net meter exporting which are sat done"
    tri = {"domain": "mdm", "topics": ["mdm_reverse_flow"], "tables": ["reverse_flow"], "kind": "data", "question": q}
    assert XD.cross_domain(q, tri) == "wfm"
    assert "sat_meter_mappings" in XD.widen(q, tri, "wfm")["tables"]


def test_mdm_only_wording_stays_single_system():
    from gmr_agents.agents.sql_writer import cross_domain as XD
    for q in ("non net meter exporting in Kashi", "non-communicating meters by zone"):
        tri = {"domain": "mdm", "topics": ["mdm_reverse_flow"], "tables": ["reverse_flow"], "kind": "data", "question": q}
        assert XD.cross_domain(q, tri) is None


def test_split_refusal_detected():
    from gmr_agents.agents.sql_writer import cross_domain as XD
    assert XD.split_refusal("SAT status and reverse flow data reside in different database engines and cannot be joined directly.")
    assert not XD.split_refusal("Per-consumer billing is not available.")


# 25 Nov: 'tickets jo raise hue wo communication mein thi ya nhi according to block data' -- O&M tickets x block data.
def test_tickets_vs_block_data_is_cross_domain_with_reading_tables():
    from gmr_agents.agents.sql_writer import cross_domain as XD
    q = "were the meters of raised tickets in communication or not according to block data"
    tri = {"domain": "wfm", "topics": ["om_open"], "tables": [], "kind": "data", "question": q}
    assert XD.cross_domain(q, tri) == "mdm"
    tables = XD.widen(q, tri, "mdm")["tables"]
    assert "block_usage" in tables and "unified_active_complaints" in tables


def test_ticket_join_on_block_usage_one_month_both_ends():
    from gmr_agents.checks.entity_check import _meter_reading_problems
    ok = ("WITH t AS (SELECT DISTINCT UPPER(TRIM(old_meter_serial_number)) AS meter_no, CAST(complaint_created_date AS date) AS d "
          "FROM gmr_wfm_silver.unified_active_complaints), u AS (SELECT meter_no, data_date, COUNT(*) AS blocks FROM "
          "hes_silver.block_usage WHERE data_date BETWEEN DATE '2026-07-01' AND DATE '2026-07-31' GROUP BY meter_no, data_date) "
          "SELECT COUNT(*) FROM t LEFT JOIN u ON u.meter_no = t.meter_no AND u.data_date = t.d "
          "WHERE t.d IN (SELECT data_date FROM u GROUP BY data_date HAVING SUM(blocks) >= 50000000)")
    assert _meter_reading_problems("tickets vs block data", [ok]) == []
    # 25 Nov live: no 'days with data' filter -> HES gap days counted as not communicating
    no_days = ok.replace(" WHERE t.d IN (SELECT data_date FROM u GROUP BY data_date HAVING SUM(blocks) >= 50000000)", "")
    assert any("gaps" in p for p in _meter_reading_problems("tickets vs block data", [no_days]))
    # any day with data, tail days included -> 'keep FULL days only'
    tails = ok.replace("SELECT data_date FROM u GROUP BY data_date HAVING SUM(blocks) >= 50000000", "SELECT DISTINCT data_date FROM u")
    assert any("tail days" in p for p in _meter_reading_problems("tickets vs block data", [tails]))
    # more than a month, or one open end: rejected
    assert _meter_reading_problems("tickets vs block data", [ok.replace("2026-07-31", "2026-08-31")])
    assert _meter_reading_problems("tickets vs block data", [
        ok.replace("BETWEEN DATE '2026-07-01' AND DATE '2026-07-31'", ">= DATE '2026-07-01'")])
    # without the ticket join block_usage stays one meter / 3 days
    plain = ("SELECT meter_no, COUNT(*) FROM hes_silver.block_usage WHERE data_date BETWEEN DATE '2026-07-01' "
             "AND DATE '2026-07-31' GROUP BY meter_no")
    assert _meter_reading_problems("blocks by meter in July", [plain])


def test_athena_grouping_alias_caught_outside_hes_gold_cards():
    from gmr_agents.checks.entity_check import _athena_slip_problems
    sql = ("WITH m AS (SELECT complaint_type FROM gmr_wfm_silver.unified_active_complaints) SELECT CASE WHEN "
           "GROUPING(complaint_type) = 1 THEN 'Total' ELSE complaint_type END AS complaint_type, COUNT(*) FROM m "
           "GROUP BY ROLLUP (complaint_type) ORDER BY GROUPING(complaint_type) DESC")
    assert any("complaint_type_name" in p for p in _athena_slip_problems([sql]))
    assert not _athena_slip_problems([sql.replace("END AS complaint_type,", "END AS complaint_type_name,")])


def test_mdm_meters_with_open_complaints_get_ticket_table():
    from gmr_agents.agents.sql_writer import cross_domain as XD
    q = "net meters not exporting which have open O&M complaints"
    tri = {"domain": "mdm", "topics": ["mdm_reverse_flow"], "tables": ["reverse_flow"], "kind": "data", "question": q}
    assert "unified_active_complaints" in XD.widen(q, tri, XD.cross_domain(q, tri))["tables"]
