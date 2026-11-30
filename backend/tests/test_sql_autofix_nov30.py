"""30 Nov: mechanical SQL fixes applied by code instead of a repair round (guards/sql_autofix.py,
planner._athena_grouping_qualify). Each must clear its check and leave everything else untouched."""

from gmr_agents.agents.sql_writer.planner import _clean_sql
from gmr_agents.checks import entity_check as E
from gmr_agents.guards import sql_autofix as A

PQ = "hes_gold.pct_time_out_of_band"


class _Col:
    def __init__(self, name, typ):
        self.column_name, self.sql_type = name, typ


class _Table:
    def __init__(self, cols):
        self.columns = [_Col(n, t) for n, t in cols.items()]


class _Catalog:
    tables = {"dim_meter": _Table({"meter_no": "varchar", "consumer_id": "varchar", "sanctioned_load_kw": "double",
                                   "zone": "varchar"}),
              "dim_meter_replaced": _Table({"meter_no": "varchar", "zone": "varchar", "replaced_on": "date"})}

    def get_table(self, name):
        return self.tables.get(name)


# -- Athena ORDER BY GROUPING(col) with an output named col -------------------------------------------------

def test_grouping_qualified_for_bare_and_coalesce_outputs():
    assert "GROUPING(p.zone)" in _clean_sql(
        f"SELECT COALESCE(zone,'Total') AS zone, SUM(x) s FROM {PQ} p GROUP BY ROLLUP(zone) ORDER BY GROUPING(zone), s")
    assert "GROUPING(pct_time_out_of_band.zone)" in _clean_sql(
        f"SELECT zone, SUM(x) s FROM {PQ} GROUP BY ROLLUP(zone) ORDER BY GROUPING(zone) DESC")
    assert "GROUPING(v.zone)" in _clean_sql(
        f"WITH v AS (SELECT zone, x FROM {PQ}) SELECT zone, SUM(x) s FROM v GROUP BY ROLLUP(zone) ORDER BY GROUPING(zone)")


def test_grouping_left_alone_without_clash_join_or_postgres():
    for sql in (f"SELECT zone AS zone_name, SUM(x) s FROM {PQ} GROUP BY ROLLUP(zone) ORDER BY GROUPING(zone)",
                f"SELECT a.zone, SUM(x) s FROM {PQ} a JOIN hes_gold.dim_meter d ON a.meter_no = d.meter_no "
                "GROUP BY ROLLUP(a.zone) ORDER BY GROUPING(zone)",
                "SELECT zone, SUM(x) s FROM public.t GROUP BY ROLLUP(zone) ORDER BY GROUPING(zone)"):
        assert _clean_sql(sql) == sql


def test_mapping_label_rule_needs_order_by_grouping():
    sql = ("SELECT CASE WHEN GROUPING(zone)=1 THEN 'Total' ELSE zone END AS zone, COUNT(*) n "
           "FROM hes_gold.mapping_audit_summary GROUP BY ROLLUP(zone) ORDER BY n DESC")
    assert not [p for p in E._mapping_problems("auto indexing zone wise", [sql]) if "ROLLUP label" in p]


# -- blank area in technical rankings --------------------------------------------------------------------------

def test_blank_area_added_with_where_bracketed():
    out = A.blank_area_ranking("Which circle has the highest out of band?",
                               f"SELECT circle, SUM(uv) s FROM {PQ} WHERE a = 1 OR b = 2 GROUP BY circle ORDER BY s DESC")
    assert "WHERE (a = 1 OR b = 2) AND circle IS NOT NULL GROUP BY" in out


def test_blank_area_needs_ranking_words():
    sql = f"SELECT zone, SUM(uv) s FROM {PQ} GROUP BY zone ORDER BY s DESC"
    assert A.blank_area_ranking("% out of band by zone", sql) == sql


def test_blank_area_rule_ignores_group_by_in_a_subquery():
    # 30 Nov live: a feeder list (no GROUP BY zone) was flagged as a zone ranking
    sql = ("SELECT feeder_code, zone, loss_pct FROM hes_gold.feeder_loss WHERE data_date = (SELECT MAX(month_date) "
           "FROM (SELECT month_date FROM hes_gold.dt_load_profile GROUP BY month_date HAVING COUNT(*) >= 10) c) "
           "ORDER BY loss_pct DESC LIMIT 10")
    assert not [p for p in E._technical_problems("Which feeders need immediate attention and why?", [sql])
                if "blank area" in p]
    assert A.blank_area_ranking("Which feeders need immediate attention and why?", sql) == sql


def test_top_percentile_is_not_a_row_limit():
    sql = "SELECT circle, n FROM t WHERE pr >= 0.9 ORDER BY n DESC LIMIT 200"
    assert not [p for p in E.check("Which circles are in the top 10 percentile for open complaints?", [sql])
                if "LIMIT" in p]
    assert [p for p in E.check("Which are the top 10 circles for open complaints?", [sql]) if "LIMIT 10" in p]


# -- UNION leg without the column -----------------------------------------------------------------------------

def test_union_leg_gets_typed_null():
    sql = ("SELECT meter_no, consumer_id, sanctioned_load_kw FROM hes_gold.dim_meter WHERE meter_no = 'AL1157049' "
           "UNION ALL SELECT meter_no, consumer_id, sanctioned_load_kw FROM hes_gold.dim_meter_replaced "
           "WHERE meter_no = 'AL1157049'")
    out = A.union_missing_columns(sql, _Catalog())
    assert "CAST(NULL AS varchar) AS consumer_id, CAST(NULL AS double) AS sanctioned_load_kw FROM hes_gold.dim_meter_replaced" in out
    assert out.startswith("SELECT meter_no, consumer_id, sanctioned_load_kw FROM hes_gold.dim_meter WHERE")


def test_union_left_alone_when_column_filters_the_leg():
    sql = ("SELECT meter_no, consumer_id FROM hes_gold.dim_meter UNION ALL "
           "SELECT meter_no, consumer_id FROM hes_gold.dim_meter_replaced WHERE consumer_id = '1'")
    assert A.union_missing_columns(sql, _Catalog()) == sql


# -- Low PF ageing rule ---------------------------------------------------------------------------------------

def test_lpf_ageing_added_and_check_clears():
    q = "How many meters have low power factor by zone?"
    sql = ("SELECT m.zone, COUNT(DISTINCT m.meter_no) n FROM hes_gold.lpf2_low_power_factor_meters m "
           "WHERE m.data_date = DATE '2026-07-01' AND m.severity NOT IN ('Normal','NoData') GROUP BY m.zone")
    out = A.lpf_ageing(q, sql)
    assert "(m.severity NOT IN ('Normal','NoData') AND m.ageing_days >= 3)" in out
    assert not [p for p in E.check(q, [out]) if "ageing_days" in p]


def test_lpf_left_alone_for_threshold_or_case():
    sql = "SELECT COUNT(*) FROM hes_gold.lpf2_low_power_factor_meters WHERE severity NOT IN ('Normal','NoData')"
    assert A.lpf_ageing("meters with power factor below 0.8", sql) == sql
    case = ("SELECT COUNT(*) FROM hes_gold.lpf2_low_power_factor_meters WHERE "
            "CASE WHEN severity = 'Critical' THEN 1 ELSE 0 END = 1")
    assert A.lpf_ageing("low pf meters", case) == case


# -- ROLLUP total labelled 'Unmapped' -------------------------------------------------------------------------

def test_unmapped_total_gets_grouping_branch():
    sql = ("SELECT CASE WHEN zone IS NULL OR zone = '' THEN 'Unmapped' ELSE UPPER(zone) END AS zone, SUM(n) s "
           "FROM public.gold_om_discom_escalation_snapshot GROUP BY ROLLUP (zone) ORDER BY GROUPING(zone) DESC")
    out = A.rollup_unmapped_total(sql)
    assert out.startswith("SELECT CASE WHEN GROUPING(zone) = 1 THEN 'Total' WHEN zone IS NULL")
    assert not [p for p in E.check("escalations zone-wise", [out]) if "ROLLUP total row" in p]


def test_unmapped_left_alone_for_rollup_over_expression():
    sql = ("SELECT CASE WHEN zone IS NULL THEN 'Unmapped' ELSE zone END AS z, COUNT(*) FROM public.t "
           "GROUP BY ROLLUP(CASE WHEN zone IS NULL THEN 'Unmapped' ELSE zone END)")
    assert A.rollup_unmapped_total(sql) == sql
