"""R10 (2 Dec 2026): two entity-check rules whose fix is mechanical are applied by code (guards/sql_autofix.py), so
no LLM repair round is spent. Each fix must fire only on its rule's trigger and leave everything else unchanged."""

from types import SimpleNamespace

from gmr_agents.checks import entity_check as EC
from gmr_agents.guards import sql_autofix as AF


class _Cat:
    """Minimal catalog: table -> columns."""

    def __init__(self, tables):
        self.tables = tables

    def get_table(self, name):
        cols = self.tables.get(name)
        return None if cols is None else SimpleNamespace(
            columns=[SimpleNamespace(column_name=c, sql_type="date") for c in cols])


CAT = _Cat({"feeder_loss": ["data_date", "feeder_code", "loss_pct", "zone"],
            "dt_load_kva": ["data_date", "month_date", "zone"],
            "dt_loading_daily": ["data_date", "month_date"],
            "lpf2_low_power_factor_daily": ["data_date", "zone"]})
DM = EC.TECHNICAL_DEFAULT_MONTH


# ----------------------------------------------------------------- latest month = MAX(data_date) on a card

def test_feeder_loss_max_data_date_becomes_default_month():
    sql = ("SELECT feeder_code, loss_pct FROM hes_gold.feeder_loss WHERE data_date = (SELECT MAX(data_date) FROM "
           "hes_gold.feeder_loss) AND loss_pct IS NOT NULL ORDER BY loss_pct DESC LIMIT 20")
    out = AF.technical_latest_month(sql, CAT)
    assert out == sql.replace("(SELECT MAX(data_date) FROM hes_gold.feeder_loss)", DM)
    assert not any("not MAX(data_date)" in p for p in EC.check("Which feeders need immediate attention?", [out]))
    assert any("not MAX(data_date)" in p for p in EC.check("Which feeders need immediate attention?", [sql]))


def test_month_date_card_uses_month_date():
    sql = "SELECT zone FROM hes_gold.dt_load_kva WHERE month_date = (SELECT MAX(month_date) FROM hes_gold.dt_load_kva)"
    assert DM in AF.technical_latest_month(sql, CAT)


def test_daily_data_date_on_month_card_left_alone():
    # dt_load_kva has month_date: its data_date is a day, so data_date = first-of-month would be wrong
    sql = "SELECT zone FROM hes_gold.dt_load_kva WHERE data_date = (SELECT MAX(data_date) FROM hes_gold.dt_load_kva)"
    assert AF.technical_latest_month(sql, CAT) == sql


def test_daily_tables_left_alone():
    for t in ("dt_loading_daily", "lpf2_low_power_factor_daily"):
        sql = f"SELECT * FROM hes_gold.{t} WHERE data_date = (SELECT MAX(data_date) FROM hes_gold.{t})"
        assert AF.technical_latest_month(sql, CAT) == sql


def test_other_forms_left_to_repair():
    for sql in (
        # WHERE inside the subquery
        "SELECT 1 FROM hes_gold.feeder_loss WHERE data_date = (SELECT MAX(data_date) FROM hes_gold.feeder_loss WHERE zone = 'X')",
        # CTE form
        "WITH m AS (SELECT MAX(data_date) AS m FROM hes_gold.feeder_loss) SELECT 1 FROM hes_gold.feeder_loss, m WHERE data_date = m.m",
        # range, not equality
        "SELECT 1 FROM hes_gold.feeder_loss WHERE data_date >= (SELECT MAX(data_date) FROM hes_gold.feeder_loss)",
        # outer SELECT reads another table
        "SELECT 1 FROM hes_gold.dt_loss WHERE data_date = (SELECT MAX(data_date) FROM hes_gold.feeder_loss)",
        # join
        "SELECT 1 FROM hes_gold.feeder_loss f JOIN hes_gold.dt_loss d ON d.feeder_code = f.feeder_code "
        "WHERE f.data_date = (SELECT MAX(data_date) FROM hes_gold.feeder_loss)",
        # non-technical table
        "SELECT 1 FROM hes_gold.tamper_alerts WHERE data_date = (SELECT MAX(data_date) FROM hes_gold.tamper_alerts)",
    ):
        assert AF.technical_latest_month(sql, CAT) == sql, sql


def test_without_catalog_unchanged():
    sql = "SELECT 1 FROM hes_gold.feeder_loss WHERE data_date = (SELECT MAX(data_date) FROM hes_gold.feeder_loss)"
    assert AF.technical_latest_month(sql, None) == sql


# ----------------------------------------------------------------- 'Unmapped' bucket in place rankings

Q_CIRCLE = "Which circles are in the top 10 percentile for open complaints?"
SQL_CIRCLE = ("WITH circle_totals AS (SELECT CASE WHEN circle IS NULL OR circle = '' THEN 'Unmapped' ELSE UPPER(circle) "
              "END AS circle, SUM(ticket_count) AS total_open_tickets FROM public.gold_om_open_ageing_snapshot GROUP BY 1), "
              "ranked AS (SELECT circle, total_open_tickets, PERCENT_RANK() OVER (ORDER BY total_open_tickets) AS pr "
              "FROM circle_totals) SELECT circle, total_open_tickets FROM ranked WHERE pr >= 0.9 "
              "ORDER BY total_open_tickets DESC LIMIT 10")


def _rule(q, sql):
    return [p for p in EC.check(q, [sql]) if "ranks real places only" in p]


def test_circle_ranking_gets_blank_filter_in_the_grouping_select():
    assert _rule(Q_CIRCLE, SQL_CIRCLE)
    out = AF.unmapped_place_ranking(Q_CIRCLE, SQL_CIRCLE)
    assert "FROM public.gold_om_open_ageing_snapshot WHERE NULLIF(TRIM(circle), '') IS NOT NULL GROUP BY 1" in out
    assert not _rule(Q_CIRCLE, out)


def test_existing_where_is_kept_and_bracketed():
    q = "Which 5 divisions in Agra have the lowest SAT percentage?"
    sql = ("SELECT CASE WHEN division IS NULL OR division = '' THEN 'Unmapped' ELSE UPPER(division) END AS division, "
           "SUM(sat) * 100.0 / SUM(mi) AS sat_pct FROM public.t WHERE LOWER(project) = 'agra' OR x = 1 "
           "GROUP BY division ORDER BY sat_pct ASC LIMIT 5")
    out = AF.unmapped_place_ranking(q, sql)
    assert "WHERE (LOWER(project) = 'agra' OR x = 1) AND NULLIF(TRIM(division), '') IS NOT NULL GROUP BY division" in out
    assert not _rule(q, out)


def test_rollup_left_to_repair():
    q = "List the top 10 zones by non-SAT meters"
    sql = ("SELECT CASE WHEN GROUPING(zone) = 1 THEN 'Total' WHEN zone IS NULL OR zone = '' THEN 'Unmapped' "
           "ELSE UPPER(zone) END AS zone, SUM(meter_count) AS n FROM public.gold_non_sat_ageing_snapshot "
           "GROUP BY ROLLUP (zone) ORDER BY GROUPING(zone) DESC, n DESC LIMIT 11")
    assert _rule(q, sql)
    assert AF.unmapped_place_ranking(q, sql) == sql


def test_no_trigger_no_change():
    # not a ranking question / no LIMIT / already filtered / technical table
    no_rank = SQL_CIRCLE
    assert AF.unmapped_place_ranking("Open complaints by circle", no_rank) == no_rank
    no_limit = SQL_CIRCLE.replace(" LIMIT 10", "")
    assert AF.unmapped_place_ranking(Q_CIRCLE, no_limit) == no_limit
    done = SQL_CIRCLE.replace("GROUP BY 1", "WHERE circle IS NOT NULL GROUP BY 1")
    assert AF.unmapped_place_ranking(Q_CIRCLE, done) == done
    tech = ("SELECT CASE WHEN zone IS NULL THEN 'Unmapped' ELSE zone END AS zone, SUM(x) AS n FROM hes_gold.feeder_loss "
            "GROUP BY zone ORDER BY n DESC LIMIT 5")
    assert AF.unmapped_place_ranking("Which zone has the highest loss?", tech) == tech


def test_unqualified_column_over_join_left_alone():
    sql = ("SELECT CASE WHEN circle IS NULL THEN 'Unmapped' ELSE circle END AS circle, SUM(a.n) AS n FROM public.a "
           "JOIN public.b ON a.id = b.id GROUP BY circle ORDER BY n DESC LIMIT 5")
    assert AF.unmapped_place_ranking("Top 5 circles by tickets", sql) == sql


def test_fix_runs_both_and_never_raises():
    assert AF.fix(Q_CIRCLE, SQL_CIRCLE, CAT) != SQL_CIRCLE
    assert AF.fix("x", "not sql ((", CAT) == "not sql (("
