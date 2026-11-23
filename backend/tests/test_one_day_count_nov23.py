"""23 Nov 2026: 'how much blockload data is available?' was pinned to one day (block_usage cost rule) but kept
COUNT(DISTINCT data_date) AS total_days -- always 1 -- and the answer called the whole dataset 'a single day'."""

from gmr_agents.checks.entity_check import _one_day_count_problems, check

LIVE = ("SELECT COUNT(*) AS total_block_load_records, COUNT(DISTINCT meter_no) AS unique_meters, "
        "COUNT(DISTINCT data_date) AS total_days FROM hes_silver.block_usage WHERE data_date = DATE '2026-08-02'")


def test_day_count_inside_one_day_filter_is_flagged():
    assert _one_day_count_problems(LIVE.lower())
    assert any("always 1" in p for p in check("how much blockload data is available?", [LIVE]))
    # alias-qualified column, plain string literal
    assert _one_day_count_problems("select count(distinct b.data_date) from t b where b.data_date = '2026-07-14'")


def test_day_count_over_a_range_is_fine():
    assert not _one_day_count_problems(
        "select count(distinct data_date) from hes_silver.daily_usage where meter_no = 'X' "
        "and data_date >= date '2026-07-01' and data_date < date '2026-08-01'")
    assert not _one_day_count_problems(
        "select count(distinct data_date) from t where data_date between date '2026-07-01' and date '2026-07-03'")


def test_one_day_filter_without_day_count_is_fine():
    assert not _one_day_count_problems(
        "select count(*) from hes_silver.block_usage where meter_no = 'X' and data_date = date '2026-08-02'")


def test_partitions_metadata_table_passes_the_guard_and_meter_rules():
    from gmr_agents.catalog.catalog import get_catalog
    from gmr_agents.guards.sql_guard import check_sql_safety

    cat = get_catalog("mdm")
    ok = ('SELECT partition.data_date AS data_date, SUM(record_count) AS records '
          'FROM hes_silver."block_usage$partitions" GROUP BY partition.data_date ORDER BY data_date')
    assert check_sql_safety(ok, cat)["ok"]
    # free metadata: the block_usage meter_no / one-day cost rules do not apply
    assert not check("how much blockload data is available?", [ok])
    # only the metadata columns exist there; unknown base tables stay unknown
    assert not check_sql_safety('SELECT meter_no FROM hes_silver."block_usage$partitions"', cat)["ok"]
    assert not check_sql_safety('SELECT COUNT(*) FROM hes_silver."nope$partitions"', cat)["ok"]
