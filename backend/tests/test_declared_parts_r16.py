"""R16 (2 Dec): a business-rule whole + parts (business_rules.yaml compositions) is named to the answer writer.

Live 2 Dec 15:05 'What is the SAT pending count by zone?' (trace ed9e6ed4): SQL and tiles right (installed_not_sat
Total 589,691), the answer listed each zone's eligible_pending_sat (263,249 in all) as the 'SAT pending count'.
Offline: no LLM, no database."""

import pandas as pd

from gmr_agents.catalog import business_rules
from gmr_agents.presentation.analyst import declared_parts, overall_and_parts, result_facts

COMPS = business_rules.compositions()

ZONE_SQL = ("SELECT CASE WHEN GROUPING(u.zone) = 1 THEN 'Total' ELSE UPPER(u.zone) END AS zone, SUM(u.not_sat) AS "
            "installed_not_sat, SUM(u.pending) AS eligible_pending_sat, SUM(u.not_sat) - SUM(u.pending) AS not_yet_due "
            "FROM (SELECT LOWER(zone) AS zone, CASE WHEN sat_stage IS NULL THEN meter_count ELSE 0 END AS not_sat, 0 AS "
            "pending FROM public.gold_mi_sat_invoice_snapshot UNION ALL SELECT LOWER(zone), 0, meter_count FROM "
            "public.gold_non_sat_ageing_snapshot) u GROUP BY ROLLUP (u.zone) ORDER BY GROUPING(u.zone) DESC, "
            "eligible_pending_sat DESC\nLIMIT 10000")
# The live result's first rows (Total + 3 zones re-totalled so every row adds up).
ZONE_DF = pd.DataFrame({"zone": ["Total", "PRAYAGRAJ II", "MIRZAPUR", "ETAH"],
                        "installed_not_sat": [227223.0, 101080.0, 63817.0, 62326.0],
                        "eligible_pending_sat": [126535.0, 51129.0, 37861.0, 37545.0],
                        "not_yet_due": [100688.0, 49951.0, 25956.0, 24781.0]})
ONE_SQL = ("SELECT SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS installed_not_sat, (SELECT SUM(meter_count) FROM "
           "public.gold_non_sat_ageing_snapshot) AS eligible_pending_sat, SUM(meter_count) FILTER (WHERE sat_stage IS "
           "NULL) - (SELECT SUM(meter_count) FROM public.gold_non_sat_ageing_snapshot) AS not_yet_due "
           "FROM public.gold_mi_sat_invoice_snapshot")


def _df(**cols):
    return pd.DataFrame(cols)


def test_rule_is_declared_once_for_the_sat_split():
    sat = [c for c in COMPS if c["whole"] == "installed_not_sat"]
    assert len(sat) == 1 and set(sat[0]["parts"]) == {"eligible_pending_sat", "not_yet_due"}


# 1 + 9. Overall count plus zone-wise components (the live failure), multi-row grouped result.
def test_zone_wise_names_the_whole_as_headline_per_zone():
    line = declared_parts(ZONE_SQL, ZONE_DF, COMPS)
    assert "installed_not_sat = eligible_pending_sat + not_yet_due" in line
    assert "give installed_not_sat for the scope and for EACH zone" in line
    assert "split to the table below the answer, unless the QUESTION asks for the split" in line
    assert "add up to its Total row" in line
    assert "ordered by eligible_pending_sat" in line
    assert not any(ch.isdigit() for ch in line.replace("R16", ""))  # no figure for the number check to trip on


# 2. Mutually exclusive parts that split the whole exactly.
def test_exact_partition_one_row():
    df = _df(installed_not_sat=[585245], eligible_pending_sat=[263249], not_yet_due=[321996])
    line = declared_parts(ONE_SQL, df, COMPS)
    assert "do not overlap and together make the whole" in line and "EACH" not in line
    assert "ordered by" not in line


# 3. Overlapping parts (sum > whole) and 4. parts covering only part of the whole -> no claim at all.
def test_overlap_or_partial_cover_is_not_called_a_split():
    assert declared_parts(ONE_SQL, _df(installed_not_sat=[100], eligible_pending_sat=[70], not_yet_due=[50]), COMPS) == ""
    assert declared_parts(ONE_SQL, _df(installed_not_sat=[100], eligible_pending_sat=[50], not_yet_due=[20]), COMPS) == ""
    bad_row = ZONE_DF.copy()
    bad_row.loc[2, "not_yet_due"] += 7          # one zone off -> nothing, even though the others add up
    assert declared_parts(ZONE_SQL, bad_row, COMPS) == ""


# 5. A part larger than the whole (other part negative).
def test_part_larger_than_whole():
    df = _df(installed_not_sat=[100], eligible_pending_sat=[130], not_yet_due=[-30])
    assert declared_parts(ONE_SQL, df, COMPS) == ""


# 6. Null and zero values.
def test_null_and_zero():
    assert declared_parts(ONE_SQL, _df(installed_not_sat=[0], eligible_pending_sat=[0], not_yet_due=[0]), COMPS) != ""
    assert declared_parts(ONE_SQL, _df(installed_not_sat=[100], eligible_pending_sat=[None], not_yet_due=[100]),
                          COMPS) == ""


# 7. Missing headline column / missing part.
def test_missing_columns():
    assert declared_parts(ONE_SQL, _df(eligible_pending_sat=[1], not_yet_due=[2]), COMPS) == ""
    assert declared_parts(ONE_SQL, _df(installed_not_sat=[3], eligible_pending_sat=[1]), COMPS) == ""


# 8. Ordinary one-row KPI result: unchanged.
def test_ordinary_kpi_untouched():
    sql = "SELECT SUM(meter_count) AS total_mi FROM public.gold_mi_sat_invoice_snapshot"
    assert declared_parts(sql, _df(total_mi=[4450000]), COMPS) == ""


# 10. Follow-up asking for the same metric (rows already filtered to one zone): same fact.
def test_follow_up_same_metric_one_zone():
    sql = ONE_SQL.replace("snapshot", "snapshot WHERE LOWER(zone) = 'etah'", 1)
    df = _df(installed_not_sat=[62326], eligible_pending_sat=[37545], not_yet_due=[24781])
    assert "installed_not_sat = eligible_pending_sat + not_yet_due" in declared_parts(sql, df, COMPS)


# 11. A different KPI with the same result shape: only a declared relation is named.
def test_other_kpi_same_shape_needs_its_own_declaration():
    sql = ("SELECT zone, SUM(supplied) AS supplied, SUM(installed) AS installed, SUM(supplied) - SUM(installed) AS gap "
           "FROM public.t GROUP BY zone")
    df = _df(zone=["A", "B"], supplied=[10, 20], installed=[6, 5], gap=[4, 15])   # adds up, but no rule says so
    assert declared_parts(sql, df, COMPS) == ""
    other = [{"whole": "supplied", "meaning": "meters supplied", "parts": {"installed": "x", "gap": "y"},
              "tables": ["public.t"]}]
    assert "supplied = installed + gap" in declared_parts(sql, df, other)


# 12. Ambiguous wording / a part asked by name: the fact never forces the whole, it says a named part wins.
def test_named_part_still_answered_with_that_part():
    line = declared_parts(ZONE_SQL, ZONE_DF, COMPS)
    assert "if it names one part (in that part's words), lead with that part for the scope and for EACH zone" in line


# Negative: arbitrary columns are never classified as parts.
def test_arbitrary_columns_not_parts():
    renamed = ZONE_DF.rename(columns={"eligible_pending_sat": "this_month", "not_yet_due": "last_month"})
    assert declared_parts(ZONE_SQL, renamed, COMPS) == ""
    extra = ZONE_DF.assign(sat_done=[1.0, 2.0, 3.0, 4.0])
    line = declared_parts(ZONE_SQL, extra, COMPS)
    assert line and "sat_done" not in line


# Negative: right names and sums, but the SQL does not read the declared tables -> nothing.
def test_tables_must_match():
    sql = "SELECT 1 AS installed_not_sat, 1 AS eligible_pending_sat, 0 AS not_yet_due FROM public.other"
    df = _df(installed_not_sat=[1], eligible_pending_sat=[1], not_yet_due=[0])
    assert declared_parts(sql, df, COMPS) == ""


def test_degenerate_inputs():
    assert declared_parts(None, ZONE_DF, COMPS) == "" and declared_parts(ZONE_SQL, None, COMPS) == ""
    assert declared_parts(ZONE_SQL, ZONE_DF, []) == "" and declared_parts(ZONE_SQL, ZONE_DF.iloc[0:0], COMPS) == ""


def test_other_facts_unchanged_by_r16():
    # R16 adds a line; it changes neither result_facts nor the R14 helper on the same result.
    facts = result_facts(ZONE_DF)
    assert "WHOLE AND PARTS" not in facts and "OVERALL (Total row" in facts
    assert overall_and_parts(ZONE_SQL, ZONE_DF) == ""
