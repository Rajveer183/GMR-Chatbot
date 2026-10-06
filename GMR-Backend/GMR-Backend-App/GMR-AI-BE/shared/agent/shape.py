"""What the answer should *contain*, and the only facts the narrator may see.

``decide_shape`` is a mechanical function of the plan's answer_kind and the
measured size of the result -- not of the question's wording alone and never of
how the question was submitted. A one-number answer gets one number; nothing
irrelevant is attached just because the code could build it.

``build_fact_sheet`` is the narrator's entire universe. Every figure it may
mention is pre-computed and pre-formatted here, which is what makes the prose
verifiable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from shared.agent.executor import format_number
from shared.profiler import SchemaProfile

MAX_CHART_CATEGORIES = 15
CHART_MIN_GROUPS = 2
CHART_MAX_GROUPS = 40
DONUT_MAX_SLICES = 8

# A "comparison" answer naming a handful of specific entities (e.g. "profit/
# loss of HEEP-Haridwar, HPVP-Visakhapatnam") gets one KPI card PER named
# entity instead of a single dominant headline -- see build_blocks. Capped
# so this only applies to genuinely small, explicitly-named comparisons;
# anything larger already has a chart/table and doesn't need this many
# cards side by side.
MAX_PER_ENTITY_KPIS = 6

# Naming hints for a period-like grouping column whose role the profiler
# didn't tag as "date" -- e.g. a text "FY2023"/"Q1" column, or a column the
# profiler saw too few distinct values in to confidently parse as a date.
# Chart-type choice is purely cosmetic (it changes no number, only how the
# same verified figures are drawn), so a naming-based guess here carries none
# of the risk a wrong guess would carry in the answer pipeline itself.
_DATE_NAME_HINTS = ("date", "month", "year", "quarter", "qtr", "period", "week", "fy")


_BOOLEAN_FLAG_LABEL_RE = re.compile(r"^is[ _](.+)$", re.IGNORECASE)


def _humanize_boolean_flag(label: str, value: Any) -> str | None:
    """A stored "0"/"1" text flag under an "IS_X"-style column (is_active,
    is_monitoring, is_clear, ...) means nothing to someone reading a raw "1"
    or "0" in a table cell or summary sentence -- verified confusing in
    practice ("IS CLEAR": "1" vs "0", no way to tell which means which
    without already knowing the convention). Whenever the column's own
    label says "IS <something>" and its value is literally a 1/0-style
    flag, render the actual meaning instead: "Clear" / "Not Clear",
    "Active" / "Not Active" -- derived directly from the column's own name,
    so this works for ANY is_-prefixed flag this or a future spreadsheet
    introduces, not a hardcoded list of known column names. Returns None
    (meaning: format this value the normal way) for anything that isn't
    both an IS_-style label AND a recognizable 1/0-ish value."""
    match = _BOOLEAN_FLAG_LABEL_RE.match(label.strip())
    if not match:
        return None
    raw = str(value).strip().lower()
    noun = match.group(1).strip().title()
    if raw in {"1", "1.0", "true", "yes"}:
        return noun
    if raw in {"0", "0.0", "false", "no"}:
        return f"Not {noun}"
    return None


def _looks_like_date_column(name: str, profile: SchemaProfile) -> bool:
    col = profile.by_name.get(name)
    if col and col.role == "date":
        return True
    lname = name.lower()
    return any(hint in lname for hint in _DATE_NAME_HINTS)


DONUT_MAX_SKEW = 0.9


def _too_skewed_for_donut(values: list[float] | None) -> bool:
    """A donut/pie communicates relative proportion between slices -- once
    one slice is ~90%+ of the total, every other slice becomes a razor-thin
    line with no perceptible area. Observed in practice: 3 categories valued
    1,724 / 1 / 3 rendered as what looks like a single solid ring, even
    though all 3 are genuinely present in the data, the legend, and the
    table right below it -- not a missing-data bug, a chart-type mismatch. A
    bar keeps every category visibly distinct (a real, if short, bar plus
    its own label) regardless of how skewed the values are, so skip the
    donut once the skew is this extreme rather than rendering something
    that looks broken."""
    if not values:
        return False
    total = sum(abs(v) for v in values)
    if total <= 0:
        return False
    return (max(abs(v) for v in values) / total) > DONUT_MAX_SKEW


def _choose_chart_type(
    answer_kind: str,
    group_by: list[str],
    profile: SchemaProfile,
    category_count: int,
    values: list[float] | None = None,
) -> str:
    """Bar/horizontal_bar (the existing default) is right for a ranking --
    order is the point, and a donut or line can't show rank. Two cases read
    better as something else:

      - A single-column group_by that looks like a time period (see
        _looks_like_date_column above): the categories ARE a sequence, so a
        line chart (trend over time) communicates more than disconnected bars.
      - answer_kind in {"comparison", "list_records"} -- a breakdown into
        parts of a whole (e.g. "profitable vs. loss-making units", or a plain
        "revenue by unit" with no ranking language), not a ranking -- with
        few enough slices to stay legible AND not so skewed that most of
        them would be invisible (see _too_skewed_for_donut). A donut shows
        composition a bar chart doesn't: how the parts relate to the whole,
        not just their relative order. "ranking" is deliberately excluded
        even when it has few rows (e.g. "top 5 units by revenue") -- there,
        order is the entire point of the question, which a donut can't convey.

    Anything else keeps the original category-count-based bar/horizontal_bar
    split.
    """
    if len(group_by) == 1 and _looks_like_date_column(group_by[0], profile):
        return "line"
    if (
        answer_kind in {"comparison", "list_records"}
        and category_count <= DONUT_MAX_SLICES
        and not _too_skewed_for_donut(values)
    ):
        return "donut"
    return "bar" if category_count <= 8 else "horizontal_bar"


@dataclass
class ResponseShape:
    include_kpi: bool = True
    include_table: bool = False
    include_chart: bool = False
    max_kpis: int = 1
    narration: str = "one or two sentences"
    reason: str = ""


def decide_shape(plan: dict[str, Any], result_bundle: dict[str, Any]) -> ResponseShape:
    kind = plan.get("answer_kind", "single_value")
    result: pd.DataFrame = result_bundle.get("result", pd.DataFrame())
    rows = int(len(result))
    groups = int(result_bundle.get("group_count") or 0)
    wants_list = bool(plan.get("wants_full_list"))

    if kind in {"unanswerable", "clarify"} or rows == 0:
        return ResponseShape(
            include_kpi=False,
            include_table=False,
            include_chart=False,
            max_kpis=0,
            narration="one short sentence",
            reason="no_result",
        )

    # Everything about one specific row: the table *is* the answer, even when
    # (especially when) it's exactly one row -- this must be checked before the
    # generic "one row -> single KPI" rule below, or a successfully-filtered
    # detail lookup collapses to a bare number with the table thrown away.
    if kind == "detail_record":
        return ResponseShape(
            include_kpi=False,
            include_table=True,
            include_chart=False,
            max_kpis=0,
            narration="two or three sentences covering the main figures",
            reason="detail_record",
        )

    # A single computed figure: state it, show it once, attach nothing else.
    # Gated on a headline actually being present -- for the pandas engine
    # this condition and a real headline always coincide (every aggregate/
    # rank operation there builds one unconditionally), so this changes
    # nothing for that path. The SQL engine can legitimately answer a plain
    # one-row lookup with no aggregation at all (e.g. "which project does
    # code X belong to") -- with no metric behind it there is no number to
    # put in a KPI card, so that case falls through to the table-based shape
    # below instead, where the actual (text) answer is still shown.
    if (kind == "single_value" or (rows == 1 and not plan.get("group_by"))) and result_bundle.get("headline"):
        return ResponseShape(
            include_kpi=True,
            include_table=False,
            include_chart=False,
            max_kpis=min(len(result_bundle.get("metrics") or [1]), 3),
            narration="one or two sentences",
            reason="single_value",
        )

    # "Which X has the most Y" -- the winner leads, a chart earns its place
    # only if there are enough comparable groups to be worth seeing.
    if kind == "ranking" and not wants_list:
        return ResponseShape(
            include_kpi=True,
            include_table=rows > 1,
            include_chart=CHART_MIN_GROUPS <= rows <= CHART_MAX_GROUPS,
            max_kpis=1,
            narration="two or three sentences naming the leader and the runners-up",
            reason="ranking",
        )

    # Explicit list / full breakdown / comparison.
    return ResponseShape(
        include_kpi=True,
        include_table=True,
        include_chart=CHART_MIN_GROUPS <= min(rows, MAX_CHART_CATEGORIES) and rows > 1,
        max_kpis=1,
        narration="two to four sentences describing the overall pattern",
        reason="list_or_comparison",
    )


def build_fact_sheet(
    question: str,
    plan: dict[str, Any],
    result_bundle: dict[str, Any],
    profile: SchemaProfile,
    *,
    dataset_name: str,
) -> dict[str, Any]:
    """Every number the narrator is allowed to use, already formatted."""
    result: pd.DataFrame = result_bundle.get("result", pd.DataFrame())
    metrics = result_bundle.get("metrics") or []
    group_by = result_bundle.get("group_by") or []
    headline = result_bundle.get("headline")

    sheet: dict[str, Any] = {
        "source_file": dataset_name,
        "rows_in_scope": result_bundle.get("scope_rows", 0),
        "filters_applied": result_bundle.get("filters_applied") or ["none"],
        # Use the true group_count when available; fall back to the preview
        # DataFrame length only when group_count is missing/zero so the
        # narrator never reports the LIMIT-truncated preview as the total.
        "result_row_count": int(result_bundle.get("group_count") or len(result)),
        "total_groups_available": result_bundle.get("group_count") or 0,
        "sort_order": plan.get("sort_order"),
    }

    if headline:
        sheet["answer"] = {
            "label": headline.get("label"),
            "value": format_number(headline.get("value", 0.0), headline.get("unit")),
            "measure": profile.label(headline.get("column", "")),
        }

    # Top rows, pre-formatted. Capped so the prompt stays small and the model
    # cannot "see" a number it might then miscopy from deep in a long table.
    # Keyed on row COUNT, not on whether the plan declared a group_by -- a
    # plain multi-row listing with no aggregation at all (e.g. "which unit
    # codes are never used as a mnf_unit", 7 rows back) is just as much a
    # list of records as a genuine GROUP BY result. This used to hand the
    # narrator only `result.iloc[0]` whenever group_by was empty, regardless
    # of how many rows actually came back -- so a real 7-row answer was
    # described as if row 0's single value were the entire, singular
    # answer. Every column reaches the fact sheet either way (not just
    # declared metrics), for the same reason: the table built from this same
    # `result` (build_blocks below) shows every column, and the narrator's
    # prose must not contradict the table sitting right next to it.
    metric_set = set(metrics)

    def _looks_numeric(value: Any) -> bool:
        """A column's presence in the plan's OWN "metrics" list is not
        evidence its values are actually numeric -- verified in practice:
        a detail-record plan for "is meter X flagged?" declared
        meter_name/severity_level/ageing_band all as "metrics" (none of
        them numeric), and format_number()'s own _safe_number() silently
        turned "HP9000061" into 0 -- correctly finding the one record
        asked for, then reporting it as "Meter Name: 0". `col in
        metric_set` alone is exactly the same "trust the declaration, not
        the data" mistake backend/agent/sql_executor.py's headline
        construction had (see its own _looks_numeric) -- fixed the same
        way here: check the actual value before formatting it as one.

        None/NaN is deliberately treated as numeric (True) -- a SUM()/
        COUNT() over zero matching rows is a real, already-established "0"
        (backend/agent/sql_executor.py's own scope_rows == 0 handling),
        not a text value masquerading as a metric. Only a genuinely
        non-null, non-numeric value should be rejected here."""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return True
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return True
        try:
            float(value)
        except (TypeError, ValueError):
            return False
        return True

    def _row_values(row: pd.Series) -> dict[str, Any]:
        entry: dict[str, Any] = {}
        for col in result.columns:
            value = row[col]
            label = profile.label(col)
            humanized = _humanize_boolean_flag(label, value)
            if humanized is not None:
                entry[label] = humanized
            elif col in metric_set and _looks_numeric(value):
                entry[label] = format_number(value, profile.unit_for(col))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                entry[label] = format_number(value)
            else:
                entry[label] = "" if pd.isna(value) else str(value)
        return entry

    if not result.empty and len(result) > 1:
        sheet["top_rows"] = [_row_values(row) for _, row in result.head(10).iterrows()]
    elif not result.empty:
        sheet["values"] = _row_values(result.iloc[0])

    if result_bundle.get("warnings"):
        sheet["notes"] = result_bundle["warnings"]

    return sheet


def build_blocks(
    plan: dict[str, Any],
    result_bundle: dict[str, Any],
    shape: ResponseShape,
    profile: SchemaProfile,
    *,
    page: int,
    page_size: int,
) -> dict[str, list]:
    """Turn the result frame into the kpi/chart/table payloads the UI renders,
    honouring the shape decision."""
    result: pd.DataFrame = result_bundle.get("result", pd.DataFrame())
    metrics = result_bundle.get("metrics") or []
    group_by = result_bundle.get("group_by") or []
    headline = result_bundle.get("headline")

    kpis: list[dict] = []
    charts: list[dict] = []
    tables: list[dict] = []

    # ---- KPIs -------------------------------------------------------------
    metric_col = metrics[0] if metrics else headline.get("column") if headline else None
    is_named_entity_comparison = (
        plan.get("answer_kind") == "comparison"
        and bool(group_by)
        and metric_col in result.columns
        and 1 < len(result) <= MAX_PER_ENTITY_KPIS
    )
    if shape.include_kpi and is_named_entity_comparison:
        # "profit/loss of HEEP-Haridwar, HPVP-Visakhapatnam" -- one KPI per
        # NAMED entity, not just the top row a single headline would pick.
        # Verified in practice: collapsing two named entities down to one
        # headline KPI made a unit whose real value is a genuine 0
        # indistinguishable from a unit that was never actually queried at
        # all -- the 0 simply never appeared anywhere in the response.
        unit = headline.get("unit") if headline else None
        for _, row in result.iterrows():
            row_label = " / ".join(str(row[g]) for g in group_by if g in result.columns)
            val = float(pd.to_numeric(row[metric_col], errors="coerce") or 0.0)
            kpis.append(
                {
                    "label": f"{row_label}: {profile.label(metric_col)}",
                    "value": val,
                    "formatted_value": format_number(val, unit),
                    "unit": unit,
                }
            )
    elif shape.include_kpi and headline:
        unit = headline.get("unit")
        kpis.append(
            {
                "label": (
                    f"{headline['label']}: {profile.label(headline.get('column',''))}"
                    if group_by
                    else profile.label(headline.get("column", ""))
                ),
                "value": float(headline.get("value") or 0.0),
                "formatted_value": format_number(headline.get("value", 0.0), unit),
                "unit": unit,
            }
        )
        if not group_by and shape.max_kpis > 1 and not result.empty:
            for m in metrics[1 : shape.max_kpis]:
                if m in result.columns:
                    val = float(pd.to_numeric(result.iloc[0][m], errors="coerce") or 0.0)
                    kpis.append(
                        {
                            "label": profile.label(m),
                            "value": val,
                            "formatted_value": format_number(val, profile.unit_for(m)),
                            "unit": profile.unit_for(m),
                        }
                    )
        kpis = kpis[: max(1, shape.max_kpis)]

    # ---- Chart ------------------------------------------------------------
    if shape.include_chart and group_by and metrics and not result.empty:
        measure = metrics[0]
        if measure in result.columns:
            chart_df = result.head(MAX_CHART_CATEGORIES)
            labels = [
                " / ".join(str(r[g]) for g in group_by if g in chart_df.columns)
                for _, r in chart_df.iterrows()
            ]
            values = [
                float(pd.to_numeric(v, errors="coerce") or 0.0) for v in chart_df[measure]
            ]
            title = (
                f"{profile.label(measure)} by "
                f"{' / '.join(profile.label(g) for g in group_by)}"
            )
            charts.append(
                {
                    "id": "primary_chart",
                    "title": title,
                    "type": _choose_chart_type(
                        plan.get("answer_kind", ""), group_by, profile, len(labels), values
                    ),
                    "x": labels,
                    "y": values,
                    "unit": profile.unit_for(measure),
                }
            )

    # ---- Table ------------------------------------------------------------
    if shape.include_table and not result.empty:
        display = result.copy()
        rename: dict[str, str] = {}
        # Two DIFFERENT original columns can legitimately resolve to the
        # SAME human label (e.g. a GROUP BY category and a COUNT metric both
        # ultimately traced back to one source column -- see backend/agent/
        # sql_executor.py::build_profile_for_plan for the actual root cause
        # this guards against). Renaming both to that identical label would
        # give the DataFrame two same-named columns, and every `row[col]`
        # lookup below would then return a two-column Series instead of a
        # scalar -- a hard crash with no clear error, verified in practice.
        # Disambiguating here makes this loop safe regardless of whether
        # every upstream cause of a label collision has been found.
        seen_labels: set[str] = set()
        # Captured here (while still iterating the ORIGINAL column names
        # profile.unit_for() actually knows about) so the record-building
        # loop below can format a currency figure WITH its unit -- until
        # now the table's numeric cells never received a unit argument at
        # all, while the KPI card and headline sentence for the identical
        # measure did, so the same rupee figure could show a unit in one
        # place and none two inches away in the table, verified in practice.
        unit_by_label: dict[str, str | None] = {}
        for col in display.columns:
            label = profile.label(col, col.replace("_", " ").title())
            if label in seen_labels:
                label = f"{label} ({col})"
            seen_labels.add(label)
            rename[col] = label
            unit_by_label[label] = profile.unit_for(col)
        display = display.rename(columns=rename)

        total_rows = int(len(display))
        start = max(0, (page - 1) * page_size)
        window = display.iloc[start : start + page_size]

        records: list[dict] = []
        for _, row in window.iterrows():
            record: dict[str, Any] = {}
            for col in display.columns:
                value = row[col]
                humanized = _humanize_boolean_flag(col, value)
                if humanized is not None:
                    record[col] = humanized
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    record[col] = format_number(value, unit_by_label.get(col))
                else:
                    record[col] = "" if pd.isna(value) else str(value)
            records.append(record)

        measure_label = (
            profile.label(metrics[0]) if metrics and metrics[0] in result.columns else None
        )
        dim_label = " / ".join(profile.label(g) for g in group_by) if group_by else None
        title = (
            f"{measure_label} by {dim_label}"
            if measure_label and dim_label
            else (measure_label or "Results")
        )

        tables.append(
            {
                "id": "primary_table",
                "title": title,
                "columns": list(display.columns),
                "rows": records,
                "page": page,
                "page_size": page_size,
                "total_rows": total_rows,
                "has_next": start + page_size < total_rows,
                "has_previous": page > 1,
            }
        )

    return {"kpis": kpis, "charts": charts, "tables": tables}
