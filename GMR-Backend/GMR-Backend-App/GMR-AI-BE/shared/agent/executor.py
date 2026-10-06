"""Plan -> numbers. Pure pandas.

This is the only module that produces figures. No LLM is involved, so the
arithmetic is reproducible: the same plan against the same file always yields
the same result.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from shared.profiler import SchemaProfile

AGG_FUNCS = {"sum": "sum", "mean": "mean", "max": "max", "min": "min", "count": "count"}


def _safe_number(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(num) or math.isinf(num):
        return 0.0
    return num


def format_number(value: float, unit: str | None = None) -> str:
    num = _safe_number(value)
    if num == int(num) and abs(num) < 1e15:
        text = f"{int(num):,}"
    else:
        text = f"{num:,.2f}"
    return f"{text} {unit}".strip() if unit else text


def apply_filters(df: pd.DataFrame, plan: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Apply equality and numeric/date filters. Returns the scoped frame plus a
    human-readable description of what was applied."""
    scoped = df
    described: list[str] = []

    for col, value in (plan.get("filters") or {}).items():
        if col not in scoped.columns or value is None:
            continue
        series = scoped[col]
        if isinstance(value, (list, tuple, set)):
            wanted = {str(v).strip().casefold() for v in value}
            mask = series.astype(str).str.strip().str.casefold().isin(wanted)
        elif pd.api.types.is_numeric_dtype(series):
            try:
                mask = series == float(value)
            except (TypeError, ValueError):
                mask = series.astype(str) == str(value)
        else:
            mask = series.astype(str).str.strip() == str(value).strip()
        scoped = scoped[mask]
        described.append(f"{col} = {value}")

    for vf in plan.get("value_filters") or []:
        col, op, value = vf.get("column"), vf.get("op"), vf.get("value")
        if col not in scoped.columns:
            continue
        series = pd.to_numeric(scoped[col], errors="coerce")
        if op == "between" and isinstance(value, (list, tuple)) and len(value) == 2:
            lo, hi = sorted((float(value[0]), float(value[1])))
            scoped = scoped[series.between(lo, hi)]
            described.append(f"{col} between {lo} and {hi}")
            continue
        ops = {
            ">=": series >= value,
            "<=": series <= value,
            ">": series > value,
            "<": series < value,
            "==": series == value,
            "!=": series != value,
        }
        if op in ops:
            scoped = scoped[ops[op]]
            described.append(f"{col} {op} {value}")

    return scoped, described


def execute(
    df: pd.DataFrame, plan: dict[str, Any], profile: SchemaProfile
) -> dict[str, Any]:
    """Run the plan and return a result bundle.

    Keys: ``result`` (DataFrame), ``scope_rows``, ``group_count``,
    ``filters_applied``, ``headline`` (label/value/column), ``warnings``.
    """
    warnings: list[str] = []
    scoped, filters_applied = apply_filters(df, plan)

    metrics = [m for m in plan.get("metrics") or [] if m in scoped.columns]
    group_by = [g for g in plan.get("group_by") or [] if g in scoped.columns]
    agg = AGG_FUNCS.get(plan.get("agg", "sum"), "sum")
    operation = plan.get("operation", "aggregate")

    if scoped.empty:
        return {
            "result": pd.DataFrame(),
            "scope_rows": 0,
            "group_count": 0,
            "filters_applied": filters_applied,
            "headline": None,
            "metrics": metrics,
            "group_by": group_by,
            "warnings": ["No rows match those filters."],
        }

    headline: dict[str, Any] | None = None

    # ---- detail: every column for a narrow, filtered set of rows -----------
    if operation == "detail":
        result = scoped.head(max(1, min(int(plan.get("limit") or 20), 200)))
        return {
            "result": result,
            "scope_rows": int(len(scoped)),
            "group_count": 0,
            "filters_applied": filters_applied,
            "headline": None,
            "metrics": metrics,
            "group_by": group_by,
            "warnings": warnings,
        }

    # ---- plain row listing (no measure available/needed) -------------------
    if operation == "list" and not metrics:
        limit = max(1, min(int(plan.get("limit") or 200), 1000))
        if group_by:
            columns = scoped[group_by]
            # Two or more named columns is a genuine "mapping between X and Y"
            # question (e.g. "the mapping between IO number and unit"): the
            # relationship is the answer, and a raw file can repeat the same
            # pair thousands of times, so collapsing to the distinct
            # combinations is the whole point.
            #
            # A SINGLE named column ("show me all project name") is different:
            # every row is a real record, so it keeps its own row even when
            # two records happen to share the same text in that one column --
            # two different projects can share a display name while
            # differing in IO number, cost, revenue... Deduplicating there
            # silently discards one of those two records entirely. Only
            # collapse a single column when the question explicitly asked for
            # unique/distinct values (plan["distinct_only"]).
            if len(group_by) > 1 or plan.get("distinct_only"):
                result = columns.drop_duplicates().head(limit)
            else:
                result = columns.head(limit)
        else:
            result = scoped.head(limit)
        # Compute true group_count (don't use the preview-limited `result` length).
        if group_by:
            if len(group_by) > 1 or plan.get("distinct_only"):
                true_group_count = int(len(columns.drop_duplicates()))
            else:
                true_group_count = int(len(scoped))
        else:
            true_group_count = int(len(scoped))
        return {
            "result": result,
            "scope_rows": int(len(scoped)),
            "group_count": true_group_count,
            "filters_applied": filters_applied,
            "headline": None,
            "metrics": [],
            "group_by": group_by,
            "warnings": warnings,
        }

    # ---- distinct count ----------------------------------------------------
    if operation == "count_distinct":
        column = plan.get("distinct_column")
        if column in scoped.columns:
            distinct = int(scoped[column].astype(str).str.strip().replace("", pd.NA).nunique())
            label = f"Distinct {profile.label(column)}"
            return {
                "result": pd.DataFrame([{"distinct_count": distinct}]),
                "scope_rows": int(len(scoped)),
                "group_count": 0,
                "filters_applied": filters_applied,
                "headline": {
                    "label": label,
                    "value": float(distinct),
                    "column": "distinct_count",
                    "unit": None,
                },
                "metrics": ["distinct_count"],
                "group_by": [],
                "warnings": warnings,
            }
        warnings.append("No column was identified for the distinct count.")

    # ---- count -------------------------------------------------------------
    if operation == "count" or (agg == "count" and not metrics):
        if group_by:
            result = (
                scoped.groupby(group_by, dropna=False)
                .size()
                .reset_index(name="record_count")
            )
            result = result.sort_values(
                "record_count", ascending=(plan.get("sort_order") == "asc")
            )
            limit = max(1, min(int(plan.get("limit") or 25), 500))
            result = result.head(limit)
            if not result.empty:
                top = result.iloc[0]
                headline = {
                    "label": " / ".join(str(top[g]) for g in group_by),
                    "value": _safe_number(top["record_count"]),
                    "column": "record_count",
                    "unit": None,
                }
            return {
                "result": result,
                "scope_rows": int(len(scoped)),
                "group_count": int(scoped.groupby(group_by, dropna=False).ngroups),
                "filters_applied": filters_applied,
                "headline": headline,
                "metrics": ["record_count"],
                "group_by": group_by,
                "warnings": warnings,
            }
        total = int(len(scoped))
        return {
            "result": pd.DataFrame([{"record_count": total}]),
            "scope_rows": total,
            "group_count": 0,
            "filters_applied": filters_applied,
            "headline": {
                "label": "Record count",
                "value": float(total),
                "column": "record_count",
                "unit": None,
            },
            "metrics": ["record_count"],
            "group_by": [],
            "warnings": warnings,
        }

    if not metrics:
        default = profile.default_measure()
        if default and default in scoped.columns:
            metrics = [default]
            warnings.append(f"No measure named in the question; used {default}.")
        else:
            return {
                "result": pd.DataFrame(),
                "scope_rows": int(len(scoped)),
                "group_count": 0,
                "filters_applied": filters_applied,
                "headline": None,
                "metrics": [],
                "group_by": group_by,
                "warnings": ["This file has no numeric column to measure."],
            }

    unit = profile.unit_for(metrics[0])

    # ---- grouped ranking / breakdown --------------------------------------
    if group_by:
        grouped = scoped.groupby(group_by, dropna=False)[metrics].agg(agg).reset_index()
        group_count = int(len(grouped))

        sort_by = plan.get("sort_by")
        if sort_by not in grouped.columns:
            sort_by = metrics[0]
        ascending = plan.get("sort_order") == "asc"
        grouped = grouped.sort_values(sort_by, ascending=ascending, kind="mergesort")

        limit = max(1, min(int(plan.get("limit") or 10), 500))
        result = grouped.head(limit)

        if not result.empty:
            top = result.iloc[0]
            headline = {
                "label": " / ".join(str(top[g]) for g in group_by),
                "value": _safe_number(top[sort_by]),
                "column": sort_by,
                "unit": profile.unit_for(sort_by) or unit,
            }
        return {
            "result": result,
            "scope_rows": int(len(scoped)),
            "group_count": group_count,
            "filters_applied": filters_applied,
            "headline": headline,
            "metrics": metrics,
            "group_by": group_by,
            "warnings": warnings,
        }

    # ---- single aggregate --------------------------------------------------
    values = {m: _safe_number(getattr(scoped[m], agg)()) for m in metrics}
    result = pd.DataFrame([values])
    primary = metrics[0]
    headline = {
        "label": profile.label(primary),
        "value": values[primary],
        "column": primary,
        "unit": unit,
    }
    return {
        "result": result,
        "scope_rows": int(len(scoped)),
        "group_count": 0,
        "filters_applied": filters_applied,
        "headline": headline,
        "metrics": metrics,
        "group_by": [],
        "warnings": warnings,
    }
