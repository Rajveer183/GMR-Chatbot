"""Plan -> numbers, for Athena -- the Athena analogue of backend/agent/
sql_executor.py. Returns the exact same `result_bundle` dict shape that
module returns (same keys, same headline shape), which is what lets
backend/agent/shape.py and narrator.py be reused UNCHANGED for these
GMR agents (see gmr_agents/graph.py) -- neither module cares which engine
or which physical database produced the numbers.

One deliberate difference from sql_executor.py, driven by Athena billing by
bytes scanned rather than being a free local query: that module always runs
two extra queries (a scope-rows count, a group-count) alongside the main
one, because a local SQLite scan costs nothing extra. Here, both extra
queries are SKIPPED unless the main query actually needs them (see
_needs_scope_check/_needs_group_count below) -- on the large tables this
data lake actually has, running three full scans per question instead of
one to two is a real, avoidable cost, not just a style choice.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import sqlglot
from sqlglot import exp

from gmr_agents.schema_catalog import AthenaCatalog

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "db_connection") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "db_connection"))

log = logging.getLogger(__name__)

DIALECT = "presto"


def _run_sql(sql: str, database: str | None, engine: str) -> pd.DataFrame:
    """Dispatches to the correct connector -- the one place execute_sql
    (and its own scope-rows/group-count follow-up queries) needs to know
    which physical engine a validated query targets. `engine` comes from
    gmr_agents/athena_guard.py::check_sql's own table-lookup, not guessed
    from the SQL text -- that guard already verified every table in this
    query is the SAME engine before this ever runs."""
    if engine == "postgres":
        from postgres import get_connection  # local import: db_connection/ added to sys.path above
        conn = get_connection()
        try:
            return pd.read_sql_query(sql, conn)
        finally:
            conn.close()
    from athena import run_query  # local import: db_connection/ added to sys.path above
    return run_query(sql, database=database)


# Keyword-sniffed rather than exception-type-matched on purpose: psycopg2's
# OperationalError covers both a connection failure AND some server-side
# errors, and boto3/Athena's own connectivity exceptions aren't imported
# here at all (this module never imports botocore directly) -- checking the
# message text works for both connectors without needing either's exception
# hierarchy, and every phrase below was confirmed to actually appear in a
# real driver's error message for exactly this class of failure.
_CONNECTIVITY_ERROR_HINTS = (
    "timed out", "timeout", "could not connect", "connection refused",
    "connection reset", "server closed the connection", "network is unreachable",
    "endpoint connection error", "name or service not known", "temporary failure in name resolution",
)


def _is_connectivity_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(hint in text for hint in _CONNECTIVITY_ERROR_HINTS)


def _safe_number(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(num) or math.isinf(num):
        return 0.0
    return num


def _looks_numeric(value: Any) -> bool:
    """Same rule as sql_executor.py's own _looks_numeric -- None/NaN counts
    as numeric (a real zero from an aggregate over zero rows), only a
    genuinely non-null non-numeric value is rejected."""
    if value is None:
        return True
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return True if math.isnan(num) else not math.isinf(num)


def _has_aggregate(parsed: exp.Select) -> bool:
    return any(
        next(parsed.find_all(cls), None) is not None
        for cls in (exp.Sum, exp.Avg, exp.Max, exp.Min, exp.Count)
    )


def _strip_limit(parsed: exp.Select) -> exp.Select:
    copy = parsed.copy()
    copy.set("limit", None)
    return copy


def _scope_count_sql(parsed: exp.Select, dialect: str) -> str:
    scoped = exp.Select(expressions=[exp.alias_(exp.Count(this=exp.Star()), "n")])
    scoped.set("from_", parsed.args.get("from_"))
    scoped.set("joins", parsed.args.get("joins"))
    scoped.set("where", parsed.args.get("where"))
    return scoped.sql(dialect=dialect)


def _group_count_sql(parsed: exp.Select, dialect: str) -> str:
    unlimited = _strip_limit(parsed)
    return f"SELECT COUNT(*) AS n FROM ({unlimited.sql(dialect=dialect)}) AS wrapped"


def _describe_filters(structured: dict) -> list[str]:
    described = []
    for f in structured.get("filters") or []:
        op = f.get("op", "=")
        described.append(f'{f.get("table")}.{f.get("column")} {op} {f.get("value")}')
    for j in structured.get("joins") or []:
        described.append(
            f'{j.get("left_table")}.{j.get("left_column")} = '
            f'{j.get("right_table")}.{j.get("right_column")} ({j.get("type", "inner")} join)'
        )
    return described


def _column_meta(catalog: AthenaCatalog, table_name: str | None, column_name: str | None):
    if not table_name or not column_name:
        return None
    table = catalog.get_table(table_name)
    if table is None:
        return None
    return next((c for c in table.columns if c.column_name == column_name), None)


def build_profile_for_plan(plan: dict, catalog: AthenaCatalog):
    """A backend.profiler.SchemaProfile keyed by the SQL result's own
    output aliases -- same purpose and shape as sql_executor.py's own
    build_profile_for_plan, reused so backend/agent/shape.py's `.label()`/
    `.unit_for()` calls work identically regardless of engine."""
    from shared.profiler import ColumnProfile, SchemaProfile

    columns: list[ColumnProfile] = []
    seen: set[str] = set()
    for m in plan.get("metrics") or []:
        alias = m.get("alias")
        if not alias or alias in seen:
            continue
        seen.add(alias)
        col = _column_meta(catalog, m.get("source_table"), m.get("source_column"))
        header_label = col.header_label if col else str(alias).replace("_", " ").title()
        columns.append(ColumnProfile(
            name=alias, header_label=header_label, role="measure",
            dtype=col.sql_type if col else "double", distinct_count=0, null_fraction=0.0,
            sample_values=[],
        ))
    for g in plan.get("group_by") or []:
        alias = g.get("alias")
        if not alias or alias in seen:
            continue
        seen.add(alias)
        col = _column_meta(catalog, g.get("source_table"), g.get("source_column"))
        columns.append(ColumnProfile(
            name=alias, header_label=col.header_label if col else str(alias).replace("_", " ").title(),
            role=col.role if col else "dimension", dtype=col.sql_type if col else "varchar",
            distinct_count=0, null_fraction=0.0, sample_values=[],
        ))
    return SchemaProfile(source_file=", ".join(plan.get("tables") or []), sheet_name="", row_count=0, columns=columns)


def execute_sql(plan: dict, catalog: AthenaCatalog) -> dict[str, Any]:
    """`plan` is the validated structured response from gmr_agents/
    sql_planner.py. Returns the same result_bundle shape as backend/agent/
    executor.py::execute() / sql_executor.py::execute_sql()."""
    sql = plan["sql"]
    database = plan.get("database")
    engine = plan.get("data_engine") or "athena"
    dialect = "postgres" if engine == "postgres" else DIALECT
    metrics = [m["alias"] for m in plan.get("metrics") or []]
    group_by = [g["alias"] for g in plan.get("group_by") or []]
    headline_alias = plan.get("headline_alias")
    warnings: list[str] = []

    try:
        result = _run_sql(sql, database, engine)
    except Exception as exc:
        log.warning("%s execution failed for plan %r: %s", engine, sql, exc)
        if _is_connectivity_error(exc):
            # A connection timeout/refusal/reset is NOT the same failure as
            # a bad column or a genuinely empty result -- confirmed live:
            # this used to return the exact same generic "couldn't be run
            # as written" message for both, misleading a user into
            # thinking their QUESTION was wrong when the real issue was
            # the RDS/Athena endpoint being unreachable. "execution_error"
            # also tells node_execute's own zero-rows retry (graph.py) not
            # to bother -- retrying a fundamentally unreachable connection
            # with a different SQL plan can only fail the same way again,
            # burning an extra LLM call and ~20s for nothing (observed
            # directly: it did exactly this before this flag existed).
            warning = (
                f"The {engine} data source is temporarily unreachable (a connection problem, "
                f"not an issue with your question) -- please try again in a moment."
            )
        else:
            warning = ("This question couldn't be run against the data as written. "
                       "Try rephrasing it, or naming a specific column or table.")
        return {
            "result": pd.DataFrame(), "scope_rows": 0, "group_count": 0,
            "filters_applied": _describe_filters(plan), "headline": None,
            "metrics": metrics, "group_by": group_by,
            "warnings": [warning], "execution_error": True,
        }

    parsed = sqlglot.parse_one(sql, dialect=dialect)
    aggregated = _has_aggregate(parsed)

    scope_rows = len(result)
    if aggregated:
        # Only pay for this extra scan when it's actually needed to tell
        # "a real aggregate over zero rows" apart from "rows found" -- see
        # module docstring.
        try:
            scope_df = _run_sql(_scope_count_sql(parsed, dialect), database, engine)
            scope_rows = int(scope_df.iloc[0]["n"])
        except Exception as exc:
            log.warning("scope_rows query failed for plan %r: %s", sql, exc)
            scope_rows = len(result)

    group_count = len(result)
    if parsed.args.get("limit") is not None:
        try:
            group_df = _run_sql(_group_count_sql(parsed, dialect), database, engine)
            group_count = int(group_df.iloc[0]["n"])
        except Exception as exc:
            log.warning("group_count query failed for plan %r: %s", sql, exc)
            group_count = len(result)

    if result.empty:
        return {
            "result": result, "scope_rows": int(scope_rows), "group_count": 0,
            "filters_applied": _describe_filters(plan), "headline": None,
            "metrics": metrics, "group_by": group_by,
            "warnings": ["No rows match those filters."],
        }

    headline = None
    headline_metric = next((m for m in plan.get("metrics") or [] if m.get("alias") == headline_alias), None)
    if headline_metric is not None and headline_alias in result.columns and _looks_numeric(result.iloc[0][headline_alias]):
        top = result.iloc[0]
        if group_by:
            label = " / ".join(str(top[g]) for g in group_by if g in result.columns)
        else:
            label = headline_metric.get("source_column", headline_alias)
        headline = {"label": label, "value": _safe_number(top[headline_alias]), "column": headline_alias, "unit": None}

    if aggregated and scope_rows == 0:
        warnings = warnings + [
            "No rows match those filters -- the figure shown reflects zero matching records, not a computed total."
        ]

    return {
        "result": result, "scope_rows": int(scope_rows), "group_count": int(group_count),
        "filters_applied": _describe_filters(plan), "headline": headline,
        "metrics": metrics, "group_by": group_by, "warnings": warnings,
    }
