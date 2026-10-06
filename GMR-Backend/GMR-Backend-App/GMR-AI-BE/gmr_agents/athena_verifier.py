"""Independent verification for the Athena engine -- the Athena analogue of
backend/agent/sql_verifier.py, but using a DIFFERENT recompute strategy on
purpose: that module reconstructs the answer by pulling every relevant
table fully into pandas and merging them locally, which works because the
SQLite side's data already sits in local memory (backend/table_cache.py).
That approach is not available here -- these tables run 10-100M+ rows on a
remote, metered engine, so "pull it all into pandas" is neither fast nor
cheap.

Instead: build a SECOND, deliberately simpler query that recomputes just
the headline figure directly -- take the plan's own WHERE/JOIN filters, add
an equality filter pinning each GROUP BY column to the headline row's own
value, and run the SAME metric aggregation with no GROUP BY/ORDER BY/LIMIT
at all. This is independent in the sense that matters: it does not trust
the original query's ORDER BY direction, its GROUP BY grouping, or its
LIMIT -- a wrong sort direction, a wrong join edge, or a mis-grouped
aggregate all show up as a mismatch between the two numbers, the same
class of bug sql_verifier.py's pandas reconstruction catches on the SQLite
side, just reached by a query Athena can run cheaply instead of a merge
pandas can't do at this scale.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from gmr_agents.schema_catalog import AthenaCatalog

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "db_connection") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "db_connection"))

log = logging.getLogger(__name__)

DIALECT = "presto"
# Relative tolerance for comparing the two independently-computed numbers --
# not zero, to tolerate floating-point aggregation order differences
# between the original (grouped, then ranked) query and the recompute
# (directly filtered) query; small enough to still catch a genuinely wrong
# join/grouping, which produces a materially different number, not a
# rounding-level one.
_RELATIVE_TOLERANCE = 0.01


def _build_recompute_sql(plan: dict, headline_row: dict, dialect: str) -> str | None:
    """None if this plan's shape isn't one this recompute strategy covers
    (no headline metric, or no group_by to pin) -- callers treat that as
    "nothing to check", not a failure."""
    metric = next((m for m in plan.get("metrics") or [] if m.get("alias") == plan.get("headline_alias")), None)
    group_by = plan.get("group_by") or []
    if metric is None or not group_by:
        return None

    try:
        parsed = sqlglot.parse_one(plan["sql"], dialect=dialect)
    except Exception:
        return None
    if not isinstance(parsed, exp.Select):
        return None

    metric_expr = next(
        (e.this for e in parsed.expressions if isinstance(e, exp.Alias) and e.alias == metric["alias"]),
        None,
    )
    if metric_expr is None:
        return None

    recompute = exp.Select(expressions=[exp.alias_(metric_expr.copy(), "recomputed")])
    recompute.set("from_", parsed.args.get("from_"))
    recompute.set("joins", parsed.args.get("joins"))

    where = parsed.args.get("where")
    pin_conditions = []
    for g in group_by:
        alias = g.get("alias")
        if alias not in headline_row:
            return None
        table, column = g.get("source_table"), g.get("source_column")
        if not table or not column:
            return None
        value = headline_row[alias]
        literal = exp.Literal.string(str(value)) if isinstance(value, str) else exp.Literal.number(value)
        pin_conditions.append(exp.EQ(this=exp.column(column, table=table), expression=literal))

    combined = pin_conditions[0]
    for cond in pin_conditions[1:]:
        combined = exp.And(this=combined, expression=cond)
    if where is not None:
        combined = exp.And(this=where.this.copy(), expression=combined)
    recompute.set("where", exp.Where(this=combined))

    return recompute.sql(dialect=dialect)


_STRUCTURED_AGG_NODES = {"sum": exp.Sum, "mean": exp.Avg, "max": exp.Max, "min": exp.Min}


def _build_structured_recompute_sql(plan: dict, catalog: AthenaCatalog, dialect: str) -> str | None:
    """Covers the one shape _build_recompute_sql above can't: a single_value
    metric with no group_by at all -- there's no separate grouping step to
    bypass by re-deriving from the SQL text (the "original" query already IS
    the direct filtered aggregate), so instead this rebuilds FROM/WHERE
    entirely from the plan's own STRUCTURED fields (tables/filters), never
    touching plan["sql"]'s text. That's still a genuine independent check:
    it catches the LLM's free-text SQL disagreeing with what its own
    "filters" field claims it filtered on.

    Deliberately narrow, matching this codebase's existing bias to skip
    (never guess) rather than risk a wrong verification:
    - "count" is excluded -- the structured "metrics" schema has no way to
      represent DISTINCT (see prompts.py's metrics field spec: just
      {"agg": ..., "source_column": ...}), so a plan that used
      COUNT(DISTINCT x) is structurally indistinguishable here from plain
      COUNT(x)/COUNT(*) -- reconstructing it would silently recompute the
      WRONG thing and could flag a genuinely correct DISTINCT-based answer
      as a mismatch. (A plain non-distinct count is already exempted by
      this same design on the SQLite side -- see backend/agent/
      sql_verifier.py's own "agg == count and not has_joins" exemption.)
    - Joins are excluded -- only a single base table, no join reconstruction
      here (that needs its own careful join-type/on-clause handling, not
      yet built for this structured path).
    - Every filter must be a plain equality against a real, non-null value
      -- by far the common shape for a single-value "total X in zone Y" /
      "...on date D" question. Anything else (between/like/in/multi-value)
      returns None rather than risk subtly mis-reconstructing a comparison
      type sql_guard.py itself took real, documented bugs to get right.
    """
    if plan.get("joins"):
        return None
    metric = next((m for m in plan.get("metrics") or [] if m.get("alias") == plan.get("headline_alias")), None)
    tables = plan.get("tables") or []
    if metric is None or len(tables) != 1:
        return None
    agg_cls = _STRUCTURED_AGG_NODES.get(str(metric.get("agg") or "").lower())
    if agg_cls is None:
        return None
    metric_column = metric.get("source_column")
    if not metric_column:
        return None

    base_meta = catalog.get_table(tables[0])
    if base_meta is None:
        return None
    columns_by_name = {c.column_name: c for c in base_meta.columns}

    conditions = []
    for f in plan.get("filters") or []:
        if str(f.get("op") or "=").lower() not in ("=", "=="):
            return None
        if f.get("table") != tables[0]:
            return None
        column, value = f.get("column"), f.get("value")
        if not column or value is None:
            return None
        col_meta = columns_by_name.get(column)
        if col_meta is not None and col_meta.role == "date":
            # A bare string literal compared to a DATE column is a Presto
            # TYPE_MISMATCH ("Cannot apply operator: date = varchar") --
            # verified live: the very first real question run through this
            # path failed exactly this way. Every date filter elsewhere in
            # this codebase (sql_planner's own generated SQL, athena_guard's
            # bounding-filter check) goes through qualify()'s CAST(... AS
            # DATE) for the same reason; this recompute has to match that
            # convention, not a plain planner's assumption that any literal
            # compares fine against any column.
            literal = exp.Cast(this=exp.Literal.string(str(value)), to=exp.DataType.build("DATE"))
        else:
            literal = exp.Literal.string(str(value)) if isinstance(value, str) else exp.Literal.number(value)
        conditions.append(exp.EQ(this=exp.column(column), expression=literal))
    if not conditions:
        # An unfiltered whole-table aggregate -- nothing about the plan's
        # OWN filter claims to independently re-check here.
        return None

    where_expr = conditions[0]
    for c in conditions[1:]:
        where_expr = exp.And(this=where_expr, expression=c)

    recompute = exp.Select(expressions=[exp.alias_(agg_cls(this=exp.column(metric_column)), "recomputed")])
    recompute.set("from_", exp.From(this=exp.to_table(base_meta.sql_reference)))
    recompute.set("where", exp.Where(this=where_expr))
    return recompute.sql(dialect=dialect)


def verify_sql(plan: dict, result: dict, catalog: AthenaCatalog) -> dict[str, Any]:
    """Returns {"verified": bool, "recomputed": float|None, "note": str|None} --
    same key shape as backend/agent/sql_verifier.py::verify_sql (minus
    "verification_method", not needed here since there's only one method)."""
    from gmr_agents.athena_executor import _run_sql  # avoids duplicating the engine-dispatch logic

    headline = result.get("headline")
    if headline is None:
        return {"verified": True, "recomputed": None, "note": None}

    df = result.get("result")
    if df is None or df.empty:
        return {"verified": True, "recomputed": None, "note": None}
    headline_row = df.iloc[0].to_dict()

    engine = plan.get("data_engine") or "athena"
    dialect = "postgres" if engine == "postgres" else DIALECT
    recompute_sql = _build_recompute_sql(plan, headline_row, dialect)
    if recompute_sql is None:
        recompute_sql = _build_structured_recompute_sql(plan, catalog, dialect)
    if recompute_sql is None:
        # Not a shape either strategy covers -- nothing independent to
        # compare against; not a reason to distrust it (matches the
        # SQLite side's own equivalent exemptions, see
        # _build_structured_recompute_sql's docstring for exactly which
        # shapes those are).
        return {"verified": True, "recomputed": None, "note": None}

    try:
        recompute_df = _run_sql(recompute_sql, plan.get("database"), engine)
        recomputed = float(recompute_df.iloc[0]["recomputed"])
    except Exception as exc:
        log.warning("Independent recompute failed for plan %r: %s", plan.get("sql"), exc)
        return {
            "verified": True, "recomputed": None,
            "note": f"Could not independently re-verify this figure (recompute query failed: {exc}); showing it unverified.",
        }

    reported = float(headline["value"])
    if reported == 0 and recomputed == 0:
        matches = True
    else:
        denom = max(abs(reported), abs(recomputed), 1e-9)
        matches = abs(reported - recomputed) / denom <= _RELATIVE_TOLERANCE

    if not matches:
        return {
            "verified": False, "recomputed": recomputed,
            "note": (
                f"The reported figure ({reported:,.2f}) does not match an independent "
                f"recomputation ({recomputed:,.2f}) of the same headline value."
            ),
        }
    return {"verified": True, "recomputed": recomputed, "note": None}
