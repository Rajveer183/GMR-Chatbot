"""Validating LLM-generated Athena SQL before it is ever executed -- the
Athena analogue of backend/agent/sql_guard.py, adapted for two real
differences between this data source and the SQLite side:

1. Dialect: Athena's SQL is Presto/Trino, not SQLite -- sqlglot's "presto"
   dialect is used throughout (parsing, qualify(), and re-emitting SQL),
   and the case-insensitive-string-filter rewrite uses LOWER(...)=LOWER(...)
   rather than SQLite's `COLLATE NOCASE` (Presto has no direct equivalent).
2. Scale: these tables run 10-100M+ rows on a metered query engine (Athena
   bills by bytes scanned). backend/agent/sql_guard.py has no equivalent
   concept -- a local SQLite file has no scan cost -- so this adds a new
   rule (see _check_bounding_filter) requiring a date or geo-hierarchy
   filter before any aggregate over a table flagged TableMeta.is_large.

Every other rule (no writes, no SELECT *, every column aliased, unique
aliases, aggregate-role checking, undeclared-join rejection) is the direct
equivalent of sql_guard.py's own rule, checked the same way: against the
real parsed SQL AST, never against the LLM's own structured description of
what it did.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

from gmr_agents.schema_catalog import AthenaCatalog

DIALECT = "presto"

_FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
    exp.Command,
)

_AGG_ROLE_RULES = (
    (exp.Sum, {"measure"}),
    (exp.Avg, {"measure"}),
    (exp.Max, {"measure", "date"}),
    (exp.Min, {"measure", "date"}),
)

# Geo-hierarchy columns present (with varying coverage) across both domains'
# tables -- an equality filter on any of these, OR a comparison on a "date"-
# role column, counts as a bounding filter for the large-table rule below.
_GEO_BOUNDING_COLUMNS = {"zone", "circle", "division", "sub_division", "discom_code", "cluster"}


def _fail(reason: str) -> dict:
    return {
        "ok": False, "reason": reason, "verification_required": "normal", "normalized_sql": None,
        "data_engine": None, "implicit_all_time_scope": False,
    }


def _case_insensitive_string_filters(root: exp.Select, bool_columns: set[str]) -> exp.Select:
    """Same motivation as sql_guard.py's own version (a filter's literal
    case doesn't reliably match the source data's case), rewritten for
    Presto: wraps both sides of a string `=`/`!=` in LOWER(...) instead of
    appending `COLLATE NOCASE` (SQLite-only syntax, not valid Presto SQL).

    `bool_columns` (bare column names known to be boolean-typed among the
    tables this query references) are skipped -- verified live: a plan
    correctly comparing `is_non_sat_pending = 'True'` (valid Postgres --
    a string literal implicitly casts to boolean in a boolean comparison)
    got rewritten into `LOWER(is_non_sat_pending) = LOWER('True')`, which
    Postgres rejects outright ("function lower(boolean) does not exist")
    -- LOWER() requires an explicit text argument, and Postgres does NOT
    implicitly cast a boolean COLUMN to text as a function argument (only
    the literal, and only in the narrower context of a direct comparison).
    The original, unwrapped comparison already works correctly as-is, so
    for a boolean column this only needs to skip the rewrite, not replace
    it with anything."""
    for node in root.find_all((exp.EQ, exp.NEQ)):
        left, right = node.this, node.expression
        if isinstance(left, exp.Column) and left.name in bool_columns:
            continue
        if isinstance(right, exp.Column) and right.name in bool_columns:
            continue
        if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
            node.set("this", exp.Lower(this=left.copy()))
            node.set("expression", exp.Lower(this=right.copy()))
        elif isinstance(right, exp.Column) and isinstance(left, exp.Literal) and left.is_string:
            node.set("this", exp.Lower(this=left.copy()))
            node.set("expression", exp.Lower(this=right.copy()))
    return root


def _resolver(alias_map: dict[str, str], tables_meta: dict[str, object]):
    def resolve(col: exp.Column) -> tuple[str, str] | None:
        table = alias_map.get(col.table, col.table)
        table = table.lower() if table else table
        if table not in tables_meta:
            return None
        return table, col.name
    return resolve


def _check_bounding_filter(qualified: exp.Select, referenced_tables: set[str], tables_meta: dict, resolve) -> str | None:
    """Returns a failure reason, or None if every LARGE table touched by an
    aggregate has a qualifying bounding filter. Checked independently of
    the dimension_name-pinning rule on the SQLite side (a different table
    shape, a different reason to require a filter) -- this is purely about
    Athena scan cost/latency, not correctness."""
    has_aggregate = any(
        next(qualified.find_all(cls), None) is not None
        for cls in (exp.Sum, exp.Avg, exp.Max, exp.Min, exp.Count)
    )
    if not has_aggregate:
        return None

    large_tables = {name for name in referenced_tables if tables_meta[name].is_large}
    if not large_tables:
        return None

    # A table joined to any other referenced table is exempt from needing
    # its OWN direct bounding filter -- the join's equality condition
    # already narrows it to matching rows (e.g. a large dim_meter joined by
    # meter_no to an already date-filtered billing table never scans
    # dim_meter unfiltered in practice). Still requires the OTHER table in
    # that join to itself be safely scannable -- a two-large-table join
    # with NEITHER side filtered nor any third anchor is exactly the
    # unbounded case this rule exists to catch, so it's still rejected below
    # if nothing in the whole query ends up filtered at all.
    joined_tables: set[str] = set()
    for join in qualified.args.get("joins") or []:
        on = join.args.get("on")
        if on is None:
            continue
        for eq in on.find_all(exp.EQ):
            left, right = resolve(eq.this) if isinstance(eq.this, exp.Column) else None, \
                          resolve(eq.expression) if isinstance(eq.expression, exp.Column) else None
            if left and right:
                joined_tables.add(left[0])
                joined_tables.add(right[0])

    # Only the WHERE clause is checked here -- a JOIN's own ON condition is
    # a column-to-column equality (handled separately above, via
    # joined_tables), not a comparison against a fixed value, so it proves
    # nothing about scan cost on its own and is deliberately excluded from
    # this check to avoid a false "bounded" verdict from an ordinary
    # zone-to-zone join condition.
    where = qualified.args.get("where")

    # A column merely being MENTIONED in the WHERE clause proves nothing
    # about scan cost -- "zone IS NOT NULL" or "zone != 'x'" references
    # `zone` but narrows nothing close to the way "zone = 'x'" does.
    # Verified this distinction matters directly: a query using exactly
    # that shape passed an earlier version of this check (which scanned
    # for ANY Column reference anywhere in the condition tree) and then
    # ran an unfiltered COUNT(*) over the full unified_installations
    # table. Only counted as bounding now: a real narrowing comparison
    # against a LITERAL -- equality, IN, BETWEEN, or a range comparison
    # (>, >=, <, <=) -- never a comparison between two columns (that's a
    # join-shaped condition, not a value pin).
    _NARROWING_NODES = (exp.EQ, exp.In, exp.Between, exp.GT, exp.GTE, exp.LT, exp.LTE)
    bounded_tables: set[str] = set()
    any_direct_filter = False
    if where is not None:
        for node in where.find_all(_NARROWING_NODES):
            if isinstance(node, exp.In):
                operands = [node.this, *(node.args.get("expressions") or [])]
            elif isinstance(node, exp.Between):
                operands = [node.this, node.args.get("low"), node.args.get("high")]
            else:  # EQ, GT, GTE, LT, LTE all have this/expression
                operands = [node.this, node.args.get("expression")]
            def _is_literal_ish(o: exp.Expression | None) -> bool:
                # A date literal comes back from qualify() wrapped as
                # CAST('2026-06-01' AS DATE), not a bare Literal -- verified
                # directly (BETWEEN DATE '...' AND DATE '...' was being
                # rejected as "not a value pin" before this check unwrapped
                # the cast).
                return isinstance(o, exp.Literal) or (isinstance(o, exp.Cast) and isinstance(o.this, exp.Literal))

            cols = [o for o in operands if isinstance(o, exp.Column)]
            literals = [o for o in operands if _is_literal_ish(o)]
            if not cols or not literals:
                continue  # column-to-column (or otherwise non-literal) comparison -- not a value pin
            for col in cols:
                resolved = resolve(col)
                if resolved is None:
                    continue
                table, column = resolved
                col_meta = next((c for c in tables_meta[table].columns if c.column_name == column), None)
                if col_meta and (col_meta.role == "date" or column in _GEO_BOUNDING_COLUMNS):
                    bounded_tables.add(table)
                    any_direct_filter = True

    if joined_tables and any_direct_filter:
        # At least one table in the join graph is directly bounded -- treat
        # every table it's joined to as covered too (see comment above).
        bounded_tables |= joined_tables

    unbounded = sorted(large_tables - bounded_tables)
    if unbounded:
        return (
            f'{", ".join(unbounded)} {"is a large table" if len(unbounded) == 1 else "are large tables"} '
            f"(500K+ rows) with no bounding filter -- an aggregate over "
            f"{'it' if len(unbounded) == 1 else 'them'} with no WHERE/JOIN-ON filter on a date "
            f"column or a geo-hierarchy column ({', '.join(sorted(_GEO_BOUNDING_COLUMNS))}) would "
            f"scan the whole table. Add a date range or a zone/circle/division filter."
        )
    return None


def _detect_implicit_all_time_scope(qualified: exp.Select, referenced_tables: set[str], tables_meta: dict, resolve) -> bool:
    """True when the query aggregates (SUM/AVG/MAX/MIN/COUNT) over a table
    that HAS a date-role column, but that column is neither in GROUP BY nor
    pinned by a direct WHERE filter -- meaning the aggregate silently spans
    every recorded date for that table, not just one period.

    NOT a rejection -- verified live that this is often a perfectly
    legitimate, reliable way to answer a no-date ranking/single_value
    question (e.g. "which feeder has the worst SAIFI" -> MAX(saifi) GROUP
    BY feeder_code across every recorded date, naming that feeder's
    all-time peak). An earlier version of this rule REJECTED this shape,
    on the wrong assumption that it was an unaggregated arbitrary-row pick;
    it isn't, so this only flags it for narrator.py to disclose the
    "across all recorded dates" scope explicitly, never to block the
    query."""
    has_aggregate = any(
        next(qualified.find_all(cls), None) is not None
        for cls in (exp.Sum, exp.Avg, exp.Max, exp.Min, exp.Count)
    )
    if not has_aggregate:
        return False

    group = qualified.args.get("group")
    grouped_cols: set[str] = set()
    for c in (group.expressions if group else []):
        if isinstance(c, exp.Column):
            resolved = resolve(c)
            if resolved:
                grouped_cols.add(resolved[1])

    where = qualified.args.get("where")
    _NARROWING_NODES = (exp.EQ, exp.In, exp.Between, exp.GT, exp.GTE, exp.LT, exp.LTE)
    filtered_cols: set[tuple[str, str]] = set()
    if where is not None:
        for node in where.find_all(_NARROWING_NODES):
            for col in node.find_all(exp.Column):
                resolved = resolve(col)
                if resolved:
                    filtered_cols.add(resolved)

    for table in referenced_tables:
        meta = tables_meta.get(table)
        if meta is None:
            continue
        for c in meta.columns:
            if c.role == "date" and c.column_name not in grouped_cols and (table, c.column_name) not in filtered_cols:
                return True
    return False


def check_sql(sql: str, catalog: AthenaCatalog) -> dict:
    """Returns {"ok": bool, "reason": str|None, "verification_required":
    "normal"|"strict", "normalized_sql": str|None, "data_engine": "athena"|
    "postgres"|None} -- same shape as backend/agent/sql_guard.py::check_sql,
    plus "data_engine" so the caller (gmr_agents/athena_executor.py) knows
    which connector to run the validated SQL through -- named "data_engine",
    not "engine", to avoid colliding with the unrelated plan["engine"]="sql"
    field (backend/agent/graph.py's "sql" vs "pandas" planner choice).
    "strict" here means the
    query used an UNVERIFIED declared join (see schema_catalog.py's module
    docstring point 2 -- every join candidate here is unverified, so any
    query with a join always comes back "strict")."""
    stripped = sql.strip()
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()
    if ";" in stripped:
        return _fail("Only a single statement is allowed.")

    # Parsed once with the "presto" dialect regardless of the query's real
    # target engine -- standard SELECT/JOIN/WHERE/GROUP BY/aggregate syntax
    # parses identically either way; only the FINAL re-emission below (once
    # the engine is known) uses that engine's own dialect, so the SQL text
    # actually sent to Postgres is Postgres-flavored.
    try:
        statements = sqlglot.parse(stripped, dialect=DIALECT)
    except Exception as exc:
        return _fail(f"Could not parse SQL: {exc}")

    if len(statements) != 1 or statements[0] is None:
        return _fail("Only a single SELECT statement is allowed.")
    root = statements[0]
    if not isinstance(root, exp.Select):
        return _fail(f"Only SELECT is allowed (got {type(root).__name__}).")

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return _fail(f"Disallowed statement type: {type(node).__name__}.")

    if any(isinstance(e, exp.Star) for e in root.expressions):
        return _fail("SELECT * is not allowed -- every column must be explicitly named with an alias.")
    if not all(isinstance(e, exp.Alias) for e in root.expressions):
        return _fail("Every selected expression must have an explicit AS alias.")

    seen_aliases: set[str] = set()
    for e in root.expressions:
        alias = e.alias_or_name
        if alias in seen_aliases:
            return _fail(f'Alias "{alias}" is used for more than one selected column -- every alias must be unique.')
        seen_aliases.add(alias)

    tables_meta = {t.table_name: t for t in catalog.list_tables()}
    schema = {name: {c.column_name: c.sql_type for c in t.columns} for name, t in tables_meta.items()}

    referenced_names = {t.name.lower() for t in root.find_all(exp.Table)}
    referenced_engines = {tables_meta[n].engine for n in referenced_names if n in tables_meta}
    if len(referenced_engines) > 1:
        return _fail(
            "This query references tables from more than one engine "
            f"({', '.join(sorted(referenced_engines))}) -- a single query cannot span both. "
            "Pick tables from only ONE engine, or answer this as two separate questions."
        )
    engine = next(iter(referenced_engines), "athena")
    emit_dialect = "postgres" if engine == "postgres" else DIALECT

    referenced_tables = referenced_names
    unknown_tables = referenced_tables - set(schema)
    if unknown_tables:
        return _fail(f"Unknown table(s): {', '.join(sorted(unknown_tables))}.")

    try:
        qualified = qualify(root.copy(), schema=schema, dialect=DIALECT)
    except Exception as exc:
        return _fail(f"Unknown or ambiguous column reference: {exc}")

    alias_map = {t.alias_or_name: t.name for t in qualified.find_all(exp.Table)}
    resolve = _resolver(alias_map, tables_meta)

    for agg_cls, allowed_roles in _AGG_ROLE_RULES:
        for node in qualified.find_all(agg_cls):
            for col in node.find_all(exp.Column):
                resolved = resolve(col)
                if resolved is None:
                    continue
                table, column = resolved
                col_meta = next((c for c in tables_meta[table].columns if c.column_name == column), None)
                if col_meta and col_meta.role not in allowed_roles:
                    return _fail(
                        f'"{table}.{column}" is a {col_meta.role} column, not a numeric '
                        f"quantity -- it cannot be used inside {agg_cls.__name__.upper()}()."
                    )

    bounding_reason = _check_bounding_filter(qualified, referenced_tables, tables_meta, resolve)
    if bounding_reason:
        return _fail(bounding_reason)

    known_pairs: dict[tuple[str, str, str, str], bool] = {}
    for jc in catalog.all_join_candidates():
        forward = (jc.left_table, jc.left_column, jc.right_table, jc.right_column)
        backward = (jc.right_table, jc.right_column, jc.left_table, jc.left_column)
        known_pairs[forward] = jc.is_reliable
        known_pairs[backward] = jc.is_reliable

    verification_required = "normal"
    for join in qualified.args.get("joins") or []:
        on = join.args.get("on")
        pairs: list[tuple[str, str, str, str]] = []
        if on is not None:
            for eq in on.find_all(exp.EQ):
                left, right = eq.this, eq.expression
                if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                    left_resolved, right_resolved = resolve(left), resolve(right)
                    if left_resolved and right_resolved:
                        pairs.append((*left_resolved, *right_resolved))
        if not pairs:
            return _fail("Every JOIN must have an explicit equality ON condition between two known columns.")
        for pair in pairs:
            if pair not in known_pairs:
                return _fail(
                    f'No known relationship between "{pair[0]}.{pair[1]}" and '
                    f'"{pair[2]}.{pair[3]}" -- this join was not declared as a candidate and cannot be trusted.'
                )
            # Every declared candidate here is unverified (schema_catalog.py
            # never checked real value overlap) -- ANY join always forces
            # strict verification, unlike the SQLite guard where a verified
            # candidate can stay "normal".
            verification_required = "strict"

    bool_columns = {
        c.column_name for name in referenced_tables if name in tables_meta
        for c in tables_meta[name].columns if c.sql_type.lower() == "boolean"
    }
    normalized = _case_insensitive_string_filters(root, bool_columns).sql(dialect=emit_dialect)
    implicit_all_time_scope = _detect_implicit_all_time_scope(qualified, referenced_tables, tables_meta, resolve)
    return {
        "ok": True, "reason": None, "verification_required": verification_required,
        "normalized_sql": normalized, "data_engine": engine,
        "implicit_all_time_scope": implicit_all_time_scope,
    }
