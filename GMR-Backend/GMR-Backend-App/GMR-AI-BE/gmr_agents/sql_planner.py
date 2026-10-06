"""Question -> Athena SQL, validated -- the Athena analogue of backend/agent/
sql_planner.py, adapted for a domain-scoped catalog (gmr_agents/
schema_catalog.py) and Presto/Athena dialect (gmr_agents/athena_guard.py).

Only ever called with a domain already decided by gmr_agents/router.py --
this module has no opinion on MDM vs WFM, it just plans against whichever
AthenaCatalog it's given.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from shared import openai_llm
from gmr_agents import athena_guard, prompts
from gmr_agents.retrieval import retrieve_tables
from gmr_agents.schema_catalog import AthenaCatalog

log = logging.getLogger(__name__)

_VALID_ANSWER_KINDS = {
    "single_value", "ranking", "list_records", "detail_record", "comparison",
}
_RETRY_TEMPERATURE = 0.3  # see backend/agent/sql_planner.py's own comment: a retry at temp 0.0 tends to just repeat itself
_CARDINALITY_QUESTION_RE = re.compile(r"\bhow many\b", re.IGNORECASE)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _clean_sql(raw_sql: Any) -> str:
    """Strips ANSI/terminal escape codes and other non-printable control
    characters from the LLM's raw "sql" string before it ever reaches
    sqlglot. Observed live: the model occasionally emits a literal
    underline escape sequence around a hyphen in a database name (e.g.
    "gmr\\x1b[4m-\\x1b[0mwfm" instead of plain "gmr-wfm") -- these can never
    be valid SQL, and left in place they turn a query that would otherwise
    run fine into a confusing sqlglot parse error instead."""
    text = str(raw_sql or "")
    text = _ANSI_ESCAPE_RE.sub("", text)
    text = "".join(ch for ch in text if ch in "\t\n\r" or ch >= " ")
    return text.strip()


def _empty_sql_plan(reason: str, answer_kind: str = "unanswerable") -> dict[str, Any]:
    return {
        "engine": "sql", "data_engine": None, "answer_kind": answer_kind, "reason": reason,
        "sql": None, "database": None, "tables": [], "joins": [], "metrics": [],
        "group_by": [], "filters": [], "sort": None, "headline_alias": None,
        "limit": 200, "wants_full_list": False, "verification_required": "normal",
        "warnings": [], "planner": "openai",
    }


def _plan_once(prompt: str, *, temperature: float = 0.0) -> dict[str, Any] | None:
    raw = openai_llm.chat_json(prompt, system=prompts.SQL_PLANNER_SYSTEM, temperature=temperature)
    return raw if isinstance(raw, dict) else None


def _column_role(catalog: AthenaCatalog, table: str | None, column: str | None) -> str | None:
    if not table or not column:
        return None
    meta = catalog.get_table(table)
    if meta is None:
        return None
    col = next((c for c in meta.columns if c.column_name == column), None)
    return col.role if col else None


def _is_uncounted_distinct_listing(raw: dict[str, Any], sql: str, catalog: AthenaCatalog, question: str) -> bool:
    """Same rule, and the same fix, as backend/agent/sql_planner.py's own
    function of this name -- see its docstring/comment for the full
    reasoning (rule 12 in gmr_agents/prompts.py here). Skipped outright for
    a "how many X are there" cardinality question -- that phrasing is
    exactly the one shape a bare COUNT(DISTINCT ...) IS the right answer."""
    if _CARDINALITY_QUESTION_RE.search(question):
        return False
    metrics = raw.get("metrics") or []
    if len(metrics) != 1 or raw.get("group_by") or "DISTINCT" not in sql.upper():
        return False
    metric = metrics[0]
    if metric.get("agg") != "count":
        return False
    role = _column_role(catalog, metric.get("source_table"), metric.get("source_column"))
    return role in {"dimension", "identifier"}


def _diagnose(raw: dict[str, Any], sql: str, question: str, catalog: AthenaCatalog) -> tuple[list[str], dict]:
    """Checks a candidate (raw plan, cleaned sql) pair for every known
    correctable problem -- ranking missing group_by/metrics, filters on an
    undeclared table, an uncounted DISTINCT listing -- plus the hard safety
    gate (athena_guard.check_sql). Returns (issue_hints, guard_result):
    every issue found becomes ONE line in a single combined retry hint
    (see create_sql_plan), rather than each firing its own separate LLM
    round-trip the way this used to work -- by explicit instruction, this
    pipeline gets exactly one retry total, not up to four chained ones."""
    issues: list[str] = []
    if str(raw.get("answer_kind")) == "ranking" and (not raw.get("group_by") or not raw.get("metrics")):
        issues.append(
            "Your answer didn't properly declare \"group_by\" and \"metrics\" for a ranking "
            "question. This question asks WHICH entity -- your SQL must select BOTH the "
            "identifying dimension column and the aggregated value."
        )

    declared_tables = set(raw.get("tables") or [])
    for join in raw.get("joins") or []:
        declared_tables.add(join.get("left_table"))
        declared_tables.add(join.get("right_table"))
    undeclared = sorted({f.get("table") for f in raw.get("filters") or [] if f.get("table")} - declared_tables)
    if undeclared:
        issues.append(
            f"Your \"filters\" referenced table(s) {undeclared} that were not listed in "
            '"tables" or brought in via "joins". Every table your filters, metrics, or '
            'group_by reference must also appear in "tables".'
        )

    if _is_uncounted_distinct_listing(raw, sql, catalog, question):
        issues.append(
            "Your query only counted the distinct values with COUNT(DISTINCT ...) -- it "
            "didn't show what they actually are. Rewrite as a GROUP BY on that column (with "
            "COUNT(*) per group) so the answer can name the values."
        )

    guard = athena_guard.check_sql(sql, catalog)
    if not guard["ok"]:
        issues.append(
            f"Your SQL was rejected for this specific reason: {guard['reason']} Fix exactly that problem."
        )
    return issues, guard


def create_sql_plan(
    question: str,
    domain: str,
    catalog: AthenaCatalog,
    prior_questions: list[str] | None = None,
    *,
    retry_hint: str | None = None,
) -> dict[str, Any]:
    if not openai_llm.available():
        return _empty_sql_plan(
            "Answering this needs the AI SQL generator, and no OpenAI key is configured/available right now."
        )

    retrieved_tables = retrieve_tables(question, catalog.list_tables())
    schema_context = catalog.prompt_context(retrieved_tables)
    prompt = prompts.build_sql_planner_prompt(question, domain, schema_context, prior_questions=prior_questions or [])
    if retry_hint:
        prompt += f"\n\n{retry_hint}"
    raw = _plan_once(prompt, temperature=_RETRY_TEMPERATURE if retry_hint else 0.0)

    if not isinstance(raw, dict):
        log.info("SQL planner: OpenAI returned no usable plan.")
        return _empty_sql_plan("The AI SQL generator did not return a usable plan for this question.")

    reasoning = raw.get("reasoning")
    reasoning = reasoning.strip() if isinstance(reasoning, str) and reasoning.strip() else None
    if reasoning:
        log.info("SQL planner reasoning: %s", reasoning[:500].replace("\n", " "))

    answer_kind = str(raw.get("answer_kind") or "").strip()
    if answer_kind in {"unanswerable", "clarify"}:
        reason = str(raw.get("reason") or "").strip() or "This question could not be answered from this domain's tables."
        return _empty_sql_plan(reason, answer_kind=answer_kind)

    sql = _clean_sql(raw.get("sql"))
    if not sql:
        return _empty_sql_plan("The AI SQL generator did not produce a SQL query for this question.")

    issues, guard = _diagnose(raw, sql, question, catalog)

    if issues:
        # Exactly ONE retry for the whole plan, no matter how many separate
        # issues were found -- one combined hint listing all of them, one
        # more LLM call, then accept or reject whatever comes back. No
        # further retries after this one.
        log.info("SQL planner: %d issue(s) found -- retrying ONCE with combined feedback.", len(issues))
        combined_hint = "\n\nYour previous answer had the following problem(s) to fix:\n" + "\n".join(
            f"- {issue}" for issue in issues
        )
        retried = _plan_once(prompt + combined_hint, temperature=_RETRY_TEMPERATURE)

        if isinstance(retried, dict):
            retried_kind = str(retried.get("answer_kind") or "").strip()
            if retried_kind in {"unanswerable", "clarify"}:
                # The retry itself concluded this is genuinely unanswerable
                # -- respect that rather than treating it as a failed retry.
                retried_reason = (
                    str(retried.get("reason") or "").strip()
                    or "This question could not be answered from this domain's tables."
                )
                return _empty_sql_plan(retried_reason, answer_kind=retried_kind)

            retried_sql = _clean_sql(retried.get("sql"))
            if retried_sql:
                retried_issues, retried_guard = _diagnose(retried, retried_sql, question, catalog)
                if retried_guard["ok"]:
                    # Accept the retry even if a SOFT issue (the ranking or
                    # distinct-listing checks, as opposed to the hard
                    # safety-guard check) still lingers -- this is the one
                    # retry this pipeline allows, not a loop until perfect.
                    raw, sql, guard, answer_kind = retried, retried_sql, retried_guard, retried_kind or answer_kind
                    reasoning = (
                        str(retried.get("reasoning") or "").strip() or reasoning
                        if isinstance(retried.get("reasoning"), str) else reasoning
                    )
                else:
                    return _empty_sql_plan(f"The generated SQL was rejected: {retried_guard['reason']}")
            elif not guard["ok"]:
                return _empty_sql_plan(f"The generated SQL was rejected: {guard['reason']}")
            else:
                return _empty_sql_plan(
                    "The AI SQL generator could not produce a usable query after one retry -- " + issues[0]
                )
        elif not guard["ok"]:
            return _empty_sql_plan(f"The generated SQL was rejected: {guard['reason']}")
        else:
            return _empty_sql_plan(
                "The AI SQL generator did not return a usable plan on retry for this question."
            )

    sql = guard.get("normalized_sql") or sql

    try:
        limit = max(1, min(int(raw.get("limit") or 200), 1000))
    except (TypeError, ValueError):
        limit = 200

    metrics = list(raw.get("metrics") or [])
    headline_alias = raw.get("headline_alias")
    metric_aliases = {m.get("alias") for m in metrics}
    if metrics and headline_alias not in metric_aliases:
        log.info(
            "SQL planner: headline_alias %r did not match any metric alias %s -- using %r instead.",
            headline_alias, sorted(metric_aliases), metrics[0]["alias"],
        )
        headline_alias = metrics[0]["alias"]

    database = str(raw.get("database") or "").strip() or None
    if database is None and raw.get("tables"):
        # Fall back to whichever database the base table actually lives in,
        # rather than trusting a missing/blank "database" field to mean
        # "doesn't matter" -- every table reference in the SQL is fully
        # qualified anyway (prompts.py rule 0), so this only sets the
        # query's default context for anything that isn't.
        base_table = catalog.get_table(raw["tables"][0])
        database = base_table.database if base_table else None

    return {
        "engine": "sql", "data_engine": guard.get("data_engine") or "athena",
        "answer_kind": answer_kind if answer_kind in _VALID_ANSWER_KINDS else "list_records",
        "reason": "", "sql": sql, "database": database,
        "tables": list(raw.get("tables") or []), "joins": list(raw.get("joins") or []),
        "metrics": metrics, "group_by": list(raw.get("group_by") or []),
        "filters": list(raw.get("filters") or []), "sort": raw.get("sort"),
        "headline_alias": headline_alias, "limit": limit,
        "wants_full_list": bool(raw.get("wants_full_list")),
        "verification_required": guard["verification_required"], "warnings": [],
        "planner": "openai", "reasoning": reasoning,
        "implicit_all_time_scope": guard.get("implicit_all_time_scope", False),
    }
