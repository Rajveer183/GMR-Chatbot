"""Dropped-filter check for follow-ups (4 Dec 2026): a follow-up that narrows, drills, rolls up or continues the
previous answer keeps that answer's filters and -- for a filter-only follow-up -- its breakdown.

4 Dec baseline: 'Show only the ones pending more than 90 days' after 'Break it down by zone' came back as one
total (the zone breakdown dropped). The problem text goes into the validator's existing entity-mismatch repair
round (sql_writer/agent.validate_node), so a flagged SQL gets one repair, and the same problem twice runs anyway.

Pure text checks on the two SQL strings: no LLM call, no query, nothing invented -- the writer is only asked to
keep a column it already filtered / grouped by in the previous SQL (so it exists in the schema).
"""

from __future__ import annotations

import re

# Types whose SQL must keep the previous filters (COMPARISON / RELATED / NEW_TOPIC may change them on purpose).
_KEEPS_FILTERS = {"REFINE", "DRILL_DOWN", "ROLL_UP", "CONTINUE", "TREND"}
# The user lifting a filter: nothing to keep.
_LIFT_RE = re.compile(r"\b(?:all|every|across|whole|entire|remove|without|drop|ignore|instead of|sab|saare|sabhi|"
                      r"poore)\b", re.I)  # 'total' / 'overall' = a roll-up: the filters stay
_CLAUSE_END = r"\b(?:group\s+by|order\s+by|having|limit|union|window|qualify)\b"
_PRED_RE = re.compile(r"(?:\b(?:lower|upper|trim|cast)\s*\(\s*)?(?:\w+\.)?([a-z_][a-z0-9_]*)\s*\)?\s*"
                      r"(?:=|<>|!=|>=|<=|>|<|\bin\s*\(|\blike\b|\bbetween\b)", re.I)
_SKIP_COLS = {"select", "and", "or", "not", "case", "when", "then", "else", "end", "date", "interval", "null",
              "true", "false", "rn", "rnk", "row_num", "grouping", "coalesce", "count", "sum", "max", "min", "avg"}
_TIME_COL_RE = re.compile(r"date|month|week|day|_ts$|_at$|time|year|period", re.I)


def _main_table(sql: str) -> str | None:
    m = re.search(r"\bfrom\s+([a-z_]+\.[a-z0-9_]+)", sql or "", re.I)
    return m.group(1).lower() if m else None


def _where_columns(sql: str) -> set[str]:
    """Columns compared in the WHERE clauses of the SQL (every WHERE, CTEs included)."""
    low = sql.lower()
    cols: set[str] = set()
    for m in re.finditer(r"\bwhere\b(.*?)(?=" + _CLAUSE_END + r"|\)\s*(?:select|,|$)|$)", low, re.S):
        clause = re.sub(r"'[^']*'", "''", m.group(1))
        for c in _PRED_RE.findall(clause):
            if c not in _SKIP_COLS and not c.isdigit():
                cols.add(c)
    return cols


def _group_columns(sql: str) -> set[str]:
    low = sql.lower()
    cols: set[str] = set()
    for m in re.finditer(r"\bgroup\s+by\b(.*?)(?=\border\s+by\b|\bhaving\b|\blimit\b|\)|$)", low, re.S):
        body = re.sub(r"\b(?:rollup|cube|grouping\s+sets)\b", "", m.group(1))
        for c in re.findall(r"(?:\w+\.)?([a-z_][a-z0-9_]*)", body):
            if c not in _SKIP_COLS and not c.isdigit() and not _TIME_COL_RE.search(c):
                cols.add(c)
    return cols


def _places() -> dict[str, str]:
    from gmr_agents.execution import hierarchy
    return hierarchy.place_names()


def _mentions(sql: str, col: str) -> bool:
    return bool(re.search(rf"\b{re.escape(col)}\b", sql or "", re.I))


_PLACE_COL_RE = re.compile(r"project|cluster|zone|circle|division|discom|feeder|substation|warehouse|store|region", re.I)
_KIND_COL_RE = re.compile(r"meter_type|category|type|phase|oem|make|sku|vendor|source|stage|status", re.I)
_PERIOD_WORDS_RE = re.compile(r"\b(?:ago|next|forecast|predict\w*|since|till|until|before|after|previous|earlier|"
                              r"yesterday|today|quarter|fy)\b", re.I)
_LEVEL_WORD_RE = re.compile(r"\b(?:project|cluster|zone|circle|division|discom|feeder|substation|warehouse|oem|make|"
                            r"category|type|status|stage|month|week|day|wise|by)\b", re.I)
_COUNT_RE = re.compile(r"\b(?:how many|how much|total|count|number of|kitne|kitna|kitni)\b", re.I)


def _restates_measure(message: str) -> bool:
    """The message names its own measure ('supply utilization zone wise in kashi'): complete on its own -- the
    triage rule is to add no place / period the user did not say, so nothing is carried and nothing is checked."""
    from gmr_agents.resolvers import conversation_state as CS
    return bool(CS._measures(CS.normalize(message))) and not CS._REFERENCE_RE.search(CS.normalize(message))


def dropped(prev_sql: str, new_sql: str, followup_type: str | None, message: str) -> list[str]:
    """Problems for the repair prompt ([] = fine)."""
    from gmr_agents.resolvers import conversation_state as CS
    from gmr_agents.resolvers import query_encoder

    if not prev_sql or not new_sql or followup_type not in _KEEPS_FILTERS or _LIFT_RE.search(message or ""):
        return []
    if _main_table(prev_sql) != _main_table(new_sql) or _restates_measure(message) or CS._WHY_RE.search(message):
        return []  # another table (other columns) / a complete question / a why (the investigation writes its own SQL)
    text = CS.normalize(message)
    enc = query_encoder.encode(text)
    names_period = followup_type == "TREND" or bool(_PERIOD_WORDS_RE.search(text)) or any(
        enc.get(k) for k in ("relative_period", "months", "years", "dates"))
    names_place = bool(enc.get("projects") or CS._found_places(text, _places()))
    names_kind = bool(enc.get("categories") or enc.get("meter_types") or enc.get("oems") or enc.get("sat_stages"))

    def replaced(col: str) -> bool:
        # A filter of the same kind the user named now was replaced, not dropped.
        return ((names_period and bool(_TIME_COL_RE.search(col))) or (names_place and bool(_PLACE_COL_RE.search(col)))
                or (names_kind and bool(_KIND_COL_RE.search(col))))

    problems = []
    new_dated = any(_TIME_COL_RE.search(c) for c in _where_columns(new_sql))

    def kept(col: str) -> bool:
        # Some date must still be FILTERED: 4 Dec live, 'Which week was the best?' kept period_start only inside
        # date_trunc() in the SELECT and lost the 30-day window. Any date column counts (a 'month' alias in one
        # SQL is period_start in the other).
        return new_dated if _TIME_COL_RE.search(col) else _mentions(new_sql, col)

    lost = sorted(c for c in _where_columns(prev_sql) if not kept(c) and not replaced(c))
    if lost:
        problems.append(f"this is a follow-up of the previous answer, but its filter on {', '.join(lost)} was "
                        "dropped -- keep every filter of the previous SQL unless the user changed it")
    if followup_type == "REFINE" and not _LEVEL_WORD_RE.search(text) and not _COUNT_RE.search(text):
        # Only a filter, no word about the grouping and no 'how many' (a count of the narrowed set is one figure).
        lost_by = sorted(c for c in _group_columns(prev_sql) if not _mentions(new_sql, c))
        if lost_by:
            problems.append(f"the user only added a filter: keep the previous answer's breakdown by "
                            f"{', '.join(lost_by)} (same GROUP BY), with the new filter applied")
    return problems
