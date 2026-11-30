"""Entity-check problems whose fix is mechanical, applied by code before the check runs.

Each fix here mirrors one entity-check rule exactly (same trigger, same edit the repair hint asks for), so the
check then passes and no repair round (~7,600 tokens, one more LLM call) is spent. Anything the code cannot place
with certainty is left as it was: the check still flags it and the repair runs as before.

  * blank area in technical-card rankings (entity_check._technical_problems): 'which circle / zone ... highest'
    on a hes_gold technical card ranks the blank area too. 41 repair rounds in November 2026. Adds
    <col> IS NOT NULL to the WHERE of the SELECT that groups by it.
"""

from __future__ import annotations

import re

from gmr_agents.checks.entity_check import _TECHNICAL_TABLES

_RANKING_RE = re.compile(r"\b(?:which|top|most|highest|lowest|worst|best)\b", re.I)
_PLACE_COLUMNS = ("sub_division", "division", "circle", "zone")
_GROUP_END_RE = re.compile(r"\b(?:having|order|limit|union|window)\b")


def _mask(text: str) -> str:
    """Lower-cased, quoted literals blanked -- positions line up with the original."""
    return re.sub(r"'(?:[^']|'')*'", lambda m: "'" + " " * (len(m.group(0)) - 2) + "'", text).lower()


def _depths(masked: str) -> list[int]:
    out, d = [], 0
    for ch in masked:
        if ch == ")":
            d -= 1
        out.append(d)
        if ch == "(":
            d += 1
    return out


def _at_depth(pattern: str, masked: str, depth: list[int], lo: int, hi: int, level: int) -> list[re.Match]:
    return [m for m in re.finditer(pattern, masked[:hi]) if m.start() >= lo and depth[m.start()] == level]


def blank_area_ranking(question: str, sql: str) -> str:
    low = sql.lower()
    if not any(re.search(rf"\bhes_gold\.{t}\b", low) for t in _TECHNICAL_TABLES):
        return sql
    if not _RANKING_RE.search(question) or not re.search(r"\border\s+by\b", low):
        return sql
    col = next((c for c in _PLACE_COLUMNS if re.search(rf"\bgroup\s+by\b[^;]*\b{c}\b", low)), None)
    if not col or re.search(rf"\b{col}\s+is\s+not\s+null", low):
        return sql
    masked = _mask(sql)
    depth = _depths(masked)
    groups = list(re.finditer(r"\bgroup\s+by\b", masked))
    if len(groups) != 1:
        return sql  # more than one GROUP BY: which one ranks is a guess -- leave it to the repair
    g = groups[0]
    level = depth[g.start()]
    scope = g.start()
    while scope > 0 and depth[scope - 1] >= level:
        scope -= 1
    end = g.end()
    while end < len(masked) and depth[end] >= level:
        end += 1
    stop = _GROUP_END_RE.search(masked, g.end())
    clause_end = min(stop.start() if stop and depth[stop.start()] == level else end, end)
    ref = re.search(rf"\b((?:\w+\.)?{col})\b", masked[g.end():clause_end])
    if not ref:
        return sql
    ref_text = sql[g.end() + ref.start(1):g.end() + ref.end(1)]
    selects = _at_depth(r"\bselect\b", masked, depth, scope, g.start(), level)
    if not selects:
        return sql
    wheres = _at_depth(r"\bwhere\b", masked, depth, selects[-1].end(), g.start(), level)
    if wheres:
        w = wheres[-1]
        cond = sql[w.end():g.start()].strip()
        return f"{sql[:w.end()]} ({cond}) AND {ref_text} IS NOT NULL {sql[g.start():]}"
    return f"{sql[:g.start()].rstrip()} WHERE {ref_text} IS NOT NULL {sql[g.start():]}"


def fix(question: str, sql: str) -> str:
    """The SQL with every mechanical entity-check fix applied (unchanged when none applies)."""
    if not sql:
        return sql
    try:
        return blank_area_ranking(question or "", sql)
    except Exception:
        return sql
