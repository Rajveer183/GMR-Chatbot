"""SQL problems whose fix is mechanical, applied by code before the SQL guard and the entity check.

Each fix mirrors one rule exactly -- same trigger, same edit the repair hint asks for -- so the check then passes
and no repair round (~7,600 tokens and one more LLM call) is spent. Anything the code cannot place with certainty
is left as it was: the check still flags it and the repair runs as before. No prompt text changes.

  * blank area in technical-card rankings (entity_check._technical_problems): 'which circle / zone ... highest'
    on a hes_gold technical card ranks the blank area too (41 repair rounds in November 2026). Adds
    <col> IS NOT NULL to the WHERE of the SELECT that groups by it.
  * UNION leg without the column (SQL guard 'could not be resolved'): dim_meter UNION ALL dim_meter_replaced with
    consumer_id / sanctioned_load_kw in both legs -- the replaced-meter table has neither (7 rejections since
    13 Nov). The leg whose table lacks the column selects CAST(NULL AS <type>) AS <col>, the type taken from the
    leg that has it -- exactly what the repairs wrote.
  * Low PF finding without the ageing rule (entity_check._card_problems_nov10): severity filter on
    lpf2_low_power_factor_meters with no ageing_days >= 3. Added next to each WHERE severity filter.
  * ROLLUP total labelled 'Unmapped' (entity_check.check): CASE WHEN col IS NULL ... 'Unmapped' with no
    GROUPING(col) branch shows the grand total as an area and counts it twice. The branch
    WHEN GROUPING(col) = 1 THEN 'Total' goes first, in a SELECT list whose own ROLLUP groups by the bare col.
  * Unfiltered 'not SAT' total (1 Dec): SUM(meter_count) AS installed_not_sat over the MI-vs-SAT snapshot with no
    sat_stage filter is all installed meters. Gets FILTER (WHERE sat_stage IS NULL).
  * Default month as one value (entity_check 'the default month must be one value'): MAX(month_date) ... GROUP BY
    month_date gives one row per month. The grouped query moves into a derived table under the MAX.
  * Latest month = MAX(data_date) on a Technical card (entity_check 'the default month is not MAX(data_date)'):
    <col> = (SELECT MAX(<col>) FROM hes_gold.<card>) -> <col> = TECHNICAL_DEFAULT_MONTH (2 Dec, R10 audit).
  * 'Unmapped' bucket in a non-technical place ranking (entity_check 'ranks real places only'): adds
    NULLIF(TRIM(<place>), '') IS NOT NULL to the WHERE of the SELECT that groups by the place (2 Dec, R10 audit).
  * Pending-SAT count without its split (entity_check 'needs the total AND its split', 3 Dec): a one-table SUM over
    one snapshot (optional place filter / one place grouping) is rebuilt as the verified whole + split SQL.
  * SAT place list sorted by a part (3 Dec, P2-3): the top-level ORDER BY key becomes the asked metric.
"""

from __future__ import annotations

import re

from gmr_agents.checks.entity_check import (TECHNICAL_DEFAULT_MONTH, _PF_CARD_WORDS_RE, _PF_THRESHOLD_RE,
                                            _TECHNICAL_TABLES, group_by_clauses, technical_sql,
                                            pending_sat_count_question, unmapped_ranking_column)

_RANKING_RE = re.compile(r"\b(?:which|top|most|highest|lowest|worst|best)\b", re.I)
_PLACE_COLUMNS = ("sub_division", "division", "circle", "zone")
_GROUP_END_RE = re.compile(r"\b(?:having|order|limit|union|window)\b")
_CLAUSE_RE = re.compile(r"\b(?:where|group|having|order|limit|union|window)\b")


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


def _scope_start(depth: list[int], pos: int) -> int:
    level, i = depth[pos], pos
    while i > 0 and depth[i - 1] >= level:
        i -= 1
    return i


def _owning_select(masked: str, depth: list[int], pos: int) -> re.Match | None:
    """The SELECT whose clause holds pos (same bracket level, last one before it)."""
    sels = _at_depth(r"\bselect\b", masked, depth, _scope_start(depth, pos), pos, depth[pos])
    return sels[-1] if sels else None


# --------------------------------------------------------------------------- blank area in rankings

def blank_area_ranking(question: str, sql: str) -> str:
    low = sql.lower()
    if not any(re.search(rf"\bhes_gold\.{t}\b", low) for t in _TECHNICAL_TABLES):
        return sql
    if not _RANKING_RE.search(question) or not re.search(r"\border\s+by\b", low):
        return sql
    col = next((c for c in _PLACE_COLUMNS if any(re.search(rf"\b{c}\b", g) for g in group_by_clauses(low))), None)
    if not col or re.search(rf"\b{col}\s+is\s+not\s+null", low):
        return sql
    masked = _mask(sql)
    depth = _depths(masked)
    groups = list(re.finditer(r"\bgroup\s+by\b", masked))
    if len(groups) != 1:
        return sql  # more than one GROUP BY: which one ranks is a guess -- leave it to the repair
    g = groups[0]
    level = depth[g.start()]
    end = g.end()
    while end < len(masked) and depth[end] >= level:
        end += 1
    stop = _GROUP_END_RE.search(masked, g.end())
    clause_end = min(stop.start() if stop and depth[stop.start()] == level else end, end)
    ref = re.search(rf"\b((?:\w+\.)?{col})\b", masked[g.end():clause_end])
    if not ref:
        return sql
    ref_text = sql[g.end() + ref.start(1):g.end() + ref.end(1)]
    sel = _owning_select(masked, depth, g.start())
    if not sel:
        return sql
    wheres = _at_depth(r"\bwhere\b", masked, depth, sel.end(), g.start(), level)
    if wheres:
        w = wheres[-1]
        cond = sql[w.end():g.start()].strip()
        return f"{sql[:w.end()]} ({cond}) AND {ref_text} IS NOT NULL {sql[g.start():]}"
    return f"{sql[:g.start()].rstrip()} WHERE {ref_text} IS NOT NULL {sql[g.start():]}"


# --------------------------------------------------------------------------- UNION leg without the column

def _split_top(masked: str, depth: list[int], lo: int, hi: int) -> list[tuple[int, int]]:
    """[lo, hi) cut at its own-level commas -> (start, end) spans, whitespace trimmed."""
    level, spans, start = depth[lo] if lo < len(depth) else 0, [], lo
    for i in range(lo, hi):
        if masked[i] == "," and depth[i] == level:
            spans.append((start, i))
            start = i + 1
    spans.append((start, hi))
    out = []
    for a, b in spans:
        while a < b and masked[a].isspace():
            a += 1
        while b > a and masked[b - 1].isspace():
            b -= 1
        out.append((a, b))
    return out


def _leg(masked: str, depth: list[int], lo: int, hi: int, catalog) -> dict | None:
    sel = next((m for m in re.finditer(r"\bselect\b", masked[:hi]) if m.start() >= lo and depth[m.start()] == 0), None)
    if not sel or masked[lo:sel.start()].strip():
        return None
    frm = next((m for m in re.finditer(r"\bfrom\b", masked[:hi]) if m.start() > sel.end() and depth[m.start()] == 0), None)
    if not frm:
        return None
    stop = next((m.start() for m in _CLAUSE_RE.finditer(masked[:hi]) if m.start() > frm.end() and depth[m.start()] == 0), hi)
    src = re.fullmatch(r"\s*\w+\.(\w+)(?:\s+(?:as\s+)?(?!(?:join|cross|inner|left|right|full)\b)\w+)?\s*", masked[frm.end():stop])
    table = catalog.get_table(src.group(1)) if src and catalog is not None else None
    if table is None:
        return None
    first = masked[sel.end():frm.start()]
    if re.match(r"\s*(?:distinct|all)\b", first):
        return None
    items = []
    for a, b in _split_top(masked, depth, sel.end(), frm.start()):
        text = masked[a:b]
        bare = re.fullmatch(r"(?:\w+\.)?(\w+)(?:\s+as\s+(\w+))?", text)
        if bare and (not bare.group(2) or bare.group(2) == bare.group(1)):
            items.append({"span": (a, b), "name": bare.group(1), "bare": True})
        else:
            alias = re.search(r"(?:\bas\s+|\s)(\w+)$", text)
            items.append({"span": (a, b), "name": alias.group(1) if alias else None, "bare": False})
    return {"lo": lo, "hi": hi, "items": items, "columns": {c.column_name.lower(): c.sql_type for c in table.columns}}


def union_missing_columns(sql: str, catalog) -> str:
    masked = _mask(sql)
    if "union" not in masked or catalog is None:
        return sql
    depth = _depths(masked)
    cuts = [m for m in re.finditer(r"\bunion(?:\s+all|\s+distinct)?\b", masked) if depth[m.start()] == 0]
    if not cuts:
        return sql
    bounds, start = [], 0
    for m in cuts:
        bounds.append((start, m.start()))
        start = m.end()
    bounds.append((start, len(masked)))
    legs = [_leg(masked, depth, lo, hi, catalog) for lo, hi in bounds]
    if any(leg is None for leg in legs) or len({len(leg["items"]) for leg in legs}) != 1:
        return sql
    edits = []
    for leg in legs:
        for i, item in enumerate(leg["items"]):
            name = item["name"]
            if not item["bare"] or name in leg["columns"]:
                continue
            donor = next((o["columns"][name] for o in legs if o is not leg and o["items"][i]["bare"]
                          and o["items"][i]["name"] == name and name in o["columns"]), None)
            a, b = item["span"]
            rest = masked[leg["lo"]:a] + " " + masked[b:leg["hi"]]
            if not donor or re.search(rf"\b{name}\b", rest):
                return sql  # used elsewhere in the leg (WHERE / ORDER BY) or no typed source: leave it
            edits.append((a, b, f"CAST(NULL AS {donor}) AS {name}"))
    for a, b, text in sorted(edits, reverse=True):
        sql = sql[:a] + text + sql[b:]
    return sql


# --------------------------------------------------------------------------- Low PF ageing rule

_SEVERITY_FILTER_RE = re.compile(r"(?<![\w.])((?:\w+\.)?)severity\s*(?:not\s+in\s*\([^()]*\)|in\s*\([^()]*\)|=\s*'[^']*')")


def lpf_ageing(question: str, sql: str) -> str:
    low = sql.lower()
    if not re.search(r"\blpf2_low_power_factor_meters\b", low) or re.search(r"\blpf2_low_power_factor\b(?!_)", low):
        return sql
    if re.search(r"\bageing_days\s*>=?\s*[1-9]|\bageing_bucket\b", low) or re.search(r"\bmeter_no\s*=\s*'", low):
        return sql
    if _PF_THRESHOLD_RE.search(question) and not _PF_CARD_WORDS_RE.search(question):
        return sql  # a stated PF threshold is its own filter -- that rule asks to drop the card flag instead
    masked = _mask(sql)
    found = list(_SEVERITY_FILTER_RE.finditer(masked))
    if not found or re.search(r"\bcase\b(?:(?!\bend\b).)*\bseverity\b", masked, re.S) \
            or re.search(r"\bfilter\s*\(\s*where\b[^)]*\bseverity\b", masked):
        return sql
    for m in found:
        if not re.search(r"\b(?:where|and)\s*$", masked[:m.start()]):
            return sql  # not a plain WHERE / AND filter: leave it to the repair
    for m in reversed(found):
        pred = sql[m.start():m.end()]
        sql = f"{sql[:m.start()]}({pred} AND {sql[m.start(1):m.end(1)]}ageing_days >= 3){sql[m.end():]}"
    return sql


# --------------------------------------------------------------------------- ROLLUP total labelled 'Unmapped'

_UNMAPPED_CASE_RE = re.compile(r"\bcase\s+when\s+((?:\w+\.)?(\w+))\s+is\s+null(?:(?!\bend\b).)*?'unmapped'", re.S)


def rollup_unmapped_total(sql: str) -> str:
    masked = _mask(sql)          # structure (brackets inside literals blanked)
    low = sql.lower()            # labels ('unmapped' / 'total') -- same positions
    if not re.search(r"\brollup\b|\bgrouping\s+sets\b|\bcube\b", masked):
        return sql
    depth = _depths(masked)
    inserts = []
    for m in _UNMAPPED_CASE_RE.finditer(low):
        col = m.group(2)
        if re.search(rf"case\s+when\s+grouping\s*\(\s*(?:\w+\.)?{col}\s*\)\s*=\s*1\s+then\s+'total'", low):
            continue
        sel = _owning_select(masked, depth, m.start())
        if not sel:
            continue
        level = depth[m.start()]
        if any(depth[f.start()] == level for f in re.finditer(r"\bfrom\b", masked[:m.start()]) if f.start() > sel.end()):
            continue  # not in that SELECT's own list
        grp = next((g for g in re.finditer(r"\bgroup\s+by\s+(?:rollup|cube)\s*\(", masked)
                    if g.start() > m.start() and depth[g.start()] == level), None)
        if not grp:
            continue
        close = grp.end()
        while close < len(masked) and depth[close] > level:
            close += 1
        args = [masked[a:b] for a, b in _split_top(masked, depth, grp.end(), close)]
        if not any(re.fullmatch(rf"(?:\w+\.)?{col}", a) for a in args):
            continue  # ROLLUP over an expression: GROUPING(col) would not be a grouping argument
        inserts.append((m.start() + 4, f" WHEN GROUPING({sql[m.start(1):m.end(1)]}) = 1 THEN 'Total'"))
    for pos, text in sorted(inserts, reverse=True):
        sql = sql[:pos] + text + sql[pos:]
    return sql


# --------------------------------------------------------------------------- unfiltered 'not SAT' total

_NOT_SAT_SUM_RE = re.compile(r"\bsum\s*\(\s*(?:(\w+)\.)?meter_count\s*\)\s+as\s+"
                             r"(\w*(?:not_sat|non_sat|pending|without_sat)\w*)\b")


def not_sat_unfiltered(sql: str) -> str:
    """SUM(meter_count) AS installed_not_sat on public.gold_mi_sat_invoice_snapshot with no sat_stage filter is every
    installed meter (incl. SAT-done), not the not-SAT ones. 1 Dec audit: 'How many meters are pending SAT?' answered
    4,452,028 'installed not SAT' = all MI. The alias names the figure: FILTER (WHERE sat_stage IS NULL), plus
    AND is_sat_eligible when the alias says eligible. Only when that SELECT reads the snapshot itself and has no
    sat_stage condition of its own (WHERE or GROUP BY)."""
    masked = _mask(sql)
    if "gold_mi_sat_invoice_snapshot" not in masked:
        return sql
    depth = _depths(masked)
    inserts = []
    for m in _NOT_SAT_SUM_RE.finditer(masked):
        level = depth[m.start()]
        end = m.start()
        while end < len(masked) and depth[end] >= level:
            end += 1
        frm = next(iter(_at_depth(r"\bfrom\s+(?:public\.)?\"?(\w+)", masked, depth, m.end(), end, level)), None)
        if not frm or frm.group(1) != "gold_mi_sat_invoice_snapshot" or not _owning_select(masked, depth, m.start()):
            continue
        tail = masked[frm.end():end]
        if re.search(r"\bjoin\b", tail) or re.search(r"\bsat_stage\b", tail):
            continue  # joined rows, or the SELECT already scopes / groups by the stage
        col = f"{m.group(1)}.sat_stage" if m.group(1) else "sat_stage"
        elig = f" AND {m.group(1) + '.' if m.group(1) else ''}is_sat_eligible" if "eligible" in m.group(2) else ""
        close = masked.index(")", m.start()) + 1
        inserts.append((close, f" FILTER (WHERE {col} IS NULL{elig})"))
    for pos, text in sorted(inserts, reverse=True):
        sql = sql[:pos] + text + sql[pos:]
    return sql


# --------------------------------------------------------------------------- default month as one value per month

_DEFAULT_MONTH_GROUPED_RE = re.compile(
    r"\bselect\s+max\s*\(\s*month_date\s*\)(\s+as\s+\w+)?\s+(from\s+hes_gold\.dt_load_profile\b)")


def default_month_one_value(sql: str) -> str:
    """'SELECT MAX(month_date) FROM hes_gold.dt_load_profile WHERE ... GROUP BY month_date HAVING COUNT(DISTINCT
    data_date) >= 10' returns one row PER qualifying month, not the default month (entity_check 'the default month
    must be one value'; 8 kept repairs since 10 Nov -- the repair rewrote everything else and kept this CTE). The
    grouped query becomes a derived table and the MAX is taken over it: exactly entity_check.TECHNICAL_DEFAULT_MONTH.
    Only when the scope is that query and nothing else (WHERE / GROUP BY month_date / HAVING, no ORDER / LIMIT)."""
    masked = _mask(sql)
    depth = _depths(masked)
    edits = []
    for m in _DEFAULT_MONTH_GROUPED_RE.finditer(masked):
        level = depth[m.start()]
        end = m.end()
        while end < len(masked) and depth[end] >= level:
            end += 1
        body = masked[m.start(2):end]
        if not re.fullmatch(r"from\s+hes_gold\.dt_load_profile(?:\s+where\s.+?)?\s+group\s+by\s+month_date\s+having\s+"
                            r"count\s*\(\s*distinct\s+data_date\s*\)\s*>=\s*10\s*", body, re.S) \
                or re.search(r"\b(?:select|union|order|limit|join)\b", body):
            continue
        stop = m.start(2) + len(body.rstrip())
        edits.append((m.start(2), stop, f"FROM (SELECT month_date {sql[m.start(2):stop]}) c"))
    for lo, hi, text in sorted(edits, reverse=True):
        sql = sql[:lo] + text + sql[hi:]
    return sql


# --------------------------------------------------------------------------- latest month = MAX(data_date)

_MAX_PIN_RE = re.compile(
    r"(?<![\w.])((?:\w+\.)?(data_date|month_date))\s*=\s*"
    r"(\(\s*select\s+max\s*\(\s*(data_date|month_date)\s*\)(?:\s+as\s+\w+)?\s+from\s+hes_gold\.(\w+)\s*\))")


def technical_latest_month(sql: str, catalog=None) -> str:
    """entity_check 'the default month is not MAX(data_date) (August 2026 holds only 2-3 days): use
    TECHNICAL_DEFAULT_MONTH' on its plainest form -- <col> = (SELECT MAX(<col>) FROM hes_gold.<card>) in a SELECT that
    reads that card itself. The subquery becomes TECHNICAL_DEFAULT_MONTH, exactly the edit the repair hint asks for
    (19 repair rounds since 2 Nov; 30 Nov 'Which feeders need immediate attention'). Only where <col> is the card's
    month column -- the one every verified example pins: month_date when the table has one (its data_date is a day),
    else data_date; daily / trend tables are left to the repair, as is any other form (WHERE inside the subquery,
    CTE, comparison other than =)."""
    if not _MAX_PIN_RE.search(sql.lower()):
        return sql
    masked = _mask(sql)
    depth = _depths(masked)
    edits = []
    for m in _MAX_PIN_RE.finditer(masked):
        col, table = m.group(2), m.group(5)
        if m.group(4) != col or table not in _TECHNICAL_TABLES or "daily" in table or "trend" in table:
            continue
        tb = catalog.get_table(table) if catalog is not None else None
        if tb is None:
            continue
        cols = {c.column_name.lower() for c in tb.columns}
        if col not in cols or col != ("month_date" if "month_date" in cols else "data_date"):
            continue
        sel = _owning_select(masked, depth, m.start())
        if not sel:
            continue
        level = depth[m.start()]
        frm = next(iter(_at_depth(r"\bfrom\s+hes_gold\.(\w+)\b", masked, depth, sel.end(), m.start(), level)), None)
        if not frm or frm.group(1) != table or re.search(r"\bjoin\b", masked[frm.end():m.start()]):
            continue  # the outer SELECT reads another table (or a join): whose month this is, is a guess
        edits.append((m.start(3), m.end(3), TECHNICAL_DEFAULT_MONTH))
    for lo, hi, text in sorted(edits, reverse=True):
        sql = sql[:lo] + text + sql[hi:]
    return sql


# --------------------------------------------------------------------------- 'Unmapped' bucket in place rankings

def unmapped_place_ranking(question: str, sql: str) -> str:
    """entity_check 'a <place> ranking ranks real places only: add WHERE NULLIF(TRIM(<place>), '') IS NOT NULL'
    (non-technical tables; same trigger via entity_check.unmapped_ranking_column). 26 Nov - 2 Dec: 3 repair rounds,
    e.g. 'Which circles are in the top 10 percentile for open complaints?' ranked the Unmapped bucket, and its second
    repair put it back. The predicate goes into the WHERE of the one SELECT that groups and labels the place.
    Left to the repair: ROLLUP / CUBE / GROUPING SETS (filtering would change what the Total row means), more than
    one GROUP BY, an unqualified place column over a JOIN, or no CASE label / GROUP BY reference to the column."""
    low = sql.lower()
    if "'unmapped'" not in low:
        return sql
    col = unmapped_ranking_column(question, low, technical_sql(low))
    if not col:
        return sql
    masked = _mask(sql)
    if re.search(r"\brollup\b|\bcube\b|\bgrouping\s+sets\b", masked):
        return sql
    depth = _depths(masked)
    groups = list(re.finditer(r"\bgroup\s+by\b", masked))
    if len(groups) != 1:
        return sql
    g = groups[0]
    level = depth[g.start()]
    sel = _owning_select(masked, depth, g.start())
    if not sel:
        return sql
    ref_text = None
    for m in _UNMAPPED_CASE_RE.finditer(low):
        if m.group(2) == col and m.start() > sel.end() and m.start() < g.start() and depth[m.start()] == level \
                and _owning_select(masked, depth, m.start()) and _owning_select(masked, depth, m.start()).start() == sel.start():
            ref_text = sql[m.start(1):m.end(1)]
            break
    if ref_text is None:
        end = g.end()
        while end < len(masked) and depth[end] >= level:
            end += 1
        stop = _GROUP_END_RE.search(masked, g.end())
        clause_end = min(stop.start() if stop and depth[stop.start()] == level else end, end)
        ref = re.search(rf"(?<![\w.])((?:\w+\.)?{col})\b", masked[g.end():clause_end])
        if not ref:
            return sql
        ref_text = sql[g.end() + ref.start(1):g.end() + ref.end(1)]
    if "." not in ref_text and _at_depth(r"\bjoin\b", masked, depth, sel.end(), g.start(), level):
        return sql
    pred = f"NULLIF(TRIM({ref_text}), '') IS NOT NULL"
    wheres = _at_depth(r"\bwhere\b", masked, depth, sel.end(), g.start(), level)
    if wheres:
        w = wheres[-1]
        cond = sql[w.end():g.start()].strip()
        return f"{sql[:w.end()]} ({cond}) AND {pred} {sql[g.start():]}"
    return f"{sql[:g.start()].rstrip()} WHERE {pred} {sql[g.start():]}"


# --------------------------------------------------------------------------- SAT whole/parts sorted by the asked metric

# Output columns of the approved composition installed_not_sat = eligible_pending_sat + not_yet_due, as the
# planner names them (logs 25 Nov - 3 Dec).
_SAT_WHOLE = "installed_not_sat"
_SAT_ELIGIBLE = ("eligible_pending_sat", "eligible_pending")
_SAT_NOT_DUE = ("not_yet_due", "not_yet_due_pending", "not_yet_due_sat")
_NOT_YET_DUE_Q_RE = re.compile(r"\bnot[- ]yet[- ]due\b|\bnot\s+due\s+yet\b", re.I)
_ELIGIBLE_Q_RE = re.compile(r"\beligible\b", re.I)
_ORDER_KEY_RE = re.compile(r"^\s*(?:\w+\.)?(\w+)(\s+(?:asc|desc))?(\s+nulls\s+(?:first|last))?\s*$")


def sat_sort_by_asked_metric(question: str, sql: str) -> str:
    """P2-3, 3 Dec: a place-wise pending-SAT answer leads with the metric asked for but was sorted by another one.
    'What is the SAT pending count by zone?' (unqualified = the whole, installed_not_sat) came back
    ORDER BY ... eligible_pending_sat DESC on 4 of 8 grouped answers 25 Nov - 3 Dec (ed9e6ed4, b01b5bfd, 978950fe,
    d36c9b0c), so the list ran in the part's order under the whole's headline. Asked metric: 'not yet due' ->
    not_yet_due, 'eligible' -> eligible_pending_sat, otherwise the whole. Only the top-level ORDER BY key that is
    another SAT composition column is swapped, and only when the asked column is an output alias of that SELECT;
    place-name / GROUPING / rate keys and every filter and count stay as written."""
    if not sql or not pending_sat_count_question(question or ""):
        return sql
    masked = _mask(sql)
    depth = _depths(masked)
    if _NOT_YET_DUE_Q_RE.search(question):
        wanted, others = _SAT_NOT_DUE, (_SAT_WHOLE, *_SAT_ELIGIBLE)
    elif _ELIGIBLE_Q_RE.search(question):
        wanted, others = _SAT_ELIGIBLE, (_SAT_WHOLE, *_SAT_NOT_DUE)
    else:
        wanted, others = (_SAT_WHOLE,), (*_SAT_ELIGIBLE, *_SAT_NOT_DUE)
    order = [m for m in re.finditer(r"\border\s+by\b", masked) if depth[m.start()] == 0]
    if len(order) != 1:
        return sql
    start = order[0].end()
    end = next((m.start() for m in re.finditer(r"\b(?:limit|offset|fetch)\b|;", masked)
                if m.start() > start and depth[m.start()] == 0), len(masked))
    head = masked[:order[0].start()]
    target = next((c for c in wanted if any(depth[m.start()] == 0 for m in re.finditer(rf"\bas\s+{c}\b", head))), None)
    if not target:
        return sql
    keys, pos = [], start
    for i in range(start, end + 1):
        if i == end or (masked[i] == "," and depth[i] == 0):
            keys.append((pos, i))
            pos = i + 1
    edits = []
    for lo, hi in keys:
        m = _ORDER_KEY_RE.match(masked[lo:hi])
        if m and m.group(1) in others:
            if any(_ORDER_KEY_RE.match(masked[a:b]) and _ORDER_KEY_RE.match(masked[a:b]).group(1) == target
                   for a, b in keys):
                return sql  # the asked metric is already a sort key: the order was chosen on purpose
            span = sql[lo:hi]
            lead = span[:len(span) - len(span.lstrip())]
            trail = span[len(span.rstrip()):]
            edits.append((lo, hi, lead + target + (m.group(2) or "").upper() + (m.group(3) or "").upper() + trail))
    if len(edits) != 1:
        return sql
    lo, hi, text = edits[0]
    return sql[:lo] + text + sql[hi:]


# --------------------------------------------------------------------------- pending-SAT count without its split

_SAT_SPLIT_PROBLEM = "a count of meters without / pending SAT needs the total AND its split"
_SAT_COMMON_COLUMNS = {"project", "discom", "zone", "circle", "division", "sub_division", "category", "meter_type"}
_SAT_AGEING = "gold_non_sat_ageing_snapshot"
_SAT_MI = "gold_mi_sat_invoice_snapshot"


def _sat_split_parts(sql: str):
    """(filters, place column, rollup, limit) of a one-table pending-SAT count the split can be rebuilt from, else None.
    Accepted: one SELECT (no CTE / JOIN / UNION / subquery) FROM one of the two snapshots; every output is SUM over
    meter_count (FILTERs allowed -- age bands are dropped with them) or the one place column / its GROUPING label;
    WHERE = AND of conditions on columns both snapshots have (plus sat_stage IS NULL on the MI-vs-SAT one);
    GROUP BY nothing, or one such column (plain or ROLLUP)."""
    import sqlglot
    from sqlglot import exp
    try:
        tree = sqlglot.parse_one(sql, dialect="postgres")
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(tree, exp.Select) or tree.args.get("with") or tree.args.get("joins") \
            or tree.find(exp.Union) or len(list(tree.find_all(exp.Select))) != 1:
        return None
    tables = [t.name.lower() for t in tree.find_all(exp.Table)]
    if len(tables) != 1 or tables[0] not in (_SAT_AGEING, _SAT_MI):
        return None
    group = tree.args.get("group")
    place, rollup = None, False
    if group:
        cols = [c.name.lower() for c in group.find_all(exp.Column)]
        rollup = bool(group.args.get("rollup")) or bool(group.find(exp.Rollup))
        if len(set(cols)) != 1 or cols[0] not in _SAT_COMMON_COLUMNS or group.args.get("cube") \
                or group.args.get("grouping_sets"):
            return None
        place = cols[0]
    for e in tree.expressions:
        inner = e.this if isinstance(e, exp.Alias) else e
        names = {c.name.lower() for c in inner.find_all(exp.Column)}
        aggs = list(inner.find_all(exp.AggFunc))
        if place and names == {place} and aggs and all(isinstance(a, exp.Grouping) for a in aggs):
            continue  # the ROLLUP label: CASE WHEN GROUPING(place) = 1 THEN 'Total' ELSE ... END
        if aggs:
            sums = list(inner.find_all(exp.Sum))
            if not sums or any(not isinstance(s.this, exp.Column) or s.this.name.lower() != "meter_count" for s in sums):
                return None
        elif not (place and names == {place}):
            return None
    filters = []
    where = tree.args.get("where")
    if where:
        def conjuncts(node):
            return conjuncts(node.left) + conjuncts(node.right) if isinstance(node, exp.And) else [node]
        for c in conjuncts(where.this):
            names = {col.name.lower() for col in c.find_all(exp.Column)}
            text = c.sql(dialect="postgres")
            if tables[0] == _SAT_MI and re.fullmatch(r"(?i)\s*sat_stage\s+is\s+null\s*", text):
                continue
            if not names or not names <= _SAT_COMMON_COLUMNS or c.find(exp.Select) or isinstance(c, exp.Or):
                return None
            filters.append(text)
    limit = tree.args.get("limit")
    return filters, place, rollup, (limit.sql(dialect="postgres") if limit else "")


def sat_split_rebuild(question: str, sql: str) -> str:
    """P3-2 (3 Dec): a plain pending-SAT count that reads only one figure. The entity check's split rule
    ('needs the total AND its split', same trigger: this runs it) was the top repeat repair since 30 Nov -- 9 of 19
    first-attempt failures still failing under current code, every one the same simple shape (one SUM over the
    Non-SAT card or the MI-vs-SAT snapshot, an optional place filter, an optional ROLLUP by one place), each costing a
    ~7.7k-token LLM round. The split is rebuilt exactly as the rule's hint and the verified examples write it: the
    overall shape of 'How many installed meters have not yet cleared SAT?' or the project-wise shape of 'SAT pending
    count project-wise', with the same place filter in both snapshots and sorted by the whole. Anything outside that
    shape is left for the repair as before."""
    low = (sql or "").lower()
    if not low or (_SAT_AGEING not in low and _SAT_MI not in low) or not pending_sat_count_question(question or ""):
        return sql
    if _ELIGIBLE_Q_RE.search(question) or _NOT_YET_DUE_Q_RE.search(question):
        return sql  # a part was named ('eligible meters in Agra still pending SAT'): left to the rule's repair
    from gmr_agents.checks import entity_check as _E
    try:
        if not any(p.startswith(_SAT_SPLIT_PROBLEM) for p in _E.check(question or "", [sql])):
            return sql
    except Exception:  # noqa: BLE001
        return sql
    parts = _sat_split_parts(sql)
    if not parts:
        return sql
    filters, place, rollup, limit = parts
    where = (" WHERE " + " AND ".join(filters)) if filters else ""
    if place is None:
        eligible = f"(SELECT SUM(meter_count) FROM public.{_SAT_AGEING}{where})"
        new = (f"SELECT SUM(meter_count) AS total_mi,\n"
               f"       SUM(meter_count) FILTER (WHERE sat_stage IS NULL) AS installed_not_sat_total,\n"
               f"       {eligible} AS of_which_eligible_pending_sat,\n"
               f"       SUM(meter_count) FILTER (WHERE sat_stage IS NULL)\n"
               f"         - {eligible} AS of_which_not_yet_due\n"
               f"FROM public.{_SAT_MI}{where}")
    else:
        label = (f"CASE WHEN GROUPING(u.{place}) = 1 THEN 'Total' ELSE UPPER(u.{place}) END" if rollup
                 else f"UPPER(u.{place})")
        new = (f"SELECT {label} AS {place},\n"
               f"       SUM(u.not_sat) AS installed_not_sat, SUM(u.pending) AS eligible_pending_sat,\n"
               f"       SUM(u.not_sat) - SUM(u.pending) AS not_yet_due\n"
               f"FROM (SELECT LOWER({place}) AS {place}, CASE WHEN sat_stage IS NULL THEN meter_count ELSE 0 END "
               f"AS not_sat, 0 AS pending\n"
               f"      FROM public.{_SAT_MI}{where}\n"
               f"      UNION ALL\n"
               f"      SELECT LOWER({place}), 0, meter_count FROM public.{_SAT_AGEING}{where}) u\n"
               f"GROUP BY {'ROLLUP (u.' + place + ')' if rollup else 'u.' + place}\n"
               f"ORDER BY {'GROUPING(u.' + place + ') DESC, ' if rollup else ''}installed_not_sat DESC")
    if limit:
        new += f"\n{limit}"
    try:
        if any(p.startswith(_SAT_SPLIT_PROBLEM) for p in _E.check(question or "", [new])):
            return sql
    except Exception:  # noqa: BLE001
        return sql
    return new


_SUBSTR_LIKE_RE = re.compile(r"((?:\b(?:lower|upper)\s*\(\s*)?(?:\w+\.)?\w+\s*\)?)\s+(i?like)\s+'%([a-z][a-z ]{1,30})%'",
                             re.I)


def place_substring_like(sql: str, names=None) -> str:
    """LIKE '%agra%' on a name column also matches PrayAGRAj (4 Dec live: 'only Agra warehouses' listed
    Prayagraj_HW and headlined 33,714 of a 68,933 total). When the pattern is a place name found INSIDE another
    known place name, it is matched at a word start only (start, or after a space / '_' / '-' / '('). Same rows
    otherwise; both Postgres and Athena take LIKE ... ESCAPE."""
    if "like" not in sql.lower():
        return sql
    if names is None:
        from gmr_agents.execution import hierarchy
        names = hierarchy.place_names()
    words = {w for n in names for w in re.findall(r"[a-z]+", str(n).lower())}

    def inside_other(value: str) -> bool:
        return any(value in w and not w.startswith(value) for w in words if w != value)

    def repl(m: re.Match) -> str:
        col, op, value = m.group(1), m.group(2), m.group(3).lower().strip()
        if value not in words or not inside_other(value):
            return m.group(0)
        alts = [f"'{value}%'", f"'% {value}%'", f"'%\\_{value}%' ESCAPE '\\'", f"'%-{value}%'", f"'%({value}%'"]
        return "(" + " OR ".join(f"{col} {op} {a}" for a in alts) + ")"

    return _SUBSTR_LIKE_RE.sub(repl, sql)


def fix(question: str, sql: str, catalog=None) -> str:
    """The SQL with every mechanical fix applied (unchanged when none applies). Never raises."""
    if not sql:
        return sql
    for step in (lambda s: blank_area_ranking(question or "", s), lambda s: union_missing_columns(s, catalog),
                 lambda s: lpf_ageing(question or "", s), rollup_unmapped_total, not_sat_unfiltered,
                 default_month_one_value, lambda s: technical_latest_month(s, catalog),
                 lambda s: unmapped_place_ranking(question or "", s),
                 lambda s: sat_split_rebuild(question or "", s),
                 lambda s: sat_sort_by_asked_metric(question or "", s), place_substring_like):
        try:
            sql = step(sql)
        except Exception:
            pass
    return sql
