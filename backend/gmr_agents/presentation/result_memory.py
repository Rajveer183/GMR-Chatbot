"""Result memory: 'Which one is highest?' / 'sabse zyada kis zone mein?' / 'top 2?' answered from the figures of the
answer just shown -- by code, no LLM call, no query (4 Dec 2026).

Only when the stored result is enough to answer. Every condition below falls back to the normal pipeline:
  * the message is a CONTINUE question about the answer (resolvers/conversation_state.py) with a direction that
    does not depend on the metric (highest / lowest / most / least / top N / bottom N -- never best / worst, where
    'most reliable OEM' means the LOWEST defect rate);
  * it names no new measure, place, period or breakdown, and any level it names is the one the table is by;
  * the previous answer is the turn just before, its result was small (main._rank_values: 2-12 items, one label
    column) and COMPLETE (not cut by LIMIT, no HAVING -- main._turn_context 'complete');
  * the column is clear: the only one, or the one the message / previous question names.
Figures are the stored ones, never recomputed or estimated; ties are named as ties.
"""

from __future__ import annotations

import re

from gmr_agents.resolvers import conversation_state as CS
from gmr_agents.resolvers import query_encoder

_MAX_RE = re.compile(r"\b(?:highest|most|max(?:imum)?|top|biggest|largest|greatest)\b", re.I)
_MIN_RE = re.compile(r"\b(?:lowest|least|fewest|min(?:imum)?|bottom|smallest)\b", re.I)
_METRIC_DEPENDENT_RE = re.compile(r"\b(?:best|worst|better|worse|good|bad|perform\w*|reliable|efficient)\b", re.I)
_LEVEL_WORDS = {"project": "project|cluster", "zone": "zone", "circle": "circle", "division": "division",
                "sub_division": "sub[- ]?division", "discom": "discom", "feeder": "feeder", "substation": "substation",
                "oem": "oem|make|vendor|manufacturer", "month": "month", "warehouse": "warehouse|store",
                "technician": "technician", "category": "category|type", "day": "day|date", "week": "week"}
_NOT_PLACE_RE = re.compile(r"^(?:unmapped|no hierarchy|unknown|not mapped|blank|none|null|n/?a|others?|-)$", re.I)
_SYN = {"pct": "percentage percent %", "perc": "percentage percent %", "mi": "installed installation installations",
        "qty": "quantity", "cnt": "count", "avg": "average", "sat": "sat"}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z%]+", str(text).lower()))


def _col_words(col: str) -> set[str]:
    parts = re.split(r"[_\s]+", col.lower())
    return set(parts) | {w for p in parts for w in _SYN.get(p, "").split()}


_ACRONYMS = {"sat": "SAT", "mi": "MI", "om": "O&M", "dt": "DT", "dtr": "DTR", "pf": "PF", "oem": "OEM", "sku": "SKU",
             "pct": "%", "kwh": "kWh", "mu": "MU", "pmpm": "PMPM", "ci": "CI"}


def _label(col: str) -> str:
    words = re.sub(r"\s+", " ", re.sub(r"_", " ", col)).strip().split(" ")
    return " ".join(_ACRONYMS.get(w.lower(), w) for w in words)


def _fmt(value: float, col: str) -> str:
    text = f"{value:,.2f}".rstrip("0").rstrip(".") if value != int(value) else f"{int(value):,}"
    return f"{text}%" if re.search(r"pct|percent|%", col, re.I) and abs(value) <= 100 else text


def _named_level(text: str) -> str | None:
    for level, rx in _LEVEL_WORDS.items():
        if re.search(rf"\b(?:{rx})s?\b", text, re.I):
            return level
    return None


def _pick_column(values: dict, message: str, prev_q: str) -> str | None:
    cols = list(values)
    if len(cols) == 1:
        return cols[0]
    for words in (_words(message), _words(prev_q)):
        scored = sorted(cols, key=lambda c: -len(_col_words(c) & words))
        best = len(_col_words(scored[0]) & words)
        if best and best > len(_col_words(scored[1]) & words):
            return scored[0]
    # Parts plus their total (consumer / dtr / feeder / total): the message names no part, so it is the total.
    totals = [c for c in cols if re.fullmatch(r"(?:grand_)?total|overall|all|total_\w+|\w+_total", c, re.I)]
    return totals[0] if len(totals) == 1 else None


_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5,
             "5th": 5, "sixth": 6, "6th": 6, "seventh": 7, "7th": 7, "eighth": 8, "8th": 8, "ninth": 9, "9th": 9,
             "tenth": 10, "10th": 10, "dusra": 2, "doosra": 2, "dusre": 2, "teesra": 3, "tisra": 3, "teesre": 3,
             "chautha": 4, "paanchva": 5, "दूसरा": 2, "दूसरे": 2, "तीसरा": 3, "तीसरे": 3, "चौथा": 4, "पहला": 1}
# 'the second one' / '2nd zone' / 'number 3' / 'dusra wala' -- an ordinal pointing at a row as shown.
_ORDINAL_RE = re.compile(r"(?:\b(?:the\s+)?(" + "|".join(k for k in _ORDINALS if k.isascii()) + r")\b\s*"
                         r"(?:one|ones|wala|wali|vala|item|row|place|entry|zone|project|circle|division|feeder|"
                         r"warehouse|oem|month|week|day)?\b|\b(?:number|no\.?|#)\s*(\d{1,2})\b|("
                         + "|".join(k for k in _ORDINALS if not k.isascii()) + "))", re.I)
# 'best' / 'worst' follow the measure's direction: more installations is better, more pending SAT is worse. Only
# when the column / question says which (both or neither: the pipeline answers).
_UP_GOOD_RE = re.compile(r"install|collect|revenue|complet|done|achiev|progress|coverage|accura|commission|"
                         r"resolv|closed|success|sat_?pass|recover|billed|paid", re.I)
_UP_BAD_RE = re.compile(r"pending|loss|defect|fail|complain|outage|overdue|violat|tamper|ageing|aging|backlog|"
                        r"delay|fault|error|stock_?out|open|interrupt|unbilled|arrear|due|non_?sat|gap|short", re.I)


def _best_direction(text: str, col: str, prev_q: str) -> str | None:
    """'max' / 'min' for best / worst over this column, or None when the direction is not clear."""
    if not re.search(r"\b(?:best|worst)\b", text, re.I) or re.search(
            r"\b(?:better|worse|good|bad|perform\w*|reliable|efficient)\b", text, re.I):
        return None
    about = f"{col} {prev_q}"
    good, bad = bool(_UP_GOOD_RE.search(about)), bool(_UP_BAD_RE.search(about))
    if good == bad:
        return None
    if bad and not re.search(r"pct|percent|rate|ratio|share|%", col, re.I):
        return None  # fewest pending / complaints is often just the smallest place: a judgement, not a pick
    up = "max" if good else "min"
    return up if re.search(r"\bbest\b", text, re.I) else ("min" if up == "max" else "max")


def _ordinal(text: str) -> int | None:
    m = _ORDINAL_RE.search(text)
    if not m:
        return None
    word = (m.group(1) or m.group(3) or "").lower()
    n = _ORDINALS.get(word) if word else int(m.group(2))
    return n if n and n >= 1 else None


def _ordinal_answer(text: str, n: int, latest: dict, ctx: dict, places) -> dict | None:
    """'What about the second one?' = the n-th row of the answer just shown, as it was ordered there."""
    ranks = ctx.get("ranks") or {}
    values = ranks.get("values") or {}
    key_col = str(ranks.get("label") or "")
    if not values or not key_col:
        return None
    level = _named_level(text)
    if level and not re.search(rf"\b(?:{_LEVEL_WORDS[level]})", key_col.replace("_", " "), re.I):
        return None
    order = list(next(iter(values.values())))  # the result's row order (Total left out)
    if n > len(order):
        return None
    item = order[n - 1]
    unit_level = _label(key_col) or "item"
    parts = [f"{_label(c)} {_fmt(v[item], c)}" for c, v in values.items() if item in v]
    if not parts:
        return None
    prev_q = str(latest.get("resolved_question") or latest.get("question") or "")
    about = re.sub(r"[\s?.]*$", "", prev_q)
    nth = next((k for k, v in _ORDINALS.items() if v == n and k.isascii() and not k[0].isdigit()), f"#{n}")
    summary = (f"{item} is {nth} in the previous answer: {'; '.join(parts)}.\n\n"
               f"These figures are from the previous answer ({about}).")
    rows = [{unit_level: item, **{_label(c): v[item] for c, v in values.items() if item in v}}]
    table = {"id": "result_memory", "title": f"{item} ({nth} {unit_level})", "heading": None,
             "columns": list(rows[0]), "rows": rows, "page": 1, "page_size": 1, "total_rows": 1,
             "has_next": False, "has_previous": False}
    context = {**{k: v for k, v in ctx.items() if k not in ("codes", "tied_top", "kpis")},
               "keys": [item], "key_column": key_col, "kpis": [f"{nth} {unit_level}: {item}"],
               "singled_out": item, "memory_of": about}
    return {"summary": summary, "tables": [table], "kpis": [], "resolved_question": f"{about} -- the {nth} "
            f"{unit_level} shown ({item})", "context": {k: v for k, v in context.items() if v is not None},
            "picked": [item], "column": None, "followup_type": "CONTINUE"}


def answer(message: str, prior_turns: list[dict] | None, places: dict[str, str] | None = None) -> dict | None:
    """{"summary", "tables", "kpis", "resolved_question", "context"} or None (the pipeline answers it)."""
    if not prior_turns:
        return None
    text = CS.normalize(message)
    label = CS.classify(message, prior_turns, places)
    if label["type"] != "CONTINUE" or CS._WHY_RE.search(text):
        return None
    if len(text.split()) > 10:
        return None
    nth = _ordinal(message) or _ordinal(text)
    want_max, want_min = bool(_MAX_RE.search(text)), bool(_MIN_RE.search(text))
    best = None
    if nth is None and _METRIC_DEPENDENT_RE.search(text):
        best = "pending"  # decided once the column is known (_best_direction)
    elif nth is None and want_max == want_min:
        return None
    latest = prior_turns[-1]
    ctx = latest.get("context") or {}
    ranks = ctx.get("ranks") or {}
    values = ranks.get("values") or {}
    # An ordinal reads the rows as shown (a LIMIT-cut top 5 still has its 2nd row); a highest / lowest needs them all.
    if not values or not (ctx.get("complete") or nth) or CS.latest_data_turn(prior_turns) is not latest:
        return None
    enc = query_encoder.encode(text)
    if any(enc.get(k) for k in ("relative_period", "months", "years", "dates", "breakdown_by", "projects", "oems",
                                "categories", "sat_stages")) or CS._found_places(text, places):
        return None  # a new period / place / breakdown / filter: a new query
    prev_q = str(latest.get("resolved_question") or latest.get("question") or "")
    if CS._measures(text) - CS._measures(prev_q):
        return None
    if nth is not None:
        return _ordinal_answer(text, nth, latest, ctx, places)
    key_col = str(ranks.get("label") or "")
    level = _named_level(text)
    if level and not re.search(rf"\b(?:{_LEVEL_WORDS[level]})", key_col.replace("_", " "), re.I):
        return None  # 'which zone' asked of a project-wise table
    col = _pick_column(values, text, prev_q)
    if col is None:
        return None
    if best is not None:
        way = _best_direction(text, col, prev_q)
        if way is None:
            return None  # 'most reliable OEM' = the LOWEST defect rate: direction unclear here, the pipeline answers
        want_max, want_min = way == "max", way == "min"
    every = {k: float(v) for k, v in values[col].items()}
    # 'Unmapped' / 'No hierarchy' buckets are not a place: left out of the pick, as SQL place rankings do
    # (entity_check 'ranks real places only'), and named with their value so nothing is hidden.
    items = {k: v for k, v in every.items() if not _NOT_PLACE_RE.match(k.strip())}
    left_out = [k for k in every if k not in items]
    if len(items) < 2:
        return None
    order = sorted(items, key=items.get, reverse=want_max)
    n = int(enc.get("top_n") or 1)
    if n >= len(order):
        return None
    what = _label(col)
    unit_level = _label(key_col) or "item"
    direction = "highest" if want_max else "lowest"
    edge = items[order[0]]
    tied = [k for k in order if round(items[k], 6) == round(edge, 6)]
    if n == 1 and len(tied) > 1:
        lead = (f"{len(tied)} are tied for the {direction} {what}, at {_fmt(edge, col)} each: "
                f"{', '.join(tied)}.")
        picked = tied
    elif n == 1:
        lead = f"{order[0]} has the {direction} {what}: {_fmt(edge, col)}."
        nxt = order[1]
        lead += f" Next is {nxt} at {_fmt(items[nxt], col)}."
        picked = [order[0]]
    else:
        picked = order[:n]
        lead = (f"The {direction} {n} by {what}: "
                + "; ".join(f"{k} ({_fmt(items[k], col)})" for k in picked) + ".")
    if left_out:
        lead += " (" + ", ".join(f"{k}: {_fmt(every[k], col)}" for k in left_out) + f" -- not a {unit_level}, left out.)"
    about = re.sub(r"[\s?.]*$", "", prev_q)
    summary = f"{lead}\n\nThese figures are from the previous answer ({about})."
    rows = [{unit_level: k, what: every[k]} for k in [*order, *left_out]]
    table = {"id": "result_memory", "title": f"{what} by {unit_level} ({direction} first)", "heading": None,
             "columns": [unit_level, what], "rows": rows, "page": 1, "page_size": len(rows),
             "total_rows": len(rows), "has_next": False, "has_previous": False}
    resolved = f"{about} -- which {unit_level} has the {direction} {what}?"
    # The next turn sees THIS answer: the row(s) it named, not the previous table's every row. Live 4 Dec: with the
    # copied keys (TRIVENI, KASHI, AGRA) 'Break it down by zone' after 'TRIVENI has the highest' lost Triveni.
    context = {**{k: v for k, v in ctx.items() if k not in ("codes", "tied_top", "kpis")},
               "keys": picked, "key_column": key_col,
               "kpis": [f"{direction} {what}: {k} {_fmt(items[k], col)}" for k in picked],
               "singled_out": picked[0] if len(picked) == 1 else None, "memory_of": about}
    return {"summary": summary, "tables": [table], "kpis": [], "resolved_question": resolved,
            "context": {k: v for k, v in context.items() if v is not None}, "picked": picked, "column": col,
            "followup_type": label["type"]}
