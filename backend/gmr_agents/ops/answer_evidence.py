"""Structured answer evidence for questions.jsonl (P1-2, 2 Dec).

What an answer showed, kept so the benchmark (eval/benchmark) can grade a logged answer later on its own
evidence, without re-running its SQL against data that has since moved:

  kpi_tiles   every tile: label, column, value, formatted value, unit, which row(s) it came from, metric_id
  figures     headline figures read from the result: one-row values / Total-row values, overall vs component
  relations   whole / parts relations that hold in the result (business-rule compositions, total = sum of columns)
  result      the result rows, bounded (LOG_RESULT_MAX_ROWS / _COLS / _CELL_CHARS), person-identifying columns
              left out; `complete` says whether every row and column is there
  extra_results  the same for each extra query
  insights    the insight lines shown with the answer

Rules:
  * Code only, from what the pipeline already holds in memory: no LLM call, no database query.
  * metric_id only from an authoritative mapping -- business_rules.yaml `compositions`, when the column IS the
    declared whole / part and the SQL reads the composition's tables. Never guessed from a label.
  * Never raises into the answer: build() returns {} (and logs) on any failure; every size is configurable
    (shared/config.py LOG_*), and the whole block is capped at LOG_EVIDENCE_MAX_BYTES (rows dropped first).
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

from shared import config

log = logging.getLogger(__name__)

EVIDENCE_VERSION = 1

# Columns that name or reach a person: never written to the log (consumer / technician names, phone numbers,
# addresses, e-mail, ID documents, bank accounts). Meter / DT / feeder codes are operational IDs and stay.
_PII_COL_RE = re.compile(
    r"(?:^|_)(?:consumer|customer|owner|person|contact|technician|tech|user|employee|emp|staff|supervisor|"
    r"father|husband|applicant)_?name(?:$|_)|^name$|mobile|phone|e_?mail|address|aadhaa?r|"
    r"(?:^|_)pan(?:_no)?$|(?:bank_)?account_?(?:no|number)|ifsc|(?:^|_)dob$|birth", re.I)
_TOTAL_RE = re.compile(r"\s*(?:grand\s+)?total\b", re.I)


def _limit(name: str) -> int:
    return max(0, int(getattr(config, name, 0) or 0))


def _clean(v: Any) -> Any:
    """A JSON-safe cell: numbers stay numbers (NaN / inf -> None), text is capped."""
    if v is None or isinstance(v, bool):
        return v
    try:
        import numpy as np
        if isinstance(v, np.generic):
            v = v.item()
    except Exception:  # noqa: BLE001
        pass
    if isinstance(v, (int, float)):
        return None if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v
    try:
        import pandas as pd
        if not isinstance(v, (list, dict)) and pd.isna(v):
            return None
    except Exception:  # noqa: BLE001
        pass
    text = str(v)
    cap = _limit("LOG_CELL_MAX_CHARS")
    return text[:cap] if cap else text


def _num(v: Any) -> float | None:
    v = _clean(v)
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def _frame(obj: Any):
    """The DataFrame inside a result dict ({'result': df}) or the frame itself; None otherwise."""
    try:
        import pandas as pd
    except Exception:  # noqa: BLE001
        return None
    df = obj.get("result") if isinstance(obj, dict) else obj
    return df if isinstance(df, pd.DataFrame) else None


def _label_cols(df) -> list[str]:
    import pandas as pd
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def _total_mask(df):
    import pandas as pd
    mask = pd.Series(False, index=df.index)
    for c in _label_cols(df):
        mask |= df[c].astype(str).str.match(_TOTAL_RE)
    return mask


def _grouping(df, row) -> dict[str, Any]:
    return {str(c): _clean(row[c]) for c in _label_cols(df) if _clean(row[c]) is not None}


# --------------------------------------------------------------------------- #
# metric ids (authoritative only)
# --------------------------------------------------------------------------- #

def metric_ids(sql: str | None, compositions: list[dict] | None) -> dict[str, dict]:
    """column -> {'metric_id', 'role', 'composition'} for the declared composition columns this SQL can hold:
    the SQL reads every table of the composition and the column name is the declared whole / part itself."""
    out: dict[str, dict] = {}
    low = str(sql or "").lower()
    for comp in compositions or []:
        whole, parts = str(comp.get("whole") or ""), list((comp.get("parts") or {}).keys())
        if not whole or not parts or not all(str(t).lower() in low for t in comp.get("tables") or []):
            continue
        out.setdefault(whole, {"metric_id": whole, "role": "whole", "composition": whole})
        for p in parts:
            out.setdefault(p, {"metric_id": p, "role": "part", "composition": whole})
    return out


# --------------------------------------------------------------------------- #
# tiles
# --------------------------------------------------------------------------- #

def tiles(kpis: list | None, meta: list | None = None, ids: dict[str, dict] | None = None) -> list[dict]:
    """Structured KPI tiles (at most LOG_MAX_TILES). `meta` (presentation/blocks.py kpi_meta) is used only when it
    lines up one-to-one with the tiles; otherwise the column is left out rather than guessed."""
    kpis = [k for k in (kpis or []) if isinstance(k, dict)]
    meta = meta if isinstance(meta, list) and len(meta) == len(kpis) else [None] * len(kpis)
    cap = _limit("LOG_MAX_TILES")
    out = []
    for k, m in list(zip(kpis, meta))[:cap or None]:
        m = m if isinstance(m, dict) else {}
        col = m.get("column")
        tile = {"label": _clean(k.get("label")), "value": _num(k.get("value")),
                "formatted_value": _clean(k.get("formatted_value")), "unit": _clean(k.get("unit"))}
        if m.get("null"):
            tile["value"] = None  # the tile shows 0 for a missing value; the evidence says it was missing
        if col is not None:
            tile["column"] = str(col)
            tile["source"] = m.get("source")
            tile["row_basis"] = m.get("row_basis")
            if m.get("grouping"):
                tile["grouping"] = {str(a): _clean(b) for a, b in m["grouping"].items()}
            if ids and str(col) in ids:
                tile["metric_id"] = ids[str(col)]["metric_id"]
                tile["role"] = ids[str(col)]["role"]
        out.append(tile)
    return out


# --------------------------------------------------------------------------- #
# headline figures + relations
# --------------------------------------------------------------------------- #

def figures(df, labels: dict | None = None, ids: dict[str, dict] | None = None,
            relations: list[dict] | None = None) -> list[dict]:
    """The result's whole-scope figures: every numeric cell of a one-row result, or of its single Total row.
    `scope` = overall unless a relation (declared composition / total = sum of columns) makes it a component."""
    import pandas as pd
    if df is None or df.empty:
        return []
    if len(df) == 1:
        row, basis = df.iloc[0], "single_row"
    else:
        tot = df[_total_mask(df)]
        if len(tot) != 1:
            return []
        row, basis = tot.iloc[0], "total_row"
    parts = {p for r in relations or [] for p in r.get("parts") or []}
    wholes = {r.get("whole") for r in relations or []}
    grouping = _grouping(df, row) if basis == "total_row" else {}
    out = []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        fig = {"column": str(c), "label": (labels or {}).get(c) or str(c).replace("_", " ").title(),
               "value": _num(row[c]), "row_basis": basis,
               "scope": "component" if c in parts and c not in wholes else "overall"}
        if grouping:
            fig["grouping"] = grouping
        if ids and str(c) in ids:
            fig["metric_id"], fig["role"] = ids[str(c)]["metric_id"], ids[str(c)]["role"]
        out.append(fig)
    return out[:_limit("LOG_RESULT_MAX_COLS") or None]


def relations(sql: str | None, df, compositions: list[dict] | None) -> list[dict]:
    """Whole / parts relations that hold in this result, found by the same code checks the answer writer is given
    (presentation/analyst.py): declared compositions, OVERALL-vs-PARTS FILTERs, total column = sum of columns."""
    from gmr_agents.presentation import analyst
    out: list[dict] = []
    if df is None or df.empty:
        return out
    for comp in compositions or []:
        if analyst.declared_parts(sql, df, [comp]):
            out.append({"kind": "declared_composition", "whole": comp["whole"],
                        "parts": list((comp.get("parts") or {}).keys()), "checked": "every row"})
    for line in (analyst.overall_and_parts(sql, df) or "").splitlines():
        m = re.search(r"\): (\w+) is the overall figure; (.+?) are the same count limited", line)
        if m:
            how = ("overlap" if "OVERLAP" in line else "exact_split" if "split it exactly" in line else "partial")
            out.append({"kind": "sql_filter_parts", "whole": m.group(1),
                        "parts": [p.strip() for p in m.group(2).split(",")], "how": how})
    head = analyst.headline_column(df)
    if head:
        out.append({"kind": "total_column", "whole": str(head[0]), "parts": [str(p) for p in head[1]],
                    "checked": "every row"})
    return out


# --------------------------------------------------------------------------- #
# bounded result rows
# --------------------------------------------------------------------------- #

def result(df, row_count: int | None = None) -> dict | None:
    """The result rows, bounded, with person-identifying columns left out. Total rows are always kept."""
    if df is None:
        return None
    cols_all = [str(c) for c in df.columns]
    dropped = [c for c in cols_all if _PII_COL_RE.search(c)]
    keep = [c for c in df.columns if str(c) not in dropped]
    max_cols, max_rows = _limit("LOG_RESULT_MAX_COLS"), _limit("LOG_RESULT_MAX_ROWS")
    if max_rows == 0:
        return {"columns": [], "rows": [], "row_count": int(row_count if row_count is not None else len(df)),
                "complete": False, "dropped_columns": dropped, "off": True}
    keep = keep[:max_cols] if max_cols else keep
    sub = df[keep]
    if len(sub) > max_rows:
        tot = _total_mask(sub)
        idx = list(sub.index[:max_rows]) + [i for i in sub.index[tot] if i not in set(sub.index[:max_rows])]
        sub = sub.loc[idx]
    seen: dict[str, int] = {}
    names = []
    for c in sub.columns:  # duplicate column names would collapse in a record
        seen[str(c)] = seen.get(str(c), 0) + 1
        names.append(str(c) if seen[str(c)] == 1 else f"{c}_{seen[str(c)]}")
    rows = [{n: _clean(v) for n, v in zip(names, r)} for r in sub.itertuples(index=False)]
    total = int(row_count if row_count is not None else len(df))
    out = {"columns": names, "rows": rows, "row_count": total,
           "complete": len(rows) >= total and len(keep) == len(cols_all) and len(df) == total}
    if dropped:
        out["dropped_columns"] = dropped
    return out


# --------------------------------------------------------------------------- #
# the record block
# --------------------------------------------------------------------------- #

def _insights(items: list | None) -> list[str]:
    cap_n, cap_c = _limit("LOG_MAX_INSIGHTS"), _limit("LOG_INSIGHT_MAX_CHARS")
    if not cap_n:
        return []
    out = []
    for x in (items or [])[:cap_n]:
        text = x if isinstance(x, str) else json.dumps(x, default=str, ensure_ascii=False)
        out.append(text[:cap_c] if cap_c else text)
    return out


def _fit(block: dict) -> dict:
    """Cap the block at LOG_EVIDENCE_MAX_BYTES: extra results' rows go first, then the main result's rows
    (each dropped result is marked incomplete); figures, relations and tiles are kept."""
    cap = _limit("LOG_EVIDENCE_MAX_BYTES")

    def size() -> int:
        return len(json.dumps(block, default=str, ensure_ascii=False).encode("utf-8"))

    if not cap or size() <= cap:
        return block
    for key in ("extra_results", "result"):
        frames = block.get(key)
        for fr in ([frames] if isinstance(frames, dict) else frames or []):
            if isinstance(fr, dict) and fr.get("rows"):
                fr["rows"], fr["complete"], fr["trimmed"] = [], False, "LOG_EVIDENCE_MAX_BYTES"
                if size() <= cap:
                    return block
    if size() > cap:  # still too large (very long insights): keep the first lines only
        while block.get("insights") and size() > cap:
            block["insights"].pop()
    return block


def build(state: dict, compositions: list[dict] | None = None) -> dict:
    """The evidence fields to merge into the questions.jsonl record. {} when there is nothing to keep or on any
    failure (logged) -- logging never breaks an answer."""
    try:
        if compositions is None:
            from gmr_agents.catalog import business_rules
            compositions = business_rules.compositions()
        plan = state.get("plan") or {}
        sql = plan.get("sql")
        ids = metric_ids(sql, compositions)
        block: dict[str, Any] = {"evidence_v": EVIDENCE_VERSION,
                                 "kpi_tiles": tiles(state.get("kpis"), state.get("kpi_meta"), ids),
                                 "insights": _insights(state.get("insights"))}
        if state.get("refused"):
            return _fit(block)
        filters = [str(f)[:300] for f in plan.get("filters") or []][:12]
        group_by = [str(g.get("alias") or g.get("source_column")) if isinstance(g, dict) else str(g)
                    for g in plan.get("group_by") or []][:8]
        if filters:
            block["filters"] = filters
        if group_by:
            block["group_by"] = group_by
        df = _frame(state.get("result"))
        if df is not None and not df.empty:
            rels = relations(sql, df, compositions)
            block["relations"] = rels
            block["figures"] = figures(df, plan.get("labels") or {}, ids, rels)
            block["result"] = result(df, state.get("row_count"))
        extras = [_frame(x) for x in state.get("extra_results") or []]
        if extras:
            block["extra_results"] = [result(x) if x is not None else None for x in extras]
        return _fit(block)
    except Exception:  # noqa: BLE001
        log.warning("answer evidence not built for %s", state.get("trace_id"), exc_info=True)
        return {}
