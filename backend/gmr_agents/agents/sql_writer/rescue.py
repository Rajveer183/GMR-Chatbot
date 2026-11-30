"""Rescue step: one more, better-informed plan for a question the normal plan could not answer.

The normal plan sees the rules of its top 2 topics and the closest verified examples. A question that
combines KPIs no example combines ('installs per technician vs SAT % by zone'), or a broad / why question
('what is going wrong in Kashi'), can fall outside both: the planner says 'unanswerable', or every query it
writes fails. Today the user then gets a refusal. Before that refusal, this step re-plans ONCE with:

  * METRICS   -- the semantic layer (catalog/data/semantic_layer.yaml): each KPI the question touches as one
                 building block (table, formula with its required filters, date column) plus the split-by
                 columns read from the live catalog, and the rules for combining two metrics;
  * DRIVERS   -- for why / open questions, the measures that usually explain the asked one
                 (catalog/data/domain_knowledge.yaml), fetched as extra queries so the answer can test them;
  * DECOMPOSE -- answer in steps: one query per metric (main sql + up to 3 extra_queries); code lines the
                 results up on their shared place column (presentation/stats.line_up) before the answer.

Cost: nothing for a question that already works -- the step runs only where the pipeline would otherwise
refuse, so prompts, tokens and latency of every answered question stay exactly as they were (replay gate).
Switch: RESCUE_ENABLED=1 (default off).
"""

from __future__ import annotations

import logging
import os
import re

import yaml

log = logging.getLogger(__name__)

_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "catalog", "data")
SEMANTIC_PATH = os.path.join(_DIR, "semantic_layer.yaml")
DOMAIN_PATH = os.path.join(_DIR, "domain_knowledge.yaml")
_CACHE: dict[str, tuple[float, dict]] = {}

MAX_METRICS = 6          # metric lines sent (~45 tokens each)
_DIMS = ["project", "cluster", "discom", "discom_code", "zone", "circle", "division", "sub_division", "sub_station",
         "feeder_code", "dtr_code", "category", "progress_category", "meter_type", "oem", "warehouse", "sku",
         "technician_name", "complaint_type", "age_key", "sat_stage", "sat_status", "meter_no", "meter_serial_number"]
_WHY_OPEN_RE = re.compile(
    r"\b(?:why|reason\w*|driv\w*|explain\w*|caus\w*|going wrong|problem\w*|issue\w*|focus|risk\w*|worry|"
    r"health\w*|perform\w*|overall|status|what should|kyun|kyon)\b", re.I)
_STOP = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "is", "are", "was", "be", "by", "with", "what",
         "which", "how", "many", "much", "show", "me", "give", "list", "each", "per", "their", "its", "this", "that",
         "last", "month", "week", "year", "today", "all", "most", "more", "than", "than", "do", "does", "have", "has"}


def enabled() -> bool:
    return os.environ.get("RESCUE_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")


def _load(path: str) -> dict:
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {}
    hit = _CACHE.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except Exception:
        log.warning("rescue: could not read %s", path, exc_info=True)
        data = {}
    _CACHE[path] = (mtime, data)
    return data


def metrics() -> dict[str, dict]:
    return _load(SEMANTIC_PATH).get("metrics") or {}


def combine_rules() -> list[str]:
    return list(_load(SEMANTIC_PATH).get("combine") or [])


def measures() -> dict[str, dict]:
    return _load(DOMAIN_PATH).get("measures") or {}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9&%]+", str(text or "").lower())
    out = {w for w in words if w not in _STOP and len(w) > 1}
    # crude stemming: 'installs' / 'installed' / 'installation' meet on 'install'
    return out | {w[:7] for w in out if len(w) > 7} | {w.rstrip("s") for w in out}


def _phrases_hit(text: str, phrases: list[str]) -> int:
    low = f" {str(text or '').lower()} "
    return sum(2 for p in phrases if p and f" {p.lower()}" in low)


def _score(question: str, qtok: set[str], key: str, words: list[str], name: str, tables: str = "") -> float:
    base = _tokens(" ".join([key.replace("_", " "), name, tables.replace("_", " ")]))
    return _phrases_hit(question, words) + len(qtok & base) + 0.5 * len(qtok & _tokens(" ".join(words)))


def _table_name(ref: str) -> str:
    return str(ref or "").split(".")[-1].strip()


def pick_metrics(question: str, tables: list[str] | None = None, k: int = MAX_METRICS) -> list[str]:
    """Metric ids for the question, best first: wording matches, then the tables the triage named."""
    qtok = _tokens(question)
    named = {str(t).lower() for t in tables or []}
    scored = []
    for key, m in metrics().items():
        s = _score(question, qtok, key, m.get("words") or [], m.get("name") or "", m.get("table") or "")
        if _table_name(m.get("table")).lower() in named:
            s += 2
        if s >= 1:  # a half-point synonym overlap alone ('wrong' in 'wrong feeder') is not a match
            scored.append((s, key))
    scored.sort(key=lambda x: -x[0])
    return [k_ for _s, k_ in scored[:k]]


def pick_drivers(question: str) -> list[tuple[str, dict]]:
    """[(measure id, measure)] whose words the why / open question uses (at most 2)."""
    if not _WHY_OPEN_RE.search(question or ""):
        return []
    qtok = _tokens(question)
    scored = []
    for key, m in measures().items():
        s = _score(question, qtok, key, m.get("words") or [], "")
        if s > 0:
            scored.append((s, key, m))
    scored.sort(key=lambda x: -x[0])
    out = [(k, m) for _s, k, m in scored[:2]]
    return out or [("overall", measures().get("overall") or {})]


def dimensions(table_ref: str) -> list[str]:
    """Split-by columns of a table, read from the live catalog (never stale); [] when it is unknown."""
    try:
        from gmr_agents.catalog.catalog import get_catalog
        meta = get_catalog("all").get_table(_table_name(table_ref))
    except Exception:
        return []
    if meta is None:
        return []
    cols = {c.column_name.lower() for c in meta.columns}
    return [d for d in _DIMS if d in cols]


def _metric_line(key: str, m: dict) -> str:
    dims = dimensions(m.get("table") or "")
    parts = [f"- {key} ({m.get('name', key)}): {m.get('table')} -- {m.get('measure')}"]
    if m.get("date"):
        parts.append(f"date: {m['date']}")
    if dims:
        parts.append(f"split by: {', '.join(dims)}")
    if m.get("note"):
        parts.append(f"note: {m['note']}")
    return "; ".join(parts)


def _domain(table_ref: str) -> str:
    return "mdm" if str(table_ref or "").lower().startswith(("hes_gold.", "hes_silver.")) else "wfm"


def plan_scope(question: str, triage: dict) -> tuple[list[str], str | None]:
    """(tables of the picked metrics, the OTHER system when they span WFM and MDM -- else None). The rescue
    re-plan puts those tables in the schema and opens both catalogs, as the cross-engine retry does (live 30 Nov:
    'OEM tamper alerts per 1,000 installed' was routed to MDM only and the WFM install table was rejected)."""
    keys, _lines = _keys_and_drivers(question, triage)
    all_m = metrics()
    refs = [all_m[k]["table"] for k in keys if k in all_m]
    tables = list(dict.fromkeys(_table_name(r).lower() for r in refs))
    own = (triage or {}).get("domain") or "wfm"
    other = next((d for d in dict.fromkeys(_domain(r) for r in refs) if d != own), None)
    return tables, other


def _keys_and_drivers(question: str, triage: dict) -> tuple[list[str], list[str]]:
    q = " ".join([str(question or ""), str((triage or {}).get("question") or "")])
    keys = pick_metrics(q, (triage or {}).get("tables"))
    drivers = pick_drivers(q)
    driver_lines, driver_keys = [], []
    for mkey, m in drivers:
        for d in m.get("drivers") or []:
            if not isinstance(d, (list, tuple)) or len(d) < 2:
                continue
            driver_lines.append(f"- {mkey}: check {d[0]} -- {d[1]}")
            if d[0] in metrics():
                driver_keys.append(d[0])
        if m.get("action"):
            driver_lines.append(f"  usual next step if confirmed: {m['action']}")
    if driver_keys:
        # why / open: the asked measure (best wording match) and its drivers -- not every loosely matching metric
        keys = keys[:2] + driver_keys
    return list(dict.fromkeys(keys))[:MAX_METRICS], driver_lines


def section(question: str, triage: dict) -> str:
    """The RESCUE block appended to the plan prompt ('' when nothing in the semantic layer matches)."""
    keys, driver_lines = _keys_and_drivers(question, triage)
    all_m = metrics()
    lines = [_metric_line(k, all_m[k]) for k in keys if k in all_m]
    if not lines:
        return ""
    out = ["RESCUE -- the first plan could not answer this question. Do NOT reply unanswerable when the metrics "
           "below can give its figures. Answer it in STEPS: one query per metric the question needs (sql = the "
           "first, extra_queries = up to 3 more, each small), every one grouped by the SAME place / category column "
           "when the question compares places, so code can line them up by name. Use each metric's formula and "
           "required filters exactly as written. Only if none of them holds the figures, reply unanswerable and "
           "say which figure is missing.",
           "COMBINING METRICS:", *[f"- {r}" for r in combine_rules()],
           "METRICS (semantic layer -- formula, date column, split-by columns):", *lines]
    if driver_lines:
        out += ["DRIVERS TO TEST (why / open question: fetch the asked measure AND these, same place and period, so "
                "the answer can say which ones the figures support; never claim a driver the figures do not show):",
                *driver_lines]
    return "\n".join(out)
