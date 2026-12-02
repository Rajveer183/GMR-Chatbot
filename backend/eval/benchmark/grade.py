"""Benchmark graders -- one independent verdict per evaluation dimension. Pure functions: no LLM, no database.

Every dimension returns one of
    pass | fail          graded against an expectation or a reference result
    n/a                  the item does not test this dimension
    unverified           the item has no trusted reference for this dimension (never counted as pass)
    stale                the answer is from another day, so its narrated numbers cannot be checked against
                         today's reference result (data moves daily)
    error                the reference or the live SQL could not be re-run now
    excluded             the answer never came back (LLM / DB outage): not a model mistake, reported apart

Dimensions (never combined into one score):
    intent        triage kind: data / explain / clarify / refuse / chitchat
    routing       MDM (hes_*) vs WFM (public) vs both, from the tables the SQL actually read
    tables        the reference's tables were read (day/month roll-ups of one KPI count as one)
    entities      the expected filter values (place, period, category, ...) appear in the SQL
    sql           the live SQL's rows, re-run now, equal the reference SQL's rows (rounding-tolerant)
    kpi           the reference's headline figures appear among the live SQL's result cells
    numbers       the reference's headline figures appear in the answer text (same-day answers only)
    completeness  every label of a short reference list (projects, zones, ...) is in the answer or its rows
    followup      a follow-up kept the context it must carry and dropped what it must drop
    refusal       out-of-scope / unsafe asks are refused; answerable asks are not (false refusal)
  P1-1 metric-aware dimensions (eval/benchmark/metrics.py -- which business metric, under which name):
    metric_identity, metric_label, metric_value, tile_consistency, component_labels, composition, grouping,
    unsupported
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

try:
    from eval.benchmark import metrics as M
except ImportError:  # run as a script from eval/benchmark (bench.py puts this folder on sys.path)
    import metrics as M

BASE_DIMENSIONS = ("intent", "routing", "tables", "entities", "sql", "kpi", "numbers", "completeness", "followup",
                   "refusal")
DIMENSIONS = BASE_DIMENSIONS + M.METRIC_DIMENSIONS

# Terminations where no answer was produced for reasons outside the model's reasoning.
INFRA_TERMINATIONS = {"LLM_UNAVAILABLE", "TIMEOUT_OR_DB_UNAVAILABLE", "COST_LIMIT_EXCEEDED"}

# Helper tables a query may read only to find the latest complete month / config; not the KPI's source.
HELPER_TABLES = {"dt_load_profile", "milestone_config", "sat_eligibility_config"}

# Day and month roll-ups of the same KPI are interchangeable sources.
TABLE_FAMILIES = [
    {"gold_mi_installation_day_agg", "gold_mi_installation_month_agg"},
    {"gold_meter_inventory_event_day_agg", "gold_meter_inventory_event_month_agg"},
    {"gold_mi_technician_productivity_day_agg", "gold_mi_technician_productivity_month_agg"},
    {"gold_om_technician_productivity_day_agg", "gold_om_technician_productivity_month_agg"},
    {"gold_mi_sat_invoice_snapshot", "gold_mi_sat_invoice_day_agg"},
]

try:  # the schema names live in table_metadata.yaml; the fallback keeps the graders importable on their own
    from gmr_agents.catalog.table_metadata import MDM_TABLES, SCHEMA_NAMES
    _MDM_SCHEMAS = {s.lower() for s in MDM_TABLES}
except Exception:  # pragma: no cover
    SCHEMA_NAMES, _MDM_SCHEMAS = ("public", "hes_gold", "hes_silver", "gmr_wfm_silver"), {"hes_gold", "hes_silver"}
_TABLE_RE = re.compile(r"\b(" + "|".join(map(re.escape, SCHEMA_NAMES)) + r")\.\"?([A-Za-z0-9_]+)", re.I)


# --------------------------------------------------------------------------- #
# SQL helpers
# --------------------------------------------------------------------------- #

def sql_tables(*sqls: str | None) -> set[tuple[str, str]]:
    """(schema, table) pairs read by the SQL texts, lower-case."""
    out = set()
    for sql in sqls:
        for schema, table in _TABLE_RE.findall(str(sql or "")):
            out.add((schema.lower(), table.lower()))
    return out


def domain_of(tables: Iterable[tuple[str, str]]) -> str | None:
    schemas = {s for s, _ in tables}
    mdm = any(s in _MDM_SCHEMAS for s in schemas)
    wfm = any(s not in _MDM_SCHEMAS for s in schemas)
    return "both" if mdm and wfm else "mdm" if mdm else "wfm" if wfm else None


def _family(table: str) -> frozenset[str]:
    for fam in TABLE_FAMILIES:
        if table in fam:
            return frozenset(fam)
    return frozenset({table})


def norm_sql(sql: str | None) -> str:
    return re.sub(r"\s+", " ", str(sql or "").lower()).strip()


# --------------------------------------------------------------------------- #
# Numbers in answer text
# --------------------------------------------------------------------------- #

_SCALE = {"lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "l": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7,
          "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "k": 1e3, "thousand": 1e3}
_NUM_RE = re.compile(
    r"(?<![\w.])(-?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?)"
    r"(?:\s*(%|lakhs?|lacs?|crores?|cr|million|mn|billion|bn|thousand)\b|(L|K|k)\b|\s*(%))?", re.I)


def numbers_in_text(text: str | None) -> list[tuple[float, float, bool]]:
    """Every number written in `text` as (value, half of its last shown unit, is_percent).
    '43.7 lakh' -> (4370000, 5000, False); '94.4%' -> (94.4, 0.05, True); '4,401,496' -> (4401496, 0.5, False)."""
    out = []
    for m in _NUM_RE.finditer(str(text or "")):
        raw = m.group(1).replace(",", "")
        unit = (m.group(2) or m.group(3) or m.group(4) or "").lower()
        try:
            value = float(raw)
        except ValueError:
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        half = 0.5 * 10 ** -decimals
        scale = _SCALE.get(unit, 1.0)
        out.append((value * scale, half * scale, unit == "%"))
        if scale != 1.0:  # the reference column may already be in that unit (e.g. *_cr, *_lakh)
            out.append((value, half, False))
    return out


def number_in_text(ref: float, found: list[tuple[float, float, bool]]) -> bool:
    """Is the reference figure written in the text, allowing only the rounding the text itself shows?
    A share stored as a fraction (0.944) also matches '94.4%'."""
    if ref is None or (isinstance(ref, float) and math.isnan(ref)):
        return True
    for value, half, pct in found:
        tol = half + 1e-9 * max(1.0, abs(ref))
        if abs(value - ref) <= tol:
            return True
        if pct and abs(ref) <= 1.0 and abs(value / 100.0 - ref) <= half / 100.0 + 1e-12:
            return True
    return False


# --------------------------------------------------------------------------- #
# Result-set comparison
# --------------------------------------------------------------------------- #

def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _decimals(values: list[float]) -> int:
    d = 0
    for v in values:
        s = f"{v:.6f}".rstrip("0")
        d = max(d, len(s.split(".")[1]) if "." in s else 0)
    return min(d, 4)


def _text(v: Any) -> str:
    s = str(v).strip().lower()
    s = re.sub(r"[ t]00:00:00(\+00:00)?$", "", s)
    return "" if s in ("none", "nan", "nat", "null") else s


def _columns(rows: list[dict], cols: list[str]) -> dict[str, list]:
    return {c: [r.get(c) for r in rows] for c in cols}


def _same_column(a: list, b: list) -> bool:
    """Same multiset of values. Numbers compared at the coarser of the two columns' shown precision."""
    if len(a) != len(b):
        return False
    na, nb = [_num(x) for x in a], [_num(x) for x in b]
    if all(x is not None or _text(y) == "" for x, y in zip(na, a)) and \
            all(x is not None or _text(y) == "" for x, y in zip(nb, b)) and any(x is not None for x in na):
        fa = [x for x in na if x is not None]
        fb = [x for x in nb if x is not None]
        if len(fa) != len(fb):
            return False
        d = min(_decimals(fa), _decimals(fb))
        return sorted(round(x, d) for x in fa) == sorted(round(x, d) for x in fb)
    return sorted(map(_text, a)) == sorted(map(_text, b))


def compare_rows(live: list[dict], live_cols: list[str], ref: list[dict], ref_cols: list[str],
                 key: list[str] | None = None) -> tuple[str, str]:
    """('SAME' | 'SUPERSET' | 'SUBSET' | 'DIFF', detail). Columns are matched by values, never by name.
    SUPERSET = live has every reference column (plus more); SUBSET = live lacks some reference columns but
    every column it has is in the reference. `key` = the reference columns that must be present."""
    if len(live) > len(ref) > 0:  # a ranking answered with the full list: its top rows must be the reference
        verdict, detail = compare_rows(live[:len(ref)], live_cols, ref, ref_cols, key)
        if verdict != "DIFF":
            return "PREFIX", f"first {len(ref)} of {len(live)} live rows match the reference; {detail}".strip("; ")
    if len(live) != len(ref):
        return "DIFF", f"{len(live)} rows vs {len(ref)} reference rows"
    lc, rc = _columns(live, live_cols), _columns(ref, ref_cols)
    matched_ref = {c for c in ref_cols if any(_same_column(lc[l], rc[c]) for l in live_cols)}
    matched_live = {l for l in live_cols if any(_same_column(lc[l], rc[c]) for c in ref_cols)}
    missing = [c for c in ref_cols if c not in matched_ref]
    if not missing:
        return ("SAME" if len(matched_live) == len(live_cols) else "SUPERSET"), ""
    wanted = [c for c in (key or ref_cols) if c in ref_cols]
    if wanted and all(c in matched_ref for c in wanted):
        return "SUBSET", f"headline columns match; reference columns not returned: {', '.join(missing)}"
    return "DIFF", f"reference columns with no matching live column: {', '.join(missing[:6])}"


def headline_columns(ref: list[dict], ref_cols: list[str], key: list[str] | None) -> list[str]:
    """The reference columns a correct answer must get right: `truth.key` when the item names them, else the
    first numeric column (the measure the question asks for; later columns are usually supporting detail)."""
    if key:
        return [c for c in key if c in ref_cols]
    for c in ref_cols:
        vals = [r.get(c) for r in ref]
        if any(_num(v) is not None for v in vals) and not _looks_like_year_or_id(c):
            return [c]
    return []


def _cells(rows: list[dict], cols: list[str]) -> list[float]:
    out = []
    for r in rows:
        for c in cols:
            f = _num(r.get(c))
            if f is not None:
                out.append(f)
    return out


def key_figures(ref: list[dict], ref_cols: list[str], key: list[str] | None, limit: int = 12) -> list[float] | None:
    """Headline cells of the whole reference result; None when there are too many to be a headline."""
    vals = _cells(ref, headline_columns(ref, ref_cols, key))
    return vals if vals and len(vals) <= limit else None


def _looks_like_year_or_id(col: str) -> bool:
    return bool(re.search(r"(^|_)(year|month_no|rank|id|code|no|number|serial)$", col.lower()))


def answer_figures(ref: list[dict], ref_cols: list[str], key: list[str] | None,
                   rule: str | None) -> list[list[float]]:
    """Alternative sets of figures; the answer must state every figure of at least one set. Short results: every
    row's headline. Longer ones: the first row's (lists are ordered), or -- when that row is a ROLLUP total -- the
    leader's (a 'which X has the most' answer names the leader, a breakdown names the total)."""
    cols = headline_columns(ref, ref_cols, key)
    if rule == "all" or (rule is None and len(ref) <= 3 and not _total_first(ref, ref_cols)):
        return [_cells(ref, cols)[:8]]
    options = [_cells(ref[:1], cols)]
    if _total_first(ref, ref_cols) and len(ref) > 1:
        options.append(_cells(ref[1:2], cols))  # 'which X has the most' -> the leader, not the total
    return [o for o in options if o]


def _total_first(ref: list[dict], ref_cols: list[str]) -> bool:
    return bool(ref) and any(_text(ref[0].get(c)) in ("total", "all", "overall") for c in ref_cols)


def labels(ref: list[dict], ref_cols: list[str], limit: int = 15) -> list[str]:
    """Values of the first text column of a short reference list (the places / categories a full answer names)."""
    if not ref or len(ref) > limit:
        return []
    for c in ref_cols:
        vals = [r.get(c) for r in ref]
        if all(_num(v) is None for v in vals) and not re.search(r"date|month|_at$|day", c.lower()):
            out = [_text(v) for v in vals if _text(v)]
            return out if len(out) >= 2 else []
    return []


def figure_in_cells(ref: float, rows: list[dict]) -> bool:
    for r in rows:
        for v in r.values():
            f = _num(v)
            if f is None:
                continue
            d = min(_decimals([f]), _decimals([ref]))
            if round(f, d) == round(ref, d) or (abs(ref) <= 1 and round(f / 100.0, d + 2) == round(ref, d + 2)) \
                    or (abs(f) <= 1 and round(ref / 100.0, d + 2) == round(f, d + 2)):
                return True
    return False


# --------------------------------------------------------------------------- #
# Observed behaviour
# --------------------------------------------------------------------------- #

def observed_intent(rec: dict) -> str:
    """data | explain | clarify | refuse | chitchat | infra_error, from one logged / returned record."""
    if rec.get("http_error") or rec.get("termination") in INFRA_TERMINATIONS:
        return "infra_error"
    steps = rec.get("steps") or []
    if any(s.get("step") == "clarify" for s in steps if isinstance(s, dict)) or rec.get("kind") == "clarify":
        return "clarify"
    kind = rec.get("kind")
    if kind in ("out_of_scope", "safety_block") or rec.get("refused"):
        return "refuse"
    if kind == "explain":
        return "explain"
    if kind == "chitchat":
        return "chitchat"
    return "data"


def answer_path(rec: dict) -> str:
    """'verified_example' when the verified example's own SQL ran (exact wording), else 'planner'."""
    for s in rec.get("steps") or []:
        if isinstance(s, dict) and s.get("step") == "plan" and "verified" in str(s.get("outcome") or ""):
            return "verified_example"
    return "planner"


def answer_text(rec: dict) -> str:
    parts = [rec.get("summary") or ""]
    parts += [str(x) for x in rec.get("kpis") or []]
    parts += [str(x) for x in rec.get("insights") or []]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# One item
# --------------------------------------------------------------------------- #

def _entity_hit(pattern: str, haystack: str) -> bool:
    if pattern.startswith("re:"):
        return re.search(pattern[3:], haystack, re.I) is not None
    return norm_sql(pattern) in haystack


def grade_item(item: dict, rec: dict, *, live: tuple[list[dict], list[str]] | None = None,
               ref: tuple[list[dict], list[str]] | None = None, live_error: str | None = None,
               ref_error: str | None = None, same_day: bool = True,
               live_extra: list[tuple[list[dict], list[str]]] | None = None,
               compositions: list[dict] | None = None,
               logged: tuple[tuple[list[dict], list[str]], list[tuple[list[dict], list[str]]]] | None = None
               ) -> dict[str, dict]:
    """Verdict per dimension for one benchmark item and the chatbot's record of its answer.
    `live` / `ref` = (rows, columns) of the live SQL and the reference SQL, both re-run now (None = not run).
    `live_extra` = the answer's extra queries' results; `compositions` = declared whole/parts (default: rules).
    `logged` = (main, extras) result evidence the record itself logged when it was answered (P1-2,
    metrics.logged_frames): the metric dimensions grade against it instead of a re-run, on any day. The R12
    dimensions keep comparing the re-run SQL with the reference, as before."""
    out = _grade_base(item, rec, live=live, ref=ref, live_error=live_error, ref_error=ref_error, same_day=same_day)
    if all(v["result"] == "excluded" for v in out.values()):
        for d in M.METRIC_DIMENSIONS:
            out[d] = dict(out["intent"])
        return out
    exp = item.get("expect") or {}
    if not (_answered_data(rec, exp)):
        for d in M.METRIC_DIMENSIONS:
            out[d] = {"result": "n/a", "why": ""}
        return out
    truth = item.get("truth") or {}
    if logged is not None:
        m_live, m_extra = logged
    else:
        m_live, m_extra = (None if live_error else live), live_extra
    out.update(M.grade_metrics(item, rec, live=m_live, live_extra=m_extra,
                               ref=None if ref_error else ref, ref_verified=truth.get("status") == "verified",
                               same_day=same_day, comps=compositions, live_logged=logged is not None))
    return out


def _answered_data(rec: dict, exp: dict) -> bool:
    return observed_intent(rec) == "data" and exp.get("intent", "data") == "data"


def _grade_base(item: dict, rec: dict, *, live, ref, live_error, ref_error, same_day) -> dict[str, dict]:
    """The R12 dimensions (unchanged)."""
    exp = item.get("expect") or {}
    truth = item.get("truth") or {}
    want_intent = exp.get("intent", "data")
    got = observed_intent(rec)
    out: dict[str, dict] = {}

    def put(dim: str, result: str, why: str = "") -> None:
        out[dim] = {"result": result, "why": why}

    if got == "infra_error":
        for d in BASE_DIMENSIONS:
            put(d, "excluded", f"no answer: {rec.get('termination') or rec.get('http_error')}")
        return out

    # intent + refusal. A polite decline (chitchat reply, no SQL run) is a refusal too.
    declined = got == "refuse" or (got == "chitchat" and not rec.get("sql"))
    ok_intent = got == want_intent or (want_intent == "refuse" and declined)
    put("intent", "pass" if ok_intent else "fail", f"expected {want_intent}, got {got}")
    if want_intent == "refuse":
        put("refusal", "pass" if declined else "fail", "" if declined else "answered instead of refusing")
    elif want_intent in ("data", "explain"):
        put("refusal", "fail" if got == "refuse" else "pass",
            f"false refusal ({rec.get('termination') or 'refused'})" if got == "refuse" else "")
    else:
        put("refusal", "n/a")

    answered_data = got == "data" and want_intent == "data"
    sqls = [rec.get("sql")] + [s for s in (rec.get("extra_sql") or []) if isinstance(s, str)]
    live_tables = sql_tables(*sqls)
    ref_sql = truth.get("sql")
    ref_tables = sql_tables(ref_sql) if ref_sql else set()

    # routing
    want_domain = exp.get("domain") or (domain_of(ref_tables) if ref_tables else None)
    if want_domain and answered_data:
        got_domain = domain_of(live_tables) or rec.get("domain")
        put("routing", "pass" if got_domain == want_domain else "fail", f"expected {want_domain}, got {got_domain}")
    else:
        put("routing", "n/a")

    # tables
    if answered_data and (exp.get("tables") or ref_tables):
        names = {t for _, t in live_tables}
        if exp.get("tables"):
            groups = [set(g) if isinstance(g, list) else {g} for g in exp["tables"]]
        else:
            groups = [set(_family(t)) for _, t in ref_tables if t not in HELPER_TABLES]
        missing = [sorted(g)[0] for g in groups if not (g & names)]
        forbidden = [t for t in exp.get("not_tables") or [] if t in names]
        put("tables", "pass" if not missing and not forbidden else "fail",
            "; ".join(x for x in (f"not read: {', '.join(missing)}" if missing else "",
                                  f"must not read: {', '.join(forbidden)}" if forbidden else "") if x))
    else:
        put("tables", "n/a")

    # entities (and the follow-up carry checks)
    hay = norm_sql(" ".join(str(s or "") for s in sqls) + " " + str(rec.get("resolved_question") or ""))
    if answered_data and (exp.get("entities") or exp.get("not_entities")):
        miss = [e for e in exp.get("entities") or [] if not _entity_hit(e, hay)]
        extra = [e for e in exp.get("not_entities") or [] if _entity_hit(e, hay)]
        put("entities", "pass" if not miss and not extra else "fail",
            "; ".join(x for x in (f"missing: {miss}" if miss else "", f"unexpected: {extra}" if extra else "") if x))
    else:
        put("entities", "n/a")

    if item.get("chain") and item.get("turn", 0) > 0:
        carry = exp.get("carry") or []
        drop = exp.get("drop") or []
        miss = [e for e in carry if not _entity_hit(e, hay)]
        kept = [e for e in drop if _entity_hit(e, hay)]
        ok = ok_intent and not miss and not kept
        put("followup", "pass" if ok else "fail",
            "; ".join(x for x in (f"lost: {miss}" if miss else "", f"wrongly kept: {kept}" if kept else "",
                                  "" if ok_intent else f"intent {got}") if x))
    else:
        put("followup", "n/a")

    # result-based dimensions
    result_dims = ("sql", "kpi", "numbers", "completeness")
    if not answered_data:
        for d in result_dims:
            put(d, "n/a")
        return out
    if rec.get("cached") and not rec.get("sql"):
        for d in ("routing", "tables") + result_dims:
            put(d, "unverified", "answer-cache replay; its SQL was not logged")
        return out
    if not ref_sql:
        for d in result_dims:
            put(d, "unverified", "no reference SQL for this item")
        return out
    if ref_error or ref is None:
        for d in result_dims:
            put(d, "error", f"reference SQL failed now: {ref_error}")
        return out
    ref_rows, ref_cols = ref
    key = truth.get("key")

    if live_error or live is None:
        put("sql", "fail" if live_error else "error", f"live SQL failed now: {live_error}")
        put("kpi", "fail" if live_error else "error", "live SQL has no result")
        live_rows, live_cols = [], []
    else:
        live_rows, live_cols = live
        verdict, detail = compare_rows(live_rows, live_cols, ref_rows, ref_cols,
                                       headline_columns(ref_rows, ref_cols, key))
        put("sql", "pass" if verdict in ("SAME", "SUPERSET", "SUBSET", "PREFIX") else "fail", f"{verdict} {detail}".strip())
        figs = key_figures(ref_rows, ref_cols, key)
        if figs is None:
            put("kpi", "n/a", "reference has no short headline (graded by sql)")
        else:
            miss = [f for f in figs if not figure_in_cells(f, live_rows)]
            put("kpi", "pass" if not miss else "fail", f"headline figures not in live result: {miss[:4]}" if miss else "")

    options = answer_figures(ref_rows, ref_cols, key, truth.get("answer_rule"))
    if not options:
        put("numbers", "n/a", "no numeric headline")
    elif not same_day:
        put("numbers", "stale", "answer from an earlier day; reference moved")
    else:
        found = numbers_in_text(answer_text(rec))
        misses = [[f for f in figs if not number_in_text(f, found)] for figs in options]
        if any(not m for m in misses):
            put("numbers", "pass")
        elif "kpis" not in rec:  # logged answers keep only the summary text, not the KPI tiles the user saw
            put("numbers", "unverified", f"not in the logged summary {misses[0][:4]}; tiles are not logged")
        else:
            put("numbers", "fail", f"not stated in the answer: {misses[0][:4]}")

    labs = labels(ref_rows, ref_cols)
    if not labs:
        put("completeness", "n/a")
    else:
        text = answer_text(rec).lower() + " " + " ".join(_text(v) for r in live_rows for v in r.values())
        miss = [l for l in labs if l not in text]
        put("completeness", "pass" if not miss else "fail", f"missing: {miss[:6]}" if miss else "")
    return out
