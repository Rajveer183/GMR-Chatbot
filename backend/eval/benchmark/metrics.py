"""P1-1 metric-aware grading: is the figure the RIGHT business metric, under the right name? Pure functions: no LLM,
no database. grade.grade_item calls `grade_metrics` and reports each dimension on its own.

Ground truth used, and nothing else:
  * metric definitions   business_rules.yaml `compositions` (R16, business-approved 2 Dec): whole = sum of parts.
                         'Installed-not-SAT = eligible pending + not yet due'.
  * metric of a column   the SQL output column name, after stripping presentation affixes
                         (installed_not_sat_total, of_which_eligible_pending_sat -> the declared metric id).
  * metric of a phrase   LEXICON below: how the declared metrics are worded in answers and questions. It restates
                         the composition `meaning` texts ("'pending SAT' / 'without SAT' / 'not SAT done' in any
                         words"; "a question naming one part is answered with that part") -- it defines no metric.
                         A metric with no lexicon entry is never recognised in text (-> unverified, never pass).
  * values               the verified reference SQL re-run now; without one, the answer's own live SQL result is
                         the basis for LABEL checks only (its column names say what each figure is) -- never for
                         value correctness.

Metric identity is decided by words (the label next to a figure, the metric a tile is named after), never by
numerical similarity, and never by position (first / largest figure). Values are used only to say whether a
figure shown under a name really is that name's figure.

Dimensions (each pass | fail | n/a | unverified | stale):
  metric_identity    the narrative names the metric the question asks for (whole vs part, per the composition)
  metric_label       every figure shown under the asked metric's name (narrative and tiles) is that metric's value
  metric_value       the asked metric's scope figure (reference single row / Total row) is stated under its name
  tile_consistency   narrative and KPI tiles give the same value for every composition metric both show
  component_labels   every figure shown under another component's name is that component's value
  composition        stated whole = sum of stated parts (narrative and tiles separately), by the declared rule
  grouping           the answer's result is at the reference's grain (its group labels are all present)
  unsupported        every figure in narrative / tiles is supported by the answer's result
                     (gmr_agents/checks/number_check, the runtime's own rule)
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any

METRIC_DIMENSIONS = ("metric_identity", "metric_label", "metric_value", "tile_consistency", "component_labels",
                     "composition", "grouping", "unsupported")

# --------------------------------------------------------------------------- #
# Declared metrics
# --------------------------------------------------------------------------- #

# How the declared metrics are worded. Checked most specific first: a part's wording ('eligible meters pending
# SAT') also contains the whole's ('pending SAT'), so parts win. Hinglish forms seen in logged answers included.
LEXICON: dict[str, list[str]] = {
    "not_yet_due": [
        r"\bnot\s+yet\s+due\b", r"\bnot\s+due\b",
        r"\bafter\s+(?:the\s+)?(?:project'?s\s+)?(?:sat\s+)?cut-?\s?off\b", r"\bcut-?\s?off\s+ke\s+baad\b",
    ],
    "eligible_pending_sat": [
        # 'eligible' about SAT that is still pending -- not 'eligible MI' (the SAT-rate denominator)
        r"\beligible\b(?!\s+(?:mi\b|meters?\s+installed))(?=.{0,60}\b(?:pending|sat|due|baaki|clear|pass))",
        r"\b(?:pending|sat)\b.{0,30}\beligible\b(?!\s+mi\b)",
    ],
    "installed_not_sat": [
        r"\bpending\s+(?:for\s+)?sat\b", r"\bsat\b.{0,25}\bpending\b", r"\bsat[- ]pending\b",
        r"\bwithout\s+sat\b", r"\bnot\s+(?:yet\s+)?sat(?:[- ]done)?\b", r"\binstalled[- _]not[- _]sat\b",
        r"\b(?:not|n't)\s+(?:yet\s+)?(?:cleared|passed|completed|done)\s+sat\b", r"\byet\s+to\s+(?:clear|pass)\s+sat\b",
    ],
}
# Terms whose metric is not settled by the rules -> never classified ('non-SAT' is the Non-SAT card = eligible
# pending in one place and 'not SAT done' in another).
_AMBIGUOUS = re.compile(r"\bnon[- ]?sat\b", re.I)

_PREFIX = re.compile(r"^(?:of_which_|overall_|total_|grand_total_)")
_SUFFIX = re.compile(r"_(?:total|count|meters|cnt)$")


def compositions() -> list[dict]:
    try:
        from gmr_agents.catalog import business_rules
        return business_rules.compositions()
    except Exception:  # pragma: no cover - graders stay importable without the catalog
        return []


def metric_ids(comps: list[dict]) -> list[str]:
    out = []
    for c in comps:
        out += [c["whole"], *list(c.get("parts") or {})]
    return out


def snake(label: str) -> str:
    s = str(label or "").lower().replace("%", " pct ")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def column_metric(col: str, known: list[str]) -> str | None:
    """The declared metric an output column / tile label holds, by name: 'installed_not_sat_total',
    'Of Which Eligible Pending Sat' -> the metric id. None when the name is not a declared metric."""
    name = snake(col)
    for _ in range(3):
        if name in known:
            return name
        new = _SUFFIX.sub("", _PREFIX.sub("", name))
        if new == name:
            break
        name = new
    return name if name in known else None


def phrase_metric(text: str, known: list[str]) -> str | None:
    """The declared metric a phrase names (most specific first), or None."""
    t = str(text or "").lower()
    if not t.strip():
        return None
    for metric in ("not_yet_due", "eligible_pending_sat", "installed_not_sat"):
        if metric in known and any(re.search(p, t, re.I | re.S) for p in LEXICON.get(metric, [])):
            return metric
    return None


def question_metric(question: str, known: list[str]) -> str | None:
    """The metric a question asks for, per the composition rule: naming a part asks for that part, otherwise
    'pending SAT' (any words) asks for the whole. 'non-SAT' wording is not settled -> None."""
    q = str(question or "")
    if _AMBIGUOUS.search(q) and not re.search(r"\beligible\b|\bnot\s+yet\s+due\b", q, re.I):
        return None
    return phrase_metric(q, known)


def composition_of(metric: str, comps: list[dict]) -> dict | None:
    for c in comps:
        if metric == c["whole"] or metric in (c.get("parts") or {}):
            return c
    return None


# --------------------------------------------------------------------------- #
# Figures in text and tiles
# --------------------------------------------------------------------------- #

_NUM = re.compile(r"(?<![\w.])(-?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?)(\s*(?:%|lakhs?|lacs?|crores?|cr|million|mn)\b|%)?",
                  re.I)
_SCALE = {"lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7,
          "million": 1e6, "mn": 1e6}
_SEGMENT = re.compile(r"(?<!\d)\.(?!\d)|[;\n|•]|\.\s")
_CUT_AFTER = re.compile(r",|\(|\)|\band\b|\bof which\b|\bincluding\b|\bisme se\b|\baur\b|\bwhile\b|\bwith\b", re.I)
_CUT_BEFORE = re.compile(r",|\(|\)|\band\b|\bof which\b|\bisme se\b|\baur\b|\bthis comprises\b|\bcomprising\b", re.I)
# A figure that is a duration, a rate or money is not a count of the metric.
_NOT_COUNT_AFTER = re.compile(r"^\s*(?:days?|din|months?|years?|hours?|hrs?|percent|%|mu\b|kwh|rs\b|inr)", re.I)
_MONEY_BEFORE = re.compile(r"(?:rs\.?|inr|₹)\s*$", re.I)


def _value(raw: str, unit: str) -> tuple[float, float]:
    num = raw.replace(",", "")
    decimals = len(num.split(".")[1]) if "." in num else 0
    scale = _SCALE.get(unit.strip().lower(), 1.0)
    return float(num) * scale, 0.5 * 10 ** -decimals * scale


def labelled_figures(text: str, known: list[str]) -> list[dict]:
    """Count figures in `text` with the declared metric their own words name: {value, half, metric, phrase}.
    The label is the noun phrase right after the figure ('589,691 meters are pending SAT'), or -- in
    'Label: value' form, or when nothing follows -- the words right before it ('Eligible pending SAT: 263,249').
    Percentages, durations and money are skipped. metric None = no declared metric named next to it."""
    out = []
    for seg_no, seg in enumerate(_SEGMENT.split(str(text or ""))):
        nums = list(_NUM.finditer(seg))
        prev_took_after = False  # the words between two figures label only one of them
        for i, m in enumerate(nums):
            unit = (m.group(2) or "").strip().lower()
            if unit.startswith("%") or unit == "%":
                continue
            after_full = seg[m.end(): nums[i + 1].start() if i + 1 < len(nums) else len(seg)]
            before_full = seg[nums[i - 1].end() if i else 0: m.start()]
            if _NOT_COUNT_AFTER.match(after_full) or _MONEY_BEFORE.search(before_full):
                prev_took_after = False
                continue
            after = _CUT_AFTER.split(after_full)[0][:90]
            before = "" if prev_took_after else _CUT_BEFORE.split(before_full)[-1][-90:]
            b_metric, a_metric = phrase_metric(before, known), phrase_metric(after, known)
            if b_metric and re.search(r"[:=\-–]\s*$", before):
                metric, phrase, prev_took_after = b_metric, before, False
            elif a_metric:
                metric, phrase, prev_took_after = a_metric, after, True
            else:
                metric, phrase, prev_took_after = b_metric, before, False
            value, half = _value(m.group(1), unit)
            if 1990 <= value <= 2100 and "," not in m.group(1) and "." not in m.group(1):
                continue  # a year
            out.append({"value": value, "half": half, "metric": metric, "phrase": phrase.strip()[:80],
                        "raw": m.group(0).strip(), "seg": seg_no})
    return out


def parse_tiles(kpis: list | None, known: list[str]) -> list[dict]:
    """Logged tiles -> {label, value, half, metric}. Old records: 'Label: value' strings, the metric from the
    label (the column it shows), else the lexicon. P1-2 records (`kpi_tiles`): dicts carrying the tile's own
    `column` (and `metric_id` when the runtime had an authoritative one), so the metric is read, not guessed."""
    out = []
    for t in kpis or []:
        col = None
        if isinstance(t, dict):
            label, col = str(t.get("label") or ""), t.get("column")
            if "column" in t and t.get("value") is None:
                continue  # the evidence says the value was missing (the tile showed a placeholder)
            raw = str(t.get("formatted_value") if t.get("formatted_value") not in (None, "") else t.get("value") or "")
        else:
            label, _, raw = str(t).rpartition(": ")
        m = _NUM.search(raw)
        if not label or not m:
            continue
        value, half = _value(m.group(1), m.group(2) or "")
        if col is not None:
            metric = (t.get("metric_id") if t.get("metric_id") in known else None) or column_metric(str(col), known)
        else:
            metric = column_metric(label, known) or phrase_metric(label, known)
        out.append({"label": label, "value": value, "half": half, "pct": "%" in raw or "%" in label,
                    "metric": metric, **({"column": str(col)} if col is not None else {})})
    return out


def logged_tiles(rec: dict) -> list | None:
    """The tiles a record logged: structured `kpi_tiles` (P1-2) when present, else the 'Label: value' `kpis`
    strings (R19), else None (logged before 2 Dec 16:10)."""
    if rec.get("kpi_tiles") is not None:
        return rec["kpi_tiles"]
    return rec.get("kpis")


def logged_frames(rec: dict) -> tuple[tuple[list[dict], list[str]] | None, list[tuple[list[dict], list[str]]]]:
    """(main result, extra results) as (rows, columns) from the record's own logged evidence (P1-2), only when the
    logged result is COMPLETE (every row and column kept) -- else (None, []) and the grader re-runs the SQL.
    An incomplete extra result makes the whole set unusable: a figure from a missing row would read as unsupported."""
    res = rec.get("result")
    if not isinstance(res, dict) or not res.get("complete") or not isinstance(res.get("rows"), list):
        return None, []
    extras = []
    for x in rec.get("extra_results") or []:
        if not isinstance(x, dict) or not x.get("complete"):
            return None, []
        extras.append((x.get("rows") or [], x.get("columns") or []))
    return (res["rows"], res.get("columns") or []), extras


def _close(a: float, b: float, half: float) -> bool:
    return abs(a - b) <= half + 1e-9 * max(1.0, abs(b))


# --------------------------------------------------------------------------- #
# Reference / result values per metric
# --------------------------------------------------------------------------- #

def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _is_total(row: dict) -> bool:
    return any(isinstance(v, str) and re.match(r"\s*(?:grand\s+)?(?:total|all|overall)\b", v, re.I) for v in row.values())


def metric_values(rows: list[dict] | None, cols: list[str] | None, known: list[str]) -> dict[str, dict]:
    """metric -> {'values': every cell of its column, 'scope': the whole-scope figure (single row or Total row)}."""
    out: dict[str, dict] = {}
    if not rows or not cols:
        return out
    totals = [r for r in rows if _is_total(r)]
    for c in cols:
        metric = column_metric(c, known)
        if not metric or metric in out:
            continue
        vals = [f for f in (_num(r.get(c)) for r in rows) if f is not None]
        if not vals:
            continue
        scope = _num(rows[0].get(c)) if len(rows) == 1 else (_num(totals[0].get(c)) if len(totals) == 1 else None)
        out[metric] = {"values": vals, "scope": scope, "column": c}
    return out


def _owner(value: float, half: float, basis: dict[str, dict]) -> set[str]:
    return {m for m, b in basis.items() if any(_close(value, v, half) for v in b["values"])}


# --------------------------------------------------------------------------- #
# Generic helpers (any item)
# --------------------------------------------------------------------------- #

def _labels_of(rows: list[dict], cols: list[str]) -> dict[str, set[str]]:
    out = {}
    for c in cols:
        vals = [r.get(c) for r in rows]
        if vals and all(_num(v) is None for v in vals):
            s = {re.sub(r"\s+", " ", str(v).strip().lower()) for v in vals if v is not None and str(v).strip()}
            s = {re.sub(r"[ t]00:00:00(\+00:00)?$", "", x) for x in s}
            s = {x for x in s if not re.match(r"(?:grand\s+)?(?:total|all|overall)\b", x) and x not in ("none", "nan")}
            if s:
                out[c] = s
    return out


def grade_grouping(live: tuple[list[dict], list[str]] | None, ref: tuple[list[dict], list[str]] | None) -> tuple[str, str]:
    if ref is None:
        return "unverified", "no reference result"
    ref_rows, ref_cols = ref
    if len([r for r in ref_rows if not _is_total(r)]) < 2:
        return "n/a", "reference is one figure (no grouping)"
    ref_groups = {c: s for c, s in _labels_of(ref_rows, ref_cols).items() if len(s) >= 2}
    if not ref_groups:
        return "n/a", "reference has no label column"
    if live is None:
        return "unverified", "live result not available"
    live_groups = _labels_of(*live)
    missing = []
    for c, want in ref_groups.items():
        if not any(want <= got for got in live_groups.values()):
            best = max((len(want & got) for got in live_groups.values()), default=0)
            missing.append(f"{c} ({best}/{len(want)} groups found)")
    return ("pass", "") if not missing else ("fail", "reference grouping not in the answer's result: " + "; ".join(missing))


def _top_k_shares(frames: list[tuple[list[dict], list[str]]]) -> list[float]:
    """'top 3 together 48.1%': the answer writer is given these by presentation/analyst.py (SHARE OF TOTAL line),
    so they count as supported. Base = the Total row, else the column sum."""
    out = []
    for rows, cols in frames:
        items = [r for r in rows if not _is_total(r)]
        totals = [r for r in rows if _is_total(r)]
        for c in cols:
            vals = sorted((v for v in (_num(r.get(c)) for r in items) if v is not None), reverse=True)
            if len(vals) < 3:
                continue
            base = _num(totals[0].get(c)) if len(totals) == 1 else sum(vals)
            if base and base > 0:
                out += [100 * sum(vals[:k]) / base for k in range(2, min(6, len(vals)))]
    return out


def grade_unsupported(rec: dict, live_frames: list | None, tiles: list[dict]) -> tuple[str, str]:
    """Narrative / tile figures that the answer's own result does not support (runtime number_check rule)."""
    if live_frames is None:
        return "unverified", "live result not available"
    try:
        import pandas as pd
        from gmr_agents.checks import number_check as NC
    except Exception as exc:  # pragma: no cover
        return "unverified", f"number_check unavailable: {exc}"
    frames = [pd.DataFrame(rows, columns=cols) for rows, cols in live_frames]
    extra = " ".join(str(rec.get(k) or "") for k in ("question", "resolved_question"))
    extra += " " + " ".join(f"{s:.4f}" for s in _top_k_shares(live_frames))
    allowed = NC.allowed_values(frames, extra)
    narrative = "\n".join([str(rec.get("summary") or "")] + [str(x) for x in rec.get("insights") or []])
    bad = [f"narrative {x}" for x in NC.unsupported(narrative, allowed)]
    for t in tiles:
        raw = f"{t['value']:.6f}".rstrip("0").rstrip(".")
        if NC.unsupported(raw, allowed):
            bad.append(f"tile '{t['label']}' {raw}")
    return ("pass", "") if not bad else ("fail", "not supported by the answer's result: " + ", ".join(bad[:6]))


# --------------------------------------------------------------------------- #
# The metric dimensions for one answer
# --------------------------------------------------------------------------- #

def grade_metrics(item: dict, rec: dict, *, live: tuple[list[dict], list[str]] | None,
                  live_extra: list[tuple[list[dict], list[str]]] | None = None,
                  ref: tuple[list[dict], list[str]] | None, ref_verified: bool, same_day: bool,
                  comps: list[dict] | None = None, live_logged: bool = False) -> dict[str, dict]:
    """Verdict per metric dimension. `ref` = (rows, columns) re-run now; `live` = the answer's own result, re-run
    now, or -- `live_logged` -- its logged evidence from the moment it was answered (P1-2), which never goes
    stale: checks against it hold on any later day. None when not available."""
    live_fresh = same_day or live_logged
    comps = compositions() if comps is None else comps
    known = metric_ids(comps)
    out: dict[str, dict] = {}

    def put(dim: str, result: str, why: str = "") -> None:
        out[dim] = {"result": result, "why": why}

    exp = item.get("expect") or {}
    has_tiles = logged_tiles(rec) is not None
    tiles = parse_tiles(logged_tiles(rec), known) if has_tiles else []
    narrative = "\n".join([str(rec.get("summary") or "")] + [str(x) for x in rec.get("insights") or []])
    figs = labelled_figures(narrative, known)

    # ---- generic dimensions
    put(*(("grouping",) + grade_grouping(live, ref)))
    live_frames = None if live is None else [live] + list(live_extra or [])
    if not live_fresh and live_frames is not None:
        put("unsupported", "stale", "answer from an earlier day; its result has moved")
    else:
        put(*(("unsupported",) + grade_unsupported(rec, live_frames, tiles)))

    # ---- which declared metric does the question ask for, and is this answer about that composition at all?
    want = exp.get("metric") or question_metric(rec.get("resolved_question") or item.get("q") or rec.get("question"),
                                                known)
    if want == "none":
        want = None
    comp = composition_of(want, comps) if want else None
    ref_basis = metric_values(*(ref or (None, None)), known) if ref else {}
    live_basis: dict[str, dict] = {}
    for rows, cols in ([live] if live else []) + list(live_extra or []):
        for m, b in metric_values(rows, cols, known).items():
            live_basis.setdefault(m, b)
    members = [comp["whole"], *comp["parts"]] if comp else []
    evidence = set(ref_basis) | set(live_basis) | {t["metric"] for t in tiles if t["metric"]}
    in_scope = bool(comp) and (bool(exp.get("metric")) or bool(evidence & set(members)))
    if not in_scope:
        nothing_seen = bool(comp) and ref is None and live is None and not tiles
        verdict = "unverified" if nothing_seen else "n/a"
        why = ("question names no declared metric" if not want else
               f"no reference, result or tile to tell whether the {want} composition applies" if nothing_seen else
               f"neither the reference, the answer's SQL nor its tiles hold the {want} composition")
        for d in ("metric_identity", "metric_label", "metric_value", "tile_consistency", "component_labels",
                  "composition"):
            put(d, verdict, why)
        _generic_tile_labels(out, tiles, ref, live, ref_verified, same_day)
        return out

    named = [f for f in figs if f["metric"] in members]
    # 1. identity -- words only
    if any(f["metric"] == want for f in named):
        put("metric_identity", "pass", f"names {want}")
    elif named:
        # An unnamed figure that IS the declared sum of the stated parts is the whole in words the lexicon does
        # not know ('589,691 meters not yet in a SAT batch; of these ...'): not provable either way -> unverified.
        # (The rule's arithmetic only downgrades a fail; it never makes a pass.)
        unnamed_whole = None
        if want == comp["whole"]:
            part_figs = [[f for f in named if f["metric"] == p] for p in comp["parts"]]
            if all(part_figs):
                for f in figs:
                    if f["metric"] is None and any(_close(sum(x["value"] for x in c), f["value"],
                                                          f["half"] + sum(x["half"] for x in c))
                                                   for c in itertools.islice(itertools.product(*part_figs), 500)):
                        unnamed_whole = f
                        break
        if unnamed_whole:
            put("metric_identity", "unverified", f"{unnamed_whole['raw']} = sum of the stated parts, but named "
                                                 f"'{unnamed_whole['phrase']}' -- not a recognised name for {want}")
        else:
            put("metric_identity", "fail", f"asked for {want}; the answer names only "
                                           f"{sorted({f['metric'] for f in named})}")
    else:
        put("metric_identity", "unverified", "no figure in the narrative is named as a declared metric")

    # 2 / 5. labels -- a figure shown under metric X must be X's value, not another member's
    basis, basis_name = (ref_basis, "reference") if (ref_verified and set(ref_basis) & set(members)) else \
        (live_basis, "answer's own result columns")
    shown = [("narrative", f["metric"], f["value"], f["half"], f["raw"]) for f in named] + \
            [("tile", t["metric"], t["value"], t["half"], t["label"]) for t in tiles if t["metric"] in members]

    def label_verdict(targets: set[str]) -> tuple[str, str]:
        rows = [s for s in shown if s[1] in targets]
        if not rows:
            return "n/a", "no figure shown under these names"
        if not (set(basis) & set(members)):
            return "unverified", "no result holds the composition's columns to check figures against"
        if not (same_day if basis is ref_basis else live_fresh):
            return "stale", "answer from an earlier day; the values have moved"
        bad, ok = [], 0
        for where, metric, value, half, text in rows:
            owners = _owner(value, half, {m: b for m, b in basis.items() if m in members})
            if metric in owners:
                ok += 1
            elif owners:
                bad.append(f"{where} '{text}' = {value:,.0f} is {'/'.join(sorted(owners))}, shown as {metric}")
        if bad:
            return "fail", "; ".join(bad[:4]) + f" (basis: {basis_name})"
        return ("pass", f"basis: {basis_name}") if ok else ("unverified", "no shown figure matches a member's value")

    put("metric_label", *label_verdict({want}))
    put("component_labels", *label_verdict(set(members) - {want}))

    # 3. value -- the asked metric's scope figure, from the verified reference only
    rb = ref_basis.get(want) if ref_verified else None
    under = [s for s in shown if s[1] == want and s[0] == "narrative"]
    if rb is None:
        put("metric_value", "unverified", f"no verified reference holds {want}")
    elif not same_day:
        put("metric_value", "stale", "answer from an earlier day; reference moved")
    elif not under:
        put("metric_value", "fail" if named else "unverified",
            f"{want} is not stated under its name" if named else "narrative names no declared metric")
    else:
        targets = [rb["scope"]] if rb["scope"] is not None else rb["values"]
        hit = any(_close(v, t, h) for _, _, v, h, _ in under for t in targets)
        if rb["scope"] is None:
            hit = all(any(_close(v, t, h) for t in targets) for _, _, v, h, _ in under)
        put("metric_value", "pass" if hit else "fail",
            "" if hit else f"stated {[round(v) for _, _, v, _, _ in under][:4]} vs reference {targets[:4]}")

    # 4. tile vs narrative
    tile_by = {}
    for t in tiles:
        if t["metric"] in members:
            tile_by.setdefault(t["metric"], []).append(t)
    if not has_tiles:
        put("tile_consistency", "unverified", "KPI tiles were not logged for this answer")
    elif not tiles:
        put("tile_consistency", "unverified", "the answer had no KPI tiles")
    elif not tile_by:
        put("tile_consistency", "unverified", "no tile shows a composition metric")
    else:
        common = [m for m in tile_by if any(f["metric"] == m for f in named)]
        if not common:
            put("tile_consistency", "unverified", "narrative and tiles name no common metric")
        else:
            bad = []
            for m in common:
                nv = [f for f in named if f["metric"] == m]
                for t in tile_by[m]:
                    if not any(_close(f["value"], t["value"], max(f["half"], t["half"])) for f in nv):
                        bad.append(f"{m}: tile '{t['label']}' {t['value']:,.0f} vs narrative "
                                   f"{[round(f['value']) for f in nv][:3]}")
            put("tile_consistency", "pass" if not bad else "fail", "; ".join(bad[:4]) or f"agree on {common}")

    # 6. composition arithmetic -- whole = sum of parts, per source
    verdicts = []
    negative = [f"{s} {x['raw'] if s == 'narrative' else x['label']}" for s, xs in
                (("narrative", named), ("tile", [t for t in tiles if t["metric"] in members])) for x in xs
                if x["metric"] in comp["parts"] and x["value"] < 0]
    for source, items in (("narrative", [(f["metric"], f["value"], f["half"], f["seg"]) for f in named]),
                          ("tiles", [(t["metric"], t["value"], t["half"], 0) for t in tiles if t["metric"] in members])):
        wholes = [(v, h, s) for m, v, h, s in items if m == comp["whole"]]
        if not wholes or not all(any(m == p for m, *_ in items) for p in comp["parts"]):
            continue
        # A whole stated WITH its parts in one sentence must equal their sum. Wholes whose parts sit only in an
        # adjacent sentence ('A total of X. This comprises A and B.') must have at least one that adds up.
        # Per-place wholes listed with no parts of their own are not checked.
        def adds_up(w, wh, near):
            combos = itertools.islice(itertools.product(*near), 2000)
            return any(_close(sum(v for v, _ in c), w, wh + sum(h for _, h in c)) for c in combos)

        bad, adjacent = [], []
        for w, wh, s in wholes:
            own = [[(v, h) for m, v, h, ps in items if m == p and ps == s] for p in comp["parts"]]
            if all(own):
                if not adds_up(w, wh, own):
                    bad.append(w)
                adjacent.append(True)
                continue
            near = [[(v, h) for m, v, h, ps in items if m == p and abs(ps - s) <= 1] for p in comp["parts"]]
            if all(near):
                adjacent.append(adds_up(w, wh, near))
        if adjacent or bad:
            if adjacent and not any(adjacent):
                bad += [w for w, _, _ in wholes][:1]
            verdicts.append((source, bad))
    if negative:
        put("composition", "fail", f"negative part (a count cannot be below zero): {', '.join(negative[:3])}")
    elif not verdicts:
        put("composition", "n/a", "the answer does not state a whole together with every part")
    elif any(bad for _, bad in verdicts):
        put("composition", "fail", "; ".join(f"{s}: {comp['whole']} {[round(b) for b in bad][:3]} != "
                                             f"{' + '.join(comp['parts'])}" for s, bad in verdicts if bad))
    else:
        put("composition", "pass", f"{comp['whole']} = {' + '.join(comp['parts'])} in "
                                   f"{', '.join(s for s, _ in verdicts)}")
    return out


def _generic_tile_labels(out: dict, tiles: list[dict], ref, live, ref_verified: bool, same_day: bool) -> None:
    """Outside a declared composition: a tile named after a reference column (one-row / Total-row reference) must
    show that column's value. A tile showing ANOTHER column's value under this name is a label error."""
    if not tiles or not ref or not ref_verified:
        return
    rows, cols = ref
    if len(rows) != 1:
        rows = [r for r in rows if _is_total(r)]
        if len(rows) != 1:
            return
    row = rows[0]
    by_name = {snake(c): c for c in cols}
    for c in cols:  # 'overall_' / 'total_' presentation prefixes
        by_name.setdefault(_PREFIX.sub("", snake(c)), c)
    checked, bad = 0, []
    for t in tiles:
        name = snake(t["label"])
        col = by_name.get(name) or by_name.get(_PREFIX.sub("", name))
        if not col or _num(row.get(col)) is None:
            continue
        checked += 1
        want = _num(row.get(col))
        if _close(t["value"], want, t["half"]):
            continue
        others = [c for c in cols if c != col and _num(row.get(c)) is not None and _close(t["value"], _num(row[c]), t["half"])]
        bad.append(f"tile '{t['label']}' {t['value']:g} " + (f"is {others[0]}" if others else f"!= {col} {want:g}"))
    if not checked:
        return
    if not same_day:
        out["metric_label"] = {"result": "stale", "why": "tiles from an earlier day; reference moved"}
    else:
        out["metric_label"] = {"result": "fail" if bad else "pass",
                               "why": "; ".join(bad[:4]) or f"{checked} tile(s) match their reference column"}
