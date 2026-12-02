"""Production observability report (R8) -- accuracy, latency, tokens, SQL and routing, by code from the logs.

    GET /api/insights/observability?hours=168&format=json|md|html
    python -m gmr_agents.ops.observability --hours 168 [--md out.md] [--html out.html]

What this adds on top of the existing views (it does not repeat them):
    /api/metrics            P50/P95, tokens per question, repair / refusal / cache rates, SLOs  (ops/metrics.py)
    /api/insights/quality   root causes, failure signatures, per-model health, feedback         (ops/learning.py)
    /api/alerts, digest     regressions vs the previous 7 days                                   (ops/alerts.py)

Sections here:
    health        headline numbers incl. P99 and the SLO verdicts from ops/metrics.py
    agents        tokens / calls / failures / latency per agent (LLM task: triage, sql, repair, answer, ...)
    stages        latency per pipeline stage (triage, context, plan, validate, execute, answer, checks)
    llm           provider errors by kind (timeout, 503, rate limit, bad JSON), per provider and model
    sql           first-attempt validity, execution success / failure signatures, final SQL failures
    repairs       every SQL repair: question (masked), reason, failed rule, outcome, repair tokens and time
    categories    the business categories (installation, SAT, revenue, O&M, PF, Low PF, outage, MDM, WFM,
                  conversational) plus follow-ups: volume, success, repairs, tokens, latency
    accuracy      MEASURED correctness (verified-SQL wording matches, user votes, offline eval grades)
                  kept apart from UNVERIFIED answers; guard detections per correctness dimension
    errors        root causes (ops/learning.py) and failure kinds per day
    trends        per-day (or per-hour for windows <= 48 h) series of the key numbers
    changes       this window vs the previous window of the same length, with flags

Rules: reads outputs/logs only (questions.jsonl, llm_calls.jsonl, feedback.jsonl) and the verified examples
and offline eval grade files on disk. No LLM call, no database query, nothing on the question path. A broken
or missing log yields an empty section, never an exception to the caller. Questions are shown with long digit
runs (meter serials, consumer / phone numbers) and e-mail addresses masked; no SQL results, no session ids.
"""

from __future__ import annotations

import glob
import html
import json
import logging
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

from shared import config

log = logging.getLogger(__name__)
_IST = timezone(timedelta(hours=5, minutes=30))

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

AGENT_LABELS = {"triage": "Router (triage)", "sql": "SQL writer (first attempt)", "repair": "SQL repair",
                "answer": "Narrator (answer)", "translate": "Translator", "explain": "Knowledge (explain)"}

CATEGORIES = ("Meter Installation", "Supply and SAT", "Revenue and Billing", "O&M", "Power Factor", "Low PF",
              "Outage and Energy", "MDM technical KPIs", "WFM technical KPIs", "Follow-up and conversational")

_INSTALL = {"installation", "defect", "mi_productivity", "installation_contracts", "cluster_meter_status"}
_SUPPLY_SAT = {"sat_progress", "sat_target", "non_sat_ageing", "inventory_utilization", "stock_ageing",
               "stock_cover", "supply_funnel", "journey_time"}
_REVENUE = {"receivables", "revenue_ageing", "current_stage", "sat_invoice", "mdm_meter_billing"}
_OM = {"meter_complaints", "hhu_reading"}
_OUTAGE_ENERGY = {"mdm_energy_loss", "mdm_hidden_outage", "mdm_reliability", "mdm_meter_events", "mdm_reverse_flow"}
_CONVERSATIONAL = {"chitchat", "out_of_scope", "explain", "reshape", "chart_restyle", "safety_block"}
_LOW_PF_RE = re.compile(r"\blow\s*(?:pf|power\s*factor)\b|\blpf\b", re.I)

_DIGITS_RE = re.compile(r"\d{6,}")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PERIOD_WORDS = re.compile(r"\b(month|period|date|year|week|day|days|quarter|window|between|since|last \d+|"
                           r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*", re.I)
_REPAIR_VALIDATE = {"entity_mismatch", "rejected", "not_allowed", "duplicate_of_failed"}


def _now() -> datetime:
    return datetime.now(_IST)


def _ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _read(name: str, since: str) -> list[dict]:
    try:
        from gmr_agents.ops.metrics import _read as read_window

        return read_window(name, since)
    except Exception:            # monitoring must never fail the caller
        log.exception("observability: could not read %s", name)
        return []


def _pct(values: list[float], p: float) -> float | None:
    from gmr_agents.ops.metrics import _pct as pct

    return pct([v for v in values if v is not None], p)


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


def safe_question(text: str | None, limit: int = 160) -> str:
    """A question fit for a report: meter serials / consumer / phone numbers and e-mails masked."""
    t = _EMAIL_RE.sub("<email>", str(text or ""))
    t = _DIGITS_RE.sub(lambda m: "#" * min(len(m.group()), 8), t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:limit]


def _steps(q: dict, name: str | None = None) -> list[dict]:
    return [s for s in q.get("steps") or [] if isinstance(s, dict) and (name is None or s.get("step") == name)]


def _ms(s: dict) -> float:
    try:
        return float(s.get("ms") or 0)
    except (TypeError, ValueError):
        return 0.0


def _ex(q: dict, key: str, default=0):
    return (q.get("execution") or {}).get(key, default) or default


def _termination(q: dict) -> str:
    return str(_ex(q, "termination", "") or q.get("termination") or "")


def _succeeded(q: dict) -> bool:
    return not q.get("refused") and not q.get("error")


def _is_sql_question(q: dict) -> bool:
    return bool(_steps(q, "plan") or _steps(q, "validate") or _steps(q, "execute"))


def _repaired(q: dict) -> bool:
    """Same definition as ops/metrics.py sql_repair_rate: more than one plan step."""
    return len(_steps(q, "plan")) > 1


def category(q: dict) -> str:
    """One business category per question, by code from the logged kind / topics / domain."""
    kind = q.get("kind")
    topics = [str(t) for t in q.get("topics") or []]
    if kind in _CONVERSATIONAL or (not topics and kind not in ("data", "feeder_compare")):
        return "Follow-up and conversational"
    if kind == "feeder_compare":
        return "MDM technical KPIs"
    t = topics[0] if topics else ""
    text = f"{q.get('question') or ''} {q.get('resolved_question') or ''}"
    if t == "mdm_power_factor" or (not t and _LOW_PF_RE.search(text)):
        return "Low PF" if _LOW_PF_RE.search(text) else "Power Factor"
    if t in _INSTALL:
        return "Meter Installation"
    if t in _SUPPLY_SAT:
        return "Supply and SAT"
    if t in _REVENUE or "billing" in t or "revenue" in t:
        return "Revenue and Billing"
    if t.startswith("om_") or t in _OM:
        return "O&M"
    if t in _OUTAGE_ENERGY or "outage" in t or "energy" in t or "event" in t:
        return "Outage and Energy"
    if t.startswith("mdm_") or (not t and q.get("domain") == "mdm"):
        return "MDM technical KPIs"
    return "WFM technical KPIs"


def is_followup(q: dict, earlier_in_session: bool) -> tuple[bool, str]:
    """(follow-up?, basis). Records from 2 Dec 2026 carry the router's own flag; older ones get a proxy:
    not the session's first question AND the router rewrote the question."""
    if "followup" in q:
        return bool(q.get("followup")), "flag"
    rq, qq = str(q.get("resolved_question") or "").strip().lower(), str(q.get("question") or "").strip().lower()
    return bool(earlier_in_session and rq and rq != qq), "proxy"


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #

def _health(qs: list[dict], hours: float) -> dict:
    live = [q for q in qs if not q.get("cached")]
    llm = [q for q in live if (q.get("llm_calls") or 0) > 0]
    lat = [q.get("total_ms") or 0 for q in qs]
    slo = {}
    try:
        from gmr_agents.ops import metrics

        slo = metrics.compute(hours).get("targets") or {}
    except Exception:
        log.exception("observability: SLO targets unavailable")
    return {"questions": len(qs), "answered": sum(1 for q in qs if _succeeded(q)),
            "success_rate": _rate(sum(1 for q in qs if _succeeded(q)), len(qs)),
            "refusal_rate": _rate(sum(1 for q in qs if q.get("refused")), len(qs)),
            "error_rate": _rate(sum(1 for q in qs if q.get("error")), len(qs)),
            "latency_ms": {"mean": _mean(lat), "p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99),
                           "p99_uncached": _pct([q.get("total_ms") or 0 for q in live], 99)},
            "tokens_per_question": {
                "input_mean": _mean([_ex(q, "input_tokens") for q in llm if _ex(q, "input_tokens")]),
                "output_mean": _mean([_ex(q, "output_tokens") for q in llm if _ex(q, "input_tokens")]),
                "total_mean": _mean([q.get("tokens") or 0 for q in llm]),
                "total_p95": _pct([q.get("tokens") or 0 for q in llm], 95)},
            "llm_calls_per_question": {"mean": _mean([q.get("llm_calls") or 0 for q in live]),
                                       "p95": _pct([q.get("llm_calls") or 0 for q in live], 95)},
            "cache": {"answer_cache_hit_rate": _rate(len(qs) - len(live), len(qs)),
                      "prompt_cached_token_share": _rate(sum(q.get("cached_tokens") or 0 for q in llm),
                                                         sum(_ex(q, "input_tokens") for q in llm))},
            "slo": slo}


def _agents(calls: list[dict]) -> list[dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for c in calls:
        by[str(c.get("task") or "-")].append(c)
    total = sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0) for c in calls) or 1
    rows = []
    for task, cs in by.items():
        ok = [c for c in cs if str(c.get("status", "")).startswith("ok")]
        tok = sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0) for c in cs)
        rows.append({"agent": AGENT_LABELS.get(task, task), "task": task, "attempts": len(cs), "ok_calls": len(ok),
                     "failed_attempts": len(cs) - len(ok), "questions": len({c.get("trace_id") for c in cs}),
                     "input_tokens": sum(c.get("prompt_tokens") or 0 for c in cs),
                     "output_tokens": sum(c.get("completion_tokens") or 0 for c in cs),
                     "tokens": tok, "token_share": round(tok / total, 3),
                     "input_mean": _mean([c.get("prompt_tokens") for c in ok]),
                     "output_mean": _mean([c.get("completion_tokens") for c in ok]),
                     "p50_ms": _pct([c.get("ms") or 0 for c in ok], 50), "p95_ms": _pct([c.get("ms") or 0 for c in ok], 95),
                     "failed_ms": round(sum(c.get("ms") or 0 for c in cs if c not in ok))})
    return sorted(rows, key=lambda r: -r["tokens"])


def _stages(qs: list[dict]) -> list[dict]:
    by: dict[str, list[float]] = defaultdict(list)
    for q in qs:
        for s in _steps(q):
            name = str(s.get("step"))
            by["extra" if name.startswith("extra") else name].append(_ms(s))
    total = sum(sum(v) for v in by.values()) or 1
    rows = [{"stage": k, "runs": len(v), "p50_ms": _pct(v, 50), "p95_ms": _pct(v, 95), "max_ms": round(max(v), 1),
             "time_share": round(sum(v) / total, 3)} for k, v in by.items()]
    return sorted(rows, key=lambda r: -r["time_share"])[:20]


def _error_kind(status: str) -> str:
    s = status.lower()
    if s.startswith("ok"):
        return "ok"
    if s.startswith("connect_"):          # connect_timeout / connect_error: never reached the provider
        return "connection"
    if s == "deadline_timeout":           # cut short by the question's remaining time, not the model
        return "deadline"
    if s == "empty_reply":
        return "empty"
    if "timeout" in s:
        return "timeout"
    if "rate" in s or "429" in s:
        return "rate_limited"
    if s.startswith("http_5") or "503" in s or "unavailable" in s:
        return "provider_5xx"
    if "json" in s:
        return "bad_json"
    if "large" in s or "context" in s:
        return "too_large"
    return s or "unknown"


def _llm(calls: list[dict], qs: list[dict]) -> dict:
    failed = [c for c in calls if not str(c.get("status", "")).startswith("ok")]
    kinds = Counter(_error_kind(str(c.get("status") or "")) for c in failed)
    by_provider: dict[str, Counter] = defaultdict(Counter)
    for c in calls:
        by_provider[str(c.get("provider") or "-")][_error_kind(str(c.get("status") or ""))] += 1
    skipped = Counter(str(s.get("kind") or s.get("reason") or "-") for c in calls for s in c.get("skipped") or []
                      if isinstance(s, dict))
    return {"attempts": len(calls), "failed_attempts": len(failed), "failure_rate": _rate(len(failed), len(calls)),
            "failed_attempt_ms": round(sum(c.get("ms") or 0 for c in failed)),
            "errors_by_kind": dict(kinds.most_common()),
            "timeouts": kinds.get("timeout", 0), "timeout_rate": _rate(kinds.get("timeout", 0), len(calls)),
            "questions_hit_by_provider_error": len({c.get("trace_id") for c in failed}),
            "llm_unavailable_answers": sum(1 for q in qs if _termination(q) == "LLM_UNAVAILABLE"),
            "by_provider": {p: dict(c.most_common()) for p, c in by_provider.items()},
            "by_model": dict(Counter(f"{c.get('model')}:{_error_kind(str(c.get('status') or ''))}"
                                     for c in failed).most_common(10)),
            "admission_skips": dict(skipped.most_common(6))}


def _sql(qs: list[dict]) -> dict:
    from gmr_agents.ops.learning import mask

    sqlq = [q for q in qs if not q.get("cached") and _is_sql_question(q)]
    first_ok = 0
    exec_fail_sigs: Counter = Counter()
    exec_runs = exec_err = 0
    final_ok = 0
    for q in sqlq:
        v = _steps(q, "validate")
        first_ok += bool(v and v[0].get("outcome") == "ok")
        ex = _steps(q, "execute")
        exec_runs += len(ex)
        for s in ex:
            if s.get("error"):
                exec_err += 1
                exec_fail_sigs[mask(s["error"])] += 1
        final_ok += bool(ex and not ex[-1].get("error") and _succeeded(q) and q.get("sql"))
    terms = Counter(_termination(q) for q in sqlq)
    return {"sql_questions": len(sqlq),
            "first_attempt_valid_rate": _rate(first_ok, len(sqlq)),
            "executions": exec_runs, "execution_errors": exec_err, "execution_error_rate": _rate(exec_err, exec_runs),
            "final_sql_success_rate": _rate(final_ok, len(sqlq)),
            "final_failures": {k: v for k, v in terms.items() if k in
                               ("VALIDATION_FAILED", "TOOL_EXECUTION_FAILED", "TIMEOUT_OR_DB_UNAVAILABLE",
                                "LOOP_DETECTED", "COST_LIMIT_EXCEEDED")},
            "sql_timeouts": sum(1 for q in sqlq for s in _steps(q, "execute")
                                if re.search(r"timeout|timed out|canceling statement", str(s.get("error") or ""), re.I)),
            "execution_error_signatures": [{"signature": k, "count": n} for k, n in exec_fail_sigs.most_common(10)],
            "note": "Executed SQL is not counted as correct SQL -- see the accuracy section for measured correctness."}


def _repair_rounds(q: dict) -> list[dict]:
    """Each repair round with what triggered it: the last failing check before the next plan step.
    Plan steps with no new trigger in between ('verified example SQL used', then the LLM re-plan, or
    'no model available') belong to the same round, so they are not counted again."""
    from gmr_agents.ops.learning import mask

    rounds, pending, plans = [], None, 0
    for s in _steps(q):
        name, outcome = s.get("step"), str(s.get("outcome") or "")
        if name == "validate" and outcome in _REPAIR_VALIDATE:
            detail = "; ".join(map(str, s.get("problems") or [])) or s.get("reason") or ""
            pending = {"reason": outcome, "rule": mask(detail, 160) if detail else outcome}
        elif name == "execute" and s.get("error"):
            pending = {"reason": "sql_error", "rule": mask(s["error"], 160)}
        elif name == "implausible":
            pending = {"reason": "implausible_result", "rule": outcome[:160]}
        elif (name == "context" and outcome.startswith("zero rows")) or \
                (name == "zero_rows" and outcome and not outcome.startswith("kept")):
            pending = {"reason": "zero_rows", "rule": outcome[:160]}
        elif name == "plan":
            plans += 1
            if plans > 1 and pending:
                rounds.append(pending)
                pending = None
            if outcome.startswith("unanswerable"):       # the plan said 'unanswerable' -> the next plan retries
                pending = {"reason": "unanswerable_retry", "rule": outcome[:160]}
    return rounds


def _repair_ms(q: dict) -> float:
    plans = _steps(q, "plan")
    validates = _steps(q, "validate")
    failed_exec = [s for s in _steps(q, "execute") if s.get("error")]
    return round(sum(_ms(s) for s in plans[1:]) + sum(_ms(s) for s in validates[1:]) + sum(_ms(s) for s in failed_exec), 1)


def _repairs(qs: list[dict], calls_by_trace: dict[str, list[dict]], verdicts: dict[str, str], limit: int) -> dict:
    live = [q for q in qs if not q.get("cached")]
    records, reasons, rules, outcomes = [], Counter(), Counter(), Counter()
    tok_total, ms_list, tok_list = 0, [], []
    for q in live:
        if not _repaired(q):
            continue
        rounds = _repair_rounds(q)
        rep_calls = [c for c in calls_by_trace.get(q.get("trace_id"), []) if c.get("task") == "repair"]
        tokens = sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0) for c in rep_calls)
        ms = _repair_ms(q)
        term = _termination(q)
        ex = _steps(q, "execute")
        if any(s.get("outcome") == "entity_mismatch_kept" for s in _steps(q, "validate")):
            outcome = "ran_with_flag_unresolved"
        elif term in ("VALIDATION_FAILED", "TOOL_EXECUTION_FAILED", "LOOP_DETECTED", "COST_LIMIT_EXCEEDED"):
            outcome = "failed_after_repair"
        elif ex and not ex[-1].get("error") and _succeeded(q):
            outcome = "repaired_sql_ran"
        else:
            outcome = (term or "other").lower()
        for r in rounds:
            reasons[r["reason"]] += 1
            rules[f"{r['reason']}: {r['rule']}"] += 1
        outcomes[outcome] += 1
        tok_total += tokens
        tok_list.append(tokens)
        ms_list.append(ms)
        records.append({"at": q.get("at"), "trace_id": q.get("trace_id"), "question": safe_question(q.get("question")),
                        "category": category(q), "rounds": len(rounds),
                        "reasons": [r["reason"] for r in rounds], "failed_rule": rounds[0]["rule"] if rounds else None,
                        "outcome": outcome, "repair_tokens": tokens, "repair_ms": ms,
                        "repair_llm_attempts": len(rep_calls),
                        # Whether the repair was needed is not labelled in the logs; the final answer is
                        # judged only when an independent signal exists (verified SQL / user vote).
                        "necessary": None,
                        "final_answer": verdicts.get(q.get("trace_id"), "unverified")})
    n = len(records)
    # repair_rate is per SQL question; /api/metrics sql_repair_rate divides by every uncached question
    return {"repaired_questions": n, "repair_rate": _rate(n, len([q for q in live if _is_sql_question(q)])),
            "rounds": dict(Counter(r["rounds"] for r in records).most_common()),
            "reasons": dict(reasons.most_common()), "top_failed_rules": [{"rule": k, "count": v} for k, v in rules.most_common(12)],
            "outcomes": dict(outcomes.most_common()),
            "final_answer": dict(Counter(r["final_answer"] for r in records).most_common()),
            "tokens_total": tok_total, "tokens_mean": _mean(tok_list), "tokens_share_of_all":
                _rate(tok_total, sum(q.get("tokens") or 0 for q in live)),
            "added_ms_mean": _mean(ms_list), "added_ms_p95": _pct(ms_list, 95),
            "necessity_note": "Repair necessity is not labelled in production logs. Measure it offline with the "
                              "logged-pair audit (old vs new checker over failed_sql pairs, as in the R6/R7 audits).",
            "records": sorted(records, key=lambda r: str(r["at"]), reverse=True)[:limit]}


def _cat_rows(qs: list[dict], key, total_tok: int | None = None) -> list[dict]:
    from gmr_agents.ops.learning import root_cause

    groups: dict[str, list[dict]] = defaultdict(list)
    for q in qs:
        groups[key(q)].append(q)
    total_tok = total_tok or sum(q.get("tokens") or 0 for q in qs) or 1
    rows = []
    for name, g in groups.items():
        sqlq = [q for q in g if not q.get("cached") and _is_sql_question(q)]
        rows.append({"category": name, "questions": len(g),
                     "success_rate": _rate(sum(1 for q in g if _succeeded(q)), len(g)),
                     # learning.root_cause: an expected refusal (out of scope, chitchat) is a good answer
                     "good_answer_rate": _rate(sum(1 for q in g if root_cause(q) is None), len(g)),
                     "refusal_rate": _rate(sum(1 for q in g if q.get("refused")), len(g)),
                     "sql_failure_rate": _rate(sum(1 for q in sqlq if _termination(q) in
                                                   ("VALIDATION_FAILED", "TOOL_EXECUTION_FAILED")
                                                   or any(s.get("error") for s in _steps(q, "execute")[-1:])), len(sqlq)),
                     "repair_rate": _rate(sum(1 for q in sqlq if _repaired(q)), len(sqlq)),
                     "tokens_mean": _mean([q.get("tokens") or 0 for q in g]),
                     "token_share": round(sum(q.get("tokens") or 0 for q in g) / total_tok, 3),
                     "p50_ms": _pct([q.get("total_ms") or 0 for q in g], 50),
                     "p95_ms": _pct([q.get("total_ms") or 0 for q in g], 95)})
    return rows


def _categories(qs: list[dict], followups: set[str], basis: Counter) -> dict:
    rows = _cat_rows(qs, category)
    order = {c: i for i, c in enumerate(CATEGORIES)}
    rows.sort(key=lambda r: order.get(r["category"], 99))
    fu = [q for q in qs if q.get("trace_id") in followups]
    fu_row = _cat_rows(fu, lambda q: "Follow-ups (any category)", sum(q.get("tokens") or 0 for q in qs))
    worst = lambda k: max((r for r in rows if r["questions"] >= 5 and r[k] is not None), key=lambda r: r[k], default=None)
    return {"rows": rows, "followups": fu_row[0] if fu_row else None, "followup_basis": dict(basis),
            "heaviest_tokens": (worst("token_share") or {}).get("category"),
            "slowest_p95": (worst("p95_ms") or {}).get("category"),
            "highest_sql_failure": (worst("sql_failure_rate") or {}).get("category"),
            "highest_repair": (worst("repair_rate") or {}).get("category"),
            "note": "Category by code from the logged topic (first topic), kind and domain. Low PF = a power-factor "
                    "question that says 'low PF' / 'low power factor'. Follow-ups overlap the other rows."}


def _norm_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", str(sql or "").strip().rstrip(";")).lower()


def _verified_wordings() -> dict[str, str]:
    """Verified example wording (q[0] and `suggest`, the parity-audit rule) -> normalised verified SQL."""
    try:
        from gmr_agents.catalog import business_rules

        norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^\w%&\s]", " ", str(t or "").lower())).strip()
        out = {}
        for ex in business_rules.examples():
            if not ex.get("sql"):
                continue
            qs = list(ex.get("q") or [])
            for q in qs[:1] + ([ex["suggest"]] if ex.get("suggest") else []):
                out.setdefault(norm(q), _norm_sql(ex["sql"]))
        return out
    except Exception:
        log.exception("observability: verified examples unavailable")
        return {}


def _eval_grades() -> list[dict]:
    """Latest offline eval grade files (eval/question_bank/results/*_grade.json): structural pass rates."""
    folder = os.path.join(os.path.dirname(config.OUTPUT_DIR), "eval", "question_bank", "results")
    rows = []
    for path in glob.glob(os.path.join(folder, "*_grade.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            items = d if isinstance(d, list) else d.get("items") or d.get("results") or []
            ok = sum(1 for x in items if isinstance(x, dict) and x.get("ok"))
            rows.append({"run": os.path.basename(path)[:-11], "graded_at": datetime.fromtimestamp(
                os.path.getmtime(path), _IST).strftime("%Y-%m-%d"), "questions": len(items), "passed": ok,
                "pass_rate": _rate(ok, len(items))})
        except Exception:
            continue
    return sorted(rows, key=lambda r: r["graded_at"], reverse=True)[:8]


def _accuracy(qs: list[dict], votes: dict[str, dict], followups: set[str]) -> tuple[dict, dict[str, str]]:
    wordings = _verified_wordings()
    norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^\w%&\s]", " ", str(t or "").lower())).strip()
    answered = [q for q in qs if _succeeded(q) and q.get("sql") and not q.get("cached")]
    verdict: dict[str, str] = {}
    vw_same = vw_diff = 0
    for q in answered:
        tid = q.get("trace_id")
        vote = (votes.get(tid) or {}).get("rating")
        ref = wordings.get(norm(q.get("question")))
        if vote == "down":
            verdict[tid] = "verified_wrong (downvoted)"
        elif ref is not None and _norm_sql(q.get("sql")) == ref:
            verdict[tid] = "verified_correct (verified SQL)"
            vw_same += 1
        elif vote == "up":
            verdict[tid] = "user_confirmed (upvoted)"
        elif any(s.get("outcome") == "entity_mismatch_kept" for s in _steps(q, "validate")):
            verdict[tid] = "at_risk (check flag unresolved)"
        else:
            verdict[tid] = "unverified"
        if ref is not None and verdict[tid] != "verified_correct (verified SQL)":
            vw_diff += 1
    counts = Counter(verdict.values())

    # Guard detections per correctness dimension (problems caught BEFORE the answer, and what reached it).
    entity = period = schema = 0
    for q in qs:
        for s in _steps(q, "validate"):
            if s.get("outcome") in ("entity_mismatch", "entity_mismatch_kept"):
                text = " ".join(map(str, s.get("problems") or []))
                if _PERIOD_WORDS.search(text):
                    period += 1
                else:
                    entity += 1
            reason = str(s.get("reason") or "").lower()
            if "unknown table" in reason or "unknown column" in reason or "not_allowed" == s.get("outcome"):
                schema += 1
    topic_domain_mismatch = sum(1 for q in qs if q.get("domain") in ("mdm", "wfm") and (q.get("topics") or [])
                                and str(q["topics"][0]).startswith("mdm_") != (q.get("domain") == "mdm")
                                and q.get("kind") == "data")
    down_reasons = Counter((votes.get(q.get("trace_id")) or {}).get("reason") or "unspecified"
                           for q in qs if (votes.get(q.get("trace_id")) or {}).get("rating") == "down")
    fu = [q for q in qs if q.get("trace_id") in followups]
    dims = {
        "sql_execution": {"measured": "executed without error (not correctness)",
                          "value": _rate(sum(1 for q in answered), len([q for q in qs if _is_sql_question(q)]))},
        "kpi_calculation": {"number_corrections": sum(1 for q in qs if _steps(q, "number_check")),
                            "downvoted_wrong_number": down_reasons.get("wrong_number", 0)},
        "entity_resolution": {"caught_by_entity_check": entity, "downvoted_wrong_filter": down_reasons.get("wrong_filter", 0)},
        "month_date_interpretation": {"caught_period_problems": period,
                                      "year_check_runs": sum(1 for q in qs if _steps(q, "year_check")),
                                      "downvoted_wrong_period": down_reasons.get("wrong_period", 0)},
        "mdm_wfm_routing": {"topic_vs_domain_mismatch": topic_domain_mismatch,
                            "cross_domain_added": sum(1 for q in qs if _steps(q, "cross_domain"))},
        "table_selection": {"unknown_or_disallowed_table_caught": schema},
        "followup_context": {"followups": len(fu), "success_rate": _rate(sum(1 for q in fu if _succeeded(q)), len(fu)),
                             "downvoted": sum(1 for q in fu if (votes.get(q.get("trace_id")) or {}).get("rating") == "down")},
        "answer_completeness": {"downvoted_incomplete": down_reasons.get("incomplete", 0),
                                "empty_result_answers": sum(1 for q in answered if q.get("rows") == 0)},
        "unsupported_or_unverified": {"abstained_no_evidence": sum(1 for q in qs if _termination(q) == "ABSTAINED_NO_EVIDENCE"),
                                      "grounding_checks": sum(1 for q in qs if _steps(q, "grounding")),
                                      "unverified_answers": counts.get("unverified", 0)},
    }
    measured = counts.get("verified_correct (verified SQL)", 0) + counts.get("user_confirmed (upvoted)", 0) \
        + counts.get("verified_wrong (downvoted)", 0)
    return {
        "answered_sql_questions": len(answered),
        "verdicts": dict(counts.most_common()),
        "measured_answers": measured,
        "measured_share": _rate(measured, len(answered)),
        "measured_correct_rate": _rate(measured - counts.get("verified_wrong (downvoted)", 0), measured),
        "verified_wording": {"matched": vw_same + vw_diff, "sql_identical": vw_same, "sql_differs": vw_diff,
                             "how_to_measure_differs": "python eval/question_bank/parity_audit.py (read-only DB; "
                                                       "compares the rows, not the SQL text)"},
        "feedback_downvote_reasons": dict(down_reasons.most_common()),
        "dimensions": dims,
        "offline_eval": _eval_grades(),
        "note": "Only verified-SQL matches and user votes count as measured. Successful execution is never counted as "
                "correct. Offline eval grades are structural (answered, kind, table, rows), dated by run.",
    }, verdict


def _bucket(at: str, hourly: bool) -> str:
    return at[:13] + ":00" if hourly else at[:10]


def _kpis(qs: list[dict], calls: list[dict]) -> dict:
    live = [q for q in qs if not q.get("cached")]
    llm = [q for q in live if (q.get("llm_calls") or 0) > 0]
    sqlq = [q for q in live if _is_sql_question(q)]
    return {"questions": len(qs), "success_rate": _rate(sum(1 for q in qs if _succeeded(q)), len(qs)),
            "p50_ms": _pct([q.get("total_ms") or 0 for q in qs], 50),
            "p95_ms": _pct([q.get("total_ms") or 0 for q in qs], 95),
            "tokens_mean": _mean([q.get("tokens") or 0 for q in llm]),
            "llm_calls_mean": _mean([q.get("llm_calls") or 0 for q in live]),
            "repair_rate": _rate(sum(1 for q in sqlq if _repaired(q)), len(sqlq)),
            "sql_failure_rate": _rate(sum(1 for q in sqlq if _termination(q) in
                                          ("VALIDATION_FAILED", "TOOL_EXECUTION_FAILED")), len(sqlq)),
            "refusal_rate": _rate(sum(1 for q in qs if q.get("refused")), len(qs)),
            "provider_error_rate": _rate(sum(1 for c in calls if not str(c.get("status", "")).startswith("ok")), len(calls))}


def _trends(qs: list[dict], calls: list[dict], hourly: bool) -> list[dict]:
    qb: dict[str, list[dict]] = defaultdict(list)
    cb: dict[str, list[dict]] = defaultdict(list)
    for q in qs:
        qb[_bucket(str(q.get("at")), hourly)].append(q)
    for c in calls:
        cb[_bucket(str(c.get("at")), hourly)].append(c)
    return [{"bucket": b, **_kpis(qb[b], cb.get(b, []))} for b in sorted(qb)]


def _errors(qs: list[dict], votes: dict[str, dict], hourly: bool) -> dict:
    from gmr_agents.ops.learning import root_cause

    by_bucket: dict[str, Counter] = defaultdict(Counter)
    total: Counter = Counter()
    for q in qs:
        cause = root_cause(q, votes.get(q.get("trace_id")))
        if cause:
            by_bucket[_bucket(str(q.get("at")), hourly)][cause] += 1
            total[cause] += 1
    return {"root_causes": dict(total.most_common()),
            "by_bucket": [{"bucket": b, **dict(c)} for b, c in sorted(by_bucket.items())],
            "repeated_failures_see": "/api/insights/quality (recurring_failures, unanswered)"}


_FLAGS = {"tokens_mean": (1.2, "tokens per question up {:.0%}"), "p95_ms": (1.3, "P95 latency up {:.0%}"),
          "llm_calls_mean": (1.2, "LLM calls per question up {:.0%}")}
_POINT_FLAGS = {"repair_rate": (0.05, "SQL repair rate up {:+.1f} pts"),
                "sql_failure_rate": (0.03, "SQL failure rate up {:+.1f} pts"),
                "provider_error_rate": (0.05, "LLM provider error rate up {:+.1f} pts"),
                "refusal_rate": (0.05, "refusal rate up {:+.1f} pts")}


def _changes(cur: dict, prev: dict) -> dict:
    flags = []
    if (cur["questions"] or 0) >= 20 and (prev["questions"] or 0) >= 20:
        for k, (ratio, text) in _FLAGS.items():
            if cur.get(k) and prev.get(k) and cur[k] > prev[k] * ratio:
                flags.append(text.format(cur[k] / prev[k] - 1))
        for k, (pts, text) in _POINT_FLAGS.items():
            if cur.get(k) is not None and prev.get(k) is not None and cur[k] - prev[k] > pts:
                flags.append(text.format((cur[k] - prev[k]) * 100))
    return {"current": cur, "previous": prev, "flags": flags,
            "note": "Flags need >= 20 questions in both windows."}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def compute(hours: float = 168.0, repair_limit: int = 50) -> dict:
    now = _now()
    since = _ts(now - timedelta(hours=hours))
    prev_since = _ts(now - timedelta(hours=2 * hours))
    rows = [q for q in _read("questions", prev_since) if q.get("session_id")]
    qs = [q for q in rows if str(q.get("at")) >= since]
    prev_qs = [q for q in rows if str(q.get("at")) < since]
    all_traces = {q.get("trace_id") for q in rows}
    all_calls = [c for c in _read("llm_calls", prev_since) if c.get("trace_id") in all_traces]
    traces = {q.get("trace_id") for q in qs}
    calls = [c for c in all_calls if c.get("trace_id") in traces]
    prev_calls = [c for c in all_calls if c.get("trace_id") not in traces]
    calls_by_trace: dict[str, list[dict]] = defaultdict(list)
    for c in calls:
        calls_by_trace[c.get("trace_id")].append(c)
    try:
        from gmr_agents.ops.learning import latest_votes

        votes = latest_votes()
    except Exception:
        votes = {}

    # Follow-ups: the router's flag where logged, else the proxy (session order needs the whole window, oldest first).
    seen_sessions: set[str] = set()
    followups: set[str] = set()
    basis: Counter = Counter()
    for q in sorted(qs, key=lambda r: str(r.get("at"))):
        fu, how = is_followup(q, q.get("session_id") in seen_sessions)
        seen_sessions.add(q.get("session_id"))
        if fu:
            followups.add(q.get("trace_id"))
            basis[how] += 1

    hourly = hours <= 48
    report: dict = {"generated_at": _ts(now), "window": {"hours": hours, "since": since, "questions": len(qs),
                                                          "llm_attempts": len(calls)}}
    sections = {
        "health": lambda: _health(qs, hours),
        "agents": lambda: _agents(calls),
        "stages": lambda: _stages(qs),
        "llm": lambda: _llm(calls, qs),
        "sql": lambda: _sql(qs),
        "categories": lambda: _categories(qs, followups, basis),
        "trends": lambda: _trends(qs, calls, hourly),
        "errors": lambda: _errors(qs, votes, hourly),
        "changes": lambda: _changes(_kpis(qs, calls), _kpis(prev_qs, prev_calls)),
    }
    verdicts: dict[str, str] = {}
    try:
        report["accuracy"], verdicts = _accuracy(qs, votes, followups)
    except Exception as exc:
        log.exception("observability: accuracy section failed")
        report["accuracy"] = {"error": type(exc).__name__}
    for name, fn in sections.items():
        try:
            report[name] = fn()
        except Exception as exc:          # one broken section must not hide the others
            log.exception("observability: section %s failed", name)
            report[name] = {"error": type(exc).__name__}
    try:
        report["repairs"] = _repairs(qs, calls_by_trace, verdicts, repair_limit)
    except Exception as exc:
        log.exception("observability: repairs section failed")
        report["repairs"] = {"error": type(exc).__name__}
    report["gaps"] = GAPS
    return report


GAPS = [
    "Repair necessity is not labelled live; it needs the offline logged-pair audit (R6/R7 method).",
    "Correctness is measured only for verified-example wordings with identical SQL and for voted answers; "
    "a different-but-equivalent SQL needs parity_audit.py (DB read) to be judged.",
    "No per-question KPI ground truth outside the verified examples and the offline eval runs.",
    "Follow-up flag is logged from 2 Dec 2026; older records use a proxy (rewritten question, not first in session).",
    "Provider time-to-first-token is logged for streamed answers only.",
    "Cache: answer-cache hits and provider prompt-cache tokens are visible; the exact SQL-result cache is not logged.",
    "Logs are local JSONL files per backend process; there is no central store if more than one instance runs.",
]


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def _f(v, kind: str = "") -> str:
    if v is None:
        return "-"
    if kind == "%":
        return f"{v * 100:.1f}%"
    if kind == "s":
        return f"{v / 1000:.1f}s"
    if isinstance(v, float):
        return f"{v:,.1f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _list(v) -> list:
    """A list section, or [] when that section failed ({'error': ...})."""
    return v if isinstance(v, list) else []


def _table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return out


def to_markdown(r: dict) -> str:
    h, w = r.get("health") or {}, r["window"]
    lat, tok = h.get("latency_ms") or {}, h.get("tokens_per_question") or {}
    L = [f"# GMR chatbot observability -- last {w['hours']:g} h (since {w['since']}, generated {r['generated_at']})", ""]
    L += ["## 1. Overall health", "",
          f"- Questions **{_f(h.get('questions'))}**, answered {_f(h.get('success_rate'), '%')}, "
          f"refused {_f(h.get('refusal_rate'), '%')}, errors {_f(h.get('error_rate'), '%')}",
          f"- Latency mean {_f(lat.get('mean'), 's')}, P50 {_f(lat.get('p50'), 's')}, P95 {_f(lat.get('p95'), 's')}, "
          f"P99 {_f(lat.get('p99'), 's')}",
          f"- Tokens/question: input {_f(tok.get('input_mean'))}, output {_f(tok.get('output_mean'))}, "
          f"total {_f(tok.get('total_mean'))} (P95 {_f(tok.get('total_p95'))}); LLM calls/question "
          f"{_f((h.get('llm_calls_per_question') or {}).get('mean'))}",
          f"- Answer-cache hit rate {_f((h.get('cache') or {}).get('answer_cache_hit_rate'), '%')}", ""]
    slo = h.get("slo") or {}
    if slo:
        L += _table(["SLO", "target", "value", "met"], [[k, v["target"], v["value"], v["met"]] for k, v in slo.items()]) + [""]
    ch = r.get("changes") or {}
    L += ["## 2. Changes vs previous window", ""]
    L += [f"- **{x}**" for x in ch.get("flags") or []] or ["- No flagged change."]
    if ch.get("current"):
        kind = lambda k: "%" if k.endswith("_rate") else "s" if k.endswith("_ms") else ""
        L += [""] + _table(["metric", "now", "previous"],
                           [[k, _f(v, kind(k)), _f(ch["previous"].get(k), kind(k))] for k, v in ch["current"].items()])
    L += ["", "## 3. Agent-wise tokens and latency", ""]
    L += _table(["agent", "attempts", "failed", "tokens", "share", "in/call", "out/call", "P50", "P95"],
                [[a["agent"], a["attempts"], a["failed_attempts"], _f(a["tokens"]), _f(a["token_share"], "%"),
                  _f(a["input_mean"]), _f(a["output_mean"]), _f(a["p50_ms"], "s"), _f(a["p95_ms"], "s")]
                 for a in _list(r.get("agents")) if isinstance(a, dict)])
    L += ["", "## 4. Stage latency", ""]
    L += _table(["stage", "runs", "P50", "P95", "time share"],
                [[s["stage"], s["runs"], _f(s["p50_ms"], "s"), _f(s["p95_ms"], "s"), _f(s["time_share"], "%")]
                 for s in _list(r.get("stages"))[:12] if isinstance(s, dict)])
    s = r.get("sql") or {}
    L += ["", "## 5. SQL success and failure", "",
          f"- SQL questions {_f(s.get('sql_questions'))}; first attempt valid {_f(s.get('first_attempt_valid_rate'), '%')}; "
          f"final SQL success {_f(s.get('final_sql_success_rate'), '%')}; execution errors "
          f"{_f(s.get('execution_errors'))}/{_f(s.get('executions'))}; SQL timeouts {_f(s.get('sql_timeouts'))}",
          f"- Final failures: {s.get('final_failures') or 'none'}"]
    L += [f"- `{x['signature']}` x{x['count']}" for x in s.get("execution_error_signatures") or []]
    rp = r.get("repairs") or {}
    L += ["", "## 6. SQL repairs", "",
          f"- Repaired {_f(rp.get('repaired_questions'))} questions ({_f(rp.get('repair_rate'), '%')} of SQL questions); "
          f"repair tokens {_f(rp.get('tokens_total'))} ({_f(rp.get('tokens_share_of_all'), '%')} of all tokens), "
          f"mean {_f(rp.get('tokens_mean'))}/repaired question; added time mean {_f(rp.get('added_ms_mean'), 's')}, "
          f"P95 {_f(rp.get('added_ms_p95'), 's')}",
          f"- Reasons: {rp.get('reasons')}", f"- Outcomes: {rp.get('outcomes')}",
          f"- Final answer: {rp.get('final_answer')}", f"- {rp.get('necessity_note', '')}", ""]
    L += _table(["rule", "count"], [[x["rule"], x["count"]] for x in rp.get("top_failed_rules") or []])
    L += ["", "Latest repairs:", ""]
    L += _table(["at", "trace", "question", "reasons", "outcome", "tokens", "added", "final answer"],
                [[x["at"], x["trace_id"], x["question"][:90], ",".join(x["reasons"]), x["outcome"], x["repair_tokens"],
                  _f(x["repair_ms"], "s"), x["final_answer"]] for x in (rp.get("records") or [])[:15]])
    c = r.get("categories") or {}
    L += ["", "## 7. Question-category performance", ""]
    rows = list(c.get("rows") or []) + ([c["followups"]] if c.get("followups") else [])
    L += _table(["category", "Qs", "answered", "good answer", "SQL fail", "repair", "tokens/Q", "token share", "P50", "P95"],
                [[x["category"], x["questions"], _f(x["success_rate"], "%"), _f(x["good_answer_rate"], "%"),
                  _f(x["sql_failure_rate"], "%"),
                  _f(x["repair_rate"], "%"), _f(x["tokens_mean"]), _f(x["token_share"], "%"), _f(x["p50_ms"], "s"),
                  _f(x["p95_ms"], "s")] for x in rows])
    L += ["", f"- Most tokens: **{c.get('heaviest_tokens')}**; slowest P95: **{c.get('slowest_p95')}**; "
              f"highest SQL failure: **{c.get('highest_sql_failure')}**; highest repair: **{c.get('highest_repair')}**",
          f"- Follow-up basis: {c.get('followup_basis')}"]
    a = r.get("accuracy") or {}
    L += ["", "## 8. Accuracy (measured vs unverified)", "",
          f"- Answered SQL questions {_f(a.get('answered_sql_questions'))}; measured {_f(a.get('measured_answers'))} "
          f"({_f(a.get('measured_share'), '%')}); of those correct {_f(a.get('measured_correct_rate'), '%')}",
          f"- Verdicts: {a.get('verdicts')}",
          f"- Verified-example wordings: {a.get('verified_wording')}",
          f"- Downvote reasons: {a.get('feedback_downvote_reasons') or 'none'}", ""]
    L += _table(["dimension", "signals"], [[k, json.dumps(v)] for k, v in (a.get("dimensions") or {}).items()])
    L += ["", "Offline eval runs (structural grades):", ""]
    L += _table(["run", "graded", "passed", "rate"], [[e["run"], e["graded_at"], f"{e['passed']}/{e['questions']}",
                                                      _f(e["pass_rate"], "%")] for e in a.get("offline_eval") or []])
    l = r.get("llm") or {}
    e = r.get("errors") or {}
    L += ["", "## 9. Errors", "",
          f"- LLM attempts {_f(l.get('attempts'))}, failed {_f(l.get('failed_attempts'))} ({_f(l.get('failure_rate'), '%')}), "
          f"time lost {_f(l.get('failed_attempt_ms'), 's')}; timeouts {_f(l.get('timeouts'))}",
          f"- By kind: {l.get('errors_by_kind')}", f"- By provider: {l.get('by_provider')}",
          f"- Root causes: {e.get('root_causes')}"]
    L += ["", "## 10. Trend", ""]
    L += _table(["bucket", "Qs", "success", "P50", "P95", "tokens/Q", "repair", "SQL fail", "LLM err"],
                [[t["bucket"], t["questions"], _f(t["success_rate"], "%"), _f(t["p50_ms"], "s"), _f(t["p95_ms"], "s"),
                  _f(t["tokens_mean"]), _f(t["repair_rate"], "%"), _f(t["sql_failure_rate"], "%"),
                  _f(t["provider_error_rate"], "%")] for t in _list(r.get("trends")) if isinstance(t, dict)])
    L += ["", "## Remaining observability gaps", ""] + [f"- {g}" for g in r.get("gaps") or []]
    return "\n".join(L) + "\n"


def _md_inline(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def to_html(r: dict) -> str:
    """A self-contained page (no scripts, no external files) rendered from the Markdown report."""
    body, table, in_list = [], [], False

    def flush_table():
        if not table:
            return
        head, *rest = table
        body.append("<div class='tw'><table><thead><tr>" + "".join(f"<th>{_md_inline(c)}</th>" for c in head)
                    + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{_md_inline(c)}</td>" for c in row)
                                                       + "</tr>" for row in rest) + "</tbody></table></div>")
        table.clear()

    for line in to_markdown(r).splitlines():
        if line.startswith("|"):
            if in_list:
                body.append("</ul>")
                in_list = False
            if not line.startswith("|---"):
                table.append([c.strip() for c in line.strip("|").split(" | ")])
            continue
        flush_table()
        if line.startswith("- "):
            if not in_list:
                body.append("<ul>")
                in_list = True
            body.append(f"<li>{_md_inline(line[2:])}</li>")
            continue
        if in_list:
            body.append("</ul>")
            in_list = False
        if line.startswith("# "):
            body.append(f"<h1>{_md_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{_md_inline(line[3:])}</h2>")
        elif line.strip():
            body.append(f"<p>{_md_inline(line)}</p>")
    flush_table()
    if in_list:
        body.append("</ul>")
    css = (":root{--bg:#fff;--fg:#1f2328;--mut:#59636e;--line:#d1d9e0;--head:#f6f8fa}"
           "@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--mut:#9198a1;--line:#30363d;--head:#161b22}}"
           "body{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1200px;"
           "padding:16px}h1{font-size:20px}h2{font-size:16px;margin-top:28px;border-bottom:1px solid var(--line)}"
           ".tw{overflow-x:auto}table{border-collapse:collapse;font-size:12.5px;margin:8px 0}"
           "th,td{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}"
           "th{background:var(--head)}code{color:var(--mut)}li{margin:2px 0}")
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>Chatbot observability</title><style>{css}</style></head><body>"
            + "".join(body) + "</body></html>")


if __name__ == "__main__":
    import argparse
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hours", type=float, default=168.0)
    ap.add_argument("--md", help="write the Markdown report to this file")
    ap.add_argument("--html", help="write the HTML report to this file")
    a = ap.parse_args()
    rep = compute(a.hours)
    if a.md:
        with open(a.md, "w", encoding="utf-8") as fh:
            fh.write(to_markdown(rep))
    if a.html:
        with open(a.html, "w", encoding="utf-8") as fh:
            fh.write(to_html(rep))
    if not (a.md or a.html):
        print(json.dumps(rep, indent=1, default=str))
