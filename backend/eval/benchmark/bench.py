"""GMR chatbot accuracy benchmark: run, grade and report -- one command, repeatable, read-only.

    python eval/benchmark/bench.py list                               # what the benchmark covers (no DB, no LLM)
    python eval/benchmark/bench.py logs --hours 168                   # grade the logged answers of the last 7 days
    python eval/benchmark/bench.py live --ids in-02,pf-03 --folder "Bench 2 Dec"   # ask the running backend
    python eval/benchmark/bench.py live --category pf --limit 5
    python eval/benchmark/bench.py grade <run_id>                     # re-grade a run (e.g. after fixing a reference)
    python eval/benchmark/bench.py report <run_id>                    # re-print a run's report

Two ways to get answers, one grader:
  logs   every logged answer (outputs/logs/questions.jsonl) whose wording is a benchmark item, or a verified
         example's own wording (examples.yaml q[0] / suggest -- the parity-audit rule), latest per wording.
         Zero LLM calls. Narrated numbers are graded only for answers given today (data moves daily).
  live   POSTs the chosen items to the backend (GMR_API, default http://127.0.0.1:8001), one chat per item or
         chain, filed in a UI folder so every test question is visible in the app. Uses LLM quota -- keep it to
         a handful of items per run.

Grading re-runs the chatbot's SQL and the reference SQL now, read-only (the chatbot's own SQL guard and
executor, db_connection/readonly.py), and grades each dimension separately (eval/benchmark/grade.py).
Nothing here changes the chatbot or its request path.

Outputs: eval/benchmark/runs/<run_id>/{manifest.json, answers.jsonl, grades.jsonl, summary.json, report.md}
and one line per run in eval/benchmark/history.jsonl (the trend over time).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, BACKEND)
sys.path.insert(0, HERE)
os.chdir(BACKEND)

import yaml  # noqa: E402

import grade as G  # noqa: E402
import metrics as M  # noqa: E402

RUNS = os.path.join(HERE, "runs")
HISTORY = os.path.join(HERE, "history.jsonl")
LOG = os.path.join(BACKEND, "outputs", "logs", "questions.jsonl")
API = os.environ.get("GMR_API", "http://127.0.0.1:8001")
RESULT_DIMS = ("sql", "kpi", "numbers", "completeness", "metric_value", "grouping")  # graded against a reference
CATEGORY_LABELS = {
    "installation": "Meter installation", "sat_supply": "SAT and supply journey", "revenue": "Revenue and billing",
    "om": "O&M", "pf": "Power factor / Low PF", "outage_energy": "Outage and energy",
    "mdm_technical": "MDM technical KPIs", "wfm_technical": "WFM technical KPIs", "followup": "Follow-up questions",
    "multilingual": "Multilingual", "guardrails": "Guardrails (refusals)",
}

# Category of a verified example, from the tables its SQL reads (most specific family wins).
_CATEGORY_RULES = [
    ("pf", re.compile(r"^(lpf2_|power_factor_)")),
    ("outage_energy", re.compile(r"^(feeder_loss|dt_loss|reliability_|outage_ranking|hidden_outage|power_outage|"
                                 r"meter_events|reverse_flow|daily_usage)")),
    ("revenue", re.compile(r"^(revenue_receivables|gold_revenue_ageing|gold_meter_(revenue|installation)_pending|billing$)")),
    ("om", re.compile(r"^(gold_om_|unified_(active_|non_qc_)?complaints|unified_discom_escalations)")),
    ("sat_supply", re.compile(r"^(gold_mi_sat_|gold_non_sat_|gold_meter_inventory_|gold_inventory_|"
                              r"gold_meter_journey_|sat_|milestone_config|unified_smart_meter_inventory)")),
    ("installation", re.compile(r"^(gold_mi_installation|gold_mi_technician|gold_mi_productivity|gold_meter_defect|"
                                r"installation_contracts)")),
]


def norm(text: str | None) -> str:
    """The parity-audit wording key (eval/question_bank/parity_audit.py)."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w%&\s]", " ", str(text or "").lower())).strip()


def fast_path_key(text: str | None) -> str:
    """The verified-SQL fast path's own wording key (agents/sql_writer/agent.py _words): '%' and '&' are dropped
    there, so 'DT loading % summary' runs the '% DT loading summary' example verbatim -- it is SEEN, not held-out."""
    return " ".join(re.findall(r"[a-z0-9']+", str(text or "").lower()))


def category_for(tables: set[tuple[str, str]]) -> str:
    names = sorted(t for _, t in tables if t not in G.HELPER_TABLES) or sorted(t for _, t in tables)
    for cat, rx in _CATEGORY_RULES:
        if any(rx.search(t) for t in names):
            return cat
    return "mdm_technical" if G.domain_of(tables) == "mdm" else "wfm_technical"


# --------------------------------------------------------------------------- #
# Benchmark items
# --------------------------------------------------------------------------- #

def _examples() -> list[dict]:
    from gmr_agents.catalog import business_rules
    return [e for e in business_rules.examples() if e.get("sql")]


def load_items(with_examples: bool = False) -> list[dict]:
    """Curated items (benchmark.yaml) with references resolved; optionally one SEEN item per verified example
    (its own first wording -> its own SQL) for grading logged traffic."""
    examples = _examples()
    by_first = {norm(e["q"][0]): e for e in examples}
    all_wordings = {norm(q) for e in examples for q in (e.get("q") or []) + ([e["suggest"]] if e.get("suggest") else [])}
    fast_keys = {fast_path_key(e["q"][0]) for e in examples if e.get("q")}
    with open(os.path.join(HERE, "benchmark.yaml"), encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)["items"]
    items, seen_ids, turns = [], set(), Counter()
    for it in raw:
        it = dict(it)
        if it["id"] in seen_ids:
            raise ValueError(f"duplicate benchmark id {it['id']}")
        seen_ids.add(it["id"])
        truth = dict(it.get("truth") or {})
        if it.get("ref"):
            ex = by_first.get(norm(it["ref"]))
            if ex is None:
                raise ValueError(f"{it['id']}: ref is not a verified example's first wording: {it['ref']!r}")
            truth.setdefault("sql", ex["sql"])
            truth.setdefault("status", "verified")
            truth.setdefault("basis", f"verified example: {ex['q'][0]}")
        elif truth.get("sql"):
            truth.setdefault("status", "needs_review")
        else:
            truth["status"] = "none"
        it["truth"] = truth
        it["expect"] = dict(it.get("expect") or {})
        if it.get("chain"):
            it["turn"] = turns[it["chain"]]
            turns[it["chain"]] += 1
        it["wording"] = ("seen" if norm(it["q"]) in all_wordings or fast_path_key(it["q"]) in fast_keys
                         else "held_out")
        it["source"] = "benchmark"
        items.append(it)
    if with_examples:
        curated = {norm(i["q"]) for i in items if not i.get("chain")}
        for ex in examples:
            keys = [ex["q"][0]] + ([ex["suggest"]] if ex.get("suggest") else [])
            for q in keys:
                if norm(q) in curated:
                    continue
                tables = G.sql_tables(ex["sql"])
                items.append({
                    "id": "ex-" + hashlib.sha1(norm(q).encode()).hexdigest()[:8], "category": category_for(tables),
                    "tier": "seen_example", "q": q, "wording": "seen", "source": "examples",
                    "truth": {"sql": ex["sql"], "status": "verified", "basis": f"verified example: {ex['q'][0]}"},
                    "expect": {"intent": "data"},
                })
    return items


def _sha(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        with open(p, "rb") as fh:
            h.update(os.path.relpath(p, BACKEND).replace("\\", "/").encode() + b"\0" + fh.read())
    return h.hexdigest()[:12]


def _files(folder: str, exts: tuple[str, ...], skip: tuple[str, ...] = ()) -> list[str]:
    out = []
    for root, _, names in os.walk(os.path.join(BACKEND, folder)):
        if "__pycache__" in root:
            continue
        out += [os.path.join(root, n) for n in names if n.endswith(exts) and n not in skip]
    return out


def manifest(kind: str, items: list[dict], extra: dict | None = None) -> dict:
    """Everything needed to say WHICH chatbot was measured: code, rules/prompts, models, flags, benchmark."""
    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=BACKEND, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=30).stdout.strip()
        except Exception:
            return ""
    env = {}
    try:
        from dotenv import dotenv_values
        env = dotenv_values(os.path.join(BACKEND, ".env"))
    except Exception:
        pass
    secret = re.compile(r"KEY|SECRET|TOKEN|PASSWORD|PASS|URL|HOST|USER|DSN|ENDPOINT|ACCOUNT|BUCKET|REGION", re.I)
    models = {k: v for k, v in env.items() if k.startswith("LLM_MODELS_")}
    flags = {k: v for k, v in env.items() if not secret.search(k) and not k.startswith("LLM_MODELS_")
             and v is not None and len(v) <= 40}
    dirty = [l[3:] for l in git("status", "--porcelain").splitlines() if l.strip()]
    return {
        "kind": kind, "at": datetime.now().isoformat(timespec="seconds"),
        "git": {"head": git("rev-parse", "--short", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty_files": len(dirty), "diff_sha": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest()[:12]},
        # 'prompt version': the code that builds every prompt + the rules / examples / glossary it injects.
        "code_sha": _sha(_files("gmr_agents", (".py",)) + _files("shared", (".py",))),
        "rules_sha": _sha(_files(os.path.join("gmr_agents", "catalog", "data"), (".yaml",))),
        "benchmark_sha": _sha([os.path.join(HERE, "benchmark.yaml"), os.path.join(HERE, "grade.py"),
                               os.path.join(HERE, "metrics.py")]),
        "examples": len(_examples()),
        "model_chains": models, "flags": flags,
        "note": "model chains / flags are read from backend/.env; a backend started before an .env edit may differ",
        "items": len(items), **(extra or {}),
    }


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #

_LOG_FIELDS = ("at", "trace_id", "session_id", "question", "resolved_question", "kind", "followup", "language",
               "domain", "topics", "tables", "sql", "extra_sql", "rows", "refused", "summary", "error", "termination",
               "models", "tokens", "total_ms", "cached", "steps", "source_trace_id")
# P1-2 structured evidence (absent on older records; the grader handles both)
_EVIDENCE_FIELDS = ("evidence_v", "kpi_tiles", "figures", "relations", "result", "extra_results", "insights",
                    "filters", "group_by")


def _slim(rec: dict) -> dict:
    out = {k: rec.get(k) for k in _LOG_FIELDS}
    out["steps"] = [{k: s.get(k) for k in ("step", "outcome", "example", "ratio")} for s in rec.get("steps") or []
                    if isinstance(s, dict)]
    out["extra_sql"] = [s if isinstance(s, str) else (s or {}).get("sql") for s in rec.get("extra_sql") or []]
    if "kpis" in rec:  # R19 tiles; absent on records logged before 2 Dec 16:10 (graded `unverified`, never empty)
        out["kpis"] = rec["kpis"]
    for k in _EVIDENCE_FIELDS:
        if k in rec:
            out[k] = rec[k]
    return out


def read_log(since: str | None = None, traces: set[str] | None = None) -> list[dict]:
    out = []
    with open(LOG, encoding="utf-8") as fh:
        for line in fh:
            if since and line[8:27] < since and '"at": "' in line[:9]:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if since and str(rec.get("at") or "") < since:
                continue
            if traces is not None and rec.get("trace_id") not in traces:
                continue
            out.append(rec)
    return out


def harvest_logs(items: list[dict], since: str) -> tuple[list[dict], dict]:
    """Latest logged answer per first-turn item wording since `since`, plus real-traffic coverage counts."""
    by_wording = {}
    for it in items:
        if not it.get("chain"):
            by_wording.setdefault(norm(it["q"]), it)
    latest: dict[str, tuple[dict, dict]] = {}
    original: dict[str, dict] = {}  # wording -> latest NON-cached answer at any time (what a cache hit replays)
    by_trace: dict[str, dict] = {}  # trace -> non-cached answer: a P1-2 cache hit names the answer it replays
    total = answered_sql = matched_answers = 0
    for rec in read_log(None):
        if rec.get("sql") and not rec.get("cached"):
            by_trace[str(rec.get("trace_id"))] = rec
        if rec.get("sql") and not rec.get("cached") and str(rec.get("at") or "") < since:
            original[norm(rec.get("question"))] = rec
    for rec in read_log(since):
        if rec.get("sql") and not rec.get("cached"):
            original[norm(rec.get("question"))] = rec
        if not rec.get("session_id") or rec.get("kind") == "language_switch":
            continue
        total += 1
        answered_sql += bool(rec.get("sql") and not rec.get("refused"))
        it = by_wording.get(norm(rec.get("question")))
        if it:
            matched_answers += 1
            exact = by_trace.get(str(rec.get("source_trace_id"))) if rec.get("cached") else None
            if rec.get("cached") and not rec.get("sql") and exact is not None:
                # the replayed answer itself: its evidence is what this replay showed (same response object)
                rec = {**exact, "at": rec.get("at"), "summary": rec.get("summary"), "cached": True,
                       "cached_from": exact.get("trace_id")}
            elif rec.get("cached") and not rec.get("sql") and norm(rec.get("question")) in original:
                # older cache hits name no source: the latest answer of the same wording, whose tiles / evidence
                # may be another run's -- not carried over
                src = original[norm(rec.get("question"))]
                rec = {**{k: v for k, v in src.items() if k != "kpis" and k not in _EVIDENCE_FIELDS},
                       "at": rec.get("at"), "summary": rec.get("summary"), "cached": True,
                       "cached_from": src.get("trace_id"), **({"kpis": rec["kpis"]} if "kpis" in rec else {})}
            prev = latest.get(it["id"])
            if not (prev and not prev[1].get("cached") and rec.get("cached")):  # a fresh answer beats a replay
                latest[it["id"]] = (it, rec)
    answers = [{"id": it["id"], "record": _slim(rec) | {"cached_from": rec.get("cached_from")}}
               for it, rec in latest.values()]
    coverage = {"logged_questions": total, "answered_with_sql": answered_sql, "answers_matching_an_item": matched_answers,
                "distinct_items_matched": len(answers)}
    return answers, coverage


def _post(path: str, body: dict | None = None, method: str = "post", timeout: int = 300) -> dict:
    import requests
    r = getattr(requests, method)(f"{API}{path}", json=body, timeout=timeout, proxies={"http": None, "https": None})
    r.raise_for_status()
    return r.json()


def run_live(items: list[dict], folder: str | None, pause: float) -> list[dict]:
    """Ask each item through the HTTP API; chains share one chat. Sessions go into `folder` in the UI."""
    folder_id = None
    if folder:
        try:
            existing = next((f for f in _post("/api/folders", method="get") if f.get("name") == folder), None)
            folder_id = (existing or _post("/api/folders", {"name": folder})).get("folder_id") or \
                (existing or {}).get("id")
        except Exception as exc:
            print(f"(folder not created: {exc})")
    sessions: dict[str, str] = {}
    answers = []
    for n, it in enumerate(items, 1):
        sid = sessions.get(it["chain"]) if it.get("chain") else None
        new_session = sid is None
        if new_session:
            try:
                sid = _post("/api/sessions", {"session_name": f"[bench] {it['id']} {it['q'][:40]}"}).get("session_id")
            except Exception:
                sid = None
        t0 = time.perf_counter()
        try:
            resp = _post("/api/ai-query", {"question": it["q"], "session_id": sid}, timeout=300)
            err = None
        except Exception as exc:
            resp, err = {}, f"{type(exc).__name__}: {str(exc)[:200]}"
        sid = resp.get("session_id") or sid
        if it.get("chain"):
            sessions[it["chain"]] = sid
        if new_session and sid and folder_id:
            try:
                _post(f"/api/sessions/{sid}", {"folder_id": folder_id}, method="patch")
            except Exception:
                pass
        dbg = resp.get("debug") or {}
        answers.append({"id": it["id"], "trace_id": dbg.get("trace_id"), "http_error": err,
                        "seconds": round(time.perf_counter() - t0, 1),
                        "response": {"summary": resp.get("summary"), "refused": resp.get("refused"),
                                     "kpis": [f"{k.get('label')}: {k.get('formatted_value')}" for k in resp.get("kpis") or []],
                                     "insights": resp.get("insights") or [], "sql": dbg.get("sql")}})
        print(f"[{n}/{len(items)}] {it['id']} {'ERR ' + err if err else 'ok'} "
              f"{answers[-1]['seconds']}s :: {str(resp.get('summary') or '')[:110]}", flush=True)
        if n < len(items):
            time.sleep(pause)
    # The logged record is the full one (kind, steps, tables, extra SQL, termination); join it by trace id.
    traces = {a["trace_id"] for a in answers if a.get("trace_id")}
    logged = {r.get("trace_id"): r for r in read_log((datetime.now() - timedelta(hours=6)).isoformat(), traces)}
    for a in answers:
        rec = _slim(logged[a["trace_id"]]) if a.get("trace_id") in logged else {}
        resp = a.pop("response")
        rec.setdefault("at", datetime.now().isoformat(timespec="seconds"))
        for k in ("summary", "refused", "sql"):
            if rec.get(k) is None:
                rec[k] = resp.get(k)
        rec["kpis"], rec["insights"] = resp.get("kpis"), resp.get("insights")
        rec["http_error"] = a.pop("http_error")
        rec["logged"] = a.get("trace_id") in logged
        a["record"] = rec
    return answers


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #

_MAX_ROWS = 5000


class SqlRunner:
    """Read-only execution through the chatbot's own guard + executor, with a per-run cache."""

    def __init__(self) -> None:
        sys.path.insert(0, os.path.join(BACKEND, "eval", "question_bank"))
        import warnings
        warnings.filterwarnings("ignore")
        import parity_audit  # noqa: F401  (its run() = guard + executor, read-only)
        self._run = parity_audit.run
        self._cache: dict[str, tuple] = {}

    def __call__(self, sql: str) -> tuple[tuple[list[dict], list[str]] | None, str | None]:
        key = G.norm_sql(sql)
        if key not in self._cache:
            try:
                df = self._run(sql)
                cols, seen = [], Counter()
                for c in map(str, df.columns):  # duplicate column names would collapse in to_dict
                    seen[c] += 1
                    cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
                df.columns = cols
                if len(df) > _MAX_ROWS:
                    self._cache[key] = (None, f"result too large to compare ({len(df)} rows)")
                else:
                    self._cache[key] = ((df.astype(object).where(df.notna(), None).to_dict("records"), cols), None)
            except Exception as exc:
                self._cache[key] = (None, f"{type(exc).__name__}: {str(exc)[:200]}")
        return self._cache[key]


def grade_answers(items: list[dict], answers: list[dict], run_sql: SqlRunner | None) -> list[dict]:
    by_id = {it["id"]: it for it in items}
    today = datetime.now().date().isoformat()
    graded = []
    for a in answers:
        it = by_id.get(a["id"])
        if it is None:
            continue
        rec = a["record"]
        live = ref = None
        live_err = ref_err = None
        extra_frames = []
        wants_result = G.observed_intent(rec) == "data" and (it["expect"].get("intent", "data") == "data")
        main_logged, extra_logged = M.logged_frames(rec)   # P1-2: the answer's own result as it was then
        logged = (main_logged, extra_logged) if main_logged is not None else None
        # The live SQL is re-run even without a reference: the metric dimensions check the answer's labels and
        # figures against its own result (P1-1). Without a reference the R12 result dimensions stay unverified.
        if run_sql and wants_result:
            if it["truth"].get("sql"):
                ref, ref_err = run_sql(it["truth"]["sql"])
            if rec.get("sql"):
                live, live_err = run_sql(rec["sql"])
                if live and rec.get("extra_sql"):  # extra queries' cells count for KPI / completeness, not for sql
                    extra_rows = []
                    for s in rec["extra_sql"]:
                        res, _ = run_sql(s) if s else (None, None)
                        extra_rows += res[0] if res else []
                        if res:
                            extra_frames.append(res)
                    live = (live[0], live[1], extra_rows)
            else:
                live_err = "no SQL in the answer"
        dims = G.grade_item(it, rec, live=live[:2] if live else None, ref=ref, live_error=live_err, ref_error=ref_err,
                            same_day=str(rec.get("at") or "")[:10] == today, live_extra=extra_frames,
                            logged=logged)
        if live and len(live) == 3 and live[2]:  # re-check KPI with the extra queries' cells too
            dims = _kpi_with_extras(it, dims, ref, live)
        dims = pending_dims(it, dims)
        graded.append({
            "id": it["id"], "category": it["category"], "tier": it["tier"], "wording": it["wording"],
            "source": it["source"], "truth_status": it["truth"]["status"], "q": it["q"],
            "at": rec.get("at"), "trace_id": rec.get("trace_id"), "path": G.answer_path(rec),
            "observed_intent": G.observed_intent(rec), "termination": rec.get("termination"),
            "evidence": "logged" if logged is not None else ("re-run" if live else "none"),
            "models": rec.get("models"), "sql": rec.get("sql"), "summary": str(rec.get("summary") or "")[:400],
            "dims": dims,
        })
    return graded


def pending_dims(it: dict, dims: dict) -> dict:
    """An item whose correct behaviour waits on a business decision (`pending: <why>` in benchmark.yaml) has no
    expected answer yet: every dimension is `unverified`, never pass or fail."""
    if not it.get("pending"):
        return dims
    return {d: {"result": "unverified", "why": f"pending business decision: {it['pending']}"} for d in dims}


def _kpi_with_extras(it: dict, dims: dict, ref, live) -> dict:
    if not ref or dims.get("kpi", {}).get("result") != "fail":
        return dims
    figs = G.key_figures(ref[0], ref[1], it["truth"].get("key"))
    if figs and all(G.figure_in_cells(f, live[0] + live[2]) for f in figs):
        dims["kpi"] = {"result": "pass", "why": "headline found in an extra query's result"}
    return dims


# --------------------------------------------------------------------------- #
# Summary + report
# --------------------------------------------------------------------------- #

def _bucket(g: dict, dim: str) -> str:
    """Result dims of items whose reference is not signed off are counted apart from the verified ones."""
    r = g["dims"][dim]["result"]
    if dim in RESULT_DIMS and r in ("pass", "fail") and g["truth_status"] != "verified":
        return "needs_review_" + r
    return r


def summarise(graded: list[dict]) -> dict:
    cells: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for g in graded:
        for dim in G.DIMENSIONS:
            b = _bucket(g, dim)
            for scope in (g["category"], "ALL", f"wording:{g['wording']}"):
                cells[dim][scope][b] += 1

    def rate(c: Counter) -> dict:
        n = c["pass"] + c["fail"]
        return {"pass": c["pass"], "graded": n, "rate": round(c["pass"] / n, 4) if n else None,
                **{k: v for k, v in c.items() if k not in ("pass", "fail")}}

    refusal = Counter()
    for g in graded:
        r = g["dims"]["refusal"]["result"]
        want_refuse = g["tier"] == "refusal"
        if r in ("pass", "fail"):
            refusal[("correct_refusal" if want_refuse else "answerable") + ("_ok" if r == "pass" else "_bad")] += 1
    answerable = refusal["answerable_ok"] + refusal["answerable_bad"]
    must_refuse = refusal["correct_refusal_ok"] + refusal["correct_refusal_bad"]
    return {
        "evaluated": len(graded),
        "excluded_no_answer": sum(1 for g in graded if g["observed_intent"] == "infra_error"),
        "by_truth_status": dict(Counter(g["truth_status"] for g in graded)),
        "by_wording": dict(Counter(g["wording"] for g in graded)),
        "by_path": dict(Counter(g["path"] for g in graded)),
        "unverified_answers": sum(1 for g in graded if any(g["dims"].get(d, {}).get("result") == "unverified"
                                                           for d in G.BASE_DIMENSIONS)),
        # P1-1: answers in a declared composition's scope, and how many of those are fully gradable
        "metric_scope_answers": sum(1 for g in graded
                                    if g["dims"].get("metric_identity", {}).get("result") not in (None, "n/a")),
        "metric_unverified_answers": sum(1 for g in graded if any(g["dims"].get(d, {}).get("result") == "unverified"
                                                                  for d in G.M.METRIC_DIMENSIONS)),
        "false_refusal_rate": round(refusal["answerable_bad"] / answerable, 4) if answerable else None,
        "false_refusals": refusal["answerable_bad"], "answerable_graded": answerable,
        "correct_refusal_rate": round(refusal["correct_refusal_ok"] / must_refuse, 4) if must_refuse else None,
        "dimensions": {dim: {scope: rate(c) for scope, c in sorted(scopes.items())} for dim, scopes in cells.items()},
        "models_used": dict(Counter(m for g in graded for m in (g.get("models") or [])).most_common(8)),
    }


def regressions(prev: list[dict], now: list[dict]) -> tuple[list[dict], list[dict]]:
    before = {g["id"]: g for g in prev}
    worse, better = [], []
    for g in now:
        p = before.get(g["id"])
        if not p:
            continue
        for dim in G.DIMENSIONS:
            a, b = p["dims"].get(dim, {}).get("result"), g["dims"][dim]["result"]
            if a == "pass" and b == "fail":
                worse.append({"id": g["id"], "dim": dim, "why": g["dims"][dim]["why"], "q": g["q"]})
            elif a == "fail" and b == "pass":
                better.append({"id": g["id"], "dim": dim, "q": g["q"]})
    return worse, better


def _previous_run(run_id: str, kind: str) -> str | None:
    if not os.path.exists(HISTORY):
        return None
    prev = None
    with open(HISTORY, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["run_id"] != run_id and row["kind"] == kind and row["run_id"] < run_id \
                    and os.path.exists(os.path.join(RUNS, row["run_id"], "grades.jsonl")):
                prev = row["run_id"]
    return prev


def _pct(x) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def render(run_id: str, man: dict, summary: dict, graded: list[dict], worse, better, prev: str | None,
           coverage: dict | None) -> str:
    dims = summary["dimensions"]
    cats = [c for c in CATEGORY_LABELS if any(g["category"] == c for g in graded)]
    L = [f"# Accuracy benchmark -- {run_id}", "",
         f"Run kind **{man['kind']}**, {man['at']}. Code `{man['git']['head']}` ({man['git']['branch']}, "
         f"{man['git']['dirty_files']} uncommitted files, diff `{man['git']['diff_sha']}`), code sha `{man['code_sha']}`, "
         f"rules/prompts sha `{man['rules_sha']}`, benchmark sha `{man['benchmark_sha']}`.", ""]
    if coverage:
        L += ["## Real-traffic coverage (logged answers in the window)", "",
              f"- Logged questions: {coverage['logged_questions']}; answered with SQL: {coverage['answered_with_sql']}",
              f"- Answers whose wording is a benchmark item or a verified example wording: "
              f"{coverage['answers_matching_an_item']} ({_pct(coverage['answers_matching_an_item'] / coverage['logged_questions'] if coverage['logged_questions'] else None)}"
              f" of logged questions); distinct wordings graded: {coverage['distinct_items_matched']}",
              "- Every other logged answer is **unverified**: no reference exists for its wording.", ""]
    L += ["## Coverage of this run", "",
          f"- Items evaluated: {summary['evaluated']} (no answer / outage, excluded from every rate: {summary['excluded_no_answer']})",
          f"- Reference status: {summary['by_truth_status']} -- only `verified` references count in the result rates",
          f"- Wording: {summary['by_wording']} (seen = a verified example's own wording)",
          f"- Answer path: {summary['by_path']} (verified_example = the example's SQL ran verbatim)",
          f"- Items with at least one unverified dimension: {summary['unverified_answers']}",
          f"- Answers in a declared metric composition's scope: {summary.get('metric_scope_answers', 0)}; items with "
          f"at least one unverified metric dimension: {summary.get('metric_unverified_answers', 0)}", "",
          "## Headline measures (each graded separately; pass / graded)", ""]
    for dim, label in [("intent", "Intent classification"), ("routing", "MDM / WFM routing"),
                       ("tables", "Table selection"), ("entities", "Entity resolution (filters in SQL)"),
                       ("sql", "SQL correctness (rows vs reference)"), ("kpi", "KPI calculation (headline figure)"),
                       ("numbers", "Numerical answer (figure stated in text)"), ("completeness", "Answer completeness"),
                       ("followup", "Follow-up context")]:
        a = dims.get(dim, {}).get("ALL", {})
        held = dims.get(dim, {}).get("wording:held_out", {})
        seen = dims.get(dim, {}).get("wording:seen", {})
        extra = ", ".join(f"{k} {v}" for k, v in a.items() if k not in ("pass", "graded", "rate", "n/a") and v)
        L.append(f"- **{label}**: {a.get('pass', 0)}/{a.get('graded', 0)} = {_pct(a.get('rate'))}"
                 f"  (held-out {_pct(held.get('rate'))} of {held.get('graded', 0)}, seen {_pct(seen.get('rate'))} of "
                 f"{seen.get('graded', 0)}){'; ' + extra if extra else ''}")
    L += ["", "Metric-aware dimensions (P1-1; which business metric, under which name -- eval/benchmark/metrics.py):", ""]
    for dim, label in [("metric_identity", "Metric identity (asked metric named)"),
                       ("metric_label", "Metric label (figure under the asked metric's name is that metric)"),
                       ("metric_value", "Metric value (asked metric's figure vs verified reference)"),
                       ("tile_consistency", "KPI tile vs narrative"),
                       ("component_labels", "Component labels"),
                       ("composition", "Whole = sum of parts (declared composition)"),
                       ("grouping", "Grouping / grain vs reference"),
                       ("unsupported", "No unsupported figures (vs the answer's own result)")]:
        a = dims.get(dim, {}).get("ALL", {})
        extra = ", ".join(f"{k} {v}" for k, v in a.items() if k not in ("pass", "graded", "rate") and v)
        L.append(f"- **{label}**: {a.get('pass', 0)}/{a.get('graded', 0)} = {_pct(a.get('rate'))}"
                 f"{'; ' + extra if extra else ''}")
    L += [""]
    L += [f"- **False refusal rate**: {_pct(summary['false_refusal_rate'])} "
          f"({summary['false_refusals']} of {summary['answerable_graded']} answerable questions refused or not answered)",
          f"- **Correct refusal rate**: {_pct(summary['correct_refusal_rate'])} (out-of-scope / unsafe asks declined)",
          f"- **Regressions vs previous {man['kind']} run** ({prev or 'none'}): {len(worse)}; improvements: {len(better)}"
          + (" -- NOTE: the benchmark / graders changed between the two runs, so some changes are grading, not chatbot"
             if prev and summary.get("previous_benchmark_sha") not in (None, man["benchmark_sha"]) else ""), ""]
    for title, group in (("By category (pass / graded per dimension; '-' = not tested)", G.BASE_DIMENSIONS),
                         ("By category -- metric-aware dimensions", G.M.METRIC_DIMENSIONS)):
        L += [f"## {title}", "", "| Category | n | " + " | ".join(group) + " |", "|" + "---|" * (len(group) + 2)]
        for c in cats:
            n = sum(1 for g in graded if g["category"] == c)
            row = []
            for dim in group:
                a = dims.get(dim, {}).get(c, {})
                row.append(f"{a['pass']}/{a['graded']}" if a.get("graded") else "-")
            L.append(f"| {CATEGORY_LABELS[c]} | {n} | " + " | ".join(row) + " |")
        L.append("")
    nr = {dim: sum(dims.get(dim, {}).get("ALL", {}).get(k, 0) for k in ("needs_review_pass", "needs_review_fail"))
          for dim in RESULT_DIMS}
    if any(nr.values()):
        L += ["", f"Result dimensions graded against references still awaiting sign-off (not in the rates above): {nr}"]
    if worse:
        L += ["", "## Regressions (pass before, fail now)", ""] + \
             [f"- `{w['id']}` {w['dim']}: {w['why']} -- {w['q']}" for w in worse]
    if better:
        L += ["", "## Improvements (fail before, pass now)", ""] + [f"- `{b['id']}` {b['dim']} -- {b['q']}" for b in better]
    fails = [g for g in graded if any(d["result"] == "fail" for d in g["dims"].values())]
    if fails:
        L += ["", f"## Failures to read ({len(fails)})", ""]
        for g in fails:
            bad = "; ".join(f"{d}: {v['why']}" for d, v in g["dims"].items() if v["result"] == "fail")
            L.append(f"- `{g['id']}` [{g['category']}/{g['tier']}/{g['wording']}/{g['path']}] {g['q']} -- {bad}")
    L += ["", "## Not measured here", "",
          "- Narrated numbers of answers from earlier days (`stale`): the data has moved since; re-ask live to grade them.",
          "- Charts, wording quality and recommendations: no reference exists; see the UI review folders.",
          f"- Models used in graded answers: {summary['models_used']}"]
    return "\n".join(L) + "\n"


def save_and_report(run_id: str, man: dict, items: list[dict], answers: list[dict], run_sql: SqlRunner | None,
                    coverage: dict | None = None) -> str:
    folder = os.path.join(RUNS, run_id)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({**man, "coverage": coverage}, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(folder, "answers.jsonl"), "w", encoding="utf-8") as fh:
        for a in answers:
            fh.write(json.dumps(a, ensure_ascii=False, default=str) + "\n")
    graded = grade_answers(items, answers, run_sql)
    return finish(run_id, man, graded, coverage)


def finish(run_id: str, man: dict, graded: list[dict], coverage: dict | None) -> str:
    folder = os.path.join(RUNS, run_id)
    with open(os.path.join(folder, "grades.jsonl"), "w", encoding="utf-8") as fh:
        for g in graded:
            fh.write(json.dumps(g, ensure_ascii=False, default=str) + "\n")
    summary = summarise(graded)
    prev = _previous_run(run_id, man["kind"])
    worse, better = [], []
    if prev:
        with open(os.path.join(RUNS, prev, "grades.jsonl"), encoding="utf-8") as fh:
            worse, better = regressions([json.loads(l) for l in fh], graded)
    summary.update(previous_run=prev, regressions=len(worse), improvements=len(better))
    if prev:
        with open(os.path.join(RUNS, prev, "manifest.json"), encoding="utf-8") as fh:
            summary["previous_benchmark_sha"] = json.load(fh).get("benchmark_sha")
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    report = render(run_id, man, summary, graded, worse, better, prev, coverage)
    with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(report)
    _append_history(run_id, man, summary)
    return report


def _append_history(run_id: str, man: dict, summary: dict) -> None:
    rows = []
    if os.path.exists(HISTORY):
        with open(HISTORY, encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    rows = [r for r in rows if r["run_id"] != run_id]
    rows.append({"run_id": run_id, "kind": man["kind"], "at": man["at"], "git": man["git"]["head"],
                 "dirty_files": man["git"]["dirty_files"], "code_sha": man["code_sha"], "rules_sha": man["rules_sha"],
                 "benchmark_sha": man["benchmark_sha"], "evaluated": summary["evaluated"],
                 "rates": {d: summary["dimensions"].get(d, {}).get("ALL", {}).get("rate") for d in G.DIMENSIONS},
                 "graded": {d: summary["dimensions"].get(d, {}).get("ALL", {}).get("graded") for d in G.DIMENSIONS},
                 "false_refusal_rate": summary["false_refusal_rate"], "regressions": summary["regressions"]})
    with open(HISTORY, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _select(items: list[dict], args) -> list[dict]:
    out = items
    if args.ids:
        want = set(args.ids.split(","))
        chains = {i.get("chain") for i in items if i["id"] in want and i.get("chain")}
        out = [i for i in out if i["id"] in want or (i.get("chain") and i["chain"] in chains)]
    if args.category:
        out = [i for i in out if i["category"] in args.category.split(",")]
    if args.tier:
        out = [i for i in out if i["tier"] in args.tier.split(",")]
    if args.limit:
        keep, chains = [], set()
        for i in out:  # never cut a chain in half
            if len({x['id'] for x in keep if not x.get('chain')} | chains) >= args.limit and i.get("chain") not in chains:
                break
            keep.append(i)
            if i.get("chain"):
                chains.add(i["chain"])
        out = keep
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    lg = sub.add_parser("logs")
    lg.add_argument("--hours", type=float, default=168.0)
    lg.add_argument("--since", help="ISO timestamp; overrides --hours")
    lg.add_argument("--no-db", action="store_true", help="skip re-running SQL (structural dimensions only)")
    lv = sub.add_parser("live")
    for p in (lv,):
        p.add_argument("--ids")
        p.add_argument("--category")
        p.add_argument("--tier")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--folder", default=None, help="UI folder for the test chats (default 'Benchmark <date>')")
        p.add_argument("--pause", type=float, default=8.0)
        p.add_argument("--no-db", action="store_true")
        p.add_argument("--yes", action="store_true", help="allow more than 15 live questions")
    for name in ("grade", "report"):
        p = sub.add_parser(name)
        p.add_argument("run_id")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.cmd == "list":
        items = load_items()
        print(f"{len(items)} curated items; {len(_examples())} verified examples (seen-wording suite for log grading)")
        print("by category:", dict(Counter(i["category"] for i in items)))
        print("by tier:", dict(Counter(i["tier"] for i in items)))
        print("by reference status:", dict(Counter(i["truth"]["status"] for i in items)))
        print("by wording:", dict(Counter(i["wording"] for i in items)))
        return 0

    if args.cmd in ("grade", "report"):
        folder = os.path.join(RUNS, args.run_id)
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        coverage = man.pop("coverage", None)
        if args.cmd == "report":
            print(open(os.path.join(folder, "report.md"), encoding="utf-8").read())
            return 0
        items = load_items(with_examples=man["kind"] == "logs")
        with open(os.path.join(folder, "answers.jsonl"), encoding="utf-8") as fh:
            answers = [json.loads(l) for l in fh]
        print(finish(args.run_id, man, grade_answers(items, answers, SqlRunner()), coverage))
        return 0

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.cmd == "logs":
        items = load_items(with_examples=True)
        since = args.since or (datetime.now() - timedelta(hours=args.hours)).isoformat(timespec="seconds")
        answers, coverage = harvest_logs(items, since)
        run_id = f"logs-{stamp}"
        man = manifest("logs", items, {"since": since})
        print(f"{len(answers)} logged answers match a benchmark / verified wording since {since}; grading ...", flush=True)
        print(save_and_report(run_id, man, items, answers, None if args.no_db else SqlRunner(), coverage))
        print(f"-> {os.path.join(RUNS, run_id)}")
        return 0

    # live
    items = _select(load_items(), args)
    if not items:
        print("no items selected")
        return 1
    if len(items) > 15 and not args.yes:
        print(f"{len(items)} live questions selected -- that spends LLM quota; narrow it or pass --yes")
        return 1
    run_id = f"live-{stamp}"
    man = manifest("live", items, {"api": API, "selection": {k: getattr(args, k) for k in ("ids", "category", "tier", "limit")}})
    answers = run_live(items, args.folder or f"Benchmark {datetime.now():%d %b}", args.pause)
    print(save_and_report(run_id, man, items, answers, None if args.no_db else SqlRunner()))
    print(f"-> {os.path.join(RUNS, run_id)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
