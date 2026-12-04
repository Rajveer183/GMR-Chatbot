"""Live multi-turn follow-up suite (followup_suite.yaml): one chat per chain, filed in a UI folder, then graded.

    python eval/question_bank/run_followup_live.py --label baseline      # against the running backend (:8001)
    python eval/question_bank/run_followup_live.py --label new
    python eval/question_bank/run_followup_live.py --compare baseline new  # report only, no questions sent

Every question goes through the backend API, so each chain shows up as a chat in the UI, in the folder
"Follow-up suite <label> <date>". It costs real LLM calls: 31 questions per run.

Graded per turn: what the follow-up was understood as (resolved question + SQL against `must` / `must_not`),
whether a query ran when none was needed (`no_sql`), clarification / refusal, and -- when the backend reports
one -- the follow-up type. Cost per turn: latency, LLM calls, input / output tokens, queries.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime

import requests
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.join(HERE, "followup_suite.yaml")
RESULTS = os.path.join(HERE, "results")
NOPROXY = {"http": None, "https": None}  # the shell's HTTP proxy turns localhost calls into fake 404s
_CLARIFY_RE = re.compile(r"\?\s*$|\bwhich\b|\bdo you mean\b|\bplease (?:tell|say|specify|name)\b|\bkaun\b|\bkis\b",
                         re.I | re.M)


def _call(api: str, method: str, path: str, body=None, timeout=60):
    r = getattr(requests, method)(api + path, json=body, timeout=timeout, proxies=NOPROXY)
    r.raise_for_status()
    return r.json()


def grade(turn: dict, rec: dict) -> list[str]:
    """Failed checks of one turn ([] = pass)."""
    fails = []
    text = f"{rec.get('resolved') or ''}\n{rec.get('sql') or ''}\n{rec.get('q')}".lower()
    for rx in turn.get("must") or []:
        if not re.search(rx, text, re.I):
            fails.append(f"missing /{rx}/")
    for rx in turn.get("must_not") or []:
        # the user's own words are not a carried filter
        if re.search(rx, f"{rec.get('resolved') or ''}\n{rec.get('sql') or ''}", re.I):
            fails.append(f"has /{rx}/")
    if turn.get("no_sql") and rec.get("db_queries"):
        fails.append(f"ran {rec['db_queries']} query(s)")
    if turn.get("clarify") and (rec.get("sql") or not _CLARIFY_RE.search(rec.get("summary") or "")):
        fails.append("did not ask back")
    if turn.get("refused") and not rec.get("refused"):
        fails.append("not refused")
    if not turn.get("refused") and not turn.get("clarify") and rec.get("refused"):
        fails.append("refused")
    if rec.get("err"):
        fails.append("error: " + rec["err"][:80])
    if rec.get("type") and turn.get("type") and rec["type"] != turn["type"]:
        fails.append(f"type {rec['type']} != {turn['type']}")
    return fails


def run(api: str, label: str, only: str | None = None) -> str:
    suite = yaml.safe_load(open(SUITE, encoding="utf-8"))
    if only:  # a chain-name prefix, e.g. "C1": rerun one chain after a fix
        suite["chains"] = [c for c in suite["chains"] if c["name"].startswith(only)]
    folder = f"Follow-up suite {label} {datetime.now():%d %b}"
    folders = _call(api, "get", "/api/folders")
    f = next((x for x in folders if x.get("name") == folder), None) or _call(api, "post", "/api/folders", {"name": folder})
    fid = f.get("folder_id") or f.get("id")
    out_path = os.path.join(RESULTS, f"followup_live_{label}.json")
    out = []
    for chain in suite["chains"]:
        sid = _call(api, "post", "/api/sessions", {"session_name": f"[FU {label}] {chain['name']}"}).get("session_id")
        try:
            _call(api, "patch", f"/api/sessions/{sid}", {"folder_id": fid})
        except requests.HTTPError:  # the folder was deleted in the UI mid-run: make it again
            f = _call(api, "post", "/api/folders", {"name": folder})
            fid = f.get("folder_id") or f.get("id")
            _call(api, "patch", f"/api/sessions/{sid}", {"folder_id": fid})
        for i, turn in enumerate(chain["turns"]):
            t0 = time.perf_counter()
            try:
                r, err = _call(api, "post", "/api/ai-query", {"question": turn["q"], "session_id": sid}, timeout=300), None
            except Exception as e:  # noqa: BLE001 -- a failed turn is recorded, the chain goes on
                r, err = {}, str(e)[:200]
            dbg, ex = r.get("debug") or {}, r.get("execution") or {}
            rec = {"chain": chain["name"], "turn": i + 1, "q": turn["q"], "s": round(time.perf_counter() - t0, 1),
                   "err": err, "refused": r.get("refused"), "summary": r.get("summary"),
                   "resolved": dbg.get("resolved_question"), "sql": dbg.get("sql"), "type": dbg.get("followup_type"),
                   "memory": dbg.get("result_memory"), "trace": dbg.get("trace_id"),
                   "llm_calls": ex.get("llm_calls", len(dbg.get("llm_calls") or [])),
                   "input_tokens": ex.get("input_tokens", sum(c.get("prompt_tokens") or 0 for c in dbg.get("llm_calls") or [])),
                   "output_tokens": ex.get("output_tokens", sum(c.get("completion_tokens") or 0 for c in dbg.get("llm_calls") or [])),
                   "db_queries": ex.get("db_queries", int(bool(dbg.get("sql")))),
                   "kpis": [f"{k.get('label')}: {k.get('formatted_value')}" for k in r.get("kpis") or []][:4]}
            rec["fails"] = grade(turn, rec)
            out.append(rec)
            print(json.dumps({k: rec[k] for k in ("chain", "turn", "q", "s", "type", "fails")}, ensure_ascii=False),
                  flush=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=1)
    return out_path


def summary(recs: list[dict]) -> dict:
    lat = sorted(r["s"] for r in recs)
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None  # noqa: E731
    later = [r for r in recs if r["turn"] > 1 or r["chain"].startswith("J ")]
    return {"turns": len(recs), "pass": sum(not r["fails"] for r in recs),
            "followups_pass": f"{sum(not r['fails'] for r in later)}/{len(later)}",
            "p50_s": q(0.5), "p95_s": q(0.95),
            "llm_calls_per_q": round(statistics.mean(r["llm_calls"] or 0 for r in recs), 2),
            "input_tokens_per_q": round(statistics.mean(r["input_tokens"] or 0 for r in recs)),
            "output_tokens_per_q": round(statistics.mean(r["output_tokens"] or 0 for r in recs)),
            "queries_per_q": round(statistics.mean(r["db_queries"] or 0 for r in recs), 2),
            "memory_hits": sum(bool(r.get("memory")) for r in recs)}


def _regraded(label: str) -> list[dict]:
    """A stored run graded again against the CURRENT suite file (checks added later apply to both runs)."""
    recs = json.load(open(os.path.join(RESULTS, f"followup_live_{label}.json"), encoding="utf-8"))
    turns = {(c["name"], i + 1): t for c in yaml.safe_load(open(SUITE, encoding="utf-8"))["chains"]
             for i, t in enumerate(c["turns"])}
    for r in recs:
        if (r["chain"], r["turn"]) in turns:
            r["fails"] = grade(turns[(r["chain"], r["turn"])], r)
    return recs


def compare(a: str, b: str) -> None:
    ra, rb = _regraded(a), _regraded(b)
    print(json.dumps({a: summary(ra), b: summary(rb)}, indent=1))
    old = {(r["chain"], r["turn"]): r for r in ra}
    for r in rb:
        o = old.get((r["chain"], r["turn"]), {})
        if bool(o.get("fails")) != bool(r["fails"]) or r["fails"]:
            print(f"{r['chain']} #{r['turn']} {r['q']!r}\n   {a}: {o.get('fails')}\n   {b}: {r['fails']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--label")
    ap.add_argument("--api", default="http://127.0.0.1:8001")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--only", help="run only chains whose name starts with this")
    ap.add_argument("--suite", help="another suite file in this folder, e.g. followup_suite2.yaml")
    args = ap.parse_args()
    if args.suite:
        SUITE = os.path.join(HERE, args.suite)
    if args.compare:
        compare(*args.compare)
    else:
        path = run(args.api, args.label, args.only)
        print(json.dumps(summary(json.load(open(path, encoding="utf-8"))), indent=1))
