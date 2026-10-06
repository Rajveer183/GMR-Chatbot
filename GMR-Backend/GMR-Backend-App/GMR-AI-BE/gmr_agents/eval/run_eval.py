"""Standalone eval runner for the GMR MDM/WFM agents.

Usage (from the project root, venv active):
    python -m gmr_agents.eval.run_eval

For each case in gmr_agents/eval/dataset.py: runs the real question through
gmr_agents.graph.run_agent (the same call gmr_agents/main.py's /api/ai-query
makes), then checks THREE things:

1. ROUTING accuracy -- did it land on the expected domain?
2. Refusal correctness -- for a refusal case, did it actually refuse?
3. Answer QUALITY, for every case that routed correctly and produced a real
   answer -- reusing this repo's shared eval infrastructure (eval/
   ragas_metrics.py's real RAGAS AnswerCorrectness/Faithfulness/
   ContextPrecision/ContextRecall, and eval/llm_judge.py's independent
   1-5 rubric), NOT reimplemented here. This works because gmr_agents.graph
   reuses shared/agent/shape.py's build_fact_sheet directly (see graph.py's
   own docstring) -- the fact sheet this pipeline produces is the IDENTICAL
   shape eval/ragas_metrics.py and this module's own _fact_sheet_to_context
   (below -- a small, generic dict-to-prose renderer, copied in rather than
   imported from elsewhere so this module has no dependency beyond eval/
   itself) were built against, so both are reusable as-is.

Plus a plain statistical "answer reliability" Precision/Recall pair over
the whole run -- no extra API calls: Recall is, of the questions that
should get a real answer (routed to a real domain, not an expect_refusal
case), how many actually got one instead of being wrongly refused; Precision
is, of the answers actually given, how many the LLM judge scored correct.

Every LLM-touching stage (the router's tiebreaker, the SQL planner, RAGAS,
the judge) needs a live, funded OpenAI key -- see gmr_agents/README.md for
this project's own credit-availability history. Cases whose expected
domain has a decisive keyword signal (see router.py's _CLEAR_WIN_MARGIN)
still route correctly with NO LLM call at all.
"""

from __future__ import annotations

import asyncio
import datetime
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from eval import llm_judge, ragas_metrics
from gmr_agents.eval.dataset import ALL_CASES, EvalCase
from gmr_agents.graph import run_agent
from shared.config import _flag

REPORTS_DIR = Path(__file__).parent / "reports"

# Same 60s default as shared.config.OPENAI_TIMEOUT_SECONDS -- bounds one
# case's total wall-clock time from OUTSIDE the HTTP/LLM call chain.
_CASE_TIMEOUT_SECONDS = 60


def _run_with_timeout(fn: Callable[[], Any], timeout: float) -> tuple[Any, bool]:
    """Returns (result, timed_out). On timeout, the underlying daemon
    thread is abandoned (still running, uselessly) rather than joined --
    the only way to bound total wall-clock time against a call that may
    never actually return. Deliberately a raw daemon threading.Thread, not
    concurrent.futures.ThreadPoolExecutor -- an Executor's module-level
    atexit hook joins every worker thread ever created before the
    interpreter is allowed to exit, so an abandoned stuck call would
    silently block the whole script at exit even after "timing out"; a
    plain daemon thread carries no such hook."""
    box: dict[str, Any] = {}

    def _target() -> None:
        box["result"] = fn()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        return None, True
    return box.get("result"), False


def _fact_sheet_to_context(fact_sheet: dict) -> str:
    """Renders shared/agent/shape.py::build_fact_sheet's dict as plain
    prose sentences, not a raw JSON dump -- verified necessary, not a
    style choice: a JSON blob passed as ragas Faithfulness's
    "retrieved_contexts" scored 0.00 across a whole run of otherwise-
    fully-correct answers (spot-checked one directly: the fact sheet's own
    "total_groups_available": 1937 WAS the answer's "1937 entries in
    total" claim, just under a JSON key the metric's claim-matching step
    evidently doesn't reliably connect to the answer's prose). The exact
    same content as a sentence ("There are 1937 entries in total.") scored
    correctly in an isolated test. This app's own narrator (shared/agent/
    narrator.py) already turns this same dict into prose for the same
    reason -- reusing that habit here rather than the LLM's."""
    parts: list[str] = []
    if fact_sheet.get("source_file"):
        parts.append(f"Source table: {fact_sheet['source_file']}.")
    if fact_sheet.get("result_row_count") is not None:
        parts.append(f"The query matched {fact_sheet['result_row_count']} row(s).")
    if fact_sheet.get("total_groups_available") is not None:
        parts.append(f"There are {fact_sheet['total_groups_available']} entries in total.")
    filters = fact_sheet.get("filters_applied") or []
    if filters and filters != ["none"]:
        parts.append(f"Filters applied: {', '.join(str(f) for f in filters)}.")
    answer = fact_sheet.get("answer") or {}
    if answer:
        parts.append(f"Headline: {answer.get('label')} has {answer.get('measure')} = {answer.get('value')}.")
    values = fact_sheet.get("values") or {}
    if values:
        parts.append("Record: " + ", ".join(f"{k} = {v}" for k, v in values.items()) + ".")
    top_rows = fact_sheet.get("top_rows") or []
    for row in top_rows[:10]:
        parts.append("Row: " + ", ".join(f"{k} = {v}" for k, v in row.items()) + ".")
    return " ".join(parts) if parts else "No facts were computed for this query."

# Same threshold and rationale as the SQLite side's own run_eval.py: 4/5
# is "correct with at most a minor phrasing/rounding nit" per the judge's
# own rubric prompt (eval/llm_judge.py); 3 and below there always denotes
# a substantive factual problem.
_JUDGE_CORRECT_THRESHOLD = 4

# RAGAS is by far the most expensive part of a run: it scores FOUR
# separate metrics per case (AnswerCorrectness, Faithfulness, Context
# Precision, Context Recall), each its own LLM call via ragas's internal
# claim-decomposition -- on an 18-case suite that's 70+ OpenAI calls just
# for RAGAS, on top of the LLM-judge's one call/case and the pipeline's
# own router/planner/narrator calls for each question. Verified directly:
# a run that exhausted the account's OpenAI credits happened right after a
# string of full eval runs. Off by default so the routine "did I break
# anything" pass (this session's own established habit -- rerun after
# every change) costs a fraction of the tokens; set GMR_EVAL_RUN_RAGAS=1
# (or true/yes/on -- shared.config._flag accepts any of those, same as
# ENABLE_LLM/ENABLE_OPENAI elsewhere in this repo) when the RAGAS numbers
# themselves are specifically wanted.
_RUN_RAGAS = _flag("GMR_EVAL_RUN_RAGAS", "0")

# Off by default too, per explicit instruction -- the LLM-judge is cheaper
# than RAGAS (one call/case, not four) but still a real per-case OpenAI
# call on top of the pipeline's own router/planner/narrator calls. Set
# GMR_EVAL_RUN_JUDGE=1 when the judge's Correctness/Completeness scores
# (and the "answer reliability" Precision they feed) are specifically
# wanted. With this off, Precision comes back as None/"n/a" -- never a
# misleading 0%, which is what would happen if this just silently found no
# "correct" answers because nothing was ever judged.
_RUN_JUDGE = _flag("GMR_EVAL_RUN_JUDGE", "0")


def _fmt_score(x: float | None) -> str:
    return f"{x:.2f}" if x is not None else "n/a"


def _fmt_pct(x: float | None) -> str:
    return f"{x * 100:.0f}%" if x is not None else "n/a"


def _case_result(case: EvalCase) -> dict:
    state = run_agent(case.question)
    domain = state.get("domain") or (state.get("agent") if state.get("agent") else None)
    routing = state.get("routing") or {}
    actual_domain = routing.get("domain") or domain or "unclear"

    domain_ok = actual_domain == case.domain
    refused = bool(state.get("refused"))
    refusal_ok = refused == case.expect_refusal if case.domain != "unclear" else True

    return {
        "case": case, "actual_domain": actual_domain, "domain_ok": domain_ok,
        "refused": refused, "refusal_ok": refusal_ok, "summary": state.get("summary", ""),
        "signal_source": routing.get("signal_source"), "trace_id": state.get("trace_id"),
        "fact_sheet": state.get("fact_sheet") or {},
        "ragas": None, "judge": None,
    }


async def _score_answer_quality(results: list[dict]) -> None:
    """Scores RAGAS and the LLM-judge, each only when its own flag is set
    (_RUN_RAGAS / _RUN_JUDGE -- see their comments), for every case that
    (a) isn't an expect_refusal case, (b) routed to the expected domain,
    and (c) actually produced an answer rather than refusing -- scoring a
    misrouted or refused case's text against the reference would just be
    noise (there's no real answer there to grade)."""
    for r in results:
        case: EvalCase = r["case"]
        if case.expect_refusal or not r["domain_ok"] or r["refused"]:
            continue

        if _RUN_RAGAS:
            context = _fact_sheet_to_context(r["fact_sheet"])
            try:
                r["ragas"] = await asyncio.wait_for(
                    ragas_metrics.score_case(
                        question=case.question, response=r["summary"], reference=case.reference, context=context,
                    ),
                    timeout=_CASE_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                r["ragas"] = ragas_metrics.RagasScores(
                    answer_correctness=None, faithfulness=None, error=f"Timed out after {_CASE_TIMEOUT_SECONDS}s.",
                )

        if _RUN_JUDGE:
            judge_result, timed_out = _run_with_timeout(
                lambda: llm_judge.judge_case(question=case.question, reference=case.reference, answer=r["summary"]),
                timeout=_CASE_TIMEOUT_SECONDS,
            )
            r["judge"] = judge_result if not timed_out else llm_judge.JudgeVerdict(
                None, None, "", error=f"Timed out after {_CASE_TIMEOUT_SECONDS}s.",
            )


def _compute_reliability(results: list[dict]) -> dict:
    should_answer = [r for r in results if not r["case"].expect_refusal]
    attempted = [r for r in should_answer if r["domain_ok"] and not r["refused"]]
    correct = [
        r for r in attempted
        if r["judge"] and r["judge"].correctness is not None and r["judge"].correctness >= _JUDGE_CORRECT_THRESHOLD
    ]
    recall = len(attempted) / len(should_answer) if should_answer else None
    # None (not 0.0) when the judge never ran at all -- otherwise this
    # would read as "0% correct" (a real, alarming finding) when the truth
    # is just "not measured this run" (GMR_EVAL_RUN_JUDGE=0).
    precision = (len(correct) / len(attempted)) if attempted and _RUN_JUDGE else None
    return {
        "n_should_answer": len(should_answer), "n_attempted": len(attempted), "n_correct": len(correct),
        "recall": recall, "precision": precision,
    }


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    print(f"Running {len(ALL_CASES)} case(s)...")

    results = []
    for case in ALL_CASES:
        print(f"  {case.id} ...", end=" ", flush=True)
        r = _case_result(case)
        ok = r["domain_ok"] and r["refusal_ok"]
        print(f"domain={r['actual_domain']} (expected {case.domain}, via {r['signal_source']}) "
              f"refused={r['refused']} -- {'PASS' if ok else 'FAIL'}")
        results.append(r)

    scoring_bits = []
    scoring_bits.append("LLM-as-judge" if _RUN_JUDGE else "judge skipped (GMR_EVAL_RUN_JUDGE=1 to include)")
    scoring_bits.append("RAGAS" if _RUN_RAGAS else "RAGAS skipped (GMR_EVAL_RUN_RAGAS=1 to include)")
    print(f"\nScoring answer quality ({', '.join(scoring_bits)})...")
    asyncio.run(_score_answer_quality(results))

    n_ok = sum(1 for r in results if r["domain_ok"] and r["refusal_ok"])
    n_domain_ok = sum(1 for r in results if r["domain_ok"])
    reliability = _compute_reliability(results)
    print(f"\n{n_ok}/{len(results)} cases fully passed. Routing alone: {n_domain_ok}/{len(results)} correct.")
    precision_counts = (
        f"{reliability['n_correct']}/{reliability['n_attempted']}" if _RUN_JUDGE else "n/a (judge skipped)"
    )
    print(
        f"Answer reliability -- Recall: {reliability['n_attempted']}/{reliability['n_should_answer']} "
        f"({_fmt_pct(reliability['recall'])}), Precision: {precision_counts} "
        f"({_fmt_pct(reliability['precision'])})"
    )

    # Two SEPARATE pools, not one shared "scored" list: RAGAS being off by
    # default must never blank out the judge averages too (they'd both
    # silently read as "n/a" if this used one list keyed off r["ragas"]).
    ragas_scored = [r for r in results if r["ragas"] is not None]
    judged = [r for r in results if r["judge"] is not None]
    avg_correctness = (
        sum(r["ragas"].answer_correctness or 0 for r in ragas_scored) / len(ragas_scored) if ragas_scored else None
    )
    avg_faithfulness = (
        sum(r["ragas"].faithfulness or 0 for r in ragas_scored) / len(ragas_scored) if ragas_scored else None
    )
    avg_context_precision = (
        sum(r["ragas"].context_precision or 0 for r in ragas_scored) / len(ragas_scored) if ragas_scored else None
    )
    avg_context_recall = (
        sum(r["ragas"].context_recall or 0 for r in ragas_scored) / len(ragas_scored) if ragas_scored else None
    )
    avg_judge_correctness = (
        sum(r["judge"].correctness or 0 for r in judged) / len(judged) if judged else None
    )
    avg_judge_completeness = (
        sum(r["judge"].completeness or 0 for r in judged) / len(judged) if judged else None
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = REPORTS_DIR / f"eval-{ts}.md"
    lines = [
        f"# GMR agent routing + answer-quality eval -- {ts}", "",
        f"**{n_ok}/{len(results)}** cases fully passed (routing/refusal). "
        f"Routing alone: **{n_domain_ok}/{len(results)}** correct.", "",
    ] + ([] if _RUN_RAGAS else [
        "*RAGAS metrics were skipped this run to save tokens -- the single biggest cost of a full "
        "run (4 LLM-scored metrics/case). Set `GMR_EVAL_RUN_RAGAS=1` to include them.*", "",
    ]) + ([] if _RUN_JUDGE else [
        "*The LLM-judge (and the Precision it feeds below) was skipped this run to save tokens. "
        "Set `GMR_EVAL_RUN_JUDGE=1` to include it.*", "",
    ]) + [
        "| Metric | Average |",
        "|---|---|",
        f"| RAGAS AnswerCorrectness | {_fmt_score(avg_correctness)} |",
        f"| RAGAS Faithfulness *(see eval/README.md's calibration caveat)* | {_fmt_score(avg_faithfulness)} |",
        f"| RAGAS Context Precision | {_fmt_score(avg_context_precision)} |",
        f"| RAGAS Context Recall | {_fmt_score(avg_context_recall)} |",
        f"| LLM-judge Correctness (1-5) | {_fmt_score(avg_judge_correctness)} |",
        f"| LLM-judge Completeness (1-5) | {_fmt_score(avg_judge_completeness)} |",
        "",
        "## Answer reliability (Precision / Recall)",
        "",
        "A plain statistical Precision/Recall pair over this run -- no extra API calls, and a "
        "different axis from the RAGAS Context Precision/Recall above (those grade context "
        "quality per-case; this grades the router's overall refuse-vs-answer decision and "
        "end-to-end correctness across the whole run).",
        "",
        "| | Count | Rate |",
        "|---|---|---|",
        f"| **Recall** -- of {reliability['n_should_answer']} questions that should get a real "
        f"answer, how many actually did (correctly routed AND not refused) "
        f"| {reliability['n_attempted']}/{reliability['n_should_answer']} | {_fmt_pct(reliability['recall'])} |",
        f"| **Precision** -- of {reliability['n_attempted']} attempted answers, how many the LLM "
        f"judge scored correct (>= {_JUDGE_CORRECT_THRESHOLD}/5) "
        f"| {precision_counts} | {_fmt_pct(reliability['precision'])} |",
        "",
        "---", "",
        "## Scorecard", "",
        "One row per case, in run order -- jump to `#<id>` below for the full question/answer/scores.", "",
        "| ID | Domain | OK | Judge Correct. | Judge Complete. | RAGAS Correct. | RAGAS Faithful. |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        c = r["case"]
        ragas, judge = r["ragas"], r["judge"]
        jc = str(judge.correctness) if judge and judge.correctness is not None else "n/a"
        jcomp = str(judge.completeness) if judge and judge.completeness is not None else "n/a"
        rc = _fmt_score(ragas.answer_correctness) if ragas else "n/a"
        rf = _fmt_score(ragas.faithfulness) if ragas else "n/a"
        ok = "PASS" if r["domain_ok"] and r["refusal_ok"] else "FAIL"
        lines.append(f"| [{c.id}](#{c.id}) | {r['actual_domain']} (exp. {c.domain}) | {ok} | {jc} | {jcomp} | {rc} | {rf} |")

    lines += ["", "---", "", "## Cases", ""]
    for r in results:
        c = r["case"]
        ragas, judge = r["ragas"], r["judge"]
        ok = "PASS" if r["domain_ok"] and r["refusal_ok"] else "FAIL"
        badge = "✅" if ok == "PASS" else "❌"
        lines += [
            f"### {c.id}",
            f"{badge} **{ok}**",
            "",
            f"**Question:** {c.question}",
            "",
            f"**Answer:** {r['summary']}",
            "",
            f"**Reference:** {c.reference}",
            "",
            "| | |",
            "|---|---|",
            f"| Routing | {r['actual_domain']} (expected {c.domain}, via {r['signal_source']}) -- "
            f"{'PASS' if r['domain_ok'] else 'FAIL'} |",
            f"| Refused | {r['refused']} (expected {c.expect_refusal}) -- {'PASS' if r['refusal_ok'] else 'FAIL'} |",
        ]
        if ragas:
            lines.append(
                f"| RAGAS Correctness / Faithfulness | {_fmt_score(ragas.answer_correctness)} / "
                f"{_fmt_score(ragas.faithfulness)}"
                + (f" (error: {ragas.error})" if ragas.error else "") + " |"
            )
            lines.append(
                f"| RAGAS Context Precision / Recall | {_fmt_score(ragas.context_precision)} / "
                f"{_fmt_score(ragas.context_recall)} |"
            )
        if judge:
            lines.append(
                f"| LLM-judge Correctness / Completeness | {judge.correctness}/5 / {judge.completeness}/5"
                + (f" (error: {judge.error})" if judge.error else "") + " |"
            )
            if judge.reason:
                lines.append(f"| LLM-judge reason | {judge.reason} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {path}")

    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
