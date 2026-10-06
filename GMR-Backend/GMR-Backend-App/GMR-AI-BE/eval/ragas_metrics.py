"""RAGAS metric wrappers, adapted to this app's shape rather than a
classic RAG (retrieve-passages-then-generate) system.

Four of ragas's collections metrics map cleanly onto what this app can
actually be checked against:

  - AnswerCorrectness: compares the app's live answer to a ground-truth
    reference (eval/dataset.py). Run with weights=[1.0, 0.0] -- pure
    LLM-judged factual overlap, no semantic-similarity (embedding) term --
    so this needs no embedding model/extra API surface at all, only the
    same chat-completions call already used everywhere else in this app.
  - Faithfulness: checks whether the app's answer's claims are all
    supported by given "context". There is no retrieved-passage context in
    a Text-to-SQL app, so the fact sheet actually handed to the narrator
    (backend/agent/shape.py::build_fact_sheet -- the ONLY numbers the LLM
    narration step is allowed to see), rendered as prose by eval/run_eval.py
    ::_fact_sheet_to_context, stands in for it: conceptually a meaningful
    check here (verifying the answer never states a fact its own fact
    sheet doesn't contain) -- but its ABSOLUTE score should be read
    cautiously in this app's reports. Verified directly: a case's fact
    sheet was spot-checked to contain, in plain prose, every single number
    and label its answer stated (a headline value AND the exact "leads N
    entries in total" figure), yet Faithfulness still scored 0.00 -- tried
    with both a raw JSON dump of the fact sheet and a hand-written prose
    rendering of it as context, neither changed the result. Whatever
    ragas's internal claim-decomposition/matching step is doing with this
    app's phrasing, it isn't yet well calibrated for it. Kept in the
    report as a real ragas metric (the ask was to use ragas), but the
    LLM-judge Correctness/Completeness scores (eval/llm_judge.py) and
    AnswerCorrectness above are the signals that have actually been
    verified to track ground truth in this app's testing so far --
    weight Faithfulness's numbers accordingly until it's recalibrated.
  - ContextPrecisionWithReference / ContextRecall: unlike Faithfulness,
    these were spot-checked directly against this app's fact-sheet-as-
    context shape before being wired in (see the git history around this
    comment for the exact test) -- a genuinely relevant fact sheet scored
    ~1.0 on both, and a deliberately irrelevant/wrong-table context scored
    0.0 on both, so unlike Faithfulness these DO discriminate correctly
    here and can be read at face value. Precision asks "does the context
    given actually support the reference answer" (checks the app isn't
    retrieving/computing from the wrong table); Recall asks "does the
    context contain everything needed to derive the reference answer"
    (checks the fact sheet the narrator saw was actually complete).

ragas.metrics.collections.SQLSemanticEquivalence exists too (compares
generated SQL against a reference query) but isn't used here -- it would
need a hand-authored reference SQL per question, which the outcome-level
AnswerCorrectness check above already covers for this app's actual
guarantee (the ANSWER is right), without doubling the authoring effort.

Uses gpt-4o-mini as the judge model regardless of what OPENAI_MODEL the
app itself is configured with -- verified necessary, not a style choice:
ragas's instructor-based client still sends the legacy `max_tokens`
parameter, which newer models (gpt-5.4-mini included) reject outright
("Unsupported parameter: 'max_tokens' ... Use 'max_completion_tokens'
instead"). gpt-4o-mini was confirmed compatible; using a fixed, separate
judge model is also just good practice regardless of that bug.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerCorrectness,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from shared import config

_JUDGE_MODEL = "gpt-4o-mini"


@dataclass
class RagasScores:
    answer_correctness: float | None
    faithfulness: float | None
    context_precision: float | None = None
    context_recall: float | None = None
    error: str | None = None


def _client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL)


_UNSTABLE_METRIC_SAMPLES = 3
# AnswerCorrectness and Faithfulness both decompose the answer into claims
# via an LLM call and match them against the reference/context -- verified
# directly (three identical back-to-back calls on the exact same question/
# response/reference/context) that this decomposition itself is
# non-deterministic enough to swing the SAME input between 0.4 and 0.8
# (AnswerCorrectness) or 0.0 and 0.33 (Faithfulness). ContextPrecision/
# ContextRecall were separately spot-checked to NOT show this -- a clearly
# relevant context scores ~1.0 and a clearly irrelevant one scores 0.0,
# consistently, across repeats -- so only the two unstable metrics are
# averaged over multiple samples here; doing it for all four would just
# multiply cost for metrics that don't need it.


async def _sampled_score(metric, samples: int, **kwargs) -> float | None:
    scores = await asyncio.gather(*(metric.ascore(**kwargs) for _ in range(samples)))
    values = [s.value for s in scores if s.value is not None]
    return sum(values) / len(values) if values else None


async def score_case(question: str, response: str, reference: str, context: str) -> RagasScores:
    """Runs all four metrics for one (question, app-answer, ground-truth,
    fact-sheet-context) tuple. Returns None for a metric that itself
    errored (network/parse failure) rather than raising -- one bad case
    must not stop the rest of the eval run; the report shows the error
    string instead of a silently-substituted score.

    Every ascore() call (including the _UNSTABLE_METRIC_SAMPLES repeats of
    AnswerCorrectness/Faithfulness -- see above) runs CONCURRENTLY via
    asyncio.gather, not one after another -- verified necessary, not a
    style choice: run sequentially, this case's total latency is the SUM
    of every individual LLM call, which routinely blew past run_eval.py's
    outer 60s per-case timeout once a 3rd and 4th metric were added
    (Context Precision/Recall), making most cases report every ragas score
    as "n/a" even though each individual call would have finished well
    within budget on its own. Concurrently, total latency is close to the
    SLOWEST single call instead."""
    try:
        client = _client()
        llm = llm_factory(_JUDGE_MODEL, provider="openai", client=client)

        correctness = AnswerCorrectness(llm=llm, weights=[1.0, 0.0])
        faithfulness = Faithfulness(llm=llm)
        context_precision = ContextPrecisionWithReference(llm=llm)
        context_recall = ContextRecall(llm=llm)

        ac_value, f_value, cp_result, cr_result = await asyncio.gather(
            _sampled_score(correctness, _UNSTABLE_METRIC_SAMPLES, user_input=question, response=response, reference=reference),
            _sampled_score(faithfulness, _UNSTABLE_METRIC_SAMPLES, user_input=question, response=response, retrieved_contexts=[context]),
            context_precision.ascore(user_input=question, reference=reference, retrieved_contexts=[context]),
            context_recall.ascore(user_input=question, retrieved_contexts=[context], reference=reference),
        )
        return RagasScores(
            answer_correctness=ac_value,
            faithfulness=f_value,
            context_precision=cp_result.value,
            context_recall=cr_result.value,
        )
    except Exception as exc:  # noqa: BLE001 -- one case's metric failure must not abort the eval run
        return RagasScores(
            answer_correctness=None, faithfulness=None, context_precision=None, context_recall=None,
            error=f"{type(exc).__name__}: {exc}",
        )
