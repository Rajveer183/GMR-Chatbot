# Evaluation harness

Standalone evaluation of the live app -- not a pytest suite, run on demand
(e.g. after a data or prompt change) to check the app still answers a set
of known-good questions correctly.

## Running it

```bash
python -m eval.run_eval
```

Requires `OPENAI_API_KEY` set (backend/config.py / `.env` -- the same key
the app itself uses) and the app's own dependencies plus `ragas` installed
(`pip install -r requirements.txt` already includes it).

Takes several minutes for the full ~22-question set (one live app call per
question, plus 2-3 LLM-judge calls per non-refusal case). Prints progress
live and writes a timestamped Markdown report to `eval/reports/`. Exit
code is `1` if any case failed its own pass/fail bar -- usable as a CI
gate even without a human reading the report.

## What's in it

- **`dataset.py`** -- the golden question/answer set. Each entry's
  `reference` is an answer independently verified against the raw data
  directly (not just trusted from a prior app response) at the time it was
  added. Add new cases here as more questions get verified.
- **`ragas_metrics.py`** -- the real `ragas` package
  (`ragas.metrics.collections.AnswerCorrectness` / `Faithfulness` /
  `ContextPrecisionWithReference` / `ContextRecall`), adapted to this
  app's Text-to-SQL shape rather than classic retrieve-then-generate RAG
  (there's no "retrieved passage" here -- the fact sheet handed to the
  narrator stands in as context for all three context-based metrics).
  **Faithfulness's absolute score is not yet well calibrated for this
  app** -- see the caveat printed in every report and the comment at the
  top of `ragas_metrics.py` for what was actually verified. Confirmed
  again independently on the gmr_agents side (`gmr_agents/eval/`, a
  different app reusing this same module): the identical question/
  response/reference/context, scored 3 times back-to-back with nothing
  changed, swung between 0.4 and 0.8 for AnswerCorrectness and 0.0 and
  0.33 for Faithfulness -- confirmed to be the metric's own claim-
  decomposition step being inherently non-deterministic for this kind of
  short, fact-dense answer, not noise that averaging reveals a high true
  value underneath (averaging 3 samples per metric, now done by default
  here -- see `_UNSTABLE_METRIC_SAMPLES` below -- made a whole eval run's
  Faithfulness average go DOWN, not up, when re-run). Context Precision/
  Recall were separately checked and don't show this instability.
  Context Precision/Recall and AnswerCorrectness have all been checked to
  discriminate correctly in the large (a deliberately wrong answer/
  irrelevant context scores near 0, a correct/relevant one scores near
  1) -- it's specifically the exact absolute value on any ONE case that's
  unreliable, not the metric's overall sense of direction.

## Precision and Recall

The report shows two genuinely different Precision/Recall pairs -- don't
conflate them:

1. **RAGAS Context Precision / Context Recall** (`ragas_metrics.py`,
   per-case, LLM-graded) -- ask whether the fact-sheet context handed to
   the narrator actually supports the reference answer (Precision) and
   actually contains everything needed to derive it (Recall). These grade
   *context quality* for one case at a time.
2. **Answer reliability Precision / Recall** (`run_eval.py::
   _compute_reliability`, whole-run, plain counting -- no extra API
   calls) -- Recall is, of the questions that should be answerable, how
   many the app actually attempted instead of wrongly refusing or timing
   out; Precision is, of the answers actually attempted, how many the
   LLM-judge scored correct (>= 4/5). These grade the app's overall
   refuse-vs-answer *decision* and end-to-end correctness across the
   whole dataset, not any single case's context.
- **`llm_judge.py`** -- a second, independent scorer built directly on
  this app's own OpenAI transport (`backend/openai_llm.py`), not ragas --
  a plain 1-5 rubric on Correctness and Completeness with a written
  reason, so a suspicious score is checkable by reading it.
- **`run_eval.py`** -- runs every case through the real pipeline
  (`backend.agent.graph.run_agent`, the same call `/api/ai-query` makes),
  scores it both ways, and writes the report.

## Why every LLM call in here has a 60-second wall-clock cap

An individual OpenAI call occasionally stalls far past its own configured
HTTP timeout -- confirmed in practice, and consistent with a known
`requests` gotcha: a single `timeout=` value caps the gap between reads,
not the total request duration, so a connection that trickles data can run
far longer than the configured budget without ever tripping it. Every
live call in this harness (the app itself, ragas, the judge) runs under a
plain daemon `threading.Thread` joined with a timeout, not
`concurrent.futures` -- verified the distinction matters: an Executor's
`future.result(timeout=N)` does raise on schedule, but the *process* still
won't exit afterward, because `concurrent.futures.thread` registers a
module-level `atexit` hook that joins every worker thread ever created
before the interpreter can shut down. A plain daemon thread is never
joined by that hook, so a stuck call is genuinely abandoned rather than
silently blocking the whole run at exit.

## A known, expected source of run-to-run variance

The judged LLM isn't perfectly deterministic. Two things were observed
repeatedly during testing, not introduced by this harness:

- The exact same question can occasionally refuse on one run and answer
  correctly on the next (or vice versa) -- a case failing once is not
  automatically a regression; re-run to check before concluding something
  broke.
- A "worst X" question can occasionally flip which direction "worst"
  means for a metric (e.g. CAIFI, where higher is worse) -- this IS worth
  investigating if seen consistently across several runs, since it points
  at a real ambiguity in how that metric's direction is inferred, not just
  API noise.
