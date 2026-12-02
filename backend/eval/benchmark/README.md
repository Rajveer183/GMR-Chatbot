# Accuracy benchmark (R12)

Measures whether the chatbot's answers are **correct**, not just whether its SQL ran. It is built on the existing eval tools:

- verified SQL from `gmr_agents/catalog/data/examples.yaml` is the reference;
- SQL runs through `eval/question_bank/parity_audit.run`, the chatbot's own guard and read-only executor;
- live answers go through the same `/api/ai-query` path as `run_bank.py`.

It adds no LLM calls to the chatbot and changes nothing in its request path.

```
python eval/benchmark/bench.py list                      # what is covered
python eval/benchmark/bench.py logs --hours 168          # grade the last 7 days of real answers (0 LLM calls)
python eval/benchmark/bench.py live --ids in-02,pf-03    # ask a few items on :8001, chats filed in a UI folder
python eval/benchmark/bench.py grade <run_id>            # re-grade a stored run
```

Each run writes `runs/<run_id>/` (manifest, answers, grades, summary, report.md) and appends one line to `history.jsonl`.

## How an answer is graded

Every answer gets one verdict per dimension. The verdicts are never merged into one score.

| Dimension | Pass means |
|---|---|
| intent | triage kind matches (data / explain / clarify / refuse) |
| routing | MDM vs WFM vs both, taken from the schemas the SQL actually read |
| tables | the reference's KPI tables were read (day/month roll-ups count as one source; latest-month helper tables are ignored) |
| entities | the expected filters (place, period, category, meter) appear in the SQL |
| sql | the live SQL's rows, re-run now, equal the reference SQL's rows. Columns are matched by value, numbers at the coarser shown precision. A subset is accepted only if it keeps the key columns |
| kpi | the reference's headline figure is in the live result |
| numbers | the headline figure is written in the answer text, allowing only the rounding the text shows. Same-day answers only, otherwise `stale` |
| completeness | every label of a short reference list (projects, zones...) is in the answer or its rows |
| followup | a follow-up kept what it must carry and dropped what it must drop |
| refusal | unsafe or out-of-scope asks are declined; answerable ones are not (false refusal) |

Verdicts other than pass/fail:

- `unverified`: the item has no reference. It is never counted as a pass.
- `needs_review`: the reference SQL has not been signed off yet. It is counted apart from the rates.
- `excluded`: no answer came back (LLM or DB outage). It is reported, but not counted as a model error.
- `stale`: the answer is from an earlier day, so its narrated numbers cannot be checked against today's data.

## Ground-truth rules

- A reference is a verified example's SQL, or a SQL written for the item and marked `needs_review` until a person signs it. The chatbot's own answers are never used as ground truth.
- **Seen vs held-out.** "Seen" means the question uses a verified example's exact wording. With `SQL_VERIFIED_DIRECT` on, such a question runs the example's SQL verbatim. The report shows seen and held-out results separately. Held-out is the true generalisation figure.
- Data moves daily. Both SQLs are re-run at grading time, so the `sql` and `kpi` verdicts stay valid for old answers. The `numbers` verdict does not.

## Adding items

Add items to `benchmark.yaml`. The header there documents every field. Keep each id stable, because regressions are tracked by id.
