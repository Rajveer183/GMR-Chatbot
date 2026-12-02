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

### Metric-aware dimensions (P1-1, `metrics.py`)

These dimensions check whether a figure is the **right business metric under the right name**, not only whether the number is plausible. Metric definitions come from the `compositions:` block in `business_rules.yaml`. Today that holds one business-approved rule: `installed_not_sat = eligible_pending_sat + not_yet_due`.

| Dimension | Pass means |
|---|---|
| metric_identity | the narrative names the metric the question asks for ('pending SAT' = the whole; naming a part asks for that part) |
| metric_label | every figure shown under the asked metric's name (narrative **and** tiles) is that metric's value. Outside a composition: a tile named after a reference column shows that column's value |
| metric_value | the asked metric's scope figure (one-row / Total-row reference) is stated under its name. Needs a **verified** reference |
| tile_consistency | narrative and KPI tiles give the same value for every composition metric both show |
| component_labels | figures shown under the other components' names are those components' values |
| composition | a stated whole equals the sum of the parts stated with it; no negative part |
| grouping | the answer's result contains every group label of the reference (right grain) |
| unsupported | every narrative / tile figure is supported by the answer's own result (the runtime `number_check` rule) |

Rules:

- Identity comes from **words**: the label next to a figure, or the column a tile is named after. It is never decided by numerical similarity or by position (first or largest figure). Values are used only to tell whether the figure under a name is that name's figure.
- The phrase lexicon (`metrics.LEXICON`) restates the composition `meaning` texts. 'non-SAT' wording is not settled by the rules and is never classified.
- No reference, result or tile, or a whole stated in words the lexicon does not know, gives `unverified`, never a pass. Tiles missing from the log give `tile_consistency` = `unverified`.
- Without a verified reference, labels are checked against the answer's own result columns (the reason line says `basis: answer's own result columns`). `metric_value` then stays `unverified`.
- Label, value and unsupported checks are `stale` for answers from an earlier day. Identity, tile consistency and composition need no data, so they are graded on any day.
- **Logged evidence (P1-2).** Records written after the P1-2 change carry `kpi_tiles` (each tile's `column`, value, row basis, and `metric_id` when the column is a declared composition member read from its tables), `figures`, `relations`, a bounded `result` (+ `extra_results`) and `insights` (`gmr_agents/ops/answer_evidence.py`). When the logged `result` is `complete` (every row and column kept; person-identifying columns are never logged, so a result that had one is incomplete), the metric dimensions grade against it instead of a re-run, and the label / unsupported checks are **not** `stale` on later days: the evidence is the answer's own. `metric_value` still needs a verified reference re-run now, so it stays `stale` on later days. The R12 dimensions are unchanged. Each graded answer reports `evidence`: `logged`, `re-run` or `none`. Older records (`kpis` strings only, or no tiles) grade exactly as before. Size limits: `LOG_*` in `shared/config.py`.
- `expect.metric` in `benchmark.yaml` overrides the metric read from the question.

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
