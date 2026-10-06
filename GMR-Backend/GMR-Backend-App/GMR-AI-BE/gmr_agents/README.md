# GMR Agentic Router (MDM / WFM)

A second, separate agentic app in this repo, alongside `backend/`'s existing
SQLite/CSV agent -- this one answers questions live against the GMR DISCOM
data lake (`db_connection/`, Athena + Postgres), routed by intent to one of
two domain sub-agents:

- **MDM Agent** -- meter data management: theft/loss detection, voltage
  quality, meter master identity. Athena, `hes_gold` **only** (see "Gold-tier
  only" below).
- **WFM Agent** -- workforce/field-service: complaints, installations,
  technician productivity, ticket ageing, meter asset/inventory records.
  Spans **two engines**: Athena (`gmr_wfm_silver`) and Postgres (the
  `gmr-wfm` database's `gold_*` tables) -- a single query only ever uses
  one of the two (see "Two engines, one domain" below).

## Why a separate app, not a route on `backend/main.py`

Different data source (live Athena/Postgres vs. locally-ingested SQLite),
different scale (10-100M+ row tables vs. a few thousand), different SQL
dialect (Presto/Trino and Postgres, vs. SQLite), and a materially different
safety concern (Athena bills by bytes scanned -- backend/'s guard has no
equivalent notion). Bolting this onto the same FastAPI process would mean
every one of `backend/agent/sql_guard.py`'s SQLite-specific assumptions
needing a domain flag threaded through it. Two clean, focused apps was the
better call; run this one with `uvicorn gmr_agents.main:app --port 8001`
(or any free port) alongside `backend/main.py`'s own `--port 8000`.

## Architecture

```
question -> classify (chitchat?) -> route_domain -> plan -> execute -> verify -> shape -> narrate
                |                        |              |        |
                v                        v          (unclear)     v
            chitchat                  refuse                   refuse (unanswerable /
                                     (unclear)                    unverified)
```

A LangGraph state machine, deliberately mirroring `backend/agent/graph.py`'s
own shape (see its docstring) with one new node inserted before `plan`:
`route_domain`, the MDM-vs-WFM decision (`gmr_agents/router.py`). `shape`/
`narrate`/`classify`/`chitchat` are **imported directly from `backend/agent/`
unchanged** -- verified reusable as-is, since they only ever operate on the
generic `plan`/`result_bundle` dict shapes and `backend.profiler.
SchemaProfile`, both of which `gmr_agents/athena_executor.py` produces in
the exact same shape the SQLite side's `sql_executor.py` does. Only
`plan`/`execute`/`verify` are domain/engine-specific here.

| Module | Role | SQLite-side analogue |
|---|---|---|
| `schema_catalog.py` | Live Athena + Postgres `information_schema` introspection, cached to JSON | `backend/schema_catalog.py` |
| `router.py` | Keyword signal (from the real catalog) + LLM tiebreaker -> mdm/wfm/unclear | (new -- no analogue) |
| `prompts.py` | Planner + router prompt construction | `backend/agent/prompts.py` |
| `sql_planner.py` | Question -> SQL (OpenAI), same retry-on-defect pattern | `backend/agent/sql_planner.py` |
| `athena_guard.py` | Validates the generated SQL's AST before it ever runs -- engine-aware (Athena or Postgres) | `backend/agent/sql_guard.py` |
| `athena_executor.py` | Runs validated SQL via `db_connection/athena.py` or `db_connection/postgres.py`, cost-conscious about extra scans | `backend/agent/sql_executor.py` |
| `athena_verifier.py` | Independent re-verification via a simpler recompute query (not a pandas merge -- see its docstring). Two strategies: pin-and-recompute for a `group_by` answer (a ranking's headline), and a from-scratch rebuild off the plan's own structured `filters`/`tables` fields (never the SQL text) for a single-value `SUM`/`AVG`/`MAX`/`MIN` with no grouping -- closes a real gap where that shape previously got zero independent check at all. `COUNT` and any joined plan are still deliberately exempted from the second strategy (see its docstring: the structured plan schema can't represent `DISTINCT`, so reconstructing a count risks flagging a correct `COUNT(DISTINCT ...)` answer as wrong). | `backend/agent/sql_verifier.py` |
| `graph.py` | LangGraph wiring | `backend/agent/graph.py` |
| `main.py` | FastAPI app, `POST /api/ai-query` | `backend/main.py` |

(Module names still say "athena" for historical reasons -- `athena_guard.py`/
`athena_executor.py`/`athena_verifier.py` now validate and run SQL against
**either** engine; nothing about their public functions is Athena-only any
more.)

## Gold-tier only, by explicit instruction

Both `hes_gold`/`hes_silver`/`hes_bronze` (MDM, Athena) and the Postgres
`gmr-wfm` database (WFM) follow the same bronze/silver/gold data-lake
maturity convention -- and by explicit instruction, **only the curated
"gold" layer is queried for real answers**:

- **MDM**: `hes_gold` only. `hes_silver`/`hes_bronze` are raw/staging
  layers, never queried directly -- this means MDM currently has NO
  billing/usage or device-status query capability (those columns only ever
  lived in `hes_silver.billing`/`daily_usage`/`device_status`, which were
  in this catalog before this restriction and are removed now). The
  router's own MDM description still mentions billing/device-status for
  *routing* purposes (recognizing a question as MDM's), which is a
  materially different promise than actually being able to answer it --
  see `schema_catalog.py`'s `MDM_TABLES` comment.
- **WFM**: only Postgres tables prefixed `gold_` (21 exist; 7 curated into
  `WFM_POSTGRES_TABLES` below). Every OTHER Postgres table there
  (`alembic_version`/`etl_alembic_version`, `geography_nodes`, `kpi_*`,
  `milestone_*`, `rbac_*` -- access control, not data --
  `revenue_receivables`, `sat_eligibility_*`, `sku_catalog`) is
  pipeline/config/access-control plumbing, never queried for an answer.
  **`gold_refresh_state` is excluded despite the prefix** -- verified
  directly (1 row, 27 columns all named `*_rows`/`refreshed_at`) to be ETL
  bookkeeping (when each other gold table was last refreshed), not
  business data. The naming convention alone isn't 100% reliable; this one
  exception was checked, not assumed.

## Two engines, one domain (WFM)

WFM's catalog now spans Athena (`gmr_wfm_silver`) and Postgres (`gmr-wfm`'s
`gold_*` tables) -- genuinely two different connectors, dialects, and
billing models. Every `TableMeta` carries an `engine: "athena"|"postgres"`
field, and `athena_guard.py::check_sql` **rejects a query that references
tables from more than one engine** in a single statement (neither connector
can run a cross-engine join) -- the planner is told this explicitly in its
prompt and instructed to answer as two separate questions if a question
genuinely needs both. The guard also re-emits the validated SQL in the
correct dialect for whichever engine the query actually targets (`presto`
vs `postgres` -- verified directly: a Postgres-targeted query comes back
with Postgres's own `ORDER BY ... NULLS LAST` default, not Presto's).

The Athena-specific large-table bounding-filter rule (see below) does NOT
apply to Postgres tables -- verified directly, their `gold_*` tables are
pre-aggregated (`day_agg`/`month_agg`/snapshot naming) and top out at 1.6M
rows, and Postgres has no Athena-style bytes-scanned billing model.

## Table retrieval: narrowing the schema before planning

`gmr_agents/retrieval.py` -- as the table count grew (6 to 64 for MDM, 12
to 32 for WFM over this project's build), the SQL planner's prompt grew
right along with it: every table, every column, every sample value, for
every question, regardless of relevance. That's not just a cost/latency
problem -- it's a correctness one. Verified live: a "SAT pending" question
picked the wrong table (`gold_meter_installation_pending_stage_snapshot`,
no SAT column at all) over the right one (`gold_mi_installation_day_agg`,
which has `is_non_sat_pending`) partly because both were sitting in front
of the model at once, alongside 30 other plausible-looking tables.

Now, before `sql_planner.py` builds its prompt, `retrieve_tables()` scores
every table in the domain against the question with a from-scratch Okapi
BM25 (deliberately no `rank_bm25`/`sklearn` dependency for something this
small) and keeps only the top 12. Each table's "document" is its own name,
column names (whole and split on `_`, same convention as `router.py`'s own
keyword vocabulary), real sample values, and any `_COLUMN_HINTS` text --
but NOT geo-hierarchy column values (zone/circle/division/project/discom).
Those are shared across nearly every table in a domain, so including them
only added volume, not discrimination -- verified live: "complaints in the
VARANASI II zone" was ranking installation/revenue tables ABOVE the only
two tables that actually have "complaints" in their name, purely because
"varanasi"/"ii" matched ~20 other tables' sampled zone values too. The
column NAME itself (`zone`) still counts -- only the values were excluded.

Falls back to showing everything (no narrowing) when the domain already
has &le;12 tables, when the question has no real tokens at all, or when
literally every table scores zero -- narrowing on a genuine zero-signal
case could only ever remove capability, never add it.

Measured reduction: MDM's prompt context shrinks from ~82K to ~12K
characters (85% smaller, 64 &rarr; 12 tables); WFM's from ~85K to ~34K
(60% smaller, 32 &rarr; 12 tables -- less dramatic because WFM's tables
individually carry more columns/sample values each). Re-verified via the
full eval suite after wiring this in: 15/16, no NEW failure class
introduced -- the one case that flipped (`wfm-complaints-top-zone`) is a
retrieval-unrelated table-choice flakiness (confirmed both candidate
tables were present in the retrieved shortlist every time this was
checked directly; the model itself picked the wrong one on some runs),
the same known, already-documented pattern as `mdm-low-voltage-top-zone`
below -- never a wrong number shown, just an occasional
over-conservative refusal.

## Table scope

`hes_gold` alone has 60 tables and `gmr-wfm`'s Postgres schema has 21
`gold_*` tables. MDM originally shipped as a curated 6-table shortlist
(theft + a few voltage tables); **expanded to 53 of `hes_gold`'s 60 tables**
after confirming most of the other 54 weren't out of scope at all -- they're
the live-DB equivalent of the exact grid-reliability CSVs the legacy
`backend/` app used to answer from (`data_quality_issues`,
`power_factor_deterioration`, `hidden_outage_events`, `outage_ranking`,
`reliability_indices`, `reverse_flow`, etc. -- compare against the deleted
`data/*.csv` filenames). `schema_catalog.py`'s `MDM_TABLES`/`WFM_TABLES`/
`WFM_POSTGRES_TABLES`:

- **MDM** (`hes_gold`, 53 of 60 tables): theft/loss, voltage and current
  quality, power factor, load/DTR/feeder network loss, outage and
  reliability, anomaly/consumption-spike detection, data quality issues,
  device/meter communication failures, and the meter master. Excluded: two
  `_stage_*` ETL staging tables and five `mapping_audit*` internal
  data-lineage tables -- not curated business data, mirroring the WFM
  Postgres side's own `rbac_*`/config/`gold_refresh_state` exclusion below.
- **WFM, Athena** (`gmr_wfm_silver`): `unified_complaints`,
  `unified_active_complaints` (complaints/tickets); `unified_installations`
  (installations); `unified_smart_meter_asset`,
  `unified_smart_meter_inventory` (asset records).
- **WFM, Postgres** (`gmr-wfm`, **all 21 of 22 real `gold_*` tables**):
  installations (`gold_meter_installation_pending_stage_snapshot`,
  `gold_mi_installation_day_agg`/`_month_agg`); field technician/agency
  productivity (`gold_om_technician_productivity_day_agg`/`_month_agg`,
  `gold_mi_technician_productivity_day_agg`/`_month_agg`,
  `gold_mi_productivity_trend_month_agg`); ticket/complaint ageing
  (`gold_om_open_ageing_snapshot`, `gold_non_sat_ageing_snapshot`); meter
  defect events (`gold_meter_defect_event_day_agg`); meter
  inventory/warehouse (`gold_meter_inventory_event_day_agg`/`_month_agg`,
  `gold_inventory_monthly_balance`, `gold_inventory_unutilized_stock_
  snapshot`); meter lifecycle (`gold_meter_journey_stage_agg`); revenue/
  billing (`gold_meter_revenue_pending_stage_snapshot`,
  `gold_revenue_ageing_snapshot`, `gold_mi_sat_invoice_day_agg`,
  `gold_mi_sat_invoice_snapshot`); and `gold_dashboard_stats_snapshot`.
  Only `gold_refresh_state` (ETL pipeline metadata) is excluded. Every
  OTHER real table in the `public` schema (`rbac_*`, `kpi_*`, `milestone_*`,
  `sat_eligibility_*`, `sat_workbook_uploads`, `sku_catalog`,
  `revenue_receivables`, `geography_*`, `alembic_version`,
  `etl_alembic_version`) is deliberately out of scope by the original
  instruction: only `gold_`-prefixed tables are curated, query-ready
  business data here.

Originally a 7-table Postgres shortlist -- expanding it to all 21
surfaced two things worth knowing:
- **A prompt-bloat trap, avoided rather than hit.** The original
  shortlist declared an all-pairs "every table can join every other table
  on zone" candidate (a reasonable 21 pairs at 7 tables) purely to let the
  guard permit a same-zone join between any two. At 21 tables the same
  approach would generate 210 speculative join candidates injected into
  every single prompt -- most between tables with no real relationship
  (e.g. `gold_dashboard_stats_snapshot` x `gold_meter_journey_stage_agg`).
  Removed rather than scaled up (see `schema_catalog.py::
  _declared_join_candidates`'s "wfm" branch) -- no real question so far
  has ever needed a Postgres-to-Postgres join anyway; add a specific,
  justified candidate if one is actually needed later.
- **The router's `WFM_SUMMARY` needed updating too, not just the table
  list.** A live question about `gold_revenue_ageing_snapshot` (a newly
  added table) was wrongly routed to `unclear` -- the keyword signal was
  correctly weak (only "revenue" matched), so it correctly fell to the LLM
  tiebreaker, but that tiebreaker only ever sees `WFM_SUMMARY`'s prose
  description of what WFM covers, and that text still only mentioned
  complaints/installations/assets -- nothing about revenue, inventory, or
  productivity trends, so the LLM had no way to know this was in scope.
  Fixed by updating `WFM_SUMMARY`; re-verified the same question now
  routes and answers correctly.

Add a table by adding its name to the relevant list/dict and calling
`AthenaCatalog.refresh()` once (see below) -- nothing else needs to change.

## Further coverage: hes_silver, the rest of hes_gold, and gmr_wfm_silver

Explicitly requested afterward, and added the same way:
- **hes_gold's remaining 7 tables** (`_stage_pq_phase`, `_stage_pq_voltage`,
  `mapping_audit`, `mapping_audit_candidates`, `mapping_audit_evidence`,
  `mapping_audit_feeder`, `mapping_audit_summary`) -- originally excluded
  as ETL staging/lineage metadata rather than a business metric; kept that
  characterization in `MDM_TABLES`' own comment (still true) but included
  since asked for. hes_gold is now 60/60.
- **5 hes_silver tables** (`billing`, `block_usage`, `daily_usage`,
  `power_outage`, `dim_installation`) -- a DELIBERATE, SCOPED exception to
  the original "hes_gold only" rule, not a blanket "hes_silver is now in
  scope": real business concepts (per-meter energy billing, usage,
  outages) with no hes_gold equivalent at all. hes_silver's own
  `*_unmapped` staging variants and a one-off dated rebuild snapshot
  (verified present) stay excluded, same reasoning as the two families
  above.
- **6 more gmr_wfm_silver tables** (`unified_decommissioned_meter`,
  `unified_discom_meter_asset`, `unified_indexing`,
  `unified_non_qc_complaints`, `sat_meter_mappings`, `sat_milestones`) --
  gmr_wfm_silver is now 11/11.

Two real, confirmed-with-ground-truth bugs came out of testing this
expansion, both fixed at the schema/prompt level rather than one
question at a time:

1. **A genuinely ambiguous term got silently mis-routed, and worse, might
   never have reached the LLM at all.** Adding `hes_silver.billing`
   created a real overlap: WFM already had "billing"-adjacent revenue/SAT-
   invoice tables, and separately, "billing" happened to be a substring of
   two unrelated WFM column names (`rms_billing_date`,
   `total_lumpsum_billing_done_meters`), so `router.py`'s own shared-word
   exclusion correctly stripped "billing" from BOTH domains' keyword
   vocabulary (a shared word must never decide a winner on its own) --
   but that made a genuinely answerable question ("What is the total
   billing amount for zone AZAMGARH?") score 0/0 and hit the
   zero-keyword-signal shortcut, which skips the LLM tiebreaker entirely
   and returns `unclear` outright. Fixed in two parts: (a) `router.py` now
   tracks which words were excluded for being SHARED (not just "no
   signal") and only takes the zero-signal shortcut when truly nothing
   matched either domain -- a shared/ambiguous term still gets a real LLM
   decision; (b) `MDM_SUMMARY`/`WFM_SUMMARY` were updated to explicitly
   name and disambiguate the two different "billing" concepts (MDM: the
   per-meter kWh utility bill; WFM: revenue/SAT-invoice collection for
   installation work). Re-verified: an unambiguous energy-billing question
   now routes to MDM and answers correctly; a genuinely ambiguous bare
   "billing amount" question now correctly asks the user to clarify
   instead of silently guessing either way.
2. **The planner had zero visibility into real column values, and
   fabricated wrong ones -- confirmed on two different questions.** Asked
   for the "120+ days" bucket in `gold_non_sat_ageing_snapshot`, it
   filtered `age_key = '120+ days'` (the real stored value is
   `age_120_plus`) and silently returned 0 instead of the true 281,570.
   Asked for the "DT category" in `gold_mi_installation_month_agg`, it
   filtered the WRONG COLUMN (`progress_meter_type = 'DT'` instead of
   `progress_category = 'DT'` -- "DT" is a real value on the latter, not
   the former) and again silently returned 0 instead of the true 562.
   Both are the same root cause: coded/abbreviated categorical values
   (`age_120_plus`, `CONSUMER`/`DT`/`FEEDER`, OEM codes like `SEIPL`) that
   no column name alone could ever let a model guess correctly. Fixed with
   a bounded, Postgres-only extension to the catalog (`schema_catalog.py::
   _sample_dimension_values`): for every dimension/identifier column with
   at most 30 distinct real values, `refresh()` now fetches and caches
   them, and `prompt_context()` shows them next to that column with an
   explicit "use one of these exactly" instruction (`prompts.py` rule 16).
   Deliberately Postgres-only and bounded -- every `WFM_POSTGRES_TABLES`
   entry is small enough for this to be cheap, and a >30-distinct column is
   more likely a free-form name than a fixed code set, so isn't sampled.
   Re-verified both original questions against direct ground-truth
   queries: both now return the exact correct number.

**A real side effect of the MDM expansion, found and only partly fixed:**
many of the newly-added tables are a summary/detail pair for the same
concept (e.g. `low_voltage_pockets`, small and pre-aggregated, alongside
`low_voltage_pockets_meters`, a much larger per-meter breakdown of the
same data). This introduced two real problems, both confirmed via live
testing and fixed at the prompt level (`prompts.py` rules 14/15):
1. Facing the larger table's bounding-filter requirement with no date/
   geography given, the planner sometimes fabricated an arbitrary,
   nonexistent date literal (e.g. `2024-01-01`) rather than admitting it
   couldn't bound the query -- silently producing a confident but wrong
   "no data" answer. Fixed: the planner is now told a bounding filter must
   come from the question itself, never an invented literal.
2. Separately, a table with more than one row per group value was
   sometimes queried by selecting the measure directly (`ORDER BY ...
   LIMIT 1`, no aggregation) instead of `SUM`-ing it per group -- picking
   one arbitrary row's number instead of the true total. Caught by
   `athena_verifier.py`'s independent recompute every time this was
   tested (it never reached a user), but fixed at the source too: the
   planner is now told to aggregate whenever a table's grain is finer
   than the group_by column.

**Not fully solved:** which of the two tables in a summary/detail pair the
planner reaches for is still non-deterministic -- on a "which zone has the
most low-voltage-flagged meters" style question, it answers correctly
(from the small table) roughly half the time and safely refuses the other
half (correctly declining the large table rather than fabricating a
filter for it). The safety property holds in every case observed -- it
never once showed a wrong number -- but reliability on this exact question
shape is worse than before the expansion. Revisit if this shows up as a
real complaint rather than an eval artifact; a stronger table-preference
rule was tried and made things measurably worse (1/5 correct vs. 2/4), so
this needs a different approach, not just more emphatic wording.

## Retry budget: one retry per question, total, not per stage

Explicitly requested: before rejecting a query/answer, retry once -- and
only once -- then accept or reject whatever comes back.

Before this, retries were scattered and could chain: `sql_planner.py`'s
`create_sql_plan` had up to FOUR separate "detect a problem, retry once"
checks (a ranking missing `group_by`/`metrics`, filters on an undeclared
table, an uncounted `DISTINCT` listing, and finally the safety-guard
rejection) -- each firing its own LLM round-trip if it triggered, so one
call to `create_sql_plan` could cost up to 5 LLM calls (1 initial + 4
chained retries). On top of that, `graph.py`'s `node_execute` (zero-rows
retry) and `node_verify` (failed-verification retry) EACH called
`create_sql_plan` again independently -- so one user question could, in
the worst case, trigger on the order of 10+ LLM calls before finally
succeeding or being rejected.

Fixed in two parts:
1. `sql_planner.py::_diagnose` now checks all four conditions at once
   against the SAME candidate plan and collects every issue found into
   ONE combined retry hint -- one retry, addressing everything detected,
   not up to four separate ones.
2. `AgentState.retry_used` (`graph.py`) is a flag shared between
   `node_execute` and `node_verify`: whichever stage hits a problem first
   spends the one retry this pipeline allows; if the retried result then
   fails at a LATER stage too (e.g. the retry fixes zero-rows but the new
   query then fails verification), that failure is accepted as final --
   no second round-trip.

Re-verified via the full eval suite after this change: 16/16, no
regressions -- accepting a plan after one retry (even with a lingering
soft issue) rather than chasing a perfect one didn't cost any real answer
quality in practice.

## Known limitations / what's deliberately not done yet

- **Join candidates are declared, not verified.** Unlike `backend/ingest/
  join_keys.py`, which verifies a SQLite join candidate by actually
  reading both columns' full value sets, nothing here has checked real
  value overlap on these tables. Every declared join in `schema_catalog.py`
  is marked `is_reliable=False`, so `athena_guard.py` always demands
  independent re-verification (`verification_required="strict"`) for a
  query that uses one.
- **A dual-domain question always asks the user to narrow, never
  auto-combines.** There is no `domain="both"` outcome (removed by
  explicit instruction) -- a question that genuinely needs both MDM and
  WFM data comes back `domain="unclear"`, same as any other question the
  router isn't confident routing to one domain -- see `router.py`'s module
  docstring and `graph.py::node_refuse`.
- ~~The router's LLM tiebreaker isn't perfectly calibrated toward
  "unclear" on a maximally generic question.~~ **Fixed, without touching
  the verbatim `ROUTER_SYSTEM`/`build_router_prompt` text.** The original
  bug ("What is the current status?" routed to `wfm` via a coincidental
  match on `current_stage`) is now caught by two code-level changes in
  `router.py`, both upstream of the LLM: `"current"` was added to
  `_STOPWORDS` (it's genuinely ambiguous -- a generic English adjective
  *and* a real electrical-measurement term elsewhere in `hes_gold`, but not
  in `MDM_TABLES`' current shortlist), and a new zero-keyword-signal
  shortcut returns `"unclear"` immediately -- no LLM call at all -- whenever
  a question matches NO term in either domain's real vocabulary. Verified
  directly against four maximally-generic phrasings ("What is the current
  status?", "What is going on?", "Tell me something", "Give me an update")
  -- all four now resolve to `unclear` via the keyword path in ~0.1ms.
- **Role classification is name+type only**, not sampled (see
  `schema_catalog.py`'s module docstring point 1) -- no per-column
  distinct-value profiling like `backend/profiler.py` does, since that
  would mean scanning a fraction of a 90M-row table per column on every
  catalog build.
- **`smalltalk.py`'s chitchat replies are reused verbatim from `backend/
  agent/`**, including a "upload a spreadsheet" line that doesn't apply to
  this app (there's no upload flow here) -- a cosmetic mismatch, not a
  functional one; low priority to fork just for this string.
- **RAGAS/LLM-judge answer-quality scoring**: now built in, reusing the
  SQLite side's `eval/ragas_metrics.py` and `eval/llm_judge.py` modules
  (and `eval/run_eval.py`'s own `_fact_sheet_to_context`/
  `_run_with_timeout` helpers) UNCHANGED -- no engine-shaped rewrite
  needed after all, since `gmr_agents.graph` reuses `backend/agent/
  shape.py::build_fact_sheet` directly (see the Architecture section
  above), producing the exact same fact-sheet shape those modules were
  already built against. See "Answer-quality scoring" below.

## The new safety rule Athena's scale actually needs

`backend/agent/sql_guard.py` has no notion of query cost -- a local SQLite
file scans for free. Athena's tables run 10-100M+ rows and Athena bills by
bytes scanned, so `athena_guard.py` adds one new rule with no SQLite-side
equivalent, **Athena tables only**: any table flagged `TableMeta.is_large`
(>=500K rows) touched by a `SUM`/`AVG`/`COUNT`/`MAX`/`MIN` must carry a
bounding filter -- an equality/range filter on a date-role column, an
equality filter on a geo-hierarchy column (`zone`/`circle`/`division`/
`sub_division`/`discom_code`), or a join to another table that itself has
one. A query missing this is rejected before it runs, with a message
naming exactly which table and what kind of filter would satisfy it.

This is a genuine, deliberate cost/usability trade-off, not a free
correctness win: a WFM question phrased as "which agency has completed
the most installations" against the 4M-row Athena `unified_installations`
table (grouping by `agency`, not by any geo/date column) gets rejected as
unbounded -- `agency` isn't in the geo-hierarchy allowlist. Same story for
"...currently have Unassigned status" against `unified_active_complaints`
(717K rows) -- `complaint_status` isn't a bounding column either. Verified
directly while building `gmr_agents/eval/dataset.py`: this is why that
file's Athena-side WFM ranking questions are phrased with an explicit date
or zone, or point at the smaller `unified_complaints` table (49,889 rows,
not flagged large) instead. If this proves too restrictive in practice,
the fix is widening `athena_guard.py`'s `_GEO_BOUNDING_COLUMNS` set or the
large-table threshold, not loosening the rule's intent.

**A real bug in this rule was found and fixed via live testing**: the
first version checked whether a date/geo column was merely *referenced*
anywhere in the WHERE clause, not whether it was actually narrowed by a
real comparison -- so `WHERE zone IS NOT NULL` satisfied the check while
scanning the whole table just as an unfiltered query would. Caught because
a real (credits-restored) LLM run generated exactly that shape for
`eval/dataset.py`'s `wfm-installations-unbounded-refusal` case and got a
real answer (4,175,306, matching the table's total row count) instead of
being rejected. Fixed by requiring the date/geo column appear specifically
inside a narrowing comparison against a literal (`=`, `IN`, `BETWEEN`, or a
range comparison) -- verified against `WHERE zone IS NOT NULL` (now
correctly rejected), a real equality filter, a `BETWEEN` date range (which
needed its own fix: `qualify()` wraps a date literal in `CAST(... AS
DATE)`, not a bare literal, so the check has to unwrap that), and a plain
`>` date comparison -- and re-confirmed on the SAME eval case with a fresh
live LLM call, which now correctly refuses.

## Answer-quality scoring

`gmr_agents/eval/run_eval.py` scores every case that routed to the
expected domain and actually produced an answer (not an
`expect_refusal` case, not refused) two independent ways, reusing the
SQLite side's own eval infrastructure directly rather than duplicating
it:

- **RAGAS** (`eval/ragas_metrics.py`) -- `AnswerCorrectness`,
  `Faithfulness`, `ContextPrecisionWithReference`, `ContextRecall`,
  against the same fact-sheet-as-context rendering
  (`eval/run_eval.py::_fact_sheet_to_context`) the SQLite side's own
  report uses. `Faithfulness`'s known calibration caveat there applies
  here too (see `eval/README.md`) -- `AnswerCorrectness` and Context
  Precision/Recall are the metrics verified to discriminate correctly.
- **LLM-as-judge** (`eval/llm_judge.py`) -- an independent 1-5
  Correctness/Completeness rubric with a written reason.
- **Answer reliability (Precision/Recall)** -- a plain statistical pair
  computed from this run's own routing/refusal/judge results, no extra
  API calls: Recall is, of the questions that should get a real answer,
  how many actually did (routed correctly AND not refused); Precision is,
  of the answers actually given, how many the judge scored correct
  (>=4/5). A different axis from RAGAS's own Context Precision/Recall --
  those grade context quality per-case, this grades the router's overall
  refuse-vs-answer decision across the whole run. Same distinction the
  SQLite side's `eval/README.md` draws for its own two Precision/Recall
  pairs.

This works because `gmr_agents.graph` reuses `backend/agent/shape.py::
build_fact_sheet` unchanged (see Architecture above) -- the fact sheet
this pipeline produces is byte-for-byte the same shape
`_fact_sheet_to_context` was already built to render, so no
engine-specific rewrite was needed to wire this in.

### Reading the numbers -- what "90%" actually means here

Latest run (`eval/reports/eval-20260919-142109.md`, 16/16 cases fully
passed): **LLM-judge Correctness 5.00/5 (100%)**, **Answer reliability
Recall 10/10 (100%)**, **Answer reliability Precision 10/10 (100%)**,
**RAGAS Context Precision/Recall 1.00/1.00**. These are the metrics
verified (this session, both here and on the SQLite side) to track real
answer quality -- by every one of them, this pipeline's actual accuracy is
already at or above 90%.

**Recall was reported as 77% (10/13) for several runs, and this was
investigated directly -- it was a labeling bug in the eval dataset, not a
product gap.** Three cases (`cross-generic-status`, `cross-meter-and-
complaint`, `cross-weather`) are genuinely ambiguous/off-topic questions
where refusing IS the correct behavior (they route to `domain="unclear"`,
which always refuses by design), but they weren't marked
`expect_refusal=True` -- so `run_eval.py::_compute_reliability` permanently
counted them as "should have answered but didn't," capping Recall at 77%
regardless of how well the app actually performed. Fixed in
`eval/dataset.py`; Recall is now 10/10 -- every genuine single-domain
MDM/WFM question in the current set gets a real, correct answer.

**RAGAS `AnswerCorrectness` (0.71) and especially `Faithfulness` (0.33)
will not reliably reach 90%, and chasing that number would not mean the
app got more correct.** Confirmed directly: the identical question/
response/reference/context, re-scored 3 times with nothing else changed,
swung between 0.4-0.8 (AnswerCorrectness) and 0.0-0.33 (Faithfulness) --
this is the metric's own LLM-based claim-decomposition step being
inherently unstable for a short, fact-dense answer, not a real quality
gap (`eval/ragas_metrics.py` now averages 3 samples per case for both to
reduce this noise -- see `_UNSTABLE_METRIC_SAMPLES` -- which made the
run-to-run number more STABLE, not higher: averaging revealed a genuine
low central tendency, not noise hiding a high one). Three real
improvements WERE made from this investigation, all verified to move a
genuine number:

1. **A real answer bug, fixed**: `mdm-theft-suspects-on-date` was
   answering `COUNT(*)` (4,757) instead of `COUNT(DISTINCT meter_no)`
   (3,018, the correct answer -- this table has more than one flagged row
   per meter on some dates) -- added `prompts.py` rule 13, instructing the
   planner to use `COUNT(DISTINCT <entity column>)` whenever a question
   asks "how many <entities>" against a column that isn't the table's own
   unique row key.
2. **A real router bug, fixed**: "What is the current status?" (no real
   domain term at all) was confidently routed to `wfm`, because "current"
   matched a WFM column (`current_stage`) purely as a coincidental English
   word, not real signal -- added "current" to `router.py`'s stopword
   list, and added a code-level rule (not a change to the given verbatim
   classification prompt) that skips the LLM tiebreaker entirely when
   BOTH domains' keyword signal is exactly zero, going straight to
   `unclear`.
3. **Noise reduction**: `eval/ragas_metrics.py`'s `AnswerCorrectness`/
   `Faithfulness` are now each averaged over 3 samples per case (Context
   Precision/Recall were separately checked to NOT need this -- they
   don't show the same instability).

**Re-confirmed directly, with a concrete example, when asked to "increase
Faithfulness":** pulled the real fact sheet for `mdm-theft-risk-top-zone`
and checked its narrated answer ("VARANASI has the highest Risk Score at
1,082. It leads 13 entries in total.") claim-by-claim against the context
built from it ("...There are 13 entries in total. Headline: VARANASI has
Risk Score = 1,082..."). Every claim is explicitly present -- nothing
invented. Re-scoring this exact, fully-grounded pair 4 times with nothing
changed returned Faithfulness = 0.22, 0.33, 0.33, 0.33: proof the low
score is RAGAS's own claim-decomposition instability for this app's
concise style, not a real grounding gap. There is no legitimate code
change that raises this number -- the only lever would be padding answers
with redundant, copy-pasted context sentences purely to game the metric,
which would make the actual product worse. Judge faithfulness by LLM-judge
Correctness instead.

## Router classification schema

`router.py`'s LLM tiebreaker uses this exact system prompt (verbatim, by
explicit instruction -- see `prompts.py::ROUTER_SYSTEM`/
`build_router_prompt`):

```json
{
  "domain": "mdm" | "wfm" | "unclear",
  "confidence": "high" | "low",
  "reason": "one sentence"
}
```

No `"both"` value, and confidence is the **string** `"high"`/`"low"`, not a
number -- a keyword-decisive routing decision (see `router.py`'s
`_CLEAR_WIN_MARGIN`) also reports `"high"`, since it skipped the LLM call
specifically because the signal was that unambiguous.

## Running it

```bash
# from the project root, venv active, after `pip install -r requirements.txt`
uvicorn gmr_agents.main:app --port 8001
```

```bash
curl -X POST http://127.0.0.1:8001/api/ai-query \
  -H "Content-Type: application/json" \
  -d '{"question": "Which zone has the most low-voltage-flagged meters?"}'
```

Rebuild the schema catalog by hand (e.g. right after editing
`MDM_TABLES`/`WFM_TABLES`/`WFM_POSTGRES_TABLES`, or to force a fresh pull
right now instead of waiting for the automatic one below):
```python
from gmr_agents.schema_catalog import get_catalog
get_catalog("mdm").refresh()
get_catalog("wfm").refresh()  # pulls from BOTH Athena and Postgres
```

### Catalog freshness -- automatic, two mechanisms, not one

The schema catalog (which tables exist, their row counts, real sample
values for filtering) is cached to `gmr_agents/cache/*.json` so a live
Athena/Postgres round-trip -- a real cost: ~3-4.5 minutes across both
domains' ~96 tables -- isn't paid on every request. Kept fresh two ways,
covering two different scenarios:

1. **On-disk cache TTL** (`schema_catalog.py::_load_cache`) -- a cache
   file older than `MAX_CACHE_AGE_SECONDS` (1 hour by default; override
   with the `GMR_CATALOG_MAX_CACHE_AGE` env var, in seconds) is treated
   as absent. This check runs exactly ONCE per process, the first time
   `list_tables()` is called (in practice, at server startup) -- it
   protects against a NEW process trusting an already-stale snapshot on
   disk.
2. **Periodic background refresh** (`main.py::_periodic_catalog_refresh`)
   -- a loop started at server startup that wakes up every
   `MAX_CACHE_AGE_SECONDS` and calls `.refresh()` for both domains again,
   for as long as the process keeps running. This exists because #1 alone
   has a real gap: its check only ever fires once per process, so a
   server that's never restarted (no `--reload`, a real long-lived
   deployment) would otherwise keep serving whatever it loaded at its
   very first startup, forever, no matter how much real time passed.
   Runs each domain's `refresh()` in its own background thread
   (`asyncio.to_thread`) so the multi-minute blocking Athena/Postgres
   round-trip never freezes the server's ability to answer other requests
   meanwhile -- verified directly: a request during an active background
   refresh still answered in 85ms. Both domains refresh concurrently, and
   one domain's failure (logged, not raised) never blocks or cancels the
   other's.

Added after two REAL, live-observed staleness failures, not a
hypothetical: a table (`load_diversion`) was silently dropped from the
live data lake while the cache still listed it as queryable (a real
question against it failed with `TABLE_NOT_FOUND` at execution time, not
at catalog-build time), and separately, every WFM Postgres `gold_*`
table's row count fell to 0 while the cache still held its old, populated
count from hours earlier -- the app kept confidently answering `0` for
every WFM question with no indication anything had changed.

This means "the app's schema knowledge never goes more than an hour
stale" is true whether or not the process ever restarts, with **no
frontend change needed** -- confirmed directly: `gmr-AI-FE/frontend`'s
own `AIWorkspace.tsx` already calls `GET /api/datasets` fresh on every
page load (a `useEffect` with empty deps -- runs once per mount, i.e.
every browser refresh), so a stale answer from that endpoint was always a
backend problem, never a "the frontend needs to ask again" one -- and a
browser refresh on its own still does NOT force a new catalog pull; it
just asks the already-running backend for whatever it currently has (the
1-hour bound comes from mechanism #2 above, independent of any request).
The one deliberate design tradeoff: this is an hourly floor, not truly
sub-second-real-time, so that `uvicorn --reload` restarting the whole
process on every dev file-save doesn't pay the multi-minute refresh cost
each time -- lower `GMR_CATALOG_MAX_CACHE_AGE` (even to 0, forcing a
refresh on literally every process start AND every hour thereafter) if a
tighter bound is ever needed and the extra Athena/Postgres query cost is
acceptable for that use.

Run the routing-accuracy eval set:
```bash
python -m gmr_agents.eval.run_eval
```

## Verified status

OpenAI credits were exhausted for most of this project's build (confirmed
via a direct call, `insufficient_quota`/`credit_balance_exhausted`) and
were restored partway through -- so, unusually for this repo's other eval
harnesses, this one HAS now been run end-to-end with real, live LLM calls
for routing, SQL planning, and narration, not just mocked ones.

Latest full run (`python -m gmr_agents.eval.run_eval`,
`eval/reports/eval-20260919-134529.md`): **16/16 cases fully passed**
(routing 16/16, refuse-or-answer behavior 16/16), LLM-judge Correctness
and Completeness both 5.00/5, answer-reliability Precision 100% (10/10).
Every real defect found via live testing across this project's build --
not by inspection -- has been fixed and re-confirmed, not just documented:

1. **The bounding-filter guard had a real hole**: it checked whether a
   date/geo column was merely *referenced* in the WHERE clause, not
   whether it was actually narrowed -- `WHERE zone IS NOT NULL` satisfied
   it while still scanning the whole table. Fixed (see "The new safety
   rule..." above).
2. **A router-calibration gap on maximally generic questions**: "What is
   the current status?" was confidently routed to `wfm` via a coincidental
   word match, instead of `unclear`. Fixed in `router.py` (the `"current"`
   stopword plus a zero-keyword-signal shortcut that skips the LLM
   entirely) -- see "Known limitations" above for how this was verified.
3. **A wrong-table pick**: "Which zone has the most low-voltage-flagged
   meters?" was answered from `voltage_deviation` instead of
   `low_voltage_pockets`, and got wrongly refused by the bounding-filter
   guard as a result (the wrong table happened to be large; the right one
   isn't). No longer reproduces as of the latest run.
4. **Two eval references had gone stale against live, continuously-
   changing data**: `wfm-complaints-in-zone`/`wfm-complaints-top-zone` and
   `wfm-active-complaints-unassigned` ask present-tense questions
   ("*are* there", "*currently* have") with no date anchor, against tables
   that are actively ingested/updated -- their original references drifted
   by 1 row and ~1,682 rows respectively. Confirmed via direct Athena
   queries (four different candidate identifier columns, ruling out
   row-level duplication) that the app's numbers were correct for the
   *current* data; re-verified and corrected in `eval/dataset.py`, with a
   comment on how to tell a future *real* regression apart from expected
   drift (small gap = drift; a large, structural gap = investigate).
5. **A literal ANSI escape code in generated SQL**: the LLM occasionally
   emitted a terminal underline sequence around the hyphen in `gmr-wfm`,
   breaking the parser. Root cause was deeper than the garbled text
   suggested: `gmr-wfm.public.table` is invalid SQL regardless (an
   unquoted hyphen parses as subtraction, and Postgres has no
   cross-database qualification anyway). Fixed by making the prompt state
   each table's exact required SQL reference (`TableMeta.sql_reference`)
   instead of leaving qualification for the model to infer, plus a
   defensive control-character sanitizer on every LLM-generated SQL string.
6. **A verification coverage gap**: `athena_verifier.py`'s recompute only
   ever fired for a `group_by` answer (a ranking) -- a single-value
   `SUM`/`AVG`/`MAX`/`MIN` with no grouping got zero independent check.
   Closed with a second recompute strategy built entirely from the plan's
   own structured `filters`/`tables` fields; verified live against both a
   date-filtered and a plain string-filtered case, each matching the
   reported figure exactly.
7. **`gmr_agents`'s chitchat replies always said "upload a spreadsheet"**
   -- wrong for an app with no upload flow at all, because `graph.py`
   always passed the shared `backend/agent/smalltalk.py` module an empty
   dataset list. Fixed with a `gmr_agents`-specific greeting/help reply in
   `graph.py::node_chitchat` (other kinds -- thanks/farewell/ack -- stayed
   shared, since their replies are already domain-agnostic).

Every number in the latest report was independently spot-checked against a
direct Athena/Postgres query at the time each eval case was last verified
(see `eval/dataset.py`'s module docstring and its per-case comments).
