# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

GMR DISCOM chatbot: natural-language (English / Hinglish / Hindi / other Indic) questions about a smart-meter
programme, answered by LLM-written read-only SQL over AWS Athena + WFM Postgres. Backend = FastAPI + LangGraph
(`backend/`), frontend = React 19 + Vite + ApexCharts (`frontend/`). README.md has the full API table, deploy
steps and "where to change what" table.

## Commands

Backend (run from `backend/`, always with the venv python — the system python lacks deps):

```powershell
.\run_backend.ps1                      # uvicorn gmr_agents.main:app on 8000 (or next free port, often 8001); -Dev = autoreload
.venv\Scripts\python eval/regression.py            # THE pre-commit gate: pytest + offline replay vs baseline
.venv\Scripts\python eval/regression.py --record   # record replay baseline from current code (do this on the OLD code before a change: git stash; --record; git stash pop)
.venv\Scripts\python eval/regression.py --db       # + verify_examples / parity_audit / benchmark (live DB, no LLM)
.venv\Scripts\python -m pytest tests/test_number_check.py            # one test file
.venv\Scripts\python -m pytest tests/test_number_check.py -k name    # one test
```

- No auto-reload by default: after a Python change, restart the backend (a running :8000/:8001 keeps serving old code).
  YAML in `gmr_agents/catalog/data/` (business rules etc.) hot-reloads.
- All tests in `backend/tests/` are offline (no LLM, no DB). Test files are named by feature + date (`test_<topic>_<dec3>.py`).
- Replay gate (`eval/question_bank/replay_prompts.py`): replays logged questions from `outputs/logs/questions.jsonl`
  with LLM and DB stubbed, hashing every prompt and final answer. "IDENTICAL" means no token/answer change.
  It can drift without code changes when the data skeleton / catalog cache refreshes — re-record on old code before blaming a change.
- Live question runs (`eval/question_bank/run_bank.py`, `run_followup_live.py`) need the backend running and spend real LLM quota.
- Optional local STT service: `voice_stt/` has its own venv, runs on :8090 (see `voice_stt/server.py` docstring).

Frontend (from `frontend/`):

```powershell
npm run dev              # :5173; proxies /api to whichever of 8001,8000 is listening (VITE_API_PORT overrides) — start backend first
npm run build            # tsc -b + vite build (the type check)
npm run lint             # oxlint
npm run verify:charts    # chart-option regression check
```

## Architecture

Request path: `gmr_agents/main.py` (FastAPI; `/api/ai-query[/stream]` plus many code-only turns handled
before the pipeline: reshape, recap, result memory, reports, glossary, translate) →
`supervisor/run.py` (`run_agent`: logs one record per question) → `supervisor/graph.py` (LangGraph, no
checkpointer; `routing.py` edges, `termination.py` / `guards/limits.py` step/repair/token caps) → agents:

1. **router** (`agents/router/`): triage LLM → kind (data/explain/chitchat/out_of_scope), standalone English
   question, topics, tables. Skipped when the wording matches a verified example (code route). `ambiguous.py`
   asks back by code before triage.
2. **sql_writer** (`agents/sql_writer/`): planner prompt = topic rules + retrieved verified examples + compact
   schema → one SELECT. Validated by `guards/sql_guard.py`/`sql_validator.py` (sqlglot) and
   `checks/entity_check.py`; deterministic fixes in `guards/sql_autofix.py`; executed via `execution/`
   (Athena or Postgres, never both in one query); bounded LLM repair loop on rejection/error/zero rows.
3. **narrator** (`agents/narrator/`): summary/insights from the rows; `checks/number_check.py`,
   `extreme_check.py`, `grounding.py` verify every number and superlative against the result in code.
   Layout/bullets are code-built (`presentation/breakdown.py`, `checks/concise.py`).
4. **knowledge** (`agents/knowledge/`): explain answers from retrieved KPI definitions; `glossary.py` answers "what is X" by code.

Supporting packages: `retrieval/` (BM25 + fastembed hybrid), `catalog/` (live table catalog + YAML knowledge in
`catalog/data/`), `resolvers/` (place scope, language, conversation state for follow-ups), `presentation/`
(KPI cards, charts, tables, dashboard-card charts), `ops/` (answer cache, metrics, observability, alerts, seed),
`shared/` (config from `.env`, `llm_gateway.py` with per-stage model chains + fallback + rate limiter, session store).

Legacy shim modules: `gmr_agents/{graph,schema,sql,validation}/` and top-level files like
`gmr_agents/answer_cache.py`, `llm_pipeline.py` are `sys.modules` aliases to the new locations — edit the real
module (e.g. `ops/answer_cache.py`, `supervisor/graph.py`, `catalog/catalog.py`), never the alias.

Config: `shared/config.py` refuses to start if a `.env` setting is missing; new settings need a default or an
entry in `backend/.env.example`. Feature flags (e.g. `SQL_VERIFIED_DIRECT`, `PREWARM_ENABLED`, `RESCUE_ENABLED`) live there.

Runtime output (git-ignored): `backend/outputs/` — `logs/questions.jsonl` (per-question trace: SQL, rows,
models, tokens, timings), `logs/llm_calls.jsonl`, `logs/backend.log`, sessions, `knowledge.json`. Table catalog
cache: `gmr_agents/cache/<domain>_catalog.json` (move aside + restart after changing which tables load).

## Project conventions

- Domain knowledge goes in YAML (`business_rules.yaml`, `examples.yaml`, `table_metadata.yaml`,
  `kpi_definitions.yaml`, `charts.yaml`), not prompts. Validate new examples with `eval/question_bank/verify_examples.py`.
- Prefer generic code-side fixes over prompt edits; any prompt change must be checked with the replay gate
  (prompt hashes change = token change). Report replay results as IDENTICAL / N diffs.
- KPI numbers must match the WFM dashboard's own card logic (the dashboard repo is read-only reference — never edit other repos).
- UI shows only answer, data, charts and recommendations — no SQL, agent steps, hypotheses or confidence internals.
  One chart per answer (detail goes in hover rows / mode switch, not a second chart).
- Dates: "today" is IST (`execution/ist_today.py`); "last N days/months" are rolling and end yesterday.
- Windows + Git Bash: Python sent through bash heredocs turns `\b`/`\n` in regex literals into control
  characters — edit regex code with the Edit tool, not shell-generated Python.
