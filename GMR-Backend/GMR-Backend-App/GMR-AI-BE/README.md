# GMR DISCOM Intelligence Agent

This repo has **two separate FastAPI apps** -- run only one at a time on
port 8000 (or run them on different ports if you genuinely need both up
together):

| | `backend/` (legacy) | `gmr_agents/` (live) |
|---|---|---|
| Data | CSVs in `data/`, ingested into local SQLite | **Live** AWS Athena + Postgres (GMR's real DISCOM data lake) |
| Status | `data/` is now empty by design -- this app has nothing to ingest | The one actually in use |
| Use it for | nothing right now, kept for reference | Theft/voltage/billing (MDM) and complaints/installations/technician (WFM) questions |

If you just want to run the app and ask it questions, skip to
**[Running `gmr_agents`](#running-gmr_agents-live-mdmwfm-router)** below.
The rest of this section (through "Behaviour notes") documents the legacy
`backend/` app.

---

A backend FastAPI service, deployed for GMR's DISCOM analytics, that ingests
spreadsheet files from `data/` and answers natural-language questions about
them. The backend analyzes each file's schema, loads tables into SQLite, and
uses a deterministic agent with optional LLM support for phrasing, speech,
and cross-table SQL.

(See `db_connection/README.md` for the connection layer to GMR's live
Athena/Postgres data lake, and `gmr_agents/README.md` for the GMR-specific
MDM/WFM routing built on top of it -- that's the app actually in use now,
documented in its own section below.)

Files are not uploaded at runtime. Place `.xlsx`, `.xls`, or `.csv` files in
`data/`, then restart the server to re-ingest them.

**The core rule: the LLM does not invent numbers. Every numeric answer is
computed from data and verified before it is returned.**

---

## Running it

Create a virtual environment once, then reuse it every time you work on the
project.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
# optionally set GROQ_API_KEY and/or OPENAI_API_KEY in .env
python -m uvicorn backend.main:app --reload --port 8000
```

**Windows (cmd.exe):**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
copy .env.example .env
python -m uvicorn backend.main:app --reload --port 8000
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# optionally set GROQ_API_KEY and/or OPENAI_API_KEY in .env
python -m uvicorn backend.main:app --reload --port 8000
```

Once the venv is activated, `python` resolves inside `.venv` -- no need to
prefix paths. Every command above deliberately runs through `python -m`
(`python -m pip`, `python -m uvicorn`) instead of calling `pip`/`uvicorn`
directly: those are separate, unsigned launcher executables
(`.venv\Scripts\pip.exe`, `.venv\Scripts\uvicorn.exe`) that a locked-down
Windows machine's Device Guard / WDAC policy can block outright --
**"Part of this app has been blocked ... we can't confirm who published
pip.exe"** is exactly that. Routing through `python.exe` (already trusted,
since it just created the venv) sidesteps the wrapper executables entirely
and works the same on every OS, so use the `python -m ...` form even if
you've deactivated the venv or are calling it from a script:

```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```

Run `deactivate` to leave the virtual environment.

The app starts by loading `data/` into `outputs/app.db` and writing chat
history into `outputs/chat_sessions.json`. If you change files in `data/`, restart
the server to reload them.

---

## How a question is answered

A LangGraph state machine (`backend/agent/graph.py`):

```
route ─▶ plan ─▶ execute ─▶ verify ─▶ shape ─▶ narrate
           │        │
           └────────┴──▶ refuse
```

| Step | Module | Responsibility |
|---|---|---|
| **route** | `agent/router.py` | Scores every loaded file against the question — filename, column names, and the literal values inside the data — and picks one. |
| **plan** | `agent/planner.py` | The LLM sees the file's real schema and returns a JSON plan. The plan is then **validated against that schema**: an unknown column, or an ID column used as a quantity, becomes a refusal rather than a query. |
| **execute** | `agent/executor.py` | Pure pandas — filter, group, aggregate, sort, limit. The only source of numbers. |
| **verify** | `agent/verifier.py` | Recomputes the headline figure by a second, simpler route. A mismatch beyond rounding stops the answer. |
| **shape** | `agent/shape.py` | Decides what the answer should contain, from the result's actual size. Also builds the fact sheet — the only numbers the narrator may see. |
| **narrate** | `agent/narrator.py` | The LLM turns the fact sheet into prose at temperature 0.1. Every number in the output is traced back to the fact sheet; ungrounded text is retried once, then replaced by a template. |
| **refuse** | `agent/graph.py` | One exit for everything unanswerable, ambiguous, or unverified. |

---

## Understanding an arbitrary file

`backend/profiler.py` reads any spreadsheet and classifies every column:

| Role | Meaning | Can be summed? |
|---|---|---|
| `measure` | a real quantity (revenue, cost, count) | yes |
| `dimension` | a category to group by (unit name, customer) | no |
| `identifier` | an ID or code (customer code, invoice no) | **never** |
| `date` | a date, for filtering and sorting | no |
| `free_text` | prose — searchable only | no |

It also finds the real header row (files often have title rows on top, or a
header merged across several rows), rescues numbers written with thousands
separators (`10,11,51,75,672.17`), and protects codes with leading zeros from
being cast to integers.

---

## Three guardrails

Each exists because it prevents a specific class of confidently-wrong answer.

**1. Identifiers are not quantities.** A plan that tries to total a
`customer_code` is refused. Summing ID numbers produces a plausible,
meaningless figure — the kind that is very hard to spot in a dashboard.

**2. A missing concept is a valid answer.** Asking for "revenue" against a file
with no revenue column returns *"I could not match this question to a numeric
column — available measures are…"*. It never falls back to a similarly-spelled
column, which is how a `REV NO` (revision counter) ends up answering questions
about revenue.

**3. Numbers are recomputed before release.** The headline figure is re-derived
independently and compared. If the two disagree, nothing is shown.

---

## What each answer contains

Decided from the shape of the result, not from wording alone:

| Question | Summary | Metric | Table | Chart |
|---|---|---|---|---|
| "What is the total revenue?" | ✓ | ✓ | — | — |
| "Which unit has the most revenue?" | ✓ | ✓ (the leader) | ✓ | ✓ (2–40 groups) |
| "List all units by revenue" | ✓ | ✓ | ✓ | ✓ (top 15) |
| "Show everything about unit X" | ✓ | — | ✓ | — |
| Unanswerable / ambiguous | ✓ (the reason) | — | — | — |

A one-number question gets one number. Unrelated charts are never attached just
because the code could build them.

---

## Layout

```
backend/
  main.py           FastAPI entrypoint and endpoint definitions
  config.py         runtime environment and paths
  db.py             SQLite connection helpers
  openai_llm.py     OpenAI transport for SQL/description generation
  llm.py            Groq transport for text-to-speech
  logging_config.py structured logging and trace IDs
  profiler.py       spreadsheet profiling and column classification
  schema_catalog.py table metadata and descriptions
  session_store.py  persisted chat sessions
  table_cache.py    cached table handles for query routing
  agent/            agent pipeline and query execution
  ingest/           data ingestion, profiling, schema description, and loading
  data/             spreadsheet sources loaded at startup
  outputs/          generated SQLite DB and persisted sessions
```

---

## Endpoints

```
GET    /api/health
POST   /api/ai-query
POST   /api/table-page
GET    /api/datasets
GET    /api/sessions
POST   /api/sessions
GET    /api/sessions/{session_id}
PATCH  /api/sessions/{session_id}
DELETE /api/sessions/{session_id}
POST   /api/text-to-speech
```

---

## Running `gmr_agents` (live MDM/WFM router)

Same venv as `backend/` above -- if you've already created and activated
`.venv` and installed `requirements.txt`, skip straight to step 3.

**1. Environment** -- `gmr_agents` needs live AWS Athena + Postgres
credentials, not the CSV/SQLite settings above. Set these in the project's
one `.env` (see `.env.example`'s "GMR DISCOM data lake connection" section):

```
AWS_REGION=
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
PROJECT_BUCKET=
PREFIX_ATHENA=athena-results
GLUE_DB_HES_GOLD=          # Athena database for MDM (hes_gold)
GLUE_DB_BRONZE=
GLUE_DB_SILVER=
GLUE_DB_HES_SILVER=
GLUE_DB_GOLD=

DB_HOST=                   # Postgres (gmr-wfm) for WFM's gold_* tables
DB_NAME=
DB_USER=postgres
DB_PASSWORD=
DATABASE_URL=
```

`OPENAI_API_KEY` (from the section above) is also required -- it powers the
domain router's LLM tiebreaker and the SQL planner for both MDM and WFM.

**2. Stop `backend/main:app` if it's running** -- both apps default to port
8000, and only one process can hold it:

```powershell
netstat -ano | findstr ":8000" | findstr LISTENING
taskkill /PID <pid> /F
```

**3. Start the server:**

```powershell
.venv\Scripts\python.exe -m uvicorn gmr_agents.main:app --reload --reload-dir gmr_agents --port 8000
```

`--reload-dir gmr_agents` matters: without it, `--reload` watches the whole
repo, so an edit anywhere else (docs, `eval/`, `backend/`) triggers an
unnecessary restart of this app.

**4. Confirm it's up and check what it can currently query:**

```powershell
curl http://127.0.0.1:8000/api/health
```

Returns `mdm_tables`/`wfm_tables` -- the live schema catalog, refreshed
from Athena/Postgres at startup (no local database, nothing to ingest).

**5. Ask it something:**

```powershell
curl -X POST http://127.0.0.1:8000/api/ai-query -H "Content-Type: application/json" -d "{\"question\": \"Which zone has the highest total theft risk score?\"}"
```

Or just point the frontend at it -- same port, same `/api/ai-query` and
`/api/sessions`/`/api/datasets` contract as `backend/`, so no frontend
changes are needed.

### Running the `gmr_agents` eval suite

Checks three things for every case in `gmr_agents/eval/dataset.py`'s golden
question set: **routing accuracy** (did it land on the expected domain?),
**refusal correctness** (did an unanswerable/ambiguous question actually
refuse?), and **answer quality** for every case that got a real answer
(RAGAS AnswerCorrectness/Faithfulness/Context Precision/Recall, plus an
independent LLM-judge 1-5 rubric -- reusing this repo's top-level `eval/`
infrastructure, not a reimplementation).

The server does **not** need to be running for this -- it calls
`gmr_agents.graph.run_agent` directly, the same function `/api/ai-query`
calls, so it's safe to run alongside a live server too. Needs a live,
funded `OPENAI_API_KEY` (it powers the router's LLM tiebreaker and the SQL
planner for every case). Takes several minutes for the full set.

```powershell
.venv\Scripts\python.exe -m gmr_agents.eval.run_eval
```

Writes a timestamped report to `gmr_agents/eval/reports/`. See
`gmr_agents/README.md` for what each metric in that report actually means
and which ones are/aren't reliable indicators.

### `gmr_agents` endpoints

```
GET    /api/health
POST   /api/ai-query
GET    /api/datasets
GET    /api/sessions
POST   /api/sessions
GET    /api/sessions/{session_id}
PATCH  /api/sessions/{session_id}
DELETE /api/sessions/{session_id}
```

### `gmr_agents` domains at a glance

| Domain | Answers questions about | Data source |
|---|---|---|
| **MDM** | Theft/loss suspects, voltage quality, meter master, billing | Athena `hes_gold` (gold-tier only) |
| **WFM** | Complaints, installations, technician/agency activity, assets | Athena `gmr_wfm_silver` + Postgres `gold_*` tables |

A question that fits neither domain, fits both, or is too vague is never
guessed at -- it comes back `domain: "unclear"` with a reason, rather than
routed to the wrong place. See `gmr_agents/README.md` for the full routing
and safety-guard design.

---

## Behaviour notes

(The notes below describe the legacy `backend/` app specifically -- e.g.
`/api/table-page` doesn't exist on `gmr_agents`.)

- **Chat history survives a refresh.** Each answer is stored with its full
  structured payload, so reloading re-renders it exactly as before.
- **Paging doesn't re-narrate.** `/api/table-page` recomputes the table only.
- **Distinct and row counts are different questions.** "How many unique
  customers" counts distinct names; "how many records" counts rows.
- **Names beat codes.** Asked about "unit", answers group by `unit_name`
  ("BAP-Ranipet") rather than `unit` ("RP") when both columns exist.
- **Uploaded files live in memory.** Restarting the server clears them; chat
  history persists on disk.
