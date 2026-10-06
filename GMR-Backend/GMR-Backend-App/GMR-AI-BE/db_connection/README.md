# GMR DISCOM Data Connection Layer

**Status: not wired into the app yet.** These files connect to a real,
separate AWS-hosted data lake (a different domain than backend/'s current
data/ CSVs + SQLite) -- copied in here so the capability lives in this
project, ahead of a decision on which backend (Postgres vs. Athena vs. Spark)
the app should actually query live, and how the query pipeline
(schema_catalog/sql_guard/profiler, all currently SQLite-specific) adapts to
it. Nothing in backend/ imports from this folder yet.

Originally a standalone project with its own `.env`/`.env.example`/
`requirements.txt`; those are now merged into this project's single root
copies of each (see the root `.env`'s "GMR DISCOM data lake connection"
section and root `requirements.txt`'s matching section) -- `config.py` here
loads the root `.env`, not a local one. Calculation-free by design -- these
files only connect, they don't transform.

This is a general-purpose connection layer for querying/exploring the GMR
DISCOM UAT data lake (WFM complaints & asset data, HES/MDM bronze/silver/gold)
and the Postgres asset-master DB, for whatever analysis is needed on top.

| File | Connects to | Use for |
|---|---|---|
| `postgres.py` | Postgres/RDS | Raw asset/installation master tables (`etl_unified_*`) |
| `athena.py` | Athena over S3 | SQL over bronze/silver/gold Iceberg tables, no Spark needed |
| `spark.py` + `iceberg.py` | Glue catalog (Iceberg) via Spark | Same tables as Athena, direct Spark DataFrames |

## Live Glue databases (as of 2026-09-18)

Verified via `athena.list_databases()`. Only these exist in the catalog right
now — `discom_bronze` / `discom_silver` / `discom_gold` / `mdms_*` from
`config.py`'s defaults and older docs **no longer exist** (`EntityNotFoundException`,
not a permissions issue):

| Database | Tables | Domain |
|---|---|---|
| `gmr_wfm_silver` | 11 | WFM — complaints, installations, meter assets |
| `hes_gold` | 60 | HES/MDM — theft, loss, voltage quality, KPIs |
| `hes_silver` | 12 | HES/MDM — billing, usage, device status |
| `hes_bronze` | 1 | HES/MDM — installation master (raw) |
| `gmr_hes2_bronze_uat` | 4 | HES 2.0 — billing, usage, mapping (raw) |

If you rely on `GLUE_DB_BRONZE`/`GLUE_DB_SILVER`/`GLUE_DB_GOLD` in `.env`
(currently `discom_bronze`/`discom_silver`/`discom_gold`), update them or
confirm with infra whether those databases should be restored.

## Known connectivity caveats (this machine)

- **Athena (`athena.py`)** — works end-to-end, this is the reliable path.
- **Postgres (`postgres.py`)** — code is correct, but the RDS host resolves to
  a private VPC IP and times out from this machine. Needs VPN/bastion access.
- **Spark (`spark.py`)** — fails locally: `.env` sets `HADOOP_HOME=C:\hadoop`
  but that folder (with `winutils.exe`) doesn't exist on this machine. Not
  required day-to-day since Athena reads the same Iceberg tables.
- `requirements.txt`'s `psycopg2-binary==2.9.9` predates Python 3.14 wheels —
  install an unpinned/newer `psycopg2-binary` if `pip install -r requirements.txt`
  fails to build it. `s3fs==2024.10.0` also conflicts with the pinned
  `boto3`/`botocore` versions via its `aiobotocore` dependency; `athena.py`
  avoids this by reading Athena results straight through `boto3` instead of
  pandas' `s3fs` backend.

## Setup
From the project root (GMR-AI-BE/), not this folder:
```
pip install -r requirements.txt
```
Real values already live in the project root's `.env` (gitignored there,
same as before). `.env.example` at the root documents every variable this
folder needs, alongside the app's own.

## Using these files
Not imported from `backend/` yet -- run/import them directly, from this
folder or with it added to `sys.path` (they use plain `from config import
...`, not package-relative imports):
```python
# Postgres
from postgres import get_connection
import pandas as pd
conn = get_connection()
df = pd.read_sql("SELECT * FROM etl_unified_smart_meter_asset LIMIT 10", conn)

# Athena
from athena import run_query, list_tables, list_databases
df = run_query("SELECT * FROM dim_meter LIMIT 10", database="hes_gold")
list_tables("gmr_wfm_silver")   # -> table names in a database
list_databases()                # -> every database Athena/Glue can see

# Spark/Iceberg
from spark import build_spark
from iceberg import read_hes_gold
spark = build_spark("gmr-discom-analysis")
df = read_hes_gold(spark, "dim_meter")
```
