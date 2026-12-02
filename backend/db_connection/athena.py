"""Amazon Athena helper — SQL queries over the S3 data lake (boto3, no Spark).

    from db_connection.athena import run_query

    df = run_query("SELECT * FROM discom_gold.kpi_energy LIMIT 10")
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor

import boto3

import pandas as pd
from botocore.config import Config

from db_connection.config import AWS_REGION, PROJECT_BUCKET, PREFIX_ATHENA
from db_connection.readonly import assert_read_only

# botocore's defaults are a 60s connect AND 60s read timeout: measured live, a
# stalled HTTPS call over the VPN held meter lookups at ~65s (then retried and
# succeeded), while the same queries normally finish in 2-4s. Every call here
# is a small API request (start / poll / fetch a small CSV), so fail fast and
# retry instead of waiting out a dead connection.
_CLIENT_CONFIG = Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 4},
                        max_pool_connections=20)
_athena = boto3.client("athena", region_name=AWS_REGION, config=_CLIENT_CONFIG)
_s3 = boto3.client("s3", region_name=AWS_REGION, config=_CLIENT_CONFIG)
_FAST_POLL_SECONDS = 0.2
_FAST_POLL_WINDOW = 6.0
# The result CSV (S3) and its column types (Athena) are two independent reads after a query succeeds.
_FETCH_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="athena-fetch")


def _execute(query: str, database: str | None, poll_seconds: float, max_seconds: float | None = None) -> str:
    """Start a query, poll to completion, return its query execution id.

    Fast poll to start (Athena queries on small results often finish in under
    a second), backing off so a long-running query doesn't hammer the API.
    """
    # Athena has no read-only session: every statement is checked here before it is sent.
    assert_read_only(query)
    output_location = f"s3://{PROJECT_BUCKET}/{PREFIX_ATHENA}/"
    kwargs = {"QueryString": query, "ResultConfiguration": {"OutputLocation": output_location}}
    if database:
        kwargs["QueryExecutionContext"] = {"Database": database}

    qid = _athena.start_query_execution(**kwargs)["QueryExecutionId"]

    # Poll every _FAST_POLL_SECONDS for the first _FAST_POLL_WINDOW (where nearly every question's query
    # finishes), then back off to poll_seconds. The old 0.3 -> 1.0 s back-off woke up ~0.6 s after the query
    # had already finished (measured 2 Dec on 6 logged queries: poll loop ~2.65 s vs Athena's own 1.7-3.0 s);
    # one status call is ~45 ms and free.
    delay = _FAST_POLL_SECONDS
    started = time.monotonic()
    while True:
        status = _athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]["State"]
        if status in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        if max_seconds and time.monotonic() - started > max_seconds:
            # A runaway query (11 Nov: a feeder -> DT -> consumer voltage join ran 6+ minutes and the request
            # never answered) is cancelled, so it stops scanning and the caller can say so / repair it.
            try:
                _athena.stop_query_execution(QueryExecutionId=qid)
            except Exception:  # noqa: BLE001 -- best effort: the timeout below is what matters
                pass
            raise RuntimeError(f"Athena query timed out after {int(max_seconds)}s and was cancelled: the query is too "
                               "heavy -- aggregate each table first and filter one month / one area")
        time.sleep(delay)
        if time.monotonic() - started > _FAST_POLL_WINDOW:
            delay = min(max(delay, 0.3) * 1.5, poll_seconds)

    if status != "SUCCEEDED":
        reason = _athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"].get("StateChangeReason", "")
        raise RuntimeError(f"Athena query {status.lower()}: {reason}")
    return qid


def run_query(query: str, database: str | None = None, poll_seconds: float = 1.0,
              max_seconds: float | None = None) -> pd.DataFrame:
    """Run a SQL query against Athena and return the result as a DataFrame.

    `database` sets the query's default database context (so unqualified table
    names resolve), e.g. run_query("SELECT * FROM dim_meter", database="hes_gold").
    Result is fetched straight from S3 via boto3 -- not pandas' s3fs backend,
    which conflicts with the pinned botocore version here.
    """
    qid = _execute(query, database, poll_seconds, max_seconds)
    types = _FETCH_POOL.submit(_text_columns, qid)  # concurrent with the CSV download (~55 ms saved, measured)
    obj = _s3.get_object(Bucket=PROJECT_BUCKET, Key=f"{PREFIX_ATHENA}/{qid}.csv")
    body = obj["Body"].read()
    return pd.read_csv(io.BytesIO(body), dtype=types.result() or None)


def _text_columns(qid: str) -> dict[str, type]:
    """Text result columns read as text: CSV inference turned the consumer number '0061239000'
    into 61239000 (leading zeros lost, and the lookup typed from it found nothing)."""
    try:
        meta = _athena.get_query_results(QueryExecutionId=qid, MaxResults=1)["ResultSet"]["ResultSetMetadata"]
    except Exception:
        return {}
    return {c["Name"]: str for c in meta.get("ColumnInfo", []) if c.get("Type", "").lower() in ("varchar", "char", "string")}


def list_tables(database: str) -> list[str]:
    """SHOW TABLES IN <database>, as a plain list of names.

    DDL/SHOW queries write their result as a plain-text `.txt` file (one name
    per line), NOT the `.csv` a SELECT produces -- fetching `.csv` here 404s.
    """
    qid = _execute(f"SHOW TABLES IN {database}", database, poll_seconds=1.0)
    obj = _s3.get_object(Bucket=PROJECT_BUCKET, Key=f"{PREFIX_ATHENA}/{qid}.txt")
    names = obj["Body"].read().decode("utf-8").splitlines()
    return sorted(n.strip() for n in names if n.strip())

