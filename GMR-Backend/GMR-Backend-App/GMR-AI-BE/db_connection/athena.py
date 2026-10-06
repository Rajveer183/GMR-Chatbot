"""Amazon Athena helper — SQL queries over the S3 data lake (boto3, no Spark).

    from athena import run_query

    df = run_query("SELECT * FROM discom_gold.kpi_energy LIMIT 10")
"""
from __future__ import annotations

import io
import time
import boto3
import pandas as pd

from config import AWS_REGION, PROJECT_BUCKET, PREFIX_ATHENA

_athena = boto3.client("athena", region_name=AWS_REGION)
_s3 = boto3.client("s3", region_name=AWS_REGION)


def _execute(query: str, database: str | None, poll_seconds: float) -> str:
    """Start a query, poll to completion, return its query execution id.

    Fast poll to start (Athena queries on small results often finish in under
    a second), backing off so a long-running query doesn't hammer the API.
    """
    output_location = f"s3://{PROJECT_BUCKET}/{PREFIX_ATHENA}/"
    kwargs = {"QueryString": query, "ResultConfiguration": {"OutputLocation": output_location}}
    if database:
        kwargs["QueryExecutionContext"] = {"Database": database}

    qid = _athena.start_query_execution(**kwargs)["QueryExecutionId"]

    delay = 0.3
    while True:
        status = _athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"]["State"]
        if status in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(delay)
        delay = min(delay * 1.5, poll_seconds)

    if status != "SUCCEEDED":
        reason = _athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]["Status"].get("StateChangeReason", "")
        raise RuntimeError(f"Athena query {status.lower()}: {reason}")
    return qid


def run_query(query: str, database: str | None = None, poll_seconds: float = 1.0) -> pd.DataFrame:
    """Run a SQL query against Athena and return the result as a DataFrame.

    `database` sets the query's default database context (so unqualified table
    names resolve), e.g. run_query("SELECT * FROM dim_meter", database="hes_gold").
    Result is fetched straight from S3 via boto3 -- not pandas' s3fs backend,
    which conflicts with the pinned botocore version here.
    """
    qid = _execute(query, database, poll_seconds)
    obj = _s3.get_object(Bucket=PROJECT_BUCKET, Key=f"{PREFIX_ATHENA}/{qid}.csv")
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def list_tables(database: str) -> list[str]:
    """SHOW TABLES IN <database>, as a plain list of names.

    DDL/SHOW queries write their result as a plain-text `.txt` file (one name
    per line), NOT the `.csv` a SELECT produces -- fetching `.csv` here 404s.
    """
    qid = _execute(f"SHOW TABLES IN {database}", database, poll_seconds=1.0)
    obj = _s3.get_object(Bucket=PROJECT_BUCKET, Key=f"{PREFIX_ATHENA}/{qid}.txt")
    names = obj["Body"].read().decode("utf-8").splitlines()
    return sorted(n.strip() for n in names if n.strip())


def list_databases() -> list[str]:
    """Every Glue database visible to Athena in this account/region."""
    client = boto3.client("glue", region_name=AWS_REGION)
    names = []
    paginator = client.get_paginator("get_databases")
    for page in paginator.paginate():
        names.extend(db["Name"] for db in page["DatabaseList"])
    return sorted(names)
