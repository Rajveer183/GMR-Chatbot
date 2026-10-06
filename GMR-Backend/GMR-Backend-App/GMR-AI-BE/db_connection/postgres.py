"""Direct PostgreSQL/RDS connection helper (installation & asset master data).

    import pandas as pd
    from postgres import get_connection

    conn = get_connection()
    df = pd.read_sql("SELECT * FROM etl_unified_smart_meter_asset LIMIT 10", conn)
    conn.close()
"""
from __future__ import annotations

import psycopg2

from config import DB_HOST, DB_NAME, DB_USER, DB_PASSWORD


def get_connection():
    """Return a live psycopg2 connection to the analytics Postgres/RDS instance."""
    return psycopg2.connect(
        host=DB_HOST,
        database=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        sslmode="require",
    )
