"""Read-only helpers for the Iceberg lake (Glue catalog via Spark).

    from spark import build_spark
    from iceberg import read_silver, read_gold

    spark = build_spark("textual-analysis")
    df = read_gold(spark, "kpi_energy")
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession

from config import GLUE_DB_SILVER, GLUE_DB_GOLD, GLUE_DB_HES_SILVER, GLUE_DB_HES_GOLD


def read_silver(spark: SparkSession, table_name: str) -> DataFrame:
    """Read a Silver Iceberg table."""
    return spark.table(f"glue_catalog.{GLUE_DB_SILVER}.{table_name}")


def read_gold(spark: SparkSession, table_name: str) -> DataFrame:
    """Read a Gold Iceberg table."""
    return spark.table(f"glue_catalog.{GLUE_DB_GOLD}.{table_name}")


def read_hes_silver(spark: SparkSession, table_name: str) -> DataFrame:
    """Read a table from the HES 2.0 lake (a different fleet, not a copy of
    discom_silver -- see GLUE_DB_HES_SILVER in config.py)."""
    return spark.table(f"glue_catalog.{GLUE_DB_HES_SILVER}.{table_name}")


def read_hes_gold(spark: SparkSession, table_name: str) -> DataFrame:
    """Read a table from the HES Gold layer (shared namespace -- see config.py)."""
    return spark.table(f"glue_catalog.{GLUE_DB_HES_GOLD}.{table_name}")
