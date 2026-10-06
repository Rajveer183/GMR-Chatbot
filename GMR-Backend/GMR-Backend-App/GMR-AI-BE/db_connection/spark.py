"""Standardised SparkSession builder with Iceberg + Glue catalog wired up.

Iceberg tables are addressable as `glue_catalog.<db>.<table>` once the
session is built — see iceberg.py for read helpers.
"""
from __future__ import annotations

import os
from pyspark.sql import SparkSession

from config import AWS_REGION, PROJECT_BUCKET


def build_spark(app_name: str, shuffle_partitions: int = 200) -> SparkSession:
    """Return a SparkSession configured for Iceberg + Glue catalog."""
    spark = (SparkSession.builder
        .appName(app_name)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.files.maxPartitionBytes", "134217728")  # 128 MB
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.extensions",
                "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.sql.catalog.glue_catalog",
                "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.glue_catalog.catalog-impl",
                "org.apache.iceberg.aws.glue.GlueCatalog")
        .config("spark.sql.catalog.glue_catalog.io-impl",
                "org.apache.iceberg.aws.s3.S3FileIO")
        .config("spark.sql.catalog.glue_catalog.warehouse",
                f"s3://{PROJECT_BUCKET}/silver/")
        .config("spark.hadoop.fs.s3a.endpoint",
                f"s3.{AWS_REGION}.amazonaws.com"))

    # Local Windows dev: inject Hadoop/AWS packages and credentials.
    if os.name == "nt":
        spark = spark.config("spark.jars.packages", "org.apache.iceberg:iceberg-spark-runtime-3.3_2.12:1.3.0,org.apache.hadoop:hadoop-aws:3.3.2,software.amazon.awssdk:bundle:2.17.178")
        spark = spark.config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        spark = spark.config("spark.hadoop.fs.s3a.aws.credentials.provider", "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
        spark = spark.config("spark.hadoop.fs.s3a.access.key", os.getenv("AWS_ACCESS_KEY_ID", ""))
        spark = spark.config("spark.hadoop.fs.s3a.secret.key", os.getenv("AWS_SECRET_ACCESS_KEY", ""))
        os.environ["HADOOP_HOME"] = os.getenv("HADOOP_HOME", r"C:\hadoop")

    spark = spark.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
