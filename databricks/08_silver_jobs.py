# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

# COMMAND ----------

gh = spark.table("workspace.h1b_bronze.greenhouse_jobs_raw")

gh_std = gh.select(
    F.lit("greenhouse").alias("ats"),
    "slug",
    "run_date",
    F.col("id").cast("string").alias("source_job_id"),
    F.col("title").alias("title"),
    F.col("location.name").alias("location_raw"),
    F.col("offices.name").alias("all_locations"),
    F.get(F.col("departments"), 0).getField("name").alias("department"),
    F.col("employment").alias("employment_type"),
    F.lit(None).cast("string").alias("country"),
    F.lit(None).cast("string").alias("workplace_type_raw"),
    F.coalesce(F.try_to_timestamp(F.col("first_published")),F.try_to_timestamp(F.col("updated_at"))).alias("posted_at"),
    F.try_to_timestamp(F.col("updated_at")).alias("updated_at"),
    F.col("absolute_url").alias("url"),
    F.col("content").alias("description_raw"),
    F.lit(None).cast("double").alias("salary_min"),
    F.lit(None).cast("double").alias("salary_max"),
    "_source_file",
    "_ingest_ts",
)
