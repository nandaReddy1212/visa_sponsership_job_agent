# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

# COMMAND ----------

lever_df = spark.read.json("/Volumes/workspace/h1b_bronze/jobs_raw/*/lever/*.json")

# COMMAND ----------

path = F.col("_metadata.file_path")
lever_df = lever_df.withColumns({
    "_source_file": path,
    "run_date": F.to_date(F.regexp_extract(path, r"jobs_raw/([^/]+)/", 1)),
    "slug": F.regexp_extract(path, r"/([^/]+)\.json$", 1)
})

# COMMAND ----------

lever_df = lever_df.withColumn("_ingest_ts", F.current_timestamp())
lever_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("workspace.h1b_bronze.lever_jobs_raw")
