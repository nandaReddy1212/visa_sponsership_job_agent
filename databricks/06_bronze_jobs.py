# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

# COMMAND ----------

greenhouse_df = spark.read.json("/Volumes/workspace/h1b_bronze/jobs_raw/*/greenhouse/*.json")

# COMMAND ----------

path = F.col("_metadata.file_path")
greenhouse_df = greenhouse_df.withColumns(
    {
        "_source_file": path,
        "run_date": F.to_date(F.regexp_extract(path, r"jobs_raw/([^/]+)/", 1)),
        "slug": F.regexp_extract(path, r"/([^/]+)\.json$", 1)
    }
)

# COMMAND ----------

gh_jobs = greenhouse_df.select("run_date", "slug", "_source_file", F.explode("jobs").alias("job")) \
                        .select("run_date", "slug", "_source_file", "job.*")

# COMMAND ----------

gh_jobs = gh_jobs.withColumn("_ingest_ts", F.current_timestamp())
gh_jobs.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable("workspace.h1b_bronze.greenhouse_jobs_raw")
