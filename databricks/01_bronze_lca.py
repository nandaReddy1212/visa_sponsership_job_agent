# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F

# COMMAND ----------

df = spark.read.parquet("/Volumes/workspace/h1b_bronze/raw/lca_raw.parquet")
print(df.count())
df.printSchema()   

# COMMAND ----------


df = df.withColumn("_source_file", F.lit("lca_raw.parquet")).withColumn("_ingest_ts", F.current_timestamp())
df.write.mode("overwrite").format("delta").saveAsTable("workspace.h1b_bronze.lca_filings_raw")