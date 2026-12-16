# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F

# COMMAND ----------

df = spark.read.parquet("/Volumes/workspace/h1b_bronze/raw/")
  

# COMMAND ----------

_source_file = F.col("_metadata.file_path")
fiscal_year = F.regexp_extract(F.col("_metadata.file_path"), r"fy(\d{4})", 1).cast("int")
fiscal_quarter = F.regexp_extract(F.col("_metadata.file_path"), r"q(\d{1})", 1).cast("int")
df = df.withColumns({
    "_source_file": _source_file,
    "fiscal_year": fiscal_year,
    "fiscal_quarter": fiscal_quarter
})

# COMMAND ----------

df.groupBy("fiscal_year", "fiscal_quarter").count().orderBy("fiscal_year", "fiscal_quarter").show()

# COMMAND ----------


df = df.withColumn("_ingest_ts", F.current_timestamp())
df.write.mode("overwrite").option("overwriteSchema", "true") \
      .saveAsTable("workspace.h1b_bronze.lca_filings_raw")
