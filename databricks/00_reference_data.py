# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

# COMMAND ----------

GEONAMES_COLS = ["country", "zip", "city", "state_name", "state", "county", "county_code",
                 "community", "community_code", "lat", "lon", "accuracy"]
zip_geo = (spark.read.csv("/Volumes/workspace/h1b_silver/reference/US.txt", sep="\t", header=False)
                .toDF(*GEONAMES_COLS)
                .select("zip", "city", "state",
                        F.col("lat").cast("double").alias("lat"),
                        F.col("lon").cast("double").alias("lon")))

zip_geo.write.mode("overwrite").option("overwriteSchema", "true") \
       .saveAsTable("workspace.h1b_silver.zip_geo")

# COMMAND ----------

ats_df = spark.read.parquet("/Volumes/workspace/h1b_silver/reference/ats_boards.parquet")
ats_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("workspace.h1b_silver.ats_boards")
