# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

# COMMAND ----------

df = spark.table("workspace.h1b_silver.lca_filings")


# COMMAND ----------

TREND_YEARS = (2024, 2026)
EXT_COLS = ["continued_employment", "change_previous_employment", "amended_petition"]

def hiring_by_year(df):
    """One row per company per filing year: hiring vs. extension positions."""
    ext = sum(F.coalesce(F.col(c), F.lit(0)) for c in EXT_COLS)

    yearly = (df.filter(F.col("filing_fiscal_year").between(*TREND_YEARS))
                .groupBy("company_key", "filing_fiscal_year")
                .agg(
                    F.coalesce(F.sum("new_employment"), F.lit(0)).alias("new_hires"),
                    F.coalesce(F.sum("change_employer"), F.lit(0)).alias("transfers_in"),
                    F.sum(ext).alias("extensions"),
                    F.coalesce(F.sum("new_concurrent_employment"), F.lit(0)).alias("concurrent"),
                    F.sum("total_worker_positions").alias("workers"),
                ))

    hiring = F.col("new_hires") + F.col("transfers_in")
    positions = hiring + F.col("extensions") + F.col("concurrent")

    yearly = yearly.withColumns({
        "positions": positions,
        "hiring_share": F.bround(F.try_divide(hiring, positions), 3),
    })
    return yearly


# COMMAND ----------

HIRING_MIN_ACTIVE = 0.30       # share >= this -> Actively hiring
HIRING_MIN_LIMITED = 0.10      # share >= this -> Limited hiring, below -> Extensions only
HIRING_MIN_POSITIONS = 10      # fewer positions in the latest year -> too few to judge
LATEST_YEAR = TREND_YEARS[1]   # 2026

def build_hiring_status(by_year):
    """One row per company: latest-year hiring share, 3-year share, trend and a hiring_status label."""
    yr = "filing_fiscal_year"
    # 1. Summarize each company's years into one row
     # 1. Summarize each company's years into one row
    status = by_year.groupBy("company_key").agg(
        F.count("*").alias("years_filed"),
        F.min(yr).alias("first_year"),
        F.max(yr).alias("latest_year"),
        F.min_by("hiring_share", yr).alias("hiring_share_first"),     # share in the earliest year
        F.max_by("hiring_share", yr).alias("hiring_share_latest"),    # share in the latest year
        F.max_by("positions", yr).alias("positions_latest"),
        F.max_by("new_hires", yr).alias("new_hires_latest"),
        F.max_by("transfers_in", yr).alias("transfers_in_latest"),
        F.sum("positions").alias("positions_total"),
        F.sum(F.col("new_hires") + F.col("transfers_in")).alias("hiring_total"),
    )

    # 2. Derived columns and the label
    share = F.col("hiring_share_latest")
    status = status.withColumns({
        "hiring_share_3yr": F.bround(F.try_divide(F.col("hiring_total"), F.col("positions_total")), 3),
        "hiring_share_change": F.when(F.col("years_filed") > 1,
                                      F.bround(share - F.col("hiring_share_first"), 3)),
        "hiring_status": (F.when(F.col("latest_year") < LATEST_YEAR, "No recent filings")
                           .when(F.col("positions_latest") < HIRING_MIN_POSITIONS, "Too few filings")
                           .when(share < HIRING_MIN_LIMITED, "Extensions only")
                           .when(share < HIRING_MIN_ACTIVE, "Limited hiring (mostly extensions)")
                           .otherwise("Actively hiring")),
    })
    return status




# COMMAND ----------

by_year = hiring_by_year(df)
status = build_hiring_status(by_year)

status.groupBy("hiring_status").count().orderBy(F.desc("count")).show(truncate=False)

status.filter(F.col("company_key").isin("941687665", "560906609")).show(truncate=False)

# COMMAND ----------

by_year.write.mode("overwrite").option("overwriteSchema", "true") \
       .saveAsTable("workspace.h1b_gold.company_hiring_by_year")
status.write.mode("overwrite").option("overwriteSchema", "true") \
      .saveAsTable("workspace.h1b_gold.company_hiring_status")
