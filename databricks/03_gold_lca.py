# Databricks notebook source
# /// script
# [tool.databricks.environment]
# base_environment = "databricks_ai_v6"
# environment_version = "6"
# ///
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import re

# COMMAND ----------

df = spark.table("workspace.h1b_silver.lca_filings")

# COMMAND ----------

def _mode_by_key(df, col):
    """Most common non-null value of col per company_key."""
    df = (df.filter(F.col(col).isNotNull())
            .groupBy("company_key", col).count()
            .withColumn("rn", F.row_number().over(Window.partitionBy("company_key").orderBy(F.col("count").desc(), col)))
            .filter(F.col("rn") == 1)
            .select("company_key", col))
    return df

# COMMAND ----------

LABEL_RULES = {
    "consulting_naics": r"^(541511|541512|541519|5416)",
    "staffing_naics":   r"^5613",
    "edu_naics":        r"^6113",
    "research_naics":   r"^5417",
    "professional_naics": r"^(5416|5412)"   # management consulting, accounting
}
MIN_SECONDARY_CONSULT = 0.30
MIN_DEPENDENT_CONSULT = 0.50
MIN_SECONDARY_PLACEMENT = 0.50

# COMMAND ----------

def build_company_profile(df):
    prof = df.groupBy("company_key").agg(
        F.first(F.col("company_name")).alias("company_name"),
        F.count("*").alias("filings"),
        F.sum(F.col("total_worker_positions")).alias("workers"),
        F.avg(F.col("secondary_entity").cast("int")).alias("pct_secondary"),
        F.avg(F.col("h_1b_dependent").cast("int")).alias("pct_h1b_dependent"),
        F.coalesce(F.bool_or(F.col("willful_violator")), F.lit(False)).alias("willful_violator")
    )
    prof = prof.join(_mode_by_key(df, "naics_code"), "company_key", "left")
    naics = F.coalesce(F.col("naics_code"), F.lit(""))
    sec = F.coalesce(F.col("pct_secondary"), F.lit(0))
    dep = F.coalesce(F.col("pct_h1b_dependent"), F.lit(0))
    is_consult_naics = naics.rlike(LABEL_RULES["consulting_naics"])

    
    prof = prof.withColumn(
        "company_type", F.when(naics.rlike(LABEL_RULES["staffing_naics"]),"Staffing")
                         .when(is_consult_naics & ((sec >= MIN_SECONDARY_CONSULT) | (dep >= MIN_DEPENDENT_CONSULT)), "IT Consulting")
                         .when(sec >= MIN_SECONDARY_PLACEMENT,"Client placement")
                         .when(naics.rlike(LABEL_RULES["professional_naics"]), "Professional services")
                         .when(naics.rlike(LABEL_RULES["edu_naics"]), "University (likely cap-exempt)")
                         .when(naics.rlike(LABEL_RULES["research_naics"]), "Research")
                         .otherwise("Direct employer"))
    
    return prof

gold = build_company_profile(df)
gold.write.mode("overwrite").option("overwriteSchema","true").saveAsTable("workspace.h1b_gold.company_profile")


# COMMAND ----------


MIN_FILINGS_TO_RANK = 5
DISTRIBUTED_MIN_STATES = 5
DISTRIBUTED_MIN_OUTSIDE = 0.60
SCORE_WEIGHTS = {"volume": 0.6, "wage": 0.4}
PLACEMENT_TYPES = {"IT Consulting", "Client placement", "Staffing"}

def add_location_and_wage_stats(df, prof):
    state_counts = (df.filter(F.col("worksite_state").isNotNull())
                    .groupBy("company_key", "worksite_state")
                    .count().withColumnRenamed("count", "state_count"))

    state_stats = state_counts.groupBy("company_key").agg(
    F.count("*").alias("n_worksite_states"),
    F.bround(1 - F.max("state_count") / F.sum("state_count"), 3).alias("pct_outside_top_state"),
)
    top_state = _mode_by_key(df, "worksite_state").withColumnRenamed("worksite_state", "top_state")

    ok = df.filter(~F.col("wage_is_suspect"))
    wage_stats  = ok.groupBy("company_key").agg(F.bround(F.median(F.col("wage_annual_from")),3).alias("median_wage_annual"),
            F.bround(F.median(F.col("wage_to_pw_ratio")),3).alias("median_wage_to_pw"))
    level_3_4 = F.coalesce(F.col("pw_wage_level").isin("III", "IV"), F.lit(False)).cast("int")
    row_stats = df.groupBy("company_key").agg(
        F.bround(F.avg(level_3_4), 3).alias("pct_level_3_4"),
        F.max("decision_date").alias("last_decision_date"),
    )

    prof = (prof.join(state_stats, "company_key", "left")
                .join(top_state, "company_key", "left")
                .join(wage_stats, "company_key", "left")
                .join(row_stats, "company_key", "left"))
    distributed = (F.col("n_worksite_states") >= DISTRIBUTED_MIN_STATES) & \
              (F.col("pct_outside_top_state") >= DISTRIBUTED_MIN_OUTSIDE)
    prof = prof.withColumn("location_pattern", F.when(distributed & F.col("company_type").isin(*PLACEMENT_TYPES),"Distributed (client sites)").when(distributed, "Distributed").otherwise("Concentrated"))
    return prof
prof = add_location_and_wage_stats(df, build_company_profile(df))

# COMMAND ----------

def pct_rank_avg(col_name):
    """Same as pandas Series.rank(pct=True): average rank for ties / count of non-null values."""
    c = F.col(col_name)
    w_order = Window.orderBy(c.asc_nulls_last())    # nulls last, so they don't shift ranks
    w_ties = Window.partitionBy(c)                   # all rows with the same value
    w_all = Window.partitionBy()                     # the whole table

    first_rank = F.rank().over(w_order)              # lowest rank in the tie group
    n_ties = F.count("*").over(w_ties)               # how many share this value
    avg_rank = first_rank + (n_ties - 1) / 2         # middle of the tie group
    n = F.count(c).over(w_all)                       # count(col) skips nulls, like pandas

    return F.when(c.isNotNull(), avg_rank / n)       # null stays null

# COMMAND ----------

import math

def rank_sponsors(prof):
    ranked = prof.filter((F.col("filings") >= MIN_FILINGS_TO_RANK) & ~F.coalesce(F.col("willful_violator"), F.lit(False)))
    max_f = ranked.agg(F.max(F.col('filings'))).first()[0]
    volume_score = F.log1p(F.col("filings"))/math.log1p(max_f)
    wage_score = F.coalesce(pct_rank_avg("median_wage_to_pw"), F.lit(0))
    sponsor_score = F.bround(100 * (SCORE_WEIGHTS["volume"] * F.col("volume_score")
                               + SCORE_WEIGHTS["wage"] * F.col("wage_score")),1)
    sponsor_rank = F.rank().over(Window.orderBy(F.col("sponsor_score").desc()))
    distribution_score = F.bround(100 * pct_rank_avg("pct_outside_top_state"), 1)
    ranked = ranked.withColumns({
        "volume_score": volume_score,
        "wage_score": wage_score,
        "distribution_score": distribution_score
    })
    ranked = ranked.withColumn("sponsor_score",  sponsor_score)
    ranked = ranked.withColumn("sponsor_rank" , sponsor_rank)
    return ranked
prof = add_location_and_wage_stats(df, build_company_profile(df))
ranked = rank_sponsors(prof)



# COMMAND ----------

score_cols = ["company_key", "volume_score", "wage_score", "sponsor_score",
              "sponsor_rank", "distribution_score"]
sponsors = prof.join(ranked.select(score_cols), "company_key", "left")
(sponsors.write.mode("overwrite").option("overwriteSchema", "true")
         .saveAsTable("workspace.h1b_gold.sponsors"))
