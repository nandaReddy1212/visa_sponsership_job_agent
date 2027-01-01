# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
from pyspark.sql import functions as F

# COMMAND ----------

# The unified silver schema: both ATSs must produce exactly these columns, in this order
STD_COLUMNS = [
    "ats", "slug", "run_date", "source_job_id", "title",
    "location_raw", "all_locations", "department", "employment_type",
    "country", "workplace_type_raw", "posted_at", "updated_at",
    "url", "description_raw", "salary_min", "salary_max",
    "_source_file", "_ingest_ts",
]

# COMMAND ----------

def standardize_greenhouse(df):
    """Greenhouse bronze -> unified silver columns (one row per job)."""
    return df.select(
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
        F.coalesce(F.try_to_timestamp(F.col("first_published")),
        F.try_to_timestamp(F.col("updated_at"))).alias("posted_at"),
        F.try_to_timestamp(F.col("updated_at")).alias("updated_at"),
        F.col("absolute_url").alias("url"),
        F.col("content").alias("description_raw"),
        F.lit(None).cast("double").alias("salary_min"),
        F.lit(None).cast("double").alias("salary_max"),
        "_source_file",
        "_ingest_ts",
    )
gh_std = standardize_greenhouse(spark.table("workspace.h1b_bronze.greenhouse_jobs_raw"))
assert gh_std.columns == STD_COLUMNS, f"column mismatch: {gh_std.columns}"

# COMMAND ----------

def standardize_lever(df):
    """Lever bronze -> unified silver columns (one row per job)."""
    # Lever splits the description into parts: intro, a list of sections, closing text
    lists_text = F.concat_ws("\n\n",
        F.transform("lists", lambda s: F.concat_ws("\n", s["text"], s["content"])))
    description = F.concat_ws("\n\n", F.col("descriptionPlain"), lists_text, F.col("additionalPlain"))

    return df.select(
        F.lit("lever").alias("ats"),
        "slug",
        "run_date",
        F.col("id").alias("source_job_id"),
        F.col("text").alias("title"),
        F.col("categories.location").alias("location_raw"),
        F.col("categories.allLocations").alias("all_locations"),
        F.coalesce(F.col("categories.department"), F.col("categories.team")).alias("department"),
        F.col("categories.commitment").alias("employment_type"),
        F.col("country").alias("country"),
        F.col("workplaceType").alias("workplace_type_raw"),
        F.timestamp_millis(F.col("createdAt")).alias("posted_at"),
        F.lit(None).cast("timestamp").alias("updated_at"),
        F.col("hostedUrl").alias("url"),
        description.alias("description_raw"),
        F.col("salaryRange.min").alias("salary_min"),
        F.col("salaryRange.max").alias("salary_max"),
        "_source_file",
        "_ingest_ts",
    )


lever_std = standardize_lever(spark.table("workspace.h1b_bronze.lever_jobs_raw"))
assert lever_std.columns == STD_COLUMNS, f"column mismatch: {lever_std.columns}"

# COMMAND ----------

jobs = gh_std.unionByName(lever_std)

# COMMAND ----------

ENTITIES = {"&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&#x27;": "'", "&nbsp;": " "}
def _unescape(c):
    """Decode the common HTML entities; &amp; last, so '&amp;lt;' becomes the text '&lt;'."""
    for ent, ch in ENTITIES.items():
        c = F.regexp_replace(c, ent, ch)
    return F.regexp_replace(c, "&amp;", "&")

def html_to_text(c):
    """Column -> Column: escaped HTML -> plain text with paragraph breaks."""
    c = _unescape(c)                                                     # Greenhouse: &lt;p&gt; -> <p>
    c = F.regexp_replace(c, r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|ul|ol)>", "\n")   # block ends -> line breaks
    c = F.regexp_replace(c, r"<[^>]+>", "")                              # remove all remaining tags
    c = _unescape(c)                                                     # entities that were inside the text
    c = F.regexp_replace(c, r"[ \t]+", " ")                              # collapse spaces
    c = F.regexp_replace(c, r"\n\s*\n+", "\n\n")                         # collapse blank lines
    return F.nullif(F.trim(c), F.lit(""))



# COMMAND ----------

jobs = jobs.withColumns({
    "job_uid": F.concat_ws(":", F.col("ats"), F.col("slug"), F.col("source_job_id")),
    "description_text": html_to_text(F.col("description_raw"))
})
jobs = jobs.withColumn("description_chars", F.length("description_text"))


# COMMAND ----------

jobs.groupBy("ats").agg(F.median("description_chars"), F.sum(F.col("description_text").isNull().cast("int"))).show()
jobs.select("description_text").filter(F.col("ats") == "greenhouse").show(1, truncate=1000)

# COMMAND ----------

jobs.count()
jobs.select("job_uid").distinct().count()

# COMMAND ----------


