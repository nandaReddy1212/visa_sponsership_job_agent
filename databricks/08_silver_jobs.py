# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "pycountry",
# ]
# ///
# MAGIC %pip install pycountry

# COMMAND ----------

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
def clean_text(c):
    """Column -> Column: normalize full-width commas and non-breaking spaces, collapse whitespace."""
    c = F.regexp_replace(c, "，", ",")
    c = F.regexp_replace(c, "\u00a0", " ")
    c = F.regexp_replace(c, r"\s+", " ")
    return F.nullif(F.trim(c), F.lit(""))

jobs = jobs.withColumns({
    "location_raw": clean_text(F.col("location_raw")),
    "all_locations": F.transform("all_locations", clean_text)
})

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

loc_text = F.concat_ws(" ",
    F.col("location_raw"),
    F.col("title"),
    F.array_join(F.col("all_locations"), " "))

is_hybrid = loc_text.rlike(r"(?i)\bhybrid\b")
is_remote = loc_text.rlike(r"(?i)\b(remote|anywhere|distributed|work from home|wfh)\b")
LEVER_WORKPLACE = {"remote": "remote", "hybrid": "hybrid", "on-site": "onsite", "onsite": "onsite"}
lever_map = F.create_map(*[F.lit(x) for kv in LEVER_WORKPLACE.items() for x in kv])
lever_wp = F.try_element_at(lever_map, F.lower(F.col("workplace_type_raw")))
jobs = jobs.withColumn("workplace_type",
     F.coalesce(lever_wp,
     F.when(is_remote, "remote")
     .when(is_hybrid, "hybrid")
     .otherwise("unknown")))

# COMMAND ----------

import re, yaml, pycountry
PARSE = yaml.safe_load(open("../config/ats_boards.yml"))["parse"]
US_STATES = ("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO "
             "MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC").split()

US_STATE_NAMES = [
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire",
    "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio",
    "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
    "Wisconsin", "Wyoming",
]
CA_PROVINCES = "AB BC MB NB NL NS NT NU ON PE QC SK YT".split()

def word_list(words):
    return r"\b(" + "|".join(map(re.escape, words)) + r")\b"

COUNTRY_NAMES = sorted({name
                        for c in pycountry.countries if c.alpha_2 not in {"US", "UM"}
                        for name in (c.name, getattr(c, "common_name", None)) if name})

US_PAT = (r"\b(United States|USA|U\.S\.A?\.?|US|D\.C\.)"
          r"|[,;\-]\s*(" + "|".join(US_STATES) + r")\b"
          r"|\b(" + "|".join(US_STATE_NAMES) + r")\b")
US_CITIES_PAT = "(?i)" + word_list(PARSE["us_cities"])
NON_US_PAT = "(?i)" + word_list(COUNTRY_NAMES + PARSE["non_us_markers"])
CA_PROVINCE_PAT = r"[,;\-]\s*(" + "|".join(CA_PROVINCES) + r")\b"

loc_only = F.concat_ws(" ", F.col("location_raw"), F.array_join(F.col("all_locations"), " "))
jobs = jobs.withColumn(
    "is_us", 
    F.when(F.col("country").isNotNull(), F.upper(F.col("country")).isin("US", "USA"))
     .when(loc_only.rlike(US_PAT) | loc_only.rlike(US_CITIES_PAT), True)
     .when(loc_only.rlike(NON_US_PAT) | loc_only.rlike(CA_PROVINCE_PAT), False)
)





# COMMAND ----------

jobs.groupBy("ats", "is_us").count().orderBy("ats", "is_us").show()
jobs.filter(F.col("is_us").isNull()).groupBy("location_raw").count().orderBy(F.desc("count")).show(15, truncate=False)

# COMMAND ----------

GENERIC_LOCATIONS = ["remote", "hybrid", "in-office", "distributed", "anywhere"]
loc = F.col("location_raw")
is_generic = F.lower(loc).isin(GENERIC_LOCATIONS) 
offices = F.nullif(F.array_join(F.slice(F.col("all_locations"), 1,3),", "), F.lit(""))
office_loc = F.concat_ws(" · ", loc, offices)
jobs = jobs.withColumn("location_display", F.when(loc.isNotNull() & (~is_generic), loc)
                        .when(loc.isNotNull() & offices.isNotNull() & (F.lower(loc) != F.lower(offices)), office_loc)
                        .otherwise(F.coalesce(loc, offices)))
jobs.filter(F.lower("location_raw").isin(GENERIC_LOCATIONS)) \
    .select("location_raw", "all_locations", "location_display").show(10, truncate=False)

# COMMAND ----------


