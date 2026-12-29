# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
dbutils.widgets.text("candidate", "example")
dbutils.widgets.text("zip", "")
dbutils.widgets.text("soc_codes", "15-1243,15-2051")     # comma-separated
dbutils.widgets.text("radius_miles", "50")
dbutils.widgets.text("commute_miles", "100")
dbutils.widgets.text("exclude_types", "Staffing,IT Consulting") 

# COMMAND ----------

import re
CANDIDATE = dbutils.widgets.get("candidate")
HOME_ZIP = dbutils.widgets.get("zip").strip()
SOC_CODES = [s.strip() for s in dbutils.widgets.get("soc_codes").split(",") if s.strip()]
RADIUS = float(dbutils.widgets.get("radius_miles"))
COMMUTE = float(dbutils.widgets.get("commute_miles"))
EXCLUDE_TYPES = [s.strip().lower() for s in dbutils.widgets.get("exclude_types").split(",") if s.strip()]


# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------

assert HOME_ZIP, "Enter your ZIP code in the 'zip' parameter"
home = spark.table("workspace.h1b_silver.zip_geo").filter(F.col("zip") == HOME_ZIP).first()
assert home, f"ZIP {HOME_ZIP} not found in zip_geo"
HOME_LAT, HOME_LON, HOME_STATE = home["lat"], home["lon"], home["state"]
assert re.fullmatch(r"[A-Za-z0-9_-]+", CANDIDATE), "candidate: letters, digits, _ or - only"
assert COMMUTE >= RADIUS, "commute_miles should be at least radius_miles"

# COMMAND ----------

zip_geo = spark.table("workspace.h1b_silver.zip_geo")


# COMMAND ----------

silver = spark.table("workspace.h1b_silver.lca_filings")

# COMMAND ----------

LATEST_YEAR = 2026

def build_role_site(df):
    """Per company and worksite: FY-latest filings for the candidate's SOC codes."""
    role_rows = df.filter(
        (F.col("filing_fiscal_year") == LATEST_YEAR)
        & F.substring("soc_code", 1, 7).isin(SOC_CODES)
    )

    hires = F.coalesce(F.col("new_employment"), F.lit(0)) + F.coalesce(F.col("change_employer"), F.lit(0))

    role_sites = role_rows.groupBy("company_key", "worksite_postal_code", "worksite_city", "worksite_state").agg(
        F.count("*").alias("role_filings"),
        F.sum(hires).alias("role_hires"),
        F.bround(F.median(F.when(~F.col("wage_is_suspect"), F.col("wage_annual_from"))), 0).alias("role_median_wage"),
        F.max("decision_date").alias("last_filed"),
        F.sum(F.when(hires > 0, 1).otherwise(0)).alias("role_hiring_filings")
    )
    return role_sites


# COMMAND ----------

role_sites = build_role_site(silver)

# COMMAND ----------

zip_geo = zip_geo.dropDuplicates(["zip"])
sites = role_sites.join(
    zip_geo.select("zip", "lat", "lon"),
    role_sites["worksite_postal_code"] == zip_geo["zip"],
    "left",
).drop("zip")

# COMMAND ----------

EARTH_RADIUS_MILES = 3958.8
def haversine_miles(lat_col, lon_col, lat0, lon0):
    """Column expression: great-circle distance in miles from (lat0, lon0)."""
    lat1, lon1 = F.radians(lat_col), F.radians(lon_col)
    lat0r, lon0r = F.radians(F.lit(lat0)), F.radians(F.lit(lon0))
    a = (F.sin((lat1 - lat0r) / 2) ** 2
         + F.cos(lat0r) * F.cos(lat1) * F.sin((lon1 - lon0r) / 2) ** 2)
    return 2 * EARTH_RADIUS_MILES * F.asin(F.sqrt(a))

sites = sites.withColumn("distance_miles",
                         F.bround(haversine_miles(F.col("lat"), F.col("lon"), HOME_LAT, HOME_LON), 1))




# COMMAND ----------

w_co = Window.partitionBy("company_key")
w_near = w_co.orderBy(F.col("distance_miles").asc_nulls_last(), F.desc("role_filings"))
near = F.col("distance_miles") <= RADIUS
nearest = (sites
    .withColumns({
        "role_filings_total": F.sum("role_filings").over(w_co),
        "role_hires_total": F.sum("role_hires").over(w_co),
        "n_role_sites": F.count("*").over(w_co),
        "rn": F.row_number().over(w_near),
        "role_filings_near": F.sum(F.when(near,F.col("role_filings")).otherwise(0)).over(w_co),
        "role_hiring_filings_near": F.sum(F.when(near, F.col("role_hiring_filings")).otherwise(0)).over(w_co),
        "role_hiring_filings_total": F.sum("role_hiring_filings").over(w_co),
        "has_site_near":F.max(F.when(near, 1).otherwise(0)).over(w_co),
        "has_site_in_state": F.max(F.when(F.col("worksite_state") == HOME_STATE, 1).otherwise(0)).over(w_co),
    })
    .filter(F.col("rn") == 1)
    .drop("rn"))

# COMMAND ----------

nearest = nearest.withColumn("location_tier",
    F.when(F.col("has_site_near") == 1, "1 Near You")
     .when(F.col("distance_miles") <= COMMUTE, "2 Within commute range")
     .when(F.col("has_site_in_state") == 1, "3 Your State")
     .otherwise("4 Elsewhere in the US"))

# COMMAND ----------

sw = spark.table("workspace.h1b_gold.sponsors_with_hiring").select(
    "company_key", "company_name", "company_type", "sponsor_rank",
    "hiring_status", "hiring_share_latest", "transfers_in_latest","location_pattern")

watch = nearest.join(sw, "company_key", "left")

# COMMAND ----------

boards = spark.table("workspace.h1b_silver.ats_boards").select("company_key")
watch = watch.join(boards, "company_key", "left_anti")

# COMMAND ----------

hiring_company = watch.filter((F.col("hiring_status") == "Actively hiring") & (F.col("role_hires_total") > 0))

if EXCLUDE_TYPES:
    hiring_company = hiring_company.filter(~F.lower(F.col("company_type")).isin(EXCLUDE_TYPES))


# COMMAND ----------

TIER_SLOTS = {"1 Near You": 15, "2 Within commute range": 5, "3 Your State": 5}

w_tier = Window.partitionBy("location_tier").orderBy(
    F.desc("role_hiring_filings_near"), F.desc("role_filings_near"),
    F.col("distance_miles").asc_nulls_last(),
    F.desc("role_hiring_filings_total"), F.col("sponsor_rank").asc_nulls_last())

slots = F.create_map(*[F.lit(x) for kv in TIER_SLOTS.items() for x in kv])
top_hiring = (hiring_company
    .withColumn("tier_rank", F.row_number().over(w_tier))
    .filter(F.col("tier_rank") <= F.coalesce(F.try_element_at(slots, F.col("location_tier")), F.lit(0))))
top_hiring = top_hiring.withColumn(
    "watch_rank", F.row_number().over(Window.orderBy("location_tier", "tier_rank")))

# COMMAND ----------

display(top_hiring.orderBy("watch_rank").select("watch_rank","tier_rank", "company_name", "company_type", "location_tier",
                  F.initcap("worksite_city").alias("worksite_city"), "distance_miles",
                  "role_hiring_filings_near", "role_filings_near", "role_filings_total",
                  "role_median_wage", "hiring_status"))
display(top_hiring.groupBy("location_tier").count().orderBy("location_tier"))

# COMMAND ----------

top_hiring = top_hiring.withColumns({
    "candidate":F.lit(CANDIDATE),
    "run_date": F.current_date(),
})
(top_hiring.write.mode("overwrite")
    .option("replaceWhere", f"candidate = '{CANDIDATE}'")
    .option("mergeSchema", "true")
    .saveAsTable("workspace.h1b_gold.sponsors_to_watch"))

