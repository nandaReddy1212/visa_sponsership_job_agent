# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
dbutils.widgets.text("candidate", "example")
dbutils.widgets.text("zip", "")
dbutils.widgets.text("soc_codes", "15-1243,15-2051")     # comma-separated
dbutils.widgets.text("radius_miles", "50")
dbutils.widgets.text("exclude_types", "") 

# COMMAND ----------

import re
CANDIDATE = dbutils.widgets.get("candidate")
HOME_ZIP = dbutils.widgets.get("zip").strip()
SOC_CODES = [s.strip() for s in dbutils.widgets.get("soc_codes").split(",") if s.strip()]
RADIUS = float(dbutils.widgets.get("radius_miles"))
STAFFING_CONSULTINGS = [re.sub(r"\s+", "_", s).lower() for s in dbutils.widgets.get("exclude_types").split(",") if s.strip()]

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

# COMMAND ----------

assert HOME_ZIP, "Enter your ZIP code in the 'zip' parameter"
home = spark.table("workspace.h1b_silver.zip_geo").filter(F.col("zip") == HOME_ZIP).first()
assert home, f"ZIP {HOME_ZIP} not found in zip_geo"
HOME_LAT, HOME_LON, HOME_STATE = home["lat"], home["lon"], home["state"]
print(CANDIDATE, HOME_ZIP, HOME_STATE, SOC_CODES, RADIUS)

# COMMAND ----------

ats_df = spark.table("workspace.h1b_silver.ats_boards")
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
    print(f"{role_rows.count():,} filings for SOC {SOC_CODES} in FY{LATEST_YEAR}")

    hires = F.coalesce(F.col("new_employment"), F.lit(0)) + F.coalesce(F.col("change_employer"), F.lit(0))

    role_sites = role_rows.groupBy("company_key", "worksite_postal_code", "worksite_city", "worksite_state").agg(
        F.count("*").alias("role_filings"),
        F.sum(hires).alias("role_hires"),
        F.bround(F.median(F.when(~F.col("wage_is_suspect"), F.col("wage_annual_from"))), 0).alias("role_median_wage"),
        F.max("decision_date").alias("last_filed"),
    )
    return role_sites


# COMMAND ----------

role_sites = build_role_site(silver)
print(role_sites.count(), role_sites.select("company_key").distinct().count())
role_sites.filter(F.col("worksite_state") == HOME_STATE).orderBy(F.desc("role_filings")).show(10, truncate=False)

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

nearest = (sites
    .withColumns({
        "role_filings_total": F.sum("role_filings").over(w_co),
        "role_hires_total": F.sum("role_hires").over(w_co),
        "n_role_sites": F.count("*").over(w_co),
        "rn": F.row_number().over(w_near),
    })
    .filter(F.col("rn") == 1)
    .drop("rn"))

# COMMAND ----------

nearest = nearest.withColumn("location_tier",
                             F.when(F.col("distance_miles") <=RADIUS, "1 NearYou")
                             .when(F.col("worksite_state") == HOME_STATE, "2 Your State")
                             .otherwise("3 Elsewhere in the US"))

# COMMAND ----------

sw = spark.table("workspace.h1b_gold.sponsors_with_hiring").select(
    "company_key", "company_name", "company_type", "sponsor_rank",
    "hiring_status", "hiring_share_latest", "transfers_in_latest")

watch = nearest.join(sw, "company_key", "left")

# COMMAND ----------

boards = spark.table("workspace.h1b_silver.ats_boards").select("company_key")
watch = watch.join(boards, "company_key", "left_anti")

# COMMAND ----------

hiring_company = watch.filter((F.col("hiring_status") == "Actively hiring") & (F.col("role_hires_total") > 0))

# COMMAND ----------

w_hires = Window.orderBy(F.col("location_tier"), F.desc("role_hires_total"), F.col("sponsor_rank").asc_nulls_last())
hiring_company = hiring_company.withColumn("watch_rank", F.row_number().over(w_hires))
top_hiring = hiring_company.filter(F.col("watch_rank") <= 25)

# COMMAND ----------

top_hiring.select("watch_rank", "company_name", "company_type", "location_tier", "worksite_city",
           "distance_miles", "role_filings_total", "role_hires_total", "role_median_wage",
           "hiring_status").show(25, truncate=False)

# COMMAND ----------

top_hiring = top_hiring.withColumns({
    "candidate":F.lit(CANDIDATE),
    "run_date": F.current_date(),
})
(top_hiring.write.mode("overwrite")
    .option("replaceWhere", f"candidate = '{CANDIDATE}'")
    .saveAsTable("workspace.h1b_gold.sponsors_to_watch"))

