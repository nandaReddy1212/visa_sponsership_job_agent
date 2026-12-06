from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StringType
import re

KEEP_VISA = {"H-1B"}
KEEP_STATUS = {"Certified", "Certified - Withdrawn"}
SUFFIXES = r"(LLC|L L C|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|LP|LLP|PLLC|PC|PA|NA|USA|US)"
BAD_FEINS = {d * 9 for d in "0123456789"}      
bronze = spark.table("workspace.h1b_bronze.lca_filings_raw")


def filter_rows(df):
    """
    Filter the DataFrame to keep only rows with H-1B certified filings. 

    Parameters:
    df (pyspark.sql.dataframe): The input DataFrame containing LCA data.
    """
    
    counts = {"raw": df.count()} 
    df = df.filter(F.trim(F.col("VISA_CLASS")).isin(KEEP_VISA))
    counts["h1b_only"] =  df.count()
    df = df.filter(F.trim(F.col("CASE_STATUS")).isin(KEEP_STATUS))
    counts["certified"] =  df.count()
    w = Window.partitionBy(F.col("CASE_NUMBER")).orderBy(F.col("DECISION_DATE").desc())
    df = df.withColumn("rk", F.row_number().over(w))
    df = df.filter(F.col("rk") == 1).drop("rk")
    counts["deduped"] =  df.count()

    for k, v in counts.items():
        print(f"{k:>10}: {v:,}")
    return df


BOOL_COLS = ["FULL_TIME_POSITION", "H_1B_DEPENDENT", "SECONDARY_ENTITY", "WILLFUL_VIOLATOR"]
DATE_COLS = ["RECEIVED_DATE", "DECISION_DATE", "BEGIN_DATE", "END_DATE"]
INT_COLS = ["TOTAL_WORKER_POSITIONS", "NEW_EMPLOYMENT", "CONTINUED_EMPLOYMENT",
            "CHANGE_EMPLOYER", "TOTAL_WORKSITE_LOCATIONS","CHANGE_PREVIOUS_EMPLOYMENT", 
            "AMENDED_PETITION", "NEW_CONCURRENT_EMPLOYMENT"]
FLOAT_COLS = ["WAGE_RATE_OF_PAY_FROM", "WAGE_RATE_OF_PAY_TO", "PREVAILING_WAGE"]
STATE_COLS = ["EMPLOYER_STATE", "WORKSITE_STATE"]
ANNUAL_MULTIPLIER = {"Year": 1, "Month": 12, "Bi-Weekly": 26, "Week": 52, "Hour": 2080}
WAGE_MIN, WAGE_MAX = 30_000, 1_000_000


def null_counts(df):
     """Return {column_name: number_of_nulls} for every column."""
     cols = df.columns
     row = df.select([F.sum(F.col(col).isNull().try_cast("int")).alias(col) for col in cols]).first()
     return row.asDict()
 

def _digits_only(c):
    """Column -> Column: drop a trailing '.0', then remove every non-digit."""
    return F.regexp_replace(F.regexp_replace(c, r"\.0$", ""), r"\D", "")

def _clean_zip(c):
    """'02139-1234' -> '02139', '2139' -> '02139'."""
    base = F.split(c,"-").getItem(0)
    return F.lpad(_digits_only(base),5, "0")

def standardize_types(df):
    string_cols = [field.name for field in df.schema.fields if isinstance(field.dataType, StringType)]
    df = df.withColumns({col: F.nullif(F.trim(F.col(col)), F.lit("")) for col in string_cols})
    before = null_counts(df)
    df = df.withColumns({col: F.col(col).try_cast("boolean") for col in BOOL_COLS })
    df = df.withColumns({col: F.col(col).try_cast("date") for col in DATE_COLS})
    df = df.withColumns({col: F.col(col).try_cast("int") for col in INT_COLS})
    df = df.withColumns({col: F.regexp_replace(F.col(col), "[$,]", "").try_cast("double") for col in FLOAT_COLS})
    fein = _digits_only(F.col("EMPLOYER_FEIN"))

    df = df.withColumns({
    "EMPLOYER_FEIN": F.when(F.length(fein) < 9, F.lpad(fein, 9, "0")).otherwise(fein),
    "NAICS_CODE": _digits_only(F.col("NAICS_CODE")),
    **{c: _clean_zip(F.col(c)) for c in ["EMPLOYER_POSTAL_CODE", "WORKSITE_POSTAL_CODE"] if c in df.columns},
    **{c: F.upper(F.col(c)) for c in STATE_COLS}})

    after = null_counts(df)
    failed = {c: after[c] - before[c] for c in after if after[c] - before[c] > 0}
    print("values that failed to convert:", failed or "none")
    return df

# silver = standardize_types(filter_rows(bronze))

def annualize_wages(df):
    """Add annualized wage columns, a unit-correction flag and a suspect-wage flag."""

    # 1. Corrected units: a wage of at least $30k must really be a yearly wage
    wage_unit = F.when(F.col("WAGE_RATE_OF_PAY_FROM") >= WAGE_MIN, "Year").otherwise(F.col("WAGE_UNIT_OF_PAY"))
    pw_unit = F.when(F.col("PREVAILING_WAGE") >= WAGE_MIN, "Year").otherwise(F.col("PW_UNIT_OF_PAY"))

    # 2. Multipliers: look up each unit in the map (unknown unit -> null)
    mult_map = F.create_map(*[F.lit(x) for kv in ANNUAL_MULTIPLIER.items() for x in kv])
    wage_mult = F.try_element_at(mult_map, wage_unit)
    pw_mult = F.try_element_at(mult_map, pw_unit)

    # 3. Report units that aren't in ANNUAL_MULTIPLIER
    unknown = set()
    for c in ["WAGE_UNIT_OF_PAY", "PW_UNIT_OF_PAY"]:
        rows = (df.filter(F.col(c).isNotNull() & ~F.col(c).isin(list(ANNUAL_MULTIPLIER)))
                  .select(c).distinct().collect())
        unknown |= {r[c] for r in rows}
    if unknown:
        print("unmapped pay units:", unknown)

    # 4. Annual wages (expressions, built on the variables above)
    wage_annual_from = F.bround(F.col("WAGE_RATE_OF_PAY_FROM") * wage_mult, 2)
    wage_annual_to = F.bround(F.col("WAGE_RATE_OF_PAY_TO") * wage_mult, 2)
    pw_annual = F.bround(F.col("PREVAILING_WAGE") * pw_mult, 2)

    # 5. Add all new columns in one step
    df = df.withColumns({
        "wage_unit_corrected": ~wage_unit.eqNullSafe(F.col("WAGE_UNIT_OF_PAY")),
        "wage_annual_from": wage_annual_from,
        "wage_annual_to": wage_annual_to,
        "pw_annual": pw_annual,
        "wage_to_pw_ratio": F.bround(F.try_divide(wage_annual_from, pw_annual), 3),
        "wage_is_suspect": ~F.coalesce(wage_annual_from.between(WAGE_MIN, WAGE_MAX), F.lit(False)),
    })

    # 6. Print how many wages look suspicious
    stats = df.agg(
        F.sum(F.col("wage_is_suspect").cast("int")).alias("n"),
        F.avg(F.col("wage_is_suspect").cast("int")).alias("pct"),
    ).first()
    print(f"\nsuspect wages: {stats['n']:,} ({stats['pct']:.2%})")

    return df

silver = annualize_wages(standardize_types(filter_rows(bronze)))
silver = silver.toDF(*[c.lower() for c in silver.columns])
silver.write.mode("overwrite").option("overwriteSchema","true").saveAsTable("workspace.h1b_silver.lca_filings")


def normalize_name(c):
    """Remove common suffixes and punctuation."""
    out = F.upper(c)
    out = F.regexp_replace(out,r"^THE\s+", "")
    out = F.regexp_replace(out, "&", " AND ")
    out = F.regexp_replace(out, r"[^A-Z0-9]", " ",)
    out = F.regexp_replace(out, r"\s+", " ")
    out = F.trim(out)
    out = F.regexp_replace(out, r"\s+(F K A|FKA|FORMERLY|D B A|DBA|A K A|AKA)\b.*$", "")
    out = F.trim(out)
    for _ in range(3):
        out = F.regexp_replace(out, rf"\s+{SUFFIXES}$", "")
        out = F.trim(out)
    return out

UMBRELLA_MIN_NAMES = 5

def build_company_key(df):
    """Add employer_name_norm, company_key and company_name (display name)."""

    # 1. Normalized name as a real column (the window below needs it)
    df = df.withColumn("employer_name_norm", normalize_name(F.col("employer_name")))

    # 2. Expressions for the key rules
    fein = F.col("employer_fein")
    norm = F.col("employer_name_norm")
    bad_fein = fein.isin(BAD_FEINS)

    w = Window.partitionBy("employer_fein")
    names_per_fein = F.size(F.collect_set("employer_name_norm").over(w))
    umbrella = names_per_fein > UMBRELLA_MIN_NAMES

    # 3. Key: umbrella first (as in pandas, where mask overwrote), then bad FEIN, then FEIN
    df = df.withColumns({
        "company_key": (F.when(umbrella, F.concat(fein, F.lit("|"), norm))
                         .when(bad_fein, F.concat(F.lit("Name:"), norm))
                         .otherwise(fein)),
        "is_umbrella": umbrella,          # helper column, used only for the print
    })

    n_umbrella = df.filter("is_umbrella").select("employer_fein").distinct().count()
    n_bad = df.filter(bad_fein).count()
    print(f"umbrella FEINs split by name: {n_umbrella:,}")
    print(f"placeholder FEINs -> name key: {n_bad:,}")
    df = df.drop("is_umbrella")

    # 4. Display name: most common original spelling per key
    rank_w = Window.partitionBy("company_key").orderBy(F.col("count").desc(), "employer_name")
    display = (df.groupBy("company_key", "employer_name").count()
                 .withColumn("rn", F.row_number().over(rank_w))
                 .filter(F.col("rn") == 1)
                 .select("company_key", F.col("employer_name").alias("company_name")))

    df = df.join(display, "company_key", "left")
    return df

silver = build_company_key(annualize_wages(standardize_types(filter_rows(bronze))))
silver = silver.toDF(*[c.lower() for c in silver.columns])
silver.write.mode("overwrite").option("overwriteSchema","true").saveAsTable("workspace.h1b_silver.lca_filings")


# silver.createOrReplaceTempView("silver_check")
