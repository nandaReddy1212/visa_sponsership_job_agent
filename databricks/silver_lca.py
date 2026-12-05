from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StringType

KEEP_VISA = {"H-1B"}
KEEP_STATUS = {"Certified", "Certified - Withdrawn"}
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

silver = standardize_types(filter_rows(bronze))
silver.write.mode("overwrite").saveAsTable("workspace.h1b_silver.lca_filings")





     
   



