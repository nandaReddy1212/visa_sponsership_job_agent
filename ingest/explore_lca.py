from pathlib import Path
import pandas as pd

RAW = list(Path("data/raw").glob("LCA_Disclosure_Data_*_*.xlsx"))
OUT_DIR  = Path("data/interim/lca")
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEEP_COLUMNS = [
    "CASE_NUMBER", "CASE_STATUS", "VISA_CLASS", "RECEIVED_DATE", "DECISION_DATE",
    "JOB_TITLE", "SOC_CODE", "SOC_TITLE", "FULL_TIME_POSITION", "BEGIN_DATE", "END_DATE",
    "TOTAL_WORKER_POSITIONS", "NEW_EMPLOYMENT", "CONTINUED_EMPLOYMENT", "CHANGE_EMPLOYER",
    "EMPLOYER_NAME", "TRADE_NAME_DBA", "EMPLOYER_FEIN", "EMPLOYER_CITY", "EMPLOYER_STATE",
    "NAICS_CODE", "H_1B_DEPENDENT", "SECONDARY_ENTITY", "SECONDARY_ENTITY_BUSINESS_NAME",
    "WILLFUL_VIOLATOR",
    "WORKSITE_CITY", "WORKSITE_STATE", "WORKSITE_POSTAL_CODE", "TOTAL_WORKSITE_LOCATIONS",
    "WAGE_RATE_OF_PAY_FROM", "WAGE_RATE_OF_PAY_TO", "WAGE_UNIT_OF_PAY",
    "PREVAILING_WAGE", "PW_UNIT_OF_PAY", "PW_WAGE_LEVEL","CHANGE_PREVIOUS_EMPLOYMENT",
    "AMENDED_PETITION", "NEW_CONCURRENT_EMPLOYMENT"
]

RENAME = {
    "H-1B_DEPENDENT": "H_1B_DEPENDENT",     # put whatever name the check prints here
}

# for file in sorted(RAW):
#     cols = pd.read_excel(file, nrows=0).columns
#     missing = [c for c in KEEP_COLUMNS if c not in cols]
#     print(file.name, "missing:", missing or "none")
#     print("   FEIN-like columns:", [c for c in cols if "FEIN" in c or "EIN" in c or "TAX" in c])

for file in RAW:
    fy, quarter  = file.stem.split("_")[-2:]
    out = OUT_DIR / f"lca_{fy.lower()}_{quarter.lower()}.parquet"
    if out.exists():
        print(f"Skipping {file.name} because {out.name} already exists.")
        continue
    
    print(f"converting {file.name} -> {out.name}")
    cols = pd.read_excel(file, nrows=0).columns
    cols = [RENAME.get(c,c) for c in cols]
    present = [c for c in KEEP_COLUMNS if c in cols]
    missing = [c for c in KEEP_COLUMNS if c not in cols]
    if missing:
        print(f"  WARNING {file.name} missing: {missing}")
    df = pd.read_excel(file, dtype=str)                     # read all columns
    df = df.rename(columns=RENAME)                          # standard names
    for c in missing:
        df[c] = pd.NA
    df = df[KEEP_COLUMNS]                                   # keep and order
    df.to_parquet(out, index=False)
# df = pd.read_parquet(out)

# print("rows:", len(df))
# print("\nnull %:\n", (df.isna().mean() * 100).round(1).sort_values(ascending=False).head(15))

# ... KEEP_COLUMNS and the conversion loop above, unchanged ...

def profile(df, label):
    print(f"\n==================== {label}: {len(df):,} rows ====================")
    print("\nnull %:\n", (df.isna().mean() * 100).round(1).sort_values(ascending=False).head(15))

    for col in ["CASE_STATUS", "VISA_CLASS", "WAGE_UNIT_OF_PAY", "PW_WAGE_LEVEL",
                "FULL_TIME_POSITION", "H_1B_DEPENDENT", "SECONDARY_ENTITY"]:
        print(f"\n--- {col} ---\n", df[col].value_counts(dropna=False).head(10))

    print("\ndistinct EMPLOYER_NAME:", df["EMPLOYER_NAME"].nunique())
    print("distinct EMPLOYER_FEIN:", df["EMPLOYER_FEIN"].nunique())
    print("\nsample wages:\n", df[["WAGE_RATE_OF_PAY_FROM", "WAGE_UNIT_OF_PAY"]].sample(5, random_state=1))
    print("\nsample dates:\n", df["DECISION_DATE"].dropna().head(3).tolist())
    d = pd.to_datetime(df["DECISION_DATE"])
    print("decision dates:", d.min().date(), "to", d.max().date())


for path in sorted(OUT_DIR.glob("*.parquet")):
    profile(pd.read_parquet(path), path.stem)

# d = pd.to_datetime(pd.read_parquet("data/interim/lca_raw.parquet")["DECISION_DATE"])
# print(d.min().date(), "to", d.max().date(), f"({len(d):,} rows)")