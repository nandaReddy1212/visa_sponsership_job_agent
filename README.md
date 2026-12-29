# H-1B Job Matching Agent

An end-to-end data engineering + AI agent project that finds jobs at companies that actually sponsor H-1B visas, ranks those sponsors, shows whether each one is **still hiring new H-1B workers or only extending existing ones**, and emails a daily top-10 list of matching roles.

It combines public U.S. Department of Labor (DOL) Labor Condition Application (LCA) filings with live job postings from Greenhouse and Lever. The LCA pipeline was first built in pandas + BigQuery, then **migrated to Databricks (PySpark, Delta, Unity Catalog)** with a bronze/silver/gold medallion design and reconciled row-for-row against the original.

## Architecture

```mermaid
flowchart LR
    A[DOL LCA quarterly files<br/>FY2024–FY2026] --> P[Excel → Parquet<br/>local Python]
    P --> V[(Unity Catalog volume)]
    V --> BR[Bronze<br/>raw Delta]
    BR --> SI[Silver<br/>clean filings]
    SI --> GO[Gold<br/>sponsors · hiring status]
    GO --> W[Gold<br/>sponsors to watch]
    J[Greenhouse / Lever<br/>job APIs] --> R[Job parsing +<br/>sponsor evidence]
    GO --> R
    R --> AG[ADK + Gemini<br/>matching agent]
    W --> AG
    AG --> E[Daily top-10 email]
```

| Layer | Tooling |
|---|---|
| Ingestion | Python, pandas, Parquet |
| Lakehouse | Databricks Free Edition — PySpark, Delta tables, Unity Catalog, Git folders |
| Original warehouse | BigQuery (Phase 1–2; kept as the reconciliation baseline) |
| Job matching | Python, YAML config, GeoNames postal data |
| Agent (planned) | Google ADK + Gemini |
| Delivery (planned) | Daily email digest |

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | LCA data → cleaning → company profiles → sponsor ranking → BigQuery | ✅ Done |
| 2 | Greenhouse / Lever job ingestion, sponsor evidence, per-candidate ranking | ✅ Done |
| 3 | Migrate the LCA pipeline to Databricks (bronze/silver/gold), add 3 fiscal years, hiring-vs-extensions analysis, sponsors-to-watch list, scheduled Job | ✅ LCA pipeline, watchlist and Job done · ⏳ job postings to Databricks |
| 4 | ADK + Gemini matching agent (incl. sponsors not on Greenhouse/Lever) | Planned |
| 5 | Daily top-10 email | Planned |

## Data source

[DOL Office of Foreign Labor Certification — LCA disclosure data](https://www.dol.gov/agencies/eta/foreign-labor/performance). Every H-1B petition requires a certified LCA, so these filings show which employers sponsor, for which roles, where, at what wage — and whether each position is a new hire, a transfer from another employer, or an extension.

**Current input:** 12 quarterly files, FY2024 Q1 → FY2026 Q4 (Oct 2023 – Sep 2026), **1,711,448 filings**.

| Fiscal year | Q1 (Oct–Dec) | Q2 (Jan–Mar) | Q3 (Apr–Jun) | Q4 (Jul–Sep) | Total |
|---|---|---|---|---|---|
| FY2024 | 99,692 | 123,978 | 216,470 | 120,897 | 561,037 |
| FY2025 | 107,414 | 132,133 | 238,425 | 118,580 | 596,552 |
| FY2026 | 82,477 | 121,912 | 230,263 | 119,207 | 553,859 |

Each file covers **one quarter only** (verified from decision-date ranges); FY2025 matches DOL's published quarterly statistics.

**Privacy:** the raw files contain names, emails and phone numbers of employer contacts, attorneys and form preparers. Those columns are dropped at ingest and never stored or committed. Raw and intermediate data, and personal candidate profiles, are excluded from the repo via `.gitignore`.

---

## Phase 1 — pandas + BigQuery pipeline

All logic lives in `ingest/clean_lca.py` as small, testable functions chained by `run()`:

```
filter_rows → standardize_types → annualize_wages → build_company_key
→ build_company_profile → add_location_and_wage_stats → rank_sponsors
```

Phase 1 was built on a single file (FY2026 Q3, 437,496 filings). Those results are the **baseline the Databricks migration was reconciled against**.

### 1. Column selection — `explore_lca.py`
Keeps 38 of ~100 columns (case, role, employer, company-type signals, worksite, wages, all six petition-type counts). Reads everything as text so FEINs and ZIP codes keep leading zeros, and writes one Parquet file per quarterly Excel file (`lca_fy2025_q3.parquet`). It tolerates schema drift: a `RENAME` map fixes column-name variants between files (FY2025 Q1 spells it `H-1B_DEPENDENT`), and missing columns are added as empty so every Parquet has the same schema.

### 2. Row filtering — `filter_rows`
H-1B only (drops E-3 and H-1B1 Chile/Singapore) → Certified + Certified-Withdrawn → deduplicated on `CASE_NUMBER`, keeping the latest decision.

### 3. Type standardization — `standardize_types`
Trims text and nulls empty strings; maps `Yes/No` and `Y/N` to booleans; parses dates; casts counts and wages to numbers; normalizes FEINs (9 digits) and ZIP codes (5 digits) as text. A conversion-failure report compares null counts before and after so nothing is silently coerced — result: 0 failures, on all 12 files.

### 4. Wage annualization — `annualize_wages`
Converts hourly, weekly, bi-weekly and monthly pay to annual (Hour × 2080, Week × 52, Bi-Weekly × 26, Month × 12) and computes `wage_to_pw_ratio` (offered wage ÷ prevailing wage).

- Fixes obvious unit errors (e.g. `151000` entered as *Hour*): any raw amount ≥ $30k is treated as annual, tracked in `wage_unit_corrected`. This cut suspect wages from 488 (0.12%) to 52 (0.01%).
- Flags the remaining out-of-range wages as `wage_is_suspect` instead of dropping them; they are excluded from wage aggregates.
- Sanity checks: the 1st-percentile wage/PW ratio is exactly 1.000 (no filing below prevailing wage), and median wage rises cleanly with wage level — I: $86k, II: $112k, III: $135k, IV: $167k.

### 5. Company key — `build_company_key`
- **Key = `EMPLOYER_FEIN`** — the legal entity that files the petition, and the one an H-1B transfer goes to.
- **Name normalization** for display names and the fallback key: uppercase, `&` → `AND`, strip punctuation, leading "THE", legal suffixes (LLC, INC, CORP…), and rename / trade-name tails ("F/K/A …", "D/B/A …").
- **Umbrella FEINs** — some public systems file many distinct employers under one tax ID (e.g. SUNY campuses, the University of Wisconsin System, the VA). FEINs with more than 5 distinct normalized names are split by FEIN + name (13 FEINs in FY2026 Q3).
- **Display name** = the most common original spelling per key.

### 6. Company type labels — `build_company_profile`
One row per company, labeled by NAICS code plus filing behavior. Rules apply in priority order (first match wins):

| Label | Rule |
|---|---|
| Staffing | NAICS `5613*` |
| IT Consulting | IT-services / consulting NAICS **and** (≥30% of filings at client sites **or** ≥50% H-1B dependent) |
| Client placement | Any NAICS, ≥50% of filings at client sites |
| Professional services | Management consulting / accounting NAICS (`5416*`, `5412*`) |
| University (likely cap-exempt) | NAICS `6113*` — can file outside the H-1B lottery |
| Research | NAICS `5417*` |
| Direct employer | Everything else |

- `pct_secondary` = share of a company's filings placing the worker at a client site; `pct_h1b_dependent` = share where the employer declared itself H-1B dependent (a legal status: H-1B workers make up a large share of its own staff).
- **Threshold check:** 93% of companies sit near 0% or 100% client-site placement, far from the cut-offs. Of the ~2,400 in between, 30% are 2–3-filing companies (spikes at ½ and ⅓); the rest are genuinely mixed business models.

### 7. Sponsor ranking and remote signal — `add_location_and_wage_stats`, `rank_sponsors`

Sponsor quality and remote-friendliness are **kept separate on purpose**. An early version blended geographic spread into the sponsor score, which pushed small staffing firms above Google and Microsoft.

**`sponsor_score` (0–100)** answers *"does this company sponsor a lot and pay well?"*

| Component | Measure | Weight |
|---|---|---|
| Volume | `log(1 + filings)` scaled to the largest sponsor | 60% |
| Pay quality | percentile of median offered wage ÷ prevailing wage | 40% |

The log scale matters: filing counts are heavy-tailed, and a plain percentile put a 54-filing firm almost level with Amazon. Companies need ≥ 5 filings and no willful-violator flag to be ranked.

**Remote signal** — separate columns the agent filters on:
- `n_worksite_states`, `pct_outside_top_state` — spread, not just raw state count.
- `location_pattern` — **Distributed** (≥ 5 states and ≥ 60% of filings outside the top state), **Distributed (client sites)** for consulting / placement / staffing firms, or **Concentrated**.
- `distribution_score` — percentile of `pct_outside_top_state`.

**Top 10 sponsors (Phase 1, FY2026 Q3):**

| Rank | Company | Type | Filings | Wage ÷ PW | Score |
|---|---|---|---|---|---|
| 1 | Ernst & Young U.S. LLP | Professional services | 5,275 | 1.33 | 90.2 |
| 2 | Amazon.com Services LLC | Direct employer | 13,711 | 1.15 | 89.9 |
| 3 | Meta Platforms, Inc | Direct employer | 5,152 | 1.22 | 87.6 |
| 4 | Wal-Mart Associates, Inc. | Direct employer | 2,246 | 1.29 | 84.1 |
| 5 | Tesla, Inc. | Direct employer | 2,809 | 1.21 | 83.2 |
| 6 | Microsoft Corporation | Direct employer | 5,107 | 1.14 | 82.9 |
| 7 | Google LLC | Direct employer | 7,339 | 1.10 | 82.3 |
| 8 | Mphasis Corporation | IT Consulting | 1,145 | 1.35 | 81.0 |
| 8 | Amazon Web Services, Inc. | Direct employer | 2,440 | 1.18 | 81.0 |
| 10 | Salesforce, Inc. | Direct employer | 1,569 | 1.24 | 80.5 |

### 8. Load to BigQuery — `ingest/load_bq.py`

| Table | Grain | Partitioning | Clustering |
|---|---|---|---|
| `h1b_jobs.lca_filings` | one row per case | `decision_date`, monthly | `company_key`, `worksite_state`, `soc_code` |
| `h1b_jobs.sponsors` | one row per company | none (small table) | `company_type`, `location_pattern` |

`WRITE_TRUNCATE` makes reruns idempotent; verification queries live in `sql/checks.sql`.

---

## Phase 2 — job postings and per-candidate ranking

| Step | Script | What it does |
|---|---|---|
| Board discovery | `jobs/discover_boards.py` | Guesses Greenhouse / Lever board slugs for the top sponsors, probes them, and accepts a board only on an exact or strong name match (tiered matching, manual `overrides` / `rejects` in `config/ats_boards.yml`) |
| Fetch | `jobs/fetch_postings.py` | Saves raw JSON per board and date, with a fetch log |
| Parse | `jobs/parse_postings.py` | Unified schema (`job_uid`, location, US / non-US, workplace type, stale flag at 180 days) |
| Sponsor evidence | `jobs/sponsor_evidence.py` | Links each posting to the company's LCA history: **strong** (≥3 filings for a matching title), **some**, **occupation** (same SOC occupation mix), or **company_only** |
| Load | `jobs/load_postings.py` | BigQuery table partitioned by `run_date`, clustered by company, evidence and workplace type |
| Rank | `jobs/rank_jobs.py` | Ranks jobs for one candidate profile and picks the daily top-N |

**Result:** 92 accepted boards → 8,624 postings. In the target set, 948 postings have *strong* sponsor evidence, 459 *some*, 877 *occupation*, 1,337 *company_only*.

**Candidate profiles** (`config/candidates/<name>.yml`, copied from `example.yml`): target job titles, management vs. individual-contributor track, home ZIP, commute radius, region order and email settings. Users never edit keyword lists — title matching uses normalization (synonyms, compounds such as *data center*), an overlap coefficient with at least two shared meaningful words, and the SOC occupation mix for adjacent roles.

**Ranking:** remote roles first, then hybrid / onsite ordered by commute distance from the candidate's ZIP (GeoNames postal data, haversine distance), then home state, then the candidate's region order (`config/regions.yml`), then anywhere in the US. A sent-history file prevents repeats across days.

```bash
python -m jobs.rank_jobs --candidate <your-name>            # preview
python -m jobs.rank_jobs --candidate <your-name> --record   # preview + save to sent history
```

---

## Phase 3 — Databricks migration (PySpark + Delta)

The LCA pipeline was rewritten in PySpark as a medallion architecture in Unity Catalog (`workspace` catalog), with notebooks in `databricks/` synced to this repo through a Databricks Git folder.

| Notebook | Layer | Output |
|---|---|---|
| `00_reference_data.py` | Reference | `h1b_silver.zip_geo` (GeoNames ZIP coordinates), `h1b_silver.ats_boards` (accepted Greenhouse / Lever boards from Phase 2) — run only when a reference file changes |
| `01_bronze_lca.py` | Bronze | `h1b_bronze.lca_filings_raw` — all quarterly Parquet files as-is, plus `_source_file` (from `_metadata.file_path`), `_ingest_ts`, `fiscal_year`, `fiscal_quarter` |
| `02_silver_lca.py` | Silver | `h1b_silver.lca_filings` — filtered, typed, annualized, company-keyed filings |
| `03_gold_lca.py` | Gold | `h1b_gold.company_profile`, `h1b_gold.sponsors` — labels, location / wage stats, scores |
| `04_gold_hiring.py` | Gold | `h1b_gold.company_hiring_by_year`, `h1b_gold.company_hiring_status`, view `sponsors_with_hiring` |
| `05_gold_watchlist.py` | Gold | `h1b_gold.sponsors_to_watch` — per-candidate list of sponsors to watch (see below) |

### Orchestration — Databricks Job with a file-arrival trigger

The notebooks run as one Databricks Job (`h1b_lca_pipeline`); each task starts only after the one it depends on succeeds:

```mermaid
flowchart LR
    T[[New Parquet file<br/>in raw volume]] --> B[bronze_lca]
    B --> S[silver_lca] --> G[gold_lca] --> H[gold_hiring] --> W[watchlist]
```

| Setting | Value |
|---|---|
| Trigger | **File arrival** on `/Volumes/workspace/h1b_bronze/raw/` — uploading a new quarterly Parquet file runs the whole pipeline end to end |
| Compute | Serverless |
| Idempotency | Every layer is rebuilt with `mode("overwrite")` and bronze reads the whole folder, so reruns and late corrections are safe; `CASE_NUMBER` dedup in silver removes cases repeated across quarters. The watchlist overwrites only its own candidate's rows (`replaceWhere`) |
| Failure handling | A failed task stops the downstream tasks, so gold never builds on a broken silver; failure emails go to the owner |
| Candidate inputs | The `watchlist` task passes the candidate's settings as **task parameters** (they fill the notebook widgets). They live in the workspace, not in the repo; one task per candidate, each depending on `gold_hiring` |
| Definition | The job's YAML is in `databricks/jobs/h1b_lca_pipeline.yml`, versioned with the notebooks (candidate parameter values replaced by placeholders) |

**Adding a new quarter:** download the DOL file → `python -m ingest.explore_lca` (Excel → Parquet, with schema-drift handling) → upload the Parquet to the volume. The trigger does the rest. The Excel → Parquet step stays local because the DOL files are large Excel workbooks; automating the download is a planned enhancement.

**Trigger detail:** file-arrival triggers fire on **new file names** only. Overwriting a file with the same name (e.g. a corrected DOL re-release) doesn't start a run — delete the old file first, or run the job manually.

Reference files (`US.txt`, `ats_boards.parquet`) live in a separate volume, `h1b_silver.reference`, so uploading them never triggers the pipeline or gets read as LCA data.

### Reconciliation against the pandas / BigQuery pipeline

Before loading more years, the PySpark version was run on the same FY2026 Q3 file and compared with BigQuery:

| Check | Result |
|---|---|
| Rows after each filter step; status split (392,175 / 25,546) | identical |
| Column totals (worker positions, new employment, continued employment, change of employer) | identical |
| Suspect wages (52), unit corrections (461), wage sums to the cent | identical |
| Company keys (51,901), FEIN / ZIP formats | identical |
| Location stats, top states, `location_pattern` counts | identical |
| `volume_score`, `wage_score`, `sponsor_score`, `sponsor_rank`, `distribution_score` (spot-checked) | identical to every decimal |
| `company_type` | identical except ~5 companies — see below |

**The ~5-company difference** comes from ties: 780 companies (in both systems) file equally often under two NAICS codes. pandas picked one arbitrarily; PySpark breaks ties deterministically (lowest code). Only ties between codes that fall under different label rules change a label.

### pandas → PySpark lessons

| pandas | PySpark | Why it matters |
|---|---|---|
| `sort_values` + `drop_duplicates` | `row_number()` over a window | Spark doesn't guarantee row order; `dropDuplicates` keeps an arbitrary row |
| `errors="coerce"` | `try_cast` | Serverless runs in ANSI mode: a plain `cast` on a bad value fails the job |
| `zfill` | `lpad` with a length guard | `lpad` truncates longer strings; `zfill` never does |
| `groupby(...).transform("nunique")` | `size(collect_set(...)) OVER (...)` | `countDistinct` isn't allowed over a window |
| `rank(pct=True)` | custom helper: average tie rank ÷ non-null count | Spark's `percent_rank` uses a different formula (0-based, min tie rank) |
| `round` (half-to-even) | `bround` | `F.round` rounds half-up |
| NaN comparisons, `isin` on NaN, `any` | `eqNullSafe`, `coalesce(..., False)` | Null semantics differ; each one would shift counts silently |
| Columns used in the same `select` | separate `withColumns` steps | A window can't reference a column alias created in the same step |

### Multi-year load

- FY2023 files lack `EMPLOYER_FEIN`, so the pipeline starts at **FY2024** (FEIN is the company key).
- After filtering: 1,711,448 raw → 1,668,748 H-1B → 1,631,857 certified → **1,603,208 deduplicated**.
- **Dedup now matters:** 28,649 cases appear in two quarters — certified in one, then *Certified - Withdrawn* in a later one (often a later fiscal year). The latest decision is kept. No plain *Withdrawn* or *Denied* rows appear among the duplicates, so filtering before deduplicating is safe.
- **`filing_fiscal_year`** (from `received_date`, US fiscal year starting Oct 1) is used for trends instead of the file's fiscal year, because a kept withdrawal row carries the withdrawal date's file, not the year the company filed.

---

## Hiring vs. extensions — is a sponsor still hiring?

Some large employers keep filing LCAs mainly to **extend** existing H-1B employees while rarely hiring new ones. Each LCA records which kind of petition it supports, so this can be measured per company and per year.

| LCA column | Meaning | Counted as |
|---|---|---|
| `NEW_EMPLOYMENT` | a new H-1B worker (includes F-1 OPT → H-1B changes) | hiring |
| `CHANGE_EMPLOYER` | a worker transferring in from another employer | hiring |
| `CONTINUED_EMPLOYMENT` | an extension for an existing worker | extension |
| `CHANGE_PREVIOUS_EMPLOYMENT` | changed terms for an existing worker | extension |
| `AMENDED_PETITION` | an amended petition for an existing worker | extension |
| `NEW_CONCURRENT_EMPLOYMENT` | a second, concurrent H-1B job | neither (reported separately) |

```
hiring_share = (new hires + transfers in) / (new hires + transfers in + extensions + concurrent)
```

The denominator is the sum of the petition categories rather than `TOTAL_WORKER_POSITIONS`: on some filings the categories add up to more than the total, which produced shares above 1.

**National picture (all sponsors):**

| Filing year | Positions | New hires | Transfers in | Extensions | Hiring share |
|---|---|---|---|---|---|
| 2024 | 769,988 | 259,544 | 114,488 | 393,660 | 48.6% |
| 2025 | 891,644 | 288,688 | 131,725 | 469,956 | 47.2% |
| 2026 | 962,519 | 297,350 | 172,429 | 491,812 | 48.8% |

About half of all positions are hiring and half retention, every year. Transfers grew fastest (+51% over two years vs. +15% for new hires).

**Labels** (`company_hiring_status`, based on the latest filing year):

| Label | Rule |
|---|---|
| No recent filings | no filings in FY2026 |
| Too few filings | fewer than 5 LCAs in the latest year |
| Extensions only | hiring share < 10% |
| Limited hiring (mostly extensions) | 10% ≤ share < 30% |
| Actively hiring | share ≥ 30% |

The minimum is based on **filings, not positions**: one LCA can cover up to 100 positions (e.g. 2 filings listing 200 "new hires"), which says little about real hiring. Of the 12,023 companies with enough data, 75% are *Actively hiring*, 17% *Limited hiring* and 8% *Extensions only*. The table also keeps `hiring_share_3yr` (all years pooled) and `hiring_share_change` (latest minus first year).

**Example — Bank of America N.A.:** hiring share 25.6% → 23.5% → 23.8% (FY2024–26), about half the national rate; roughly 100–120 new-employment and 30–60 transfer positions a year, against 400–600 extensions. Label: *Limited hiring (mostly extensions)* — retention-heavy, but not zero.

---

## Sponsors to watch — sponsors that never show up in job feeds

Many large H-1B sponsors (Amazon, Microsoft, Capital One, Citibank…) post jobs on their own careers sites, not on Greenhouse or Lever, so the Phase 2 job feed never sees them. `05_gold_watchlist.py` builds a short per-candidate list of sponsors that:

1. **filed LCAs for the candidate's occupation** (SOC codes) in the latest fiscal year,
2. **hired or took transfers for that role** (`new_employment + change_employer > 0`),
3. are **actively hiring** overall (`hiring_status` from `04_gold_hiring`),
4. are **not** among the accepted Greenhouse / Lever boards (a `left_anti` join), and
5. are not an excluded company type, if the candidate chooses (e.g. Staffing).

**Inputs — notebook widgets** (task parameters when run as a Job; the ZIP code never appears in code):

| Widget | Example | Meaning |
|---|---|---|
| `candidate` | `example` | profile name; letters, digits, `_` or `-` only |
| `zip` | — | home ZIP, looked up in `zip_geo` |
| `soc_codes` | `15-1243,15-2051` | target occupations (the first 7 characters of `soc_code`) |
| `radius_miles` | `50` | "near you" — daily commute |
| `commute_miles` | `100` | the farthest still worth commuting, in any state |
| `exclude_types` | `Staffing,IT Consulting` | company types to leave out (optional) |

To choose SOC codes, look at what employers actually file for a title:

```sql
SELECT LEFT(soc_code, 7) AS soc6, FIRST(soc_title) AS soc_title, COUNT(*) AS filings
FROM workspace.h1b_silver.lca_filings
WHERE filing_fiscal_year = 2026 AND LOWER(job_title) LIKE '%data engineer%'
GROUP BY 1 ORDER BY filings DESC LIMIT 10;
```

**How it works**

| Step | What happens |
|---|---|
| Role sites | Silver filings for the SOC codes → one row per company × worksite: filings, hiring filings (LCAs with at least one new hire or transfer), median wage, last filed |
| Distance | Worksite ZIP joined to `zip_geo`; haversine distance in miles from the candidate's ZIP |
| Per company | Window functions keep each company's **nearest** worksite and add company-wide flags and totals: activity within the radius, nationwide totals, `has_site_near`, `has_site_in_state` |
| Filters | join `sponsors_with_hiring`, anti-join `ats_boards`, keep actively hiring companies with role hires, drop excluded types |
| Rank and save | slots per location tier → `h1b_gold.sponsors_to_watch` |

**Location tiers** — commute distance beats state lines, so a closer site across the border ranks above a farther one in the home state:

| Tier | Rule | Slots |
|---|---|---|
| 1 Near You | any worksite within `radius_miles` | 15 |
| 2 Within commute range | nearest worksite within `commute_miles`, any state | 5 |
| 3 Your State | a worksite in the home state | 5 |
| 4 Elsewhere in the US | everything else | 0 |

Within a tier, companies are ranked by **hiring filings near the candidate**, then role filings near the candidate, then distance, then nationwide role activity, then `sponsor_rank`. Each tier fills its own slots (`row_number` partitioned by tier, with the quota looked up from a map), and `watch_rank` gives the overall order 1–25.

Design choices:
- **Local, not national, activity decides the order.** An early version ranked by nationwide totals, which put a company with one local filing and thousands elsewhere above a company with fifty local filings.
- **Filings, not positions.** One LCA can list many positions (one firm had 73 filings but 292 "hires"), so hiring activity counts LCAs that include a hire.
- **One table, many candidates.** Each run writes with Delta `replaceWhere candidate = '<name>'`, so it refreshes only that candidate's rows.

Unused slots in a tier are not passed to another tier, so the list can be shorter than 25 when a tier has few companies.

## Known limitations

- **An LCA is the first step of the H-1B process**, not an approved petition: counts show an employer's intent and pattern, not visas issued.
- **Trends cover FY2024–FY2026 only.** Earlier filing years appear only as later withdrawals of old LCAs (100% *Certified - Withdrawn* for 2020–2022) or late-FY2023 filings, so they're excluded from trends but kept in totals.
- **FY2023 has no `EMPLOYER_FEIN`.** Planned: backfill via a normalized-name → FEIN lookup built from later years.
- **New employment includes OPT → H-1B conversions**, so some "new hires" are people already working at the company.
- **Positions ≠ people:** some employers file few LCAs covering many positions.
- **Acquisitions split companies:** e.g. Juniper Networks files through FY2025 and then disappears, consistent with filings moving to the acquirer's FEIN after the acquisition. Planned: a `company_merges` mapping in YAML.
- **Typo-driven umbrella splits:** a company filing under several misspellings can cross the 5-name umbrella threshold and be split (e.g. one consulting firm into 8 keys). Planned: a `no_split_feins` override.
- Large companies appear as several legal entities (e.g. several Amazon FEINs); a parent-company rollup is a planned enhancement.
- LCA worksite fields show only the first worksite per filing; LCAs show where people work, not whether a role is remote.
- Annualizing hourly pay at 2,080 hours overstates part-time pay (~2% of filings).
- Cap-exempt status is inferred from NAICS.
- The watchlist shows each company's nearest worksite from its LCAs; a company with no recent filings for the role near the candidate can still hire there.
- `company_type` thresholds (30% / 50%) and hiring thresholds (10% / 30%) are deliberate judgment calls, kept as constants so they can be tuned.

## Setup

```bash
git clone https://github.com/nandaReddy1212/visa_sponsership_job_agent.git
cd visa_sponsership_job_agent
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**1. Convert LCA files (local).** Download the quarterly LCA files (Q1–Q4 for each fiscal year) from the DOL link above into `data/raw/`, then:

```bash
python -m ingest.explore_lca   # one Parquet per file in data/interim/lca/ + per-file profile
```

**2. Databricks.** In Unity Catalog create schemas `h1b_bronze`, `h1b_silver`, `h1b_gold` and volumes `h1b_bronze.raw` (LCA Parquet files) and `h1b_silver.reference` (`US.txt` from [GeoNames](https://download.geonames.org/export/zip/), `ats_boards.parquet` from Phase 2). Clone this repo as a Git folder, run `00_reference_data`, then `01`–`05` in order — or create the Job from `databricks/jobs/h1b_lca_pipeline.yml` and set the watchlist task's parameters.

**3. Job matching (local).** Copy `config/candidates/example.yml` to `config/candidates/<your-name>.yml`, edit it, and run the Phase 2 scripts (`discover_boards` → `fetch_postings` → `parse_postings` → `sponsor_evidence` → `rank_jobs`).

**BigQuery (Phase 1–2):**

```bash
gcloud auth application-default login
export GCP_PROJECT=your-project-id          # PowerShell: $env:GCP_PROJECT = "your-project-id"
python -m ingest.load_bq
```

## Project structure

```
├── config/
│   ├── ats_boards.yml       # discovery, parsing, evidence and ranking settings
│   ├── regions.yml          # US regions -> states
│   └── candidates/
│       └── example.yml      # profile template (personal copies are gitignored)
├── data/                    # raw files, Parquet, reference data (gitignored)
├── databricks/
│   ├── 00_reference_data.py # reference tables: ZIP coordinates, ATS boards
│   ├── 01_bronze_lca.py     # bronze: raw quarterly files -> Delta
│   ├── 02_silver_lca.py     # silver: filter, types, wages, company key
│   ├── 03_gold_lca.py       # gold: company profiles, labels, sponsor ranking
│   ├── 04_gold_hiring.py    # gold: hiring vs. extensions per company and year, sponsors_with_hiring view
│   ├── 05_gold_watchlist.py # gold: per-candidate sponsors to watch
│   └── jobs/
│       └── h1b_lca_pipeline.yml  # Databricks Job definition
├── ingest/
│   ├── explore_lca.py       # Excel -> Parquet per quarter, schema-drift handling, profiling
│   ├── clean_lca.py         # Phase 1 pandas pipeline (reconciliation baseline)
│   └── load_bq.py           # load filings and sponsors into BigQuery
├── jobs/
│   ├── common.py            # config loading, HTTP session
│   ├── discover_boards.py   # find Greenhouse / Lever boards for sponsors
│   ├── fetch_postings.py    # download postings
│   ├── parse_postings.py    # unified posting schema
│   ├── sponsor_evidence.py  # link postings to LCA history
│   ├── load_postings.py     # load postings into BigQuery
│   ├── rank_jobs.py         # per-candidate ranking and daily picks
│   └── test_*.py            # tests for selection and sent history
├── sql/
│   └── checks.sql           # verification queries
├── requirements.txt
└── README.md
```