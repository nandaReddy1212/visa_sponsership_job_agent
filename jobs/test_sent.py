from pathlib import Path
import pandas as pd
from jobs.rank_jobs import select_top_jobs, load_sent, exclude_sent, record_sent

# paste the same `jobs = pd.DataFrame({...})` block from test_select.py here
jobs = pd.DataFrame({
    "job_uid":        ["r1", "r2", "r3", "r4", "h1", "h2", "h3", "x1"],
    "workplace_type": ["remote", "remote", "remote", "remote", "hybrid", "unknown", "onsite", "remote"],
    "location_tier":  [0, 0, 0, 0, 3, 1, 3, 0],
    "role_fit":       ["title", "title", "adjacent", "title", "title", "title", "title", "title"],
    "evidence_level": ["some", "strong", "strong", "strong", "strong", "occupation", "strong", "company_only"],
    "sponsor_score":  [80, 70, 90, 60, 75, 50, 85, 99],
    "posted_at": pd.to_datetime(["2026-11-20", "2026-11-01", "2026-11-25", "2026-11-10",
                                 "2026-11-15", "2026-11-18", "2026-11-05", "2026-11-27"]),
})


email = {"top_n": 5, "remote_slots": 3, "min_evidence": ["strong", "some", "occupation"]}
path = Path("data/state/test_sent.parquet")
path.unlink(missing_ok=True)                       # start every test run fresh

day1 = pd.Timestamp("2026-11-29").date()
day2 = pd.Timestamp("2026-11-30").date()

for label, today in [("day 1", day1), ("day 2", day2), ("day 2 rerun", day2)]:
    candidates = exclude_sent(jobs, load_sent(path), today)
    picked = select_top_jobs(candidates, email)
    history = record_sent(path, picked, today)
    print(f"{label:12} picked {list(picked['job_uid'])}  |  history rows: {len(history)}")

path.unlink(missing_ok=True)                       # clean up