import pandas as pd
from jobs.rank_jobs import select_top_jobs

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

cases = {
    "normal":   {"top_n": 5, "remote_slots": 3, "min_evidence": ["strong", "some", "occupation"]},
    "backfill": {"top_n": 6, "remote_slots": 2, "min_evidence": ["strong", "some", "occupation"]},
    "strict":   {"top_n": 5, "remote_slots": 3, "min_evidence": ["strong"]},
}
for name, email in cases.items():
    print(f"--- {name}")
    print(select_top_jobs(jobs, email)[["rank", "slot", "job_uid"]].to_string(index=False))