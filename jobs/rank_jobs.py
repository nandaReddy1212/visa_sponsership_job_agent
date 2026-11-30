import argparse
import re
from pathlib import Path

import yaml
import math

import pandas as pd
from google.cloud import bigquery

from jobs.common import CONFIG
from jobs.sponsor_evidence import (ENRICHED_PATH, EVIDENCE, PROJECT, STATE_NAME_TO_CODE,
                                   US_STATE_NAMES, build_soc_index, load_title_soc,
                                   make_soc_lookup, title_score, title_tokens)
from jobs.parse_postings import US_STATES

RANKING = CONFIG["ranking"]

CANDIDATES_DIR = Path("config/candidates")
REGIONS_PATH = Path("config/regions.yml")
VALID_EVIDENCE = {"strong", "some", "occupation", "company_only"}

VALID_TRACKS = {"individual_contributor", "management", "any"}

MANAGEMENT_RE = re.compile(
    r"\b(?:" + "|".join(map(re.escape, RANKING["management_words"])) + r")\b", re.I)

GENERIC_ROLE_WORDS = set(RANKING["generic_role_words"])

CONTRACT_RE = re.compile(
    r"\b(?:" + "|".join(map(re.escape, RANKING["contract_words"])) + r")\b", re.I)

GEONAMES_PATH = Path("data/reference/US.txt")
GEONAMES_COLS = ["country", "zip", "city", "state_name", "state", "county", "county_code",
                 "community", "community_code", "lat", "lon", "accuracy"]
EARTH_RADIUS_MILES = 3958.8

US_STATE_SET = set(US_STATES)
CITY_STATE_RE = re.compile(
    r"([A-Za-z][A-Za-z .'\-]*?)\s*,\s*("
    + "|".join(sorted(US_STATE_NAMES, key=len, reverse=True)) + r"|[A-Z]{2})\b")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z.'\-]*")
LOC_COLS = ["location_tier", "location_tier_label", "nearest_miles", "nearest_location"]

SENT_DIR = Path("data/state/sent")
SENT_COLS = ["job_uid", "sent_date", "rank", "slot"]


def load_regions(path: Path = REGIONS_PATH) -> dict[str, set[str]]:
    raw = yaml.safe_load(path.read_text(encoding='UTF-8'))['regions']
    return {name:set(states) for name, states in raw.items()}

REGIONS = load_regions()

def load_candidate(name: str) -> dict:
    """Read config/candidates/<name>.yml and check it, listing every problem at once."""
    path = CANDIDATES_DIR/f"{name}.yml"
    if not path.exists():
        return FileNotFoundError(
            f"no profile at {path} - copy {CANDIDATES_DIR / 'example.yml'} to create one"
        )
    c = yaml.safe_load(path.read_text(encoding='UTF-8')) or {}
    c["name"] = name
    
    errors = []
    if not c.get("target_titles"):
        errors.append("target_titles must list at least one job title")

    zip_code = str((c.get("location") or {}).get('zip',""))
    if not re.fullmatch(r"\d{5}",zip_code):
        errors.append(f'location.zip must be 5 digits in quotes, e.g. "02139" - got {zip_code!r}')

    unknown = set(c.get("region_order") or []) - REGIONS.keys()
    if unknown:
        errors.append(f"unknown region names {sorted(unknown)} - choose from {sorted(REGIONS)}")

    if c.get("track", "any") not in VALID_TRACKS:
        errors.append(f"track must be one of {sorted(VALID_TRACKS)} - got {c.get('track')!r}")

    email = c.get("email") or {}
    if email.get("remote_slots",0) > email.get('top_n'):
        errors.append("email.remote_slots cannot be larger than email.top_n")

    bad_evidence = set(email.get("min_evidence") or []) - VALID_EVIDENCE
    if bad_evidence:
        errors.append(f"unknown min_evidence values {sorted(bad_evidence)} - "
                      f"choose from {sorted(VALID_EVIDENCE)}")

    if errors:
        raise ValueError(f"problems in {path}:\n  - " + "\n  - ".join(errors))
    
    return c

def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Similarity of two occupation mixes: 1.0 = identical mix, 0.0 = nothing in common."""
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k,0.0) for k, v in a.items() )
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot/(norm_a * norm_b) 

FIT_COLS = ["role_fit", "role_fit_target", "role_fit_score"]

def role_fit(postings: pd.DataFrame, candidate: dict, job_socs) -> pd.DataFrame:
    """Add role_fit (title / adjacent / None), the target title it matched, and the score."""
    targets = [(t, title_tokens(t)) for t in candidate['target_titles']]
    target_mixes = [(t, job_socs(tokens)) for t, tokens in targets]
    use_adjacent = candidate.get("include_adjacent")
    track = candidate.get("track", "any")

    rows = []
    for r in postings.itertuples(index=False):
        is_mgmt = bool(MANAGEMENT_RE.search(r.title or ""))
        if (track == "individual_contributor" and is_mgmt) or (track == "management" and not is_mgmt):
            rows.append((None, None, None))
            continue
        if CONTRACT_RE.search(r.title or ""):
            rows.append((None, None, None))
            continue
        jt = title_tokens(r.title)

        # stage 1: title match against any target title
        best_t, best_s = max(((t, title_score(jt, tok)) for t, tok in targets), key=lambda x: x[1])
        if best_s > EVIDENCE["title_match_min"]:
            rows.append(("title", best_t, round(best_s, 3)))
            continue

        # Stage 2: similar occupation mix
        if use_adjacent:
            mix = job_socs(jt)
            scored = [(t, cosine(mix, m)) for (t,m), (_, tok) in zip(target_mixes, targets) if (jt & tok) - GENERIC_ROLE_WORDS]

            if scored:
                adj_t, sim = max(scored, key=lambda x: x[1])
                if sim >= RANKING["adjacent_min_similarity"]:
                    rows.append(("adjacent", adj_t, round(sim, 3)))
                    continue

        rows.append((None, None, None))

    return postings.join(pd.DataFrame(rows, columns=FIT_COLS, index=postings.index))

def load_geonames(path: Path = GEONAMES_PATH) -> pd.DataFrame:
    """US zip codes with city, state code and coordinates."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - download https://download.geonames.org/export/zip/US.zip "
            f"and unzip US.txt into {path.parent}/")
    g = pd.read_csv(path, sep="\t", header=None, names=GEONAMES_COLS,
                    dtype={"zip": str}, keep_default_na=False, na_values=[""])
    return g[["zip", "city", "state", "lat", "lon"]].dropna(subset=["lat", "lon"])

def build_geo(g: pd.DataFrame) -> tuple[dict, dict]:
    """zip -> (lat, lon, city, state)   and   (city, state) -> (lat, lon)"""
    zips = {r.zip: (r.lat, r.lon, r.city, r.state) for r in g.itertuples(index=False)}
    cities = g.groupby([g['city'].str.lower(), 'state'])[['lat','lon']].mean()
    city_index = {key:(lat, lon) for key , (lat, lon) in zip(cities.index, cities.to_numpy())}
    return zips, city_index

def miles_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in miles between two (lat, lon) points."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(h))

def build_unique_cities(city_index: dict) -> dict:
    """City names that exist in only ONE state: 'san francisco' -> ((lat, lon), 'CA')"""
    by_name: dict[str, list] = {}
    for (city, state), point in city_index.items():
        by_name.setdefault(city,[]).append((point, state))
        return {city: matches[0] for city, matches in by_name.items() if len(matches) == 1}

def _match_city(words: list[str], lookup) -> tuple | None:
    """Try the last 4, 3, 2, 1 words as the city name: 'Remote - San Francisco' -> 'san francisco'"""
    for n in range(min(len(words),4), 0 , -1):
        hit = lookup(" ".join(words[-n:]).lower())
        if hit:
            return hit
    return None

def job_points(texts: list, city_index: dict, unique_cities: dict) -> list[tuple]:
    """US (lat, lon) points and their states found in a job's location texts."""
    points = []
    for t in texts:
        if not t:
            continue
        found = False
        for m in CITY_STATE_RE.finditer(t):
            state = STATE_NAME_TO_CODE.get(m.group(2), m.group(2))
            if state not in US_STATE_SET:
                continue
            point = _match_city(WORD_RE.findall(m.group(1)),
                                lambda c: city_index.get((c, state)))
            if point:
                points.append((point, state, " ".join(WORD_RE.findall(m.group(1))[-4:])))
                found = True

            if not found and ","  not in t:
                hit = _match_city(WORD_RE.findall(t), unique_cities.get)
                if hit:
                    point, state = hit
                    points.append((point, state, " ".join(WORD_RE.findall(t)[-4:])))
    return points

def location_tiers(postings: pd.DataFrame, candidate: dict, zips: dict,
                   city_index: dict, unique_cities: dict) -> pd.DataFrame:
    zip_code = candidate["location"]["zip"]
    if zip_code not in zips:
        raise ValueError(f"zip {zip_code} from profile '{candidate['name']}' is not a known US zip")
    home_lat, home_lon, _, home_state = zips[zip_code]
    home = (home_lat, home_lon)
    commute = candidate["location"].get("commute_miles", 40)
    order = candidate.get("region_order") or []
    anywhere_tier = 3 + len(order)

    rows = []
    for r in postings.itertuples(index=False):
        if r.workplace_type == "remote":
            rows.append((0, "remote", None))
            continue

        offices = list(r.all_locations) if r.all_locations is not None else []
        points = job_points([r.location_raw, *offices], city_index, unique_cities)
        nearest = min(points,key= lambda p: miles_between(home, p[0]), default=None)
        dist = miles_between(home, nearest[0]) if nearest else None
        states = set(r.job_states if r.job_states is not None else []) | {s for _, s, _ in points}
        nearest_label = f"{nearest[2]},{nearest[1]}, ({dist:,.0f} mi)" if nearest else None

        if dist is not None and dist <= commute:
            tier = (1, "commute")
        elif home_state in states:
            tier = (2, "home_state")
        else:
            tier = next(((3 + i, name) for i, name in enumerate(order) if states & REGIONS[name]),
                        None)
            if tier is None:
                tier = ((anywhere_tier, "anywhere_us")
                        if candidate.get("include_anywhere_us", True) else (None, None))

        rows.append((*tier, round(dist, 1) if dist is not None else None, nearest_label))

    return postings.join(pd.DataFrame(rows, columns=LOC_COLS, index=postings.index))

FIT_ORDER = {"title": 0, "adjacent": 1}          # TODO: title first, then adjacent
EVIDENCE_ORDER = {"strong": 0, "some": 1, "occupation": 2}     # TODO: strong, some, occupation
WORKPLACE_ORDER = {"hybrid": 0, "onsite":1}    # TODO: hybrid first, then onsite and unknown (same rank)


def select_top_jobs(jobs: pd.DataFrame, email: dict) -> pd.DataFrame:
    """Today's top N: remote_slots remote jobs + the rest hybrid/onsite, with backfill."""
    # Step 1: keep only allowed evidence levels (work on a copy)
    df = jobs[jobs["evidence_level"].isin(email["min_evidence"])].copy()

    # Step 2 + 3a: helper rank columns using the three dictionaries
    df_remote = df[df['location_tier'] == 0]
    df_hybrid_onsite =  df[df['location_tier'] > 0 ]
    # Step 3b: remote group, sorted
    df_remote = (df_remote.assign(
        _rank_role_fit = df_remote['role_fit'].map(FIT_ORDER),
        _evi_rank = df_remote['evidence_level'].map(EVIDENCE_ORDER),
        
     ).sort_values(by = ["_rank_role_fit", "_evi_rank", "sponsor_score", "posted_at"], 
                    ascending=[True, True, False, False],ignore_index=True, na_position="last")
    .drop(columns=["_rank_role_fit","_evi_rank"]))
    # Step 3c: hybrid/onsite group, sorted
    df_hybrid_onsite = (df_hybrid_onsite.assign(
        _workplace_order = df_hybrid_onsite['workplace_type'].map(WORKPLACE_ORDER),
        _rank_role_fit = df_hybrid_onsite['role_fit'].map(FIT_ORDER),
        _evi_rank = df_hybrid_onsite['evidence_level'].map(EVIDENCE_ORDER),
    ).sort_values(by=["location_tier","_workplace_order","_rank_role_fit","_evi_rank","sponsor_score","posted_at"],
                 ascending=[True,True,True,True,False,False], ignore_index=True, na_position="last" )
                 .drop(columns=["_workplace_order","_rank_role_fit","_evi_rank"]))

    # Step 4: how many from each group (three min() lines)
    remote_slots = min(email['remote_slots'],len(df_remote))
    hybrid_onsite_slots = email['top_n'] - remote_slots
    hybrid_onsite_count = min(hybrid_onsite_slots, len(df_hybrid_onsite))
    remote_slots_left = email['top_n'] - hybrid_onsite_count
    remote_count = min(remote_slots_left, len(df_remote))



    # Step 5: combine, add slot and rank, drop helper columns, reset index
    remote_count_df = df_remote.head(remote_count)
    remote_count_df = remote_count_df.assign(slot="remote")
    hybrid_onsite_count_df = df_hybrid_onsite.head(hybrid_onsite_count)
    hybrid_onsite_count_df = hybrid_onsite_count_df.assign(slot="hybrid/onsite")
    combine_df = pd.concat([remote_count_df, hybrid_onsite_count_df], ignore_index=True)
    combine_df['rank'] = range(1,len(combine_df) + 1)
    return combine_df

SENT_DIR = Path("data/state/sent")
SENT_COLS = ["job_uid", "sent_date", "rank", "slot"]

def load_sent(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SENT_COLS)
    return pd.read_parquet(path)

def exclude_sent(jobs: pd.DataFrame, sent: pd.DataFrame, today) -> pd.DataFrame:
    sent_df = sent[sent['sent_date'] < today]
    exclude_df = jobs[~jobs['job_uid'].isin(sent_df['job_uid'])]
    return exclude_df
def record_sent(path: Path, picked: pd.DataFrame, today) -> pd.DataFrame:
    df =  load_sent(path)
    removetoday_jobs = df[df['sent_date'] != today]
    picked_df = picked[['job_uid', 'rank','slot']].copy()
    picked_df['sent_date'] = today
    picked_df = picked_df[SENT_COLS]
    record_sent_df = pd.concat([removetoday_jobs,picked_df], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    record_sent_df.to_parquet(path, index=False)
    return record_sent_df

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Rank jobs for one candidate profile")
#     parser.add_argument("--candidate", required=True, help="profile name in config/candidates/")
#     args = parser.parse_args()

#     candidate = load_candidate(args.candidate)
#     client = bigquery.Client(project=PROJECT)
#     job_socs = make_soc_lookup(build_soc_index(load_title_soc(client)))
#     jobs = pd.read_parquet(ENRICHED_PATH)
#     jobs = jobs[jobs["is_us"].fillna(False) & ~jobs["is_stale"] & ~jobs["is_internship"]]
#     jobs = role_fit(jobs, candidate, job_socs)

#     print(f"profile '{candidate['name']}': targets {candidate['target_titles']}")
#     print(f"target set: {len(jobs):,} postings")
#     print("\nrole_fit:\n", jobs["role_fit"].value_counts(dropna=False))

#     cols = ["company_name", "title", "role_fit_target", "role_fit_score", "evidence_level"]

#     cols = ["company_name", "title", "role_fit_target", "role_fit_score", "evidence_level"]
#     for fit in ["title", "adjacent"]:
#         sub = jobs[jobs["role_fit"] == fit]
#         print(f"\nsample {fit.upper()} fit:\n",
#               sub.sample(min(12, len(sub)), random_state=1)[cols].to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rank jobs for one candidate profile")
    parser.add_argument("--candidate", required=True, help="profile name in config/candidates/")
    args = parser.parse_args()

    candidate = load_candidate(args.candidate)
    client = bigquery.Client(project=PROJECT)
    job_socs = make_soc_lookup(build_soc_index(load_title_soc(client)))
    zips, city_index = build_geo(load_geonames())
    unique_cities = build_unique_cities(city_index)

    jobs = pd.read_parquet(ENRICHED_PATH)
    jobs = jobs[jobs["is_us"].fillna(False) & ~jobs["is_stale"] & ~jobs["is_internship"]]
    jobs = role_fit(jobs, candidate, job_socs)
    jobs = jobs[jobs["role_fit"].notna()]
    jobs = location_tiers(jobs, candidate, zips, city_index, unique_cities)

    home = zips[candidate["location"]["zip"]]
    print(f"profile '{candidate['name']}': home {home[2]}, {home[3]}  |  fitting jobs: {len(jobs):,}")
    print("\nlocation tiers:\n",
          jobs.groupby(["location_tier", "location_tier_label"]).size().to_string())

    cols = ["company_name", "title", "workplace_type", "location_display",
            "location_tier_label", "nearest_miles", "nearest_location"]
    print("\nclosest hybrid/onsite jobs:\n",
          jobs[jobs["location_tier"] > 0].sort_values(["location_tier", "nearest_miles"])
          [cols].head(20).to_string(index=False))