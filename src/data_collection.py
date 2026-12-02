"""Load historical results and fetch/cached upcoming World Cup fixtures."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

RESULTS_CSV = Path("data/results.csv")
FIXTURES_CACHE = Path("data/wc2026_fixtures.json")
API_URL = "https://api.football-data.org/v4/competitions/WC/matches"

# 2026 hosts get a home-style edge on their group-stage games.
HOST_NATIONS_2026 = {"United States", "Canada", "Mexico"}

# Map football-data.org names -> Kaggle (results.csv) canonical names.
# Add entries as you discover mismatches when running predict.
TEAM_NAME_MAP: dict[str, str] = {
    "USA": "United States",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "IR Iran": "Iran",
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
    "Cabo Verde": "Cape Verde",
    "Cape Verde Islands": "Cape Verde",
    "DR Congo": "DR Congo",
    "Congo DR": "DR Congo",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "North Macedonia": "North Macedonia",
    "Republic of Ireland": "Republic of Ireland",
    "Trinidad and Tobago": "Trinidad and Tobago",
}


def normalize_team(name: str) -> str:
    if name is None:
        return name
    return TEAM_NAME_MAP.get(name, name)


def load_results(path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Load the Kaggle international results CSV.

    Expected columns: date, home_team, away_team, home_score, away_score,
    tournament, city, country, neutral.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Could not find {path}. Download the Kaggle dataset "
            "'International football results from 1872 to present' and put "
            "results.csv there."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(bool)
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return df


def fetch_wc_fixtures(
    api_key: str | None = None,
    cache_path: Path = FIXTURES_CACHE,
    force_refresh: bool = False,
) -> dict:
    """Fetch the WC 2026 fixture list from football-data.org, cached to disk.

    Free tier is 10 req/min and only provides scheduled/finished match data
    (no shot stats). The fixture list rarely changes; the cache is reused.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_refresh:
        with cache_path.open() as f:
            return json.load(f)

    if api_key is None:
        api_key = os.environ.get("FOOTBALL_DATA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "FOOTBALL_DATA_API_KEY is not set. Put it in a .env file or "
            "export it in your shell."
        )

    headers = {"X-Auth-Token": api_key}
    # Polite retry on 429 — free tier is 10 req/min.
    for attempt in range(3):
        resp = requests.get(API_URL, headers=headers, timeout=30)
        if resp.status_code == 429:
            time.sleep(15 * (attempt + 1))
            continue
        resp.raise_for_status()
        break
    else:
        resp.raise_for_status()

    payload = resp.json()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w") as f:
        json.dump(payload, f, indent=2)
    return payload


def fixtures_to_dataframe(payload: dict) -> pd.DataFrame:
    """Flatten the API payload into a row-per-match DataFrame, with names
    normalized to the Kaggle canonical form so they line up with training."""
    rows = []
    for m in payload.get("matches", []):
        home = normalize_team((m.get("homeTeam") or {}).get("name"))
        away = normalize_team((m.get("awayTeam") or {}).get("name"))
        if not home or not away:
            # Knockout slots are unfilled until groups resolve — skip those.
            continue
        rows.append(
            {
                "match_id": m.get("id"),
                "utc_date": m.get("utcDate"),
                "stage": m.get("stage"),
                "group": m.get("group"),
                "status": m.get("status"),
                "home_team": home,
                "away_team": away,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["utc_date"] = pd.to_datetime(df["utc_date"], errors="coerce")
        df = df.sort_values("utc_date").reset_index(drop=True)
    return df
