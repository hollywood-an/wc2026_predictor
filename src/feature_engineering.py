"""Turn the date-sorted results into per-match feature rows.

Each row captures only information that would have been available at kickoff.
The model trains on the three columns in FEATURE_COLUMNS: pre-match Elo
difference, match importance and a home-advantage flag.

The walk also keeps a rolling last-N history per team (form, strength of
schedule, major-tournament form, Elo residual). Those were tried as features
and dropped (see the notes under FEATURE_COLUMNS); the history is still saved
because `debug_team.py` prints it. The walk is single-pass so a match's
outcome never leaks into its own feature row.
"""
from __future__ import annotations

import pickle
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from src.elo import get_match_importance

LAST_N = 10
MAJOR_IMPORTANCE_THRESHOLD = 40  # nations league / continental cup / WC

# Bayesian shrinkage on major-tournament form. A team with a 5-from-5 hot
# streak (Morocco 2022, Senegal AFCON) gets pulled toward a neutral prior so
# it doesn't look identical to a team with the same rate over 50+ matches.
# Pseudo-count of 5 means the prior contributes half-weight at n_majors=5.
MAJOR_PSEUDO_COUNT = 5
# Teams that *appear* in major tournaments are a selected, above-average
# subset — using a 1/3 prior pulls established sides like France down too
# hard when they have a short hot/cold window. 0.45 is roughly the empirical
# average win rate of teams that reach a continental or world tournament.
MAJOR_PRIOR_WINRATE = 0.45
MAJOR_PRIOR_GD = 0.0

FEATURE_COLUMNS = [
    "elo_diff",
    "importance",
    "home_advantage",
]
# Notes on what's intentionally NOT here:
# - Raw rolling features (gf/ga/gd/win_rate/gd_trend/sos) carry opponent-
#   strength bias that Elo already corrects for.
# - major_winrate_diff and major_gd_diff penalized teams with sparse recent
#   major samples (France) while rewarding teams whose last-N window happened
#   to contain a deep run (Morocco/Senegal). They did the opposite of the
#   tournament-team pattern they were supposed to capture.
# - elo_residual_diff measured recent over/under-performance vs Elo. With
#   coefficient equal to elo_diff's it fully cancelled real Elo gaps:
#   Spain (higher Elo, steady form) lost to France (hot recent residual)
#   despite a +83 Elo gap. The residual let short hot streaks dominate over
#   cumulative team strength, which the Elo rating already encodes properly.
# What's left: Elo itself (which already integrates form via its K-factor
# updates) plus a stage-aware home_advantage and the importance constant.

# Mild shrinkage on the Elo-residual mean toward 0 (no over/underperformance).
# Same idea as the major-form shrinkage — keeps small-history teams from
# dominating on a 2-match hot streak vs. a strong opponent.
RESIDUAL_PSEUDO_COUNT = 3


def _result_char(gf: int, ga: int) -> str:
    if gf > ga:
        return "W"
    if gf < ga:
        return "L"
    return "D"


def _team_summary(history) -> dict[str, float]:
    """Per-team rolling summary of the last-N matches.

    Not a model input any more (see the notes under FEATURE_COLUMNS); only
    `n_played` is used, to drop rows where a team has too little history.

    Returns NaN for the "major form" fields when the team has no major
    matches in its recent window, so "no major experience" stays
    distinguishable from a measured zero.
    """
    n = len(history)
    if n == 0:
        return {
            "gf_avg": 0.0, "ga_avg": 0.0, "gd_avg": 0.0,
            "win_rate": 0.0, "gd_trend": 0.0, "n_played": 0,
            "sos_avg": float("nan"),
            "elo_residual": float("nan"),
            "major_winrate": float("nan"),
            "major_gd_avg": float("nan"),
            "major_n": 0,
        }
    gf = np.array([m["gf"] for m in history])
    ga = np.array([m["ga"] for m in history])
    opp_elo = np.array([m.get("opp_elo_pre", 1500.0) for m in history], dtype=float)
    own_elo = np.array([m.get("own_elo_pre", 1500.0) for m in history], dtype=float)
    wins = sum(1 for m in history if m["result"] == "W")

    # Per-match expected score from pure Elo (no HFA — captured separately by
    # the home_advantage feature). Residual = actual outcome above expected.
    # Teams beating only weak opponents have residual ≈ 0 (Elo *predicted*
    # those wins); teams beating strong opponents have residual > 0.
    actual = np.array([
        1.0 if m["result"] == "W" else (0.5 if m["result"] == "D" else 0.0)
        for m in history
    ])
    expected = 1.0 / (1.0 + 10 ** ((opp_elo - own_elo) / 400.0))
    residual_sum = float((actual - expected).sum())
    elo_residual = residual_sum / (n + RESIDUAL_PSEUDO_COUNT)

    majors = [m for m in history if m.get("importance", 0) >= MAJOR_IMPORTANCE_THRESHOLD]
    if majors:
        m_n = len(majors)
        m_wins = sum(1 for m in majors if m["result"] == "W")
        m_sum_gd = sum(m["gf"] - m["ga"] for m in majors)
        denom = m_n + MAJOR_PSEUDO_COUNT
        major_winrate = (m_wins + MAJOR_PSEUDO_COUNT * MAJOR_PRIOR_WINRATE) / denom
        major_gd_avg = (m_sum_gd + MAJOR_PSEUDO_COUNT * MAJOR_PRIOR_GD) / denom
    else:
        major_winrate = float("nan")
        major_gd_avg = float("nan")

    return {
        "gf_avg": float(gf.mean()),
        "ga_avg": float(ga.mean()),
        "gd_avg": float((gf - ga).mean()),
        "win_rate": wins / n,
        "gd_trend": float((gf - ga).sum()),
        "n_played": n,
        "sos_avg": float(opp_elo.mean()),
        "elo_residual": elo_residual,
        "major_winrate": float(major_winrate),
        "major_gd_avg": float(major_gd_avg),
        "major_n": len(majors),
    }


def _diff(a: float, b: float) -> float:
    # NaN - x or x - NaN should stay NaN (missing, not zero).
    if pd.isna(a) or pd.isna(b):
        return float("nan")
    return a - b


def build_features(
    results: pd.DataFrame,
    elo_history: pd.DataFrame,
    last_n: int = LAST_N,
    min_history: int = 5,
) -> tuple[pd.DataFrame, dict[str, deque]]:
    """Build the per-match feature frame and return the final per-team history.

    The history dict is what `predict.py` needs to score an unplayed fixture
    using the freshest available form snapshot.

    Rows where either team has fewer than `min_history` prior matches are
    dropped — early rolling stats are too noisy to train on.
    """
    # Attach each match's pre-match Elo by index label *before* sorting.
    # `elo_history` is indexed like `results`; joining by position after a
    # re-sort is wrong because sort_values' default quicksort is not stable,
    # so same-day matches get shuffled and pick up another match's Elo.
    df = (
        results.join(elo_history)
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
    )
    if df[["home_elo_pre", "away_elo_pre"]].isna().any().any():
        raise ValueError(
            "elo_history does not line up with results; pass the frame "
            "returned by compute_elo() for these same results."
        )

    histories: dict[str, deque] = defaultdict(lambda: deque(maxlen=last_n))
    rows = []

    for row in df.itertuples(index=False):
        home, away = row.home_team, row.away_team
        home_summary = _team_summary(histories[home])
        away_summary = _team_summary(histories[away])

        gd = row.home_score - row.away_score
        if gd > 0:
            outcome = "H"
        elif gd < 0:
            outcome = "A"
        else:
            outcome = "D"

        importance = get_match_importance(row.tournament)

        feat = {
            "date": row.date,
            "home_team": home,
            "away_team": away,
            "tournament": row.tournament,
            "elo_diff": row.home_elo_pre - row.away_elo_pre,
            "home_elo_pre": row.home_elo_pre,
            "away_elo_pre": row.away_elo_pre,
            "importance": importance,
            "home_advantage": 0 if bool(row.neutral) else 1,
            "home_n_played": home_summary["n_played"],
            "away_n_played": away_summary["n_played"],
            "outcome": outcome,
        }
        rows.append(feat)

        histories[home].append({
            "gf": int(row.home_score),
            "ga": int(row.away_score),
            "result": _result_char(row.home_score, row.away_score),
            "opp_elo_pre": float(row.away_elo_pre),
            "own_elo_pre": float(row.home_elo_pre),
            "importance": importance,
        })
        histories[away].append({
            "gf": int(row.away_score),
            "ga": int(row.home_score),
            "result": _result_char(row.away_score, row.home_score),
            "opp_elo_pre": float(row.home_elo_pre),
            "own_elo_pre": float(row.away_elo_pre),
            "importance": importance,
        })

    feat_df = pd.DataFrame(rows)
    mask = (feat_df["home_n_played"] >= min_history) & (
        feat_df["away_n_played"] >= min_history
    )
    feat_df = feat_df[mask].reset_index(drop=True)
    return feat_df, histories


def features_for_fixture(
    home: str,
    away: str,
    ratings: dict[str, float],
    histories: dict[str, deque],
    importance: int = 60,
    home_advantage: int = 0,
) -> pd.DataFrame:
    """Single-row feature frame for an unplayed match."""
    from src.elo import INITIAL_ELO

    home_summary = _team_summary(histories.get(home, deque()))
    away_summary = _team_summary(histories.get(away, deque()))
    r_home = ratings.get(home, INITIAL_ELO)
    r_away = ratings.get(away, INITIAL_ELO)

    row = {
        "elo_diff": r_home - r_away,
        "importance": importance,
        "home_advantage": home_advantage,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def save_histories(histories: dict[str, deque], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plain = {team: list(dq) for team, dq in histories.items()}
    with path.open("wb") as f:
        pickle.dump({"last_n": LAST_N, "histories": plain}, f)


def load_histories(path: Path) -> dict[str, deque]:
    with Path(path).open("rb") as f:
        blob = pickle.load(f)
    maxlen = blob.get("last_n", LAST_N)
    return {team: deque(items, maxlen=maxlen) for team, items in blob["histories"].items()}
