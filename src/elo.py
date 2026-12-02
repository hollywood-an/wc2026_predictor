"""Elo ratings for international football, walked forward chronologically."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

INITIAL_ELO = 1500.0
HOME_FIELD_ADVANTAGE = 100.0  # Elo points added to home team for expectation.


def get_match_importance(tournament: str) -> int:
    """Importance weight, also used as the Elo K-factor.

    Friendly < qualifier < secondary cup < continental cup < World Cup.
    """
    if not isinstance(tournament, str):
        return 20
    t = tournament.lower()
    if "friendly" in t:
        return 20
    if "qualif" in t:
        return 30
    if "nations league" in t or "confederations cup" in t or "gold cup" in t:
        return 40
    if "fifa world cup" in t:
        return 60
    # UEFA Euro, Copa America, AFC Asian Cup, Africa Cup of Nations, ...
    return 50


def _expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def _margin_multiplier(goal_diff: int) -> float:
    # eloratings.net-style — dampens runaway scorelines but still rewards them.
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8.0


def compute_elo(results: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """Walk through results in date order, returning final ratings plus a
    history frame with each match's *pre-match* home/away Elo.

    Pre-match values (not post-match) are what feature engineering needs:
    they're what a predictor would have known at kickoff.
    """
    ratings: dict[str, float] = defaultdict(lambda: INITIAL_ELO)
    history = {
        "home_elo_pre": np.empty(len(results), dtype=float),
        "away_elo_pre": np.empty(len(results), dtype=float),
    }

    # Stable sort: same-day matches keep their file order, so ratings are
    # reproducible run to run.
    sorted_results = results.sort_values("date", kind="stable").reset_index(drop=False)

    for i, row in enumerate(sorted_results.itertuples(index=False)):
        home = row.home_team
        away = row.away_team
        r_home = ratings[home]
        r_away = ratings[away]

        history["home_elo_pre"][i] = r_home
        history["away_elo_pre"][i] = r_away

        hfa = 0.0 if getattr(row, "neutral", False) else HOME_FIELD_ADVANTAGE
        exp_home = _expected(r_home + hfa, r_away)

        gd = row.home_score - row.away_score
        if gd > 0:
            actual_home = 1.0
        elif gd < 0:
            actual_home = 0.0
        else:
            actual_home = 0.5

        k = get_match_importance(row.tournament)
        mult = _margin_multiplier(gd)
        delta = k * mult * (actual_home - exp_home)

        ratings[home] = r_home + delta
        ratings[away] = r_away - delta

    # Re-align history back to the caller's original index order.
    hist_df = pd.DataFrame(history, index=sorted_results["index"])
    hist_df = hist_df.sort_index()
    return dict(ratings), hist_df


def save_ratings(ratings: dict[str, float], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(ratings, f, indent=2, sort_keys=True)


def load_ratings(path: Path) -> dict[str, float]:
    with Path(path).open() as f:
        return json.load(f)
