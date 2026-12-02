"""Score upcoming World Cup fixtures using the trained model."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_collection import HOST_NATIONS_2026
from src.feature_engineering import FEATURE_COLUMNS, features_for_fixture
from src.model import MULTI_CLASSES


def _multi_proba(model: Pipeline, x: np.ndarray) -> np.ndarray:
    """Predict probabilities and reorder columns to MULTI_CLASSES."""
    class_order = list(model.named_steps["clf"].classes_)
    perm = [class_order.index(c) for c in MULTI_CLASSES]
    return model.predict_proba(x)[:, perm]


def predict_match(
    home: str,
    away: str,
    multi_model: Pipeline,
    ratings: dict[str, float],
    histories: dict,
    stage: str = "GROUP_STAGE",
    importance: int = 60,
) -> dict:
    """Return both the 3-class outcome probabilities and a knockout-style
    advancer probability for one fixture.

    For knockouts, P(home advances) is derived from the 3-class model by
    renormalizing on the decisive outcomes: p(H) / (p(H) + p(A)).

    Home advantage:
      - Group stage: hosts (USA / Canada / Mexico) play their group games at
        home and get home_advantage=1. Everyone else is neutral. The fixture
        list sometimes names the host second (e.g. Switzerland vs Canada);
        that match is scored from the host's side and the result swapped
        back, so the host keeps its edge either way.
      - Knockout stage: 0 for everyone. FIFA treats knockout venues as
        neutral even when they physically sit in a host country.

    Neutral matches are scored in both listing orders and averaged. In the
    training data the first-listed team wins a little more often even at
    neutral venues, so the model gives it an edge (about 53/47 between equal
    teams). For a World Cup fixture the listing order is arbitrary, and
    without the averaging, swapping the two names changed the odds.
    """
    is_group = stage == "GROUP_STAGE"
    host_listed_away = (
        is_group and away in HOST_NATIONS_2026 and home not in HOST_NATIONS_2026
    )
    if host_listed_away:
        model_home, model_away, home_advantage = away, home, 1
    else:
        model_home, model_away = home, away
        home_advantage = 1 if (is_group and home in HOST_NATIONS_2026) else 0

    def class_probs(first: str, second: str) -> tuple[float, float, float]:
        """(p_first_wins, p_draw, p_second_wins) with `first` as the home side."""
        x = features_for_fixture(
            first, second, ratings, histories,
            importance=importance, home_advantage=home_advantage,
        )
        proba = _multi_proba(multi_model, x[FEATURE_COLUMNS].values)[0]
        return (
            float(proba[MULTI_CLASSES.index("H")]),
            float(proba[MULTI_CLASSES.index("D")]),
            float(proba[MULTI_CLASSES.index("A")]),
        )

    p_h, p_d, p_a = class_probs(model_home, model_away)
    if home_advantage == 0:
        # Neutral venue: average with the same match listed the other way.
        rev_a, rev_d, rev_h = class_probs(model_away, model_home)
        p_h, p_d, p_a = (p_h + rev_h) / 2, (p_d + rev_d) / 2, (p_a + rev_a) / 2
    if host_listed_away:
        # Probabilities were computed with the host as "home"; report them
        # in the fixture's own home/away order.
        p_h, p_a = p_a, p_h

    decisive = p_h + p_a
    p_home_advance = p_h / decisive if decisive > 0 else 0.5

    by_class = {"A": p_a, "D": p_d, "H": p_h}
    pred_label = max(MULTI_CLASSES, key=lambda c: by_class[c])
    return {
        "home_team": home,
        "away_team": away,
        "stage": stage,
        "p_home_win": p_h,
        "p_draw": p_d,
        "p_away_win": p_a,
        "predicted_outcome": pred_label,
        "p_home_advance": p_home_advance,
        "predicted_advancer": home if p_home_advance >= 0.5 else away,
    }


def predict_fixtures(
    fixtures: pd.DataFrame,
    multi_model: Pipeline,
    ratings: dict[str, float],
    histories: dict,
) -> pd.DataFrame:
    rows = []
    for fx in fixtures.itertuples(index=False):
        pred = predict_match(
            fx.home_team, fx.away_team,
            multi_model, ratings, histories,
            stage=getattr(fx, "stage", "GROUP_STAGE"),
        )
        pred["utc_date"] = getattr(fx, "utc_date", None)
        pred["group"] = getattr(fx, "group", None)
        rows.append(pred)
    return pd.DataFrame(rows)


# --- Group-stage simulator -------------------------------------------------

def simulate_group_stage(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute expected points per team within each group.

    Uses 3-class probabilities: expected_points = 3*p_win + 1*p_draw.
    Returns a frame sorted by group then expected points (descending) so the
    top rows of each group are the projected qualifiers.
    """
    group_preds = predictions[predictions["group"].notna()].copy()
    if group_preds.empty:
        return pd.DataFrame()

    accum: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"xpts": 0.0, "xgd": 0.0, "matches": 0}
    )
    for row in group_preds.itertuples(index=False):
        g = row.group
        home, away = row.home_team, row.away_team
        home_xpts = 3 * row.p_home_win + 1 * row.p_draw
        away_xpts = 3 * row.p_away_win + 1 * row.p_draw
        home_xgd = row.p_home_win - row.p_away_win
        accum[(g, home)]["xpts"] += home_xpts
        accum[(g, away)]["xpts"] += away_xpts
        accum[(g, home)]["xgd"] += home_xgd
        accum[(g, away)]["xgd"] -= home_xgd
        accum[(g, home)]["matches"] += 1
        accum[(g, away)]["matches"] += 1

    rows = [
        {"group": g, "team": t, **vals}
        for (g, t), vals in accum.items()
    ]
    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["group", "xpts", "xgd"], ascending=[True, False, False]
    ).reset_index(drop=True)
    table["group_rank"] = table.groupby("group").cumcount() + 1
    return table


def save_predictions(predictions: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
