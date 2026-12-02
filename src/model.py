"""Train and evaluate the W/D/L model. Knockouts reuse it via renormalization.

Multinomial logistic regression on the three features in FEATURE_COLUMNS
(elo_diff, importance, home_advantage), dominated by elo_diff. Why not
gradient boosting:
  - With correlated features (elo_diff and elo_residual_diff both encode team
    strength), the GBM greedily picks one and ignores the other — and on real
    data it picked the wrong one, leaving the +247 Elo gap from France vs
    Austria barely registering in the prediction.
  - Trees can't extrapolate. A +247 elo gap gets averaged with the +200..+300
    leaf's training outcomes, so probabilities collapse toward the leaf mean
    instead of scaling with the gap. Logistic regression scales the logit
    linearly with elo_diff and gives sharp, calibrated probabilities at the
    tails — exactly what was missing.
With only three features and elo_diff carrying most of the weight, the old
"logistic-is-conservative" pathology (which was a 13-feature problem) doesn't
return.

Evaluation notes:
  - The test set is every match from the split date on, friendlies included,
    even though friendlies are filtered out of training. `competitive_only`
    reports the same metrics on the test matches that look like the training
    data (importance >= MIN_TRAIN_IMPORTANCE).
  - `baselines` gives the two numbers the model has to beat: always predicting
    a home win, and predicting the training class frequencies for every match.
  - "knockout_renormalized" is measured on all decisive (non-draw) test
    matches, not on knockout-round matches specifically.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import FEATURE_COLUMNS

MULTI_CLASSES = ["A", "D", "H"]  # away win, draw, home win
TEMPORAL_SPLIT_DATE = pd.Timestamp("2022-01-01")
# We predict WC matches (importance 60). Friendlies (importance 20) have
# noticeably noisier results — top teams rest starters, experiment
# tactically. Filtering them out leaves qualifiers and above, sharpening the
# elo_diff coefficient against the kind of matches we're actually predicting.
MIN_TRAIN_IMPORTANCE = 30


class TrainResult(NamedTuple):
    multiclass: Pipeline
    metrics: dict
    test_frame: pd.DataFrame
    importances: pd.DataFrame
    coefficients: pd.DataFrame


def _make_pipeline() -> Pipeline:
    # The imputer is a safety net: none of the three current features can be
    # missing. Standardize features so logistic regression converges quickly
    # and the coefficient on elo_diff is comparable to the others.
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000, C=1.0, solver="lbfgs",
        )),
    ])


def temporal_split(
    features: pd.DataFrame, cutoff: pd.Timestamp = TEMPORAL_SPLIT_DATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = features[features["date"] < cutoff].copy()
    test = features[features["date"] >= cutoff].copy()
    return train, test


def _decisive_metrics(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float, int]:
    """Accuracy and log loss of p(H) / (p(H) + p(A)) on the non-draw matches.

    `proba` columns follow MULTI_CLASSES. Returns (accuracy, log_loss, n).
    """
    mask = y_true != "D"
    if not mask.any():
        return float("nan"), float("nan"), 0
    p_home = proba[mask, MULTI_CLASSES.index("H")]
    p_away = proba[mask, MULTI_CLASSES.index("A")]
    renorm = p_home / (p_home + p_away)
    y_bin = (y_true[mask] == "H").astype(int)
    acc = float(accuracy_score(y_bin, (renorm >= 0.5).astype(int)))
    ll = float(log_loss(y_bin, renorm, labels=[0, 1]))
    return acc, ll, int(mask.sum())


def train_models(features: pd.DataFrame) -> TrainResult:
    train, test = temporal_split(features)
    if train.empty or test.empty:
        raise ValueError(
            "Temporal split produced an empty side. Check `date` range and "
            "the cutoff."
        )

    n_total = len(train)
    train = train[train["importance"] >= MIN_TRAIN_IMPORTANCE].copy()
    print(f"      training filter: kept {len(train):,}/{n_total:,} matches "
          f"(importance >= {MIN_TRAIN_IMPORTANCE})")

    x_train = train[FEATURE_COLUMNS].values
    x_test = test[FEATURE_COLUMNS].values
    y_train = train["outcome"].values
    y_test = test["outcome"].values

    multi = _make_pipeline()
    multi.fit(x_train, y_train)

    class_order = list(multi.named_steps["clf"].classes_)
    perm = [class_order.index(c) for c in MULTI_CLASSES]
    proba = multi.predict_proba(x_test)[:, perm]
    pred = np.array(MULTI_CLASSES)[proba.argmax(axis=1)]

    multi_acc = accuracy_score(y_test, pred)
    multi_ll = log_loss(y_test, proba, labels=MULTI_CLASSES)
    multi_cm = confusion_matrix(y_test, pred, labels=MULTI_CLASSES)

    # Knockout: drop draws on test set, ask "given a decisive outcome, who
    # wins?" using renormalized 3-class output. No second model.
    decisive_mask = y_test != "D"
    knockout_acc, knockout_ll, n_knockout = _decisive_metrics(y_test, proba)

    # Baselines on the same test set, so the model's numbers have a floor to
    # be compared against.
    prior = np.array([(y_train == c).mean() for c in MULTI_CLASSES])
    prior_proba = np.tile(prior, (len(y_test), 1))
    elo_diff_test = test["elo_diff"].values
    if decisive_mask.any():
        home_won = y_test[decisive_mask] == "H"
        always_home_decisive = float(home_won.mean())
        higher_elo_decisive = float(
            ((elo_diff_test[decisive_mask] > 0) == home_won).mean()
        )
    else:
        always_home_decisive = higher_elo_decisive = float("nan")
    baselines = {
        "always_home_accuracy": float((y_test == "H").mean()),
        "class_prior_log_loss": float(
            log_loss(y_test, prior_proba, labels=MULTI_CLASSES)
        ),
        "always_home_decisive_accuracy": always_home_decisive,
        "higher_elo_decisive_accuracy": higher_elo_decisive,
    }

    # Same metrics on the test matches that resemble the training data
    # (friendlies are filtered out of training but not out of the test set).
    comp_mask = test["importance"].values >= MIN_TRAIN_IMPORTANCE
    if comp_mask.any():
        comp_dec_acc, comp_dec_ll, comp_dec_n = _decisive_metrics(
            y_test[comp_mask], proba[comp_mask]
        )
        competitive = {
            "accuracy": float(accuracy_score(y_test[comp_mask], pred[comp_mask])),
            "log_loss": float(
                log_loss(y_test[comp_mask], proba[comp_mask], labels=MULTI_CLASSES)
            ),
            "n_test": int(comp_mask.sum()),
            "decisive_accuracy": comp_dec_acc,
            "decisive_log_loss": comp_dec_ll,
            "n_decisive": comp_dec_n,
        }
    else:
        competitive = {"n_test": 0}

    # Permutation importance — model-agnostic; doesn't depend on linear coefs.
    r = permutation_importance(
        multi, x_test, y_test, n_repeats=5, random_state=42, n_jobs=1,
        scoring="neg_log_loss",
    )
    importances = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": r.importances_mean,
        "std": r.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    clf = multi.named_steps["clf"]
    class_order = list(clf.classes_)
    coef_rows = []
    for cls, row in zip(class_order, clf.coef_):
        for fname, c in zip(FEATURE_COLUMNS, row):
            coef_rows.append({"class": cls, "feature": fname, "coef": float(c)})
    coefficients = pd.DataFrame(coef_rows)

    metrics = {
        "multiclass": {
            "accuracy": float(multi_acc),
            "log_loss": float(multi_ll),
            "confusion_matrix": multi_cm.tolist(),
            "classes": MULTI_CLASSES,
            "n_test": int(len(y_test)),
        },
        "knockout_renormalized": {
            "accuracy": knockout_acc,
            "log_loss": knockout_ll,
            "n_test": n_knockout,
            "note": "Derived from 3-class probs as p(H) / (p(H) + p(A)) on decisive matches.",
        },
        "baselines": baselines,
        "competitive_only": competitive,
        "feature_columns": FEATURE_COLUMNS,
        "model": "LogisticRegression",
    }

    test_frame = test.copy()
    for cls, idx in zip(MULTI_CLASSES, range(3)):
        test_frame[f"prob_{cls}"] = proba[:, idx]
    test_frame["pred"] = pred

    return TrainResult(multi, metrics, test_frame, importances, coefficients)


def save_models(result: TrainResult, dir_path: Path) -> None:
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.multiclass, dir_path / "multiclass.joblib")
    with (dir_path / "metrics.json").open("w") as f:
        json.dump(result.metrics, f, indent=2)
    result.importances.to_csv(dir_path / "feature_importances.csv", index=False)
    result.coefficients.to_csv(dir_path / "coefficients.csv", index=False)


def load_models(dir_path: Path) -> tuple[Pipeline, dict]:
    dir_path = Path(dir_path)
    multi = joblib.load(dir_path / "multiclass.joblib")
    with (dir_path / "metrics.json").open() as f:
        metrics = json.load(f)
    return multi, metrics
