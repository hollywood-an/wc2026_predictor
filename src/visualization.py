"""Seaborn plots for evaluating the model and inspecting predictions."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_confusion_matrix(cm, classes, out_path: Path) -> Path:
    cm = np.asarray(cm)
    cm_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_pct, annot=cm, fmt="d", cmap="Blues",
        xticklabels=classes, yticklabels=classes, ax=ax, cbar=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("3-class confusion matrix (rows normalized)")
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=140)
    plt.close(fig)
    return out_path


def plot_feature_importance(imp_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot permutation feature importances (mean ± std, sorted)."""
    df = imp_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(df))))
    ax.barh(df["feature"], df["importance"], xerr=df.get("std"),
            color="steelblue", ecolor="gray")
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("Permutation importance (Δ log loss)")
    ax.set_title("Feature importance — logistic regression (permutation)")
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=140)
    plt.close(fig)
    return out_path


def plot_top_elo(ratings: dict[str, float], out_path: Path, top: int = 25) -> Path:
    df = (
        pd.DataFrame({"team": list(ratings.keys()), "elo": list(ratings.values())})
        .sort_values("elo", ascending=False)
        .head(top)
    )
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(df) + 1))
    sns.barplot(data=df, x="elo", y="team", orient="h", color="steelblue", ax=ax)
    ax.set_title(f"Top {top} teams by current Elo")
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=140)
    plt.close(fig)
    return out_path


def plot_prediction_distribution(predictions: pd.DataFrame, out_path: Path) -> Path:
    melted = predictions.melt(
        id_vars=["home_team", "away_team"],
        value_vars=["p_home_win", "p_draw", "p_away_win"],
        var_name="outcome", value_name="probability",
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.violinplot(data=melted, x="outcome", y="probability", inner="box", ax=ax)
    ax.set_title("Distribution of predicted outcome probabilities")
    fig.tight_layout()
    fig.savefig(_ensure_dir(out_path), dpi=140)
    plt.close(fig)
    return out_path
