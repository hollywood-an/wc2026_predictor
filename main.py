"""CLI entry point: `python main.py train` then `python main.py predict`."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.data_collection import (
    FIXTURES_CACHE,
    RESULTS_CSV,
    fetch_wc_fixtures,
    fixtures_to_dataframe,
    load_results,
)
from src.elo import compute_elo, load_ratings, save_ratings
from src.feature_engineering import (
    build_features,
    load_histories,
    save_histories,
)
from src.model import (
    load_models,
    save_models,
    train_models,
)
from src.predict import (
    predict_fixtures,
    save_predictions,
    simulate_group_stage,
)
from src.bracket import (
    deterministic_bracket,
    monte_carlo_bracket,
    save_bracket,
)
from src.visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_prediction_distribution,
    plot_top_elo,
)

MODELS_DIR = Path("models")
PLOTS_DIR = Path("plots")
PREDICTIONS_CSV = Path("data/wc2026_predictions.csv")
GROUP_TABLE_CSV = Path("data/wc2026_group_table.csv")
BRACKET_CSV = Path("data/wc2026_bracket.csv")
MC_CSV = Path("data/wc2026_monte_carlo.csv")


def cmd_train(args: argparse.Namespace) -> int:
    print(f"[1/5] Loading results from {RESULTS_CSV}")
    results = load_results(RESULTS_CSV)
    print(f"      {len(results):,} matches between "
          f"{results['date'].min().date()} and {results['date'].max().date()}")

    print("[2/5] Computing Elo ratings (single-pass, chronological)")
    ratings, elo_history = compute_elo(results)
    save_ratings(ratings, MODELS_DIR / "elo_ratings.json")

    print("[3/5] Building per-match features")
    features, histories = build_features(results, elo_history)
    print(f"      {len(features):,} trainable feature rows")
    save_histories(histories, MODELS_DIR / "team_histories.pkl")

    print("[4/5] Training models (temporal split at 2022-01-01)")
    result = train_models(features)
    save_models(result, MODELS_DIR)

    m = result.metrics["multiclass"]
    k = result.metrics["knockout_renormalized"]
    print(f"\n  3-class   | acc={m['accuracy']:.3f}  log_loss={m['log_loss']:.3f}"
          f"  n={m['n_test']}")
    print(f"  decisive  | acc={k['accuracy']:.3f}  log_loss={k['log_loss']:.3f}"
          f"  n={k['n_test']}  (non-draw matches, p(H)/(p(H)+p(A)); used for knockouts)")
    b = result.metrics["baselines"]
    print(f"  baselines | always-home acc={b['always_home_accuracy']:.3f}"
          f"  class-prior log_loss={b['class_prior_log_loss']:.3f}"
          f"  decisive: always-home={b['always_home_decisive_accuracy']:.3f}"
          f"  higher-Elo={b['higher_elo_decisive_accuracy']:.3f}")
    c = result.metrics["competitive_only"]
    if c.get("n_test"):
        print(f"  no friendlies | acc={c['accuracy']:.3f}  log_loss={c['log_loss']:.3f}"
              f"  n={c['n_test']}  decisive acc={c['decisive_accuracy']:.3f}"
              f"  (n={c['n_decisive']})")
    print(f"  confusion matrix (rows actual, cols predicted, classes={m['classes']}):")
    for cls, row in zip(m["classes"], m["confusion_matrix"]):
        print(f"    {cls}: {row}")

    print("\n  Top features by permutation importance (Δ log loss):")
    for r in result.importances.head(8).itertuples(index=False):
        print(f"    {r.feature:<24} {r.importance:+.4f}  ± {r.std:.4f}")

    print("\n  Logistic coefficients (standardized features) per class:")
    pivot = result.coefficients.pivot(
        index="feature", columns="class", values="coef"
    ).reindex(result.importances["feature"].tolist())
    cls_cols = list(pivot.columns)
    header = "    " + "feature".ljust(24) + "  " + "  ".join(f"{c:>8}" for c in cls_cols)
    print(header)
    for feat, row in pivot.iterrows():
        cells = "  ".join(f"{row[c]:+8.3f}" for c in cls_cols)
        print(f"    {feat:<24}  {cells}")

    if not args.no_plots:
        print("\n[5/5] Writing plots")
        plot_confusion_matrix(
            m["confusion_matrix"], m["classes"], PLOTS_DIR / "confusion_matrix.png"
        )
        plot_feature_importance(result.importances, PLOTS_DIR / "feature_importance.png")
        plot_top_elo(ratings, PLOTS_DIR / "top_elo.png")
    else:
        print("\n[5/5] Skipping plots (--no-plots)")

    print(f"\nArtifacts saved under {MODELS_DIR}/ and {PLOTS_DIR}/.")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    load_dotenv()
    api_key = os.environ.get("FOOTBALL_DATA_API_KEY")

    print(f"[1/4] Loading trained model from {MODELS_DIR}/")
    multi_model, _metrics = load_models(MODELS_DIR)
    ratings = load_ratings(MODELS_DIR / "elo_ratings.json")
    histories = load_histories(MODELS_DIR / "team_histories.pkl")

    print(f"[2/4] Fetching WC fixtures (cache: {FIXTURES_CACHE})")
    payload = fetch_wc_fixtures(
        api_key=api_key, cache_path=FIXTURES_CACHE, force_refresh=args.refresh
    )
    fixtures = fixtures_to_dataframe(payload)
    print(f"      {len(fixtures)} fixtures with both teams set")

    if fixtures.empty:
        print("No fixtures with confirmed teams available — try again after the draw.")
        return 1

    unknown = (
        set(fixtures["home_team"]).union(fixtures["away_team"]) - set(ratings.keys())
    )
    if unknown:
        print(f"  WARNING: {len(unknown)} team(s) absent from training data. "
              f"They'll be predicted from default Elo: {sorted(unknown)}")

    print("[3/4] Scoring matches")
    predictions = predict_fixtures(fixtures, multi_model, ratings, histories)
    save_predictions(predictions, PREDICTIONS_CSV)
    print(f"      wrote {PREDICTIONS_CSV}")

    group_table = simulate_group_stage(predictions)
    if not group_table.empty:
        group_table.to_csv(GROUP_TABLE_CSV, index=False)
        print(f"      wrote {GROUP_TABLE_CSV}")
        print("\nProjected group standings (top 2 per group qualify directly):")
        for grp, sub in group_table.groupby("group"):
            print(f"  {grp}")
            for r in sub.itertuples(index=False):
                print(f"    {int(r.group_rank)}. {r.team:<24} "
                      f"xPts={r.xpts:5.2f}  xGD={r.xgd:+.2f}")

    print("\n[4/4] Simulating knockout bracket (FIFA-published R32 pairings)")
    bracket, champion = deterministic_bracket(
        predictions, multi_model, ratings, histories
    )
    if bracket.empty:
        print("  (Not all 12 groups present — skipping bracket.)")
    else:
        save_bracket(bracket, BRACKET_CSV)
        print(f"  wrote {BRACKET_CSV}")
        _print_bracket(bracket, champion)

    if args.monte_carlo:
        n_iter = args.monte_carlo
        print(f"\nMonte Carlo: simulating {n_iter:,} tournaments")
        mc = monte_carlo_bracket(
            predictions, multi_model, ratings, histories,
            n_iter=n_iter, seed=args.seed,
        )
        if mc.empty:
            print("  (No groups to sample from — skipping.)")
        else:
            mc.to_csv(MC_CSV, index=False)
            print(f"  wrote {MC_CSV}")
            print("\n  Top 15 champion probabilities:")
            print(f"  {'team':<24} {'P(R16)':>7} {'P(QF)':>7} "
                  f"{'P(SF)':>7} {'P(Final)':>9} {'P(Champ)':>9}")
            for r in mc.head(15).itertuples(index=False):
                print(f"  {r.team:<24} {r.p_r16:>7.1%} {r.p_qf:>7.1%} "
                      f"{r.p_sf:>7.1%} {r.p_final:>9.1%} {r.p_champion:>9.1%}")

    if not args.no_plots:
        print("\nWriting prediction plot")
        plot_prediction_distribution(predictions, PLOTS_DIR / "prediction_dist.png")

    return 0


def _print_bracket(bracket: pd.DataFrame, champion: str | None) -> None:
    """Print the deterministic bracket round-by-round."""
    round_order = ["R32", "R16", "QF", "SF", "Final"]
    for rd in round_order:
        sub = bracket[bracket["round"] == rd]
        if sub.empty:
            continue
        print(f"\n  {rd}")
        for r in sub.itertuples(index=False):
            mark = "*" if r.winner == r.home_team else " "
            mark2 = "*" if r.winner == r.away_team else " "
            print(f"    {mark} {r.home_team:>22}  vs  {r.away_team:<22} {mark2}"
                  f"   p(home)={r.p_home_advance:.2f}")
    if champion:
        print(f"\n  >>> Predicted champion: {champion}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FIFA World Cup 2026 match predictor")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train models on the Kaggle results CSV")
    train.add_argument("--no-plots", action="store_true")
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="Predict outcomes for 2026 WC fixtures")
    predict.add_argument(
        "--refresh", action="store_true",
        help="Re-fetch fixtures from the API even if cached.",
    )
    predict.add_argument(
        "--monte-carlo", nargs="?", type=int, const=10000, default=0,
        metavar="N",
        help="Run Monte Carlo with N iterations (default 10000 when "
             "the flag is given without a number).",
    )
    predict.add_argument(
        "--seed", type=int, default=42, help="RNG seed for Monte Carlo.",
    )
    predict.add_argument("--no-plots", action="store_true")
    predict.set_defaults(func=cmd_predict)

    return parser


def main() -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
