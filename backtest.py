"""Score the saved 2026 predictions against the real tournament results.

Run after `python main.py predict --monte-carlo`:

    python backtest.py            # reuses data/wc2026_results.json if present
    python backtest.py --refresh  # re-download the results

The final results come from the same football-data.org endpoint as the
fixtures. They are cached to their own file so the fixture cache that
`predict` reads is left untouched.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import log_loss

from src.data_collection import fetch_wc_fixtures, normalize_team
from src.model import MULTI_CLASSES

RESULTS_CACHE = Path("data/wc2026_results.json")
PREDICTIONS_CSV = Path("data/wc2026_predictions.csv")
BRACKET_CSV = Path("data/wc2026_bracket.csv")
MC_CSV = Path("data/wc2026_monte_carlo.csv")
OUT_JSON = Path("data/wc2026_backtest.json")

# Bracket round name -> football-data.org stage name.
ROUND_STAGES = {
    "R32": "LAST_32",
    "R16": "LAST_16",
    "QF": "QUARTER_FINALS",
    "SF": "SEMI_FINALS",
    "Final": "FINAL",
}


def load_actual(payload: dict) -> pd.DataFrame:
    """One row per finished match, with team names in the Kaggle form."""
    rows = []
    for m in payload.get("matches", []):
        if m.get("status") != "FINISHED":
            continue
        score = m.get("score") or {}
        full_time = score.get("fullTime") or {}
        rows.append({
            "stage": m.get("stage"),
            "home_team": normalize_team((m.get("homeTeam") or {}).get("name")),
            "away_team": normalize_team((m.get("awayTeam") or {}).get("name")),
            "home_goals": full_time.get("home"),
            "away_goals": full_time.get("away"),
            # HOME_TEAM / AWAY_TEAM / DRAW; includes extra time and penalties.
            "winner": score.get("winner"),
        })
    return pd.DataFrame(rows)


def score_group_stage(predictions: pd.DataFrame, actual: pd.DataFrame) -> dict:
    """3-class accuracy and log loss on the group matches, with baselines."""
    groups = actual[actual["stage"] == "GROUP_STAGE"].copy()
    groups["outcome"] = "D"
    groups.loc[groups["home_goals"] > groups["away_goals"], "outcome"] = "H"
    groups.loc[groups["home_goals"] < groups["away_goals"], "outcome"] = "A"

    merged = predictions.merge(groups, on=["home_team", "away_team"], how="inner")
    if merged.empty:
        return {"n_matches": 0}

    # Columns in MULTI_CLASSES order: away win, draw, home win.
    proba = merged[["p_away_win", "p_draw", "p_home_win"]].to_numpy()
    correct = merged["predicted_outcome"] == merged["outcome"]
    decisive = merged[merged["outcome"] != "D"]
    favourite_won = (
        (decisive["p_home_win"] > decisive["p_away_win"]) == (decisive["outcome"] == "H")
    )
    return {
        "n_matches": int(len(merged)),
        "n_correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "log_loss": float(log_loss(merged["outcome"], proba, labels=MULTI_CLASSES)),
        "baseline_always_home_accuracy": float((merged["outcome"] == "H").mean()),
        "baseline_uniform_log_loss": math.log(3),
        "n_decisive": int(len(decisive)),
        "decisive_favourite_won": int(favourite_won.sum()),
        "actual_outcomes": merged["outcome"].value_counts().to_dict(),
    }


def score_bracket(bracket: pd.DataFrame, actual: pd.DataFrame) -> dict:
    """How many of the teams that really reached each round were predicted to."""
    rounds = {}
    for round_name, stage in ROUND_STAGES.items():
        real = actual[actual["stage"] == stage]
        real_teams = set(real["home_team"]) | set(real["away_team"])
        if not real_teams:
            continue
        predicted = bracket[bracket["round"] == round_name]
        predicted_teams = set(predicted["home_team"]) | set(predicted["away_team"])
        rounds[round_name] = {
            "correct": len(real_teams & predicted_teams),
            "of": len(real_teams),
            "missed": sorted(real_teams - predicted_teams),
        }

    result = {"rounds": rounds}
    final = actual[actual["stage"] == "FINAL"]
    predicted_final = bracket[bracket["round"] == "Final"]
    if not final.empty and not predicted_final.empty:
        f = final.iloc[0]
        result["actual_champion"] = f["home_team"] if f["winner"] == "HOME_TEAM" else f["away_team"]
        result["predicted_champion"] = predicted_final.iloc[0]["winner"]
        result["champion_correct"] = result["actual_champion"] == result["predicted_champion"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true",
                        help="Re-download the results even if cached.")
    args = parser.parse_args()

    load_dotenv()
    payload = fetch_wc_fixtures(
        api_key=os.environ.get("FOOTBALL_DATA_API_KEY"),
        cache_path=RESULTS_CACHE,
        force_refresh=args.refresh,
    )
    actual = load_actual(payload)
    if actual.empty:
        print("No finished matches in the results yet.")
        return 1

    predictions = pd.read_csv(PREDICTIONS_CSV)
    report = {"group_stage": score_group_stage(predictions, actual)}

    g = report["group_stage"]
    print(f"Finished matches: {len(actual)}")
    if g["n_matches"]:
        print(f"\nGroup stage ({g['n_matches']} matches, actual outcomes {g['actual_outcomes']})")
        print(f"  correct outcome : {g['n_correct']}/{g['n_matches']} = {g['accuracy']:.1%}"
              f"   (always home win: {g['baseline_always_home_accuracy']:.1%})")
        print(f"  log loss        : {g['log_loss']:.3f}"
              f"   (uniform 1/3 guess: {g['baseline_uniform_log_loss']:.3f})")
        print(f"  non-draw matches: favourite won {g['decisive_favourite_won']}/{g['n_decisive']}")

    if BRACKET_CSV.exists():
        bracket = pd.read_csv(BRACKET_CSV)
        report["bracket"] = score_bracket(bracket, actual)
        b = report["bracket"]
        print("\nDeterministic bracket (teams that really reached each round)")
        for round_name, r in b["rounds"].items():
            missed = f"   missed: {', '.join(r['missed'])}" if r["missed"] and r["of"] <= 8 else ""
            print(f"  {round_name:<5}: {r['correct']}/{r['of']}{missed}")
        if "actual_champion" in b:
            verdict = "correct" if b["champion_correct"] else "wrong"
            print(f"  champion: predicted {b['predicted_champion']}, "
                  f"actual {b['actual_champion']} ({verdict})")

        if MC_CSV.exists() and "actual_champion" in b:
            mc = pd.read_csv(MC_CSV).reset_index(drop=True)
            row = mc.index[mc["team"] == b["actual_champion"]]
            if len(row):
                rank = int(row[0]) + 1
                p = float(mc.loc[row[0], "p_champion"])
                report["monte_carlo"] = {
                    "champion": b["actual_champion"], "p_champion": p, "rank": rank,
                }
                print(f"\nMonte Carlo: P({b['actual_champion']} champion) = {p:.1%} "
                      f"(rank {rank} of {len(mc)})")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
