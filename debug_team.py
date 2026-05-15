"""Diagnostic: show per-feature values and predicted probabilities for any
matchup. Run after `python main.py train`.

Usage:
    python debug_team.py France Austria
    python debug_team.py Senegal France
"""
import json
import sys
from pathlib import Path

from src.feature_engineering import FEATURE_COLUMNS, features_for_fixture, load_histories
from src.model import load_models
from src.predict import predict_match

if len(sys.argv) != 3:
    print("Usage: python debug_team.py <home_team> <away_team>")
    sys.exit(1)

home, away = sys.argv[1], sys.argv[2]

multi, metrics = load_models(Path("models"))
ratings = json.load(open("models/elo_ratings.json"))
histories = load_histories(Path("models/team_histories.pkl"))

print(f"\n=== {home}  vs  {away}  (knockout / neutral) ===\n")

for team in (home, away):
    elo = ratings.get(team, 1500.0)
    hist = histories.get(team, [])
    n = len(hist)
    n_majors = sum(1 for m in hist if m.get("importance", 0) >= 40)
    recent = list(hist)[-5:]
    print(f"{team:<22} Elo={elo:6.1f}  n_recent={n}  n_majors_in_window={n_majors}")
    for m in recent:
        print(f"    {m.get('importance',0):>2}  gf={m['gf']}  ga={m['ga']}  "
              f"opp_elo={m.get('opp_elo_pre',1500):.0f}  result={m['result']}")
print()

x = features_for_fixture(home, away, ratings, histories,
                         importance=60, home_advantage=0)
print("Feature row (home - away differences except for `importance` / `home_advantage`):")
for col in FEATURE_COLUMNS:
    val = x[col].iloc[0]
    print(f"  {col:<24} {val:+.3f}" if isinstance(val, float) else f"  {col:<24} {val}")
print()

pred = predict_match(home, away, multi, ratings, histories, stage="KNOCKOUT")
print(f"Prediction:")
print(f"  P(home win) = {pred['p_home_win']:.3f}")
print(f"  P(draw)     = {pred['p_draw']:.3f}")
print(f"  P(away win) = {pred['p_away_win']:.3f}")
print(f"  P(home advance, knockout) = {pred['p_home_advance']:.3f}")
