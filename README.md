# FIFA World Cup 2026 Match Predictor

Trains logistic-regression models on ~150 years of international football
results, then scores the upcoming 2026 World Cup fixtures.

## Data sources

Two, by necessity. The Kaggle dataset has rich history but stops at "now"; the
football-data.org API has scheduled WC matches but no history worth training on.

1. **Kaggle — "International football results from 1872 to present"**
   Download `results.csv` manually and place it at `data/results.csv`.
   Schema: `date, home_team, away_team, home_score, away_score, tournament, city, country, neutral`.
2. **football-data.org v4** (free tier, 10 req/min, fixtures/results only — no
   shot/possession/player stats).
   - Endpoint: `https://api.football-data.org/v4/competitions/WC/matches`
   - Auth: `X-Auth-Token` header, key read from env var `FOOTBALL_DATA_API_KEY`
   - The fixture payload is cached to `data/wc2026_fixtures.json` after the
     first request; re-use `--refresh` to force a re-fetch.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and paste your football-data.org API key
```

Download `results.csv` from Kaggle into `data/`.

## Usage

```bash
# Train. Reads data/results.csv, writes models/ and plots/.
python main.py train

# Predict. Reads models/, fetches fixtures (cached), writes data/wc2026_predictions.csv.
python main.py predict

# Force a re-fetch of the fixture list:
python main.py predict --refresh
```

## What it does

- **Elo ratings**: walked forward chronologically in a single pass. K-factor is
  the same number used as the match-importance feature: friendly 20 → qualifier
  30 → minor cup 40 → continental cup 50 → World Cup 60. Margin-of-victory
  multiplier mirrors eloratings.net.
- **Features** (all derivable from results):
  - Elo difference
  - Rolling avg goals scored & conceded over last 10 internationals
  - Win rate, goal-difference average and goal-difference trend over last 10
  - **Strength of schedule** — mean Elo of recent opponents per team. Without
    this, a team beating weak opponents looks the same as a team beating
    strong opponents at the same win rate.
  - **Major-tournament form** — win rate and avg goal diff over the team's
    recent matches *in continental/World Cup-level matches only* (importance
    ≥ 40). Captures "tournament team" patterns (France, Germany, Argentina
    raise their level for majors) that flat rolling form misses.
  - Match-importance weight
  - Home-field advantage flag — set for the literal home team in training;
    for 2026 predictions, the USA/Canada/Mexico hosts get it for their
    *group-stage* games only (knockouts at neutral venues, even physically
    in a host country, are treated as neutral). No separate "this team is a
    host" feature — that double-counted with home advantage and overfit to
    CONCACAF schedule strength.
- **Model**: HistGradientBoostingClassifier — gradient boosting on the 13
  features above. Two reasons over the original logistic regression:
  - It captures non-linear interactions (e.g. "elo gap matters more when both
    teams have major-tournament experience").
  - It pushes probabilities away from 0.5 when the input is decisive, fixing
    the "every favorite hovers around 55%" pathology that made compounded
    bracket probabilities collapse for strong teams.

  Group-stage matches use the raw 3-class probabilities. Knockouts reuse the
  same model — advancer probability is the renormalization
  `P(home) / (P(home) + P(away))`. No separate model, no data dropped.
- **Evaluation**: temporal split — train on pre-2022, test on 2022+
  (includes the 2022 World Cup). Reports accuracy, log loss, and a 3-class
  confusion matrix.
- **Group sim**: expected points per team within each group (3·p(win) +
  1·p(draw)), sorted to project group standings.
- **Knockout bracket**: uses FIFA's published 2026 R32 pairings (1A vs
  3rd-from-{C,E,F,H,I}, 1E vs 3rd-from-{A,B,C,D,F}, …) plus the R16/QF/SF/Final
  wiring (W73 vs W75 → W89, etc.). Third-place slots are filled by the top 8
  3rd-placed teams via constraint-satisfying backtracking. Deterministic mode
  picks each match by the higher renormalized win probability; Monte Carlo
  mode samples both group outcomes and knockout outcomes.

## Bracket prediction

```bash
# Just the deterministic bracket (printed by default with `predict`):
python main.py predict

# Add Monte Carlo with 10,000 simulated tournaments:
python main.py predict --monte-carlo

# Custom iteration count and seed:
python main.py predict --monte-carlo 50000 --seed 7
```
Monte Carlo writes per-team round-by-round survival probabilities to
`data/wc2026_monte_carlo.csv`. The deterministic walk writes the full bracket
path (every R32→Final match with its predicted winner) to
`data/wc2026_bracket.csv`.

## Project layout

```
main.py                      CLI: `train` / `predict`
src/data_collection.py       Load Kaggle CSV, fetch+cache WC fixtures, team-name map
src/elo.py                   Chronological Elo updates
src/feature_engineering.py   Per-match feature rows + rolling team histories
src/model.py                 Train / evaluate / save logistic models
src/predict.py               Score fixtures, simulate group stage
src/visualization.py         Seaborn plots
data/                        results.csv (you provide), cached fixtures, predictions
models/                      Trained artifacts (Elo, histories, joblib pipelines)
plots/                       Confusion matrix, coefficients, Elo bar plot
```

## Limitations

- Free-tier football-data.org gives fixtures only — no advanced stats. The
  feature set is intentionally restricted to what's derivable from results.
- Team names diverge between sources (`USA` vs. `United States`,
  `Korea Republic` vs. `South Korea`). `src/data_collection.py:TEAM_NAME_MAP`
  has the known mappings — add to it when the predict step warns about an
  unknown team.
- Knockout fixtures in the API have empty team slots until the draw resolves;
  those rows are skipped automatically.
