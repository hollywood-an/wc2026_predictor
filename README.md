# FIFA World Cup 2026 Match Predictor

Rates national teams with Elo over ~150 years of international results,
trains a 3-class (home win / draw / away win) logistic regression on top of
those ratings, then scores the 2026 World Cup fixtures and simulates the
knockout bracket.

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

- **Elo ratings**: walked forward chronologically in a single pass. Every team
  starts at 1500. The K-factor is the match-importance tier: friendly 20 →
  qualifier 30 → Nations League / Confederations Cup / Gold Cup 40 → other
  tournaments (Euro, Copa América, AFCON, Asian Cup, ...) 50 → World Cup 60.
  The home side gets +100 Elo in the expectation for non-neutral matches, and
  a margin-of-victory multiplier mirrors eloratings.net.
- **Features** (three, all derivable from results):
  - `elo_diff` — home pre-match Elo minus away pre-match Elo.
  - `importance` — the match-importance tier above.
  - `home_advantage` — 1 for the literal home team in training. For 2026
    predictions the USA/Canada/Mexico hosts get it for their *group-stage*
    games only, whichever side of the fixture they are listed on; knockouts
    are treated as neutral. There is no separate "this team is a host"
    feature — that double-counted with home advantage.
- **Tried and dropped**: rolling last-10 form (goals for/against, win rate,
  goal-difference trend), strength of schedule, major-tournament form and an
  Elo-residual feature. They are still computed into the per-team history
  that `debug_team.py` prints, but they are not model inputs: the raw form
  stats repeat what Elo already captures, and the residual let short hot
  streaks cancel real Elo gaps. Notes are in `src/feature_engineering.py`.
- **Model**: multinomial `LogisticRegression` in a scikit-learn pipeline
  (constant imputer → `StandardScaler` → classifier). Gradient boosting was
  tried first and dropped: trees can't extrapolate a large Elo gap, so strong
  favourites collapsed toward the leaf average. Friendlies are left out of
  training because their results are noisier.

  Group-stage matches use the 3-class probabilities. Knockouts reuse the
  same model — advancer probability is the renormalization
  `P(home) / (P(home) + P(away))`. No separate model.

  Neutral-venue matches (every knockout, and every group match without a
  host) are scored in both listing orders and averaged. In the training data
  the first-listed team wins slightly more often even at neutral venues, so
  the raw model gives it an edge of about 53/47 between equal teams. A World
  Cup fixture's listing order is arbitrary, so that edge is averaged out.
- **Evaluation**: temporal split — train on matches before 2022-01-01, test
  on everything after (includes the 2022 World Cup). Reports accuracy, log
  loss and a 3-class confusion matrix, next to two baselines (always predict a
  home win; predict the training class frequencies) and the same metrics with
  friendlies removed from the test set. See [Results](#results).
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

## Results

From `python main.py train` on results through 2026-03-31 (test set: 4,396
matches from 2022-01-01 on):

| Metric | Model | Baseline |
|---|---|---|
| 3-class accuracy | 59.6% | 47.5% (always home win) |
| 3-class log loss | 0.881 | 1.054 (training class frequencies) |
| Winner picked, non-draw matches (n = 3,383) | 77.4% | 61.7% (always home) / 77.2% (higher Elo) |
| 3-class accuracy, friendlies removed (n = 3,262) | 60.3% | — |

Reading these honestly: almost all of the lift over "always home" comes from
Elo itself — picking the higher-rated side is already right 77.2% of the time
on decisive matches. The regression adds calibrated win/draw/loss
probabilities and the home-advantage adjustment, which is what the bracket
simulation needs. The model never makes a draw its single most likely
outcome (draw probability tops out below the favourite's win probability).

`models/`, `data/` and `plots/` are gitignored, so these numbers are
reproduced by running `train`, not stored in the repo.

## How the predictions did

The tournament finished on 2026-07-19 (Spain 1–0 Argentina after extra time).
`python backtest.py` downloads the final results and scores the saved
predictions against them:

| | Model | Reference |
|---|---|---|
| Group-stage outcome correct (72 matches) | 45 (62.5%) | 47.2% always home win |
| Group-stage log loss | 0.904 | 1.099 uniform guess |
| Round-of-32 teams predicted | 25 of 32 | — |
| Round-of-16 teams predicted | 11 of 16 | — |
| Quarter-finalists predicted | 4 of 8 | — |
| Semi-finalists predicted | 4 of 4 | — |
| Finalists predicted | 2 of 2 | — |
| Champion | Spain (correct) | — |
| Monte Carlo P(Spain champion) | 31.6%, ranked 1st of 48 | — |

**Read this with one caveat.** These are not the predictions as they stood
before kickoff. The pre-tournament version of this code had a bug that
attached pre-match Elo ratings to the wrong rows for about half the training
matches, which flattened every probability toward 50/50. That version's
bracket picked France as champion (its Monte Carlo still ranked Spain first,
at 8.7%) and its group-stage log loss was 0.973. The bug was found and fixed
on 2026-12-02, and the model was retrained on the same results file (matches
through 2026-03-31), so no tournament result is in the training data. It is
still a fix made after the outcome was known, not a forecast registered in
advance.

A second change was made the same day, also after the results were known:
neutral matches are now averaged over both listing orders (see the Model
notes above). It flipped one near-even quarter-final (Brazil–England, from
51/49 to 48/52), which is the only reason the semi-finalists row reads 4 of 4
instead of 3 of 4. Group-stage log loss moved from 0.902 to 0.904 and the
champion pick did not change. A coin-flip match landing the right way is not
evidence of skill.

20 of the 72 group matches were draws, and the model never predicts a draw,
so 52 of 72 was the ceiling for it; it got 45 of those 52.

## Project layout

```
main.py                      CLI: `train` / `predict`
src/data_collection.py       Load Kaggle CSV, fetch+cache WC fixtures, team-name map
src/elo.py                   Chronological Elo updates
src/feature_engineering.py   Per-match feature rows + rolling team histories
src/model.py                 Train / evaluate / save the logistic model
src/predict.py               Score fixtures, simulate group stage
src/bracket.py               Knockout bracket: deterministic walk + Monte Carlo
src/visualization.py         Seaborn plots
debug_team.py                Print ratings, recent history and probabilities for one matchup
backtest.py                  Score saved predictions against the real tournament results
data/                        results.csv (you provide), cached fixtures, predictions
models/                      Trained artifacts (Elo, histories, joblib pipeline, metrics)
plots/                       Confusion matrix, feature importance, Elo bar plot, prediction distribution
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
- Third-placed teams are slotted into the Round of 32 by a backtracking
  search over FIFA's allowed-group rules. It returns a valid assignment, which
  is not always the one in FIFA's official lookup table.
- Monte Carlo samples win/draw/loss, not scorelines: a win counts as +1 goal
  difference, so group tie-breaks are coarser than the real ones.
- `K = 50` is a catch-all for every tournament that is not a friendly,
  qualifier, the three K = 40 competitions or the World Cup, so minor regional
  cups weigh the same as continental championships.
