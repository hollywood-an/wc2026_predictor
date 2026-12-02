"""WC 2026 knockout bracket: deterministic walk + Monte-Carlo champion stats.

Bracket structure is the FIFA published one (R32 pairings, then R16/QF/SF/Final
match wiring). Source: 2026 FIFA World Cup knockout-stage match schedule.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.predict import predict_match

# Round of 32: (match_id, home_slot, away_slot, allowed_3rd_groups).
# allowed is None for "regular" pairings; a frozenset of group letters for the
# eight slots that hold a third-placed team (1A vs "3rd-from-{C,E,F,H,I}", ...).
R32_FIXTURES = [
    (73, "2A", "2B", None),
    (74, "1E", "3rd", frozenset("ABCDF")),
    (75, "1F", "2C", None),
    (76, "1C", "2F", None),
    (77, "1I", "3rd", frozenset("CDFGH")),
    (78, "2E", "2I", None),
    (79, "1A", "3rd", frozenset("CEFHI")),
    (80, "1L", "3rd", frozenset("EHIJK")),
    (81, "1D", "3rd", frozenset("BEFIJ")),
    (82, "1G", "3rd", frozenset("AEHIJ")),
    (83, "2K", "2L", None),
    (84, "1H", "2J", None),
    (85, "1B", "3rd", frozenset("EFGIJ")),
    (86, "1J", "2H", None),
    (87, "1K", "3rd", frozenset("DEIJL")),
    (88, "2D", "2G", None),
]

# (match_id, source_match_a, source_match_b) — winner of A plays winner of B.
R16_PAIRS = [
    (89, 74, 77), (90, 73, 75), (91, 76, 78), (92, 79, 80),
    (93, 83, 84), (94, 81, 82), (95, 86, 88), (96, 85, 87),
]
QF_PAIRS = [(97, 89, 90), (98, 93, 94), (99, 91, 92), (100, 95, 96)]
SF_PAIRS = [(101, 97, 98), (102, 99, 100)]
FINAL_PAIR = (104, 101, 102)


def _group_letter(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip().upper()
    if s.startswith("GROUP_") or s.startswith("GROUP "):
        return s[6:].strip()
    return s[-1] if s else None


def _assign_thirds(third_groups: list[str]) -> dict[int, str] | None:
    """Map each "3rd-placer" R32 slot to one of the eight advancing teams
    (by group letter), respecting FIFA's allowed-groups constraint.

    Backtracking — finishes instantly. The chosen assignment is *a* valid one;
    FIFA's published rotation chart sometimes prefers a specific one when
    multiple satisfy the constraints. Close enough for a bracket projection.
    """
    slots = [(m_id, allowed) for m_id, _, a, allowed in R32_FIXTURES if a == "3rd"]
    assignment: dict[int, str] = {}

    def solve(idx: int, remaining: set[str]) -> bool:
        if idx == len(slots):
            return True
        m_id, allowed = slots[idx]
        for g in sorted(remaining):
            if g in allowed:
                assignment[m_id] = g
                remaining.remove(g)
                if solve(idx + 1, remaining):
                    return True
                remaining.add(g)
        return False

    if not solve(0, set(third_groups)):
        return None
    return assignment


# --- Group standings (deterministic xPts and sampled) ----------------------

def _build_group_state(predictions: pd.DataFrame):
    """{group_letter -> list of (home, away, p_h, p_d, p_a)}."""
    by_group: dict[str, list] = defaultdict(list)
    for r in predictions.itertuples(index=False):
        letter = _group_letter(getattr(r, "group", None))
        if not letter:
            continue
        by_group[letter].append(
            (r.home_team, r.away_team, r.p_home_win, r.p_draw, r.p_away_win)
        )
    return by_group


def _deterministic_standings(by_group) -> pd.DataFrame:
    rows = []
    for grp, matches in by_group.items():
        stats: dict[str, dict] = defaultdict(lambda: {"pts": 0.0, "gd": 0.0})
        for home, away, p_h, p_d, p_a in matches:
            stats[home]["pts"] += 3 * p_h + p_d
            stats[away]["pts"] += 3 * p_a + p_d
            stats[home]["gd"] += p_h - p_a
            stats[away]["gd"] -= p_h - p_a
        for t, s in stats.items():
            rows.append({"group": grp, "team": t, "pts": s["pts"], "gd": s["gd"]})
    df = pd.DataFrame(rows).sort_values(
        ["group", "pts", "gd"], ascending=[True, False, False]
    ).reset_index(drop=True)
    df["rank"] = df.groupby("group").cumcount() + 1
    return df


def _sample_standings(by_group, rng) -> pd.DataFrame:
    """Sample W/D/L for every group fixture; rank teams within group."""
    rows = []
    for grp, matches in by_group.items():
        stats: dict[str, dict] = defaultdict(lambda: {"pts": 0, "gd": 0, "gf": 0})
        for home, away, p_h, p_d, p_a in matches:
            r = rng.random()
            if r < p_h:
                stats[home]["pts"] += 3
                stats[home]["gd"] += 1; stats[away]["gd"] -= 1
                stats[home]["gf"] += 1
            elif r < p_h + p_d:
                stats[home]["pts"] += 1; stats[away]["pts"] += 1
            else:
                stats[away]["pts"] += 3
                stats[away]["gd"] += 1; stats[home]["gd"] -= 1
                stats[away]["gf"] += 1
        items = sorted(
            [(t, s["pts"], s["gd"], s["gf"], rng.random()) for t, s in stats.items()],
            key=lambda x: (-x[1], -x[2], -x[3], x[4]),
        )
        for rank, (t, pts, gd, gf, tb) in enumerate(items, start=1):
            rows.append({
                "group": grp, "team": t, "pts": pts, "gd": gd,
                "gf": gf, "tb": tb, "rank": rank,
            })
    return pd.DataFrame(rows)


def _pick_qualifiers(standings: pd.DataFrame) -> dict[str, str]:
    """Resolve slot placeholders ('1A', '2C', '3rd_M79', ...) to teams."""
    slots: dict[str, str] = {}
    for grp, sub in standings.groupby("group"):
        teams = sub.sort_values("rank")["team"].tolist()
        if len(teams) >= 1:
            slots[f"1{grp}"] = teams[0]
        if len(teams) >= 2:
            slots[f"2{grp}"] = teams[1]

    # Rank the third-placed teams across groups. Sampled standings carry the
    # same tie-breakers used inside a group (wins proxy `gf`, then a random
    # draw `tb`). Without them, the many integer ties on points and goal
    # difference were settled by row order, which always favoured the groups
    # listed first.
    thirds = standings[standings["rank"] == 3]
    sort_cols = ["pts", "gd"] + [c for c in ("gf", "tb") if c in thirds.columns]
    thirds = thirds.sort_values(sort_cols, ascending=False, kind="stable").head(8)
    assignment = _assign_thirds(thirds["group"].tolist())
    if assignment is None:
        return slots
    third_team_by_group = dict(zip(thirds["group"], thirds["team"]))
    for match_id, group_letter in assignment.items():
        slots[f"3rd_M{match_id}"] = third_team_by_group[group_letter]
    return slots


# --- Knockout walker -------------------------------------------------------

class _ProbCache:
    """Lazy cache of (home, away) -> p_home_advance. Each unique pairing only
    asks the model once even across 10k MC iterations."""

    def __init__(self, multi_model, ratings, histories):
        self.model = multi_model
        self.ratings = ratings
        self.histories = histories
        self._cache: dict[tuple[str, str], float] = {}

    def p(self, home: str, away: str) -> float:
        key = (home, away)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        pred = predict_match(
            home, away, self.model, self.ratings, self.histories,
            stage="KNOCKOUT", importance=60,
        )
        self._cache[key] = pred["p_home_advance"]
        return self._cache[key]


def _walk_bracket(slots, cache, rng=None):
    winners: dict[int, str] = {}
    matches = []

    def play(round_name, m_id, home, away):
        p = cache.p(home, away)
        if rng is None:
            winner = home if p >= 0.5 else away
        else:
            winner = home if rng.random() < p else away
        winners[m_id] = winner
        matches.append({
            "round": round_name, "match_id": m_id,
            "home_team": home, "away_team": away,
            "p_home_advance": p, "winner": winner,
        })

    for m_id, h_slot, a_slot, _allowed in R32_FIXTURES:
        home = slots.get(h_slot)
        away = slots.get(a_slot) if a_slot != "3rd" else slots.get(f"3rd_M{m_id}")
        if home is None or away is None:
            return [], None
        play("R32", m_id, home, away)

    for pairs, round_name in (
        (R16_PAIRS, "R16"),
        (QF_PAIRS, "QF"),
        (SF_PAIRS, "SF"),
        ([FINAL_PAIR], "Final"),
    ):
        for m_id, a, b in pairs:
            play(round_name, m_id, winners[a], winners[b])

    return matches, winners[FINAL_PAIR[0]]


# --- Public API ------------------------------------------------------------

def deterministic_bracket(predictions, multi_model, ratings, histories):
    """Best-guess walk: xPts for group standings, argmax for every knockout.

    Returns (DataFrame of every knockout match, champion team or None).
    """
    by_group = _build_group_state(predictions)
    if len(by_group) < 12:
        return pd.DataFrame(), None
    standings = _deterministic_standings(by_group)
    slots = _pick_qualifiers(standings)
    cache = _ProbCache(multi_model, ratings, histories)
    matches, champion = _walk_bracket(slots, cache, rng=None)
    return pd.DataFrame(matches), champion


def monte_carlo_bracket(
    predictions, multi_model, ratings, histories,
    n_iter: int = 10000, seed: int = 42,
) -> pd.DataFrame:
    """Sample group standings + knockout outcomes n_iter times.

    Returns one row per team that reaches the Round of 32 in at least one
    simulation, with its estimated probability of reaching each round.
    """
    by_group = _build_group_state(predictions)
    if len(by_group) < 12:
        return pd.DataFrame()

    rng = random.Random(seed)
    cache = _ProbCache(multi_model, ratings, histories)

    champ_count: dict[str, int] = defaultdict(int)
    final_count: dict[str, int] = defaultdict(int)
    sf_count: dict[str, int] = defaultdict(int)
    qf_count: dict[str, int] = defaultdict(int)
    r16_count: dict[str, int] = defaultdict(int)
    r32_count: dict[str, int] = defaultdict(int)

    qf_match_ids = {97, 98, 99, 100}
    sf_match_ids = {101, 102}
    r16_match_ids = {89, 90, 91, 92, 93, 94, 95, 96}
    r32_match_ids = {m[0] for m in R32_FIXTURES}

    completed = 0
    for _ in range(n_iter):
        standings = _sample_standings(by_group, rng)
        slots = _pick_qualifiers(standings)
        matches, champion = _walk_bracket(slots, cache, rng=rng)
        if champion is None:
            continue
        completed += 1
        by_id = {m["match_id"]: m for m in matches}

        # Anyone playing a match made it to that round.
        for m_id in r32_match_ids:
            r32_count[by_id[m_id]["home_team"]] += 1
            r32_count[by_id[m_id]["away_team"]] += 1
        for m_id in r16_match_ids:
            r16_count[by_id[m_id]["home_team"]] += 1
            r16_count[by_id[m_id]["away_team"]] += 1
        for m_id in qf_match_ids:
            qf_count[by_id[m_id]["home_team"]] += 1
            qf_count[by_id[m_id]["away_team"]] += 1
        for m_id in sf_match_ids:
            sf_count[by_id[m_id]["home_team"]] += 1
            sf_count[by_id[m_id]["away_team"]] += 1
        # Final has just one match.
        final_match = by_id[FINAL_PAIR[0]]
        final_count[final_match["home_team"]] += 1
        final_count[final_match["away_team"]] += 1
        champ_count[champion] += 1

    if completed == 0:
        return pd.DataFrame()

    teams = set().union(r32_count, r16_count, qf_count, sf_count, final_count, champ_count)
    rows = [
        {
            "team": t,
            "p_r32": r32_count[t] / completed,
            "p_r16": r16_count[t] / completed,
            "p_qf": qf_count[t] / completed,
            "p_sf": sf_count[t] / completed,
            "p_final": final_count[t] / completed,
            "p_champion": champ_count[t] / completed,
        }
        for t in teams
    ]
    df = (
        pd.DataFrame(rows)
        .sort_values("p_champion", ascending=False)
        .reset_index(drop=True)
    )
    return df


def save_bracket(matches: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(path, index=False)
