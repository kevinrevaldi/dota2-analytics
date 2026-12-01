"""Predict DreamLeague Season 30 with Elo ratings + Monte Carlo simulation.

Tournament (verified 1 Dec 2026 from ESL's published field as reported by
multiple outlets mirroring Liquipedia data; the Liquipedia page itself
returned HTTP 403 from this network):

    DreamLeague Season 30, online (Europe), 2-13 December 2026,
    24 teams, $750,000. Swiss stage Dec 2-7: six Bo3 rounds, top 8
    advance. Playoffs Dec 8-13: 8-team double elimination, Bo3 series,
    Bo5 grand final.

Method:
    * Per-game win probability from Elo (models/team_ratings.json):
      P(A beats B) = 1 / (1 + 10 ** (-(Ra - Rb) / 400)).
    * Series probabilities derived from the game probability
      (Bo3: p^2 * (3 - 2p); Bo5: p^3 * (1 + 3q + 6q^2), q = 1 - p).
    * The full tournament is simulated 10,000 times (seeded RNG).

Documented assumptions / simplifications:
    * The official Swiss draw was not published yet, so round 1 pairings
      are drawn at random; later rounds pair teams on equal records
      (Buchholz, then Elo, as the ordering inside a record group) and
      avoid rematches where a simple swap makes that possible.
    * Final Swiss ranking: series wins, then Buchholz (sum of opponents'
      series wins), then Elo. ESL's extra play-in tiebreaker bracket for
      the last playoff seed is NOT simulated.
    * Playoff seeding follows the standard 1v8 / 4v5 / 2v7 / 3v6 upper
      bracket layout; the grand final has no bracket reset.
    * Team Tidebound and RISE have no team-id league matches in the
      180-day OpenDota window, so they enter at the 1500 default rating
      and are flagged "no_data" in the output.

Run:  python src/predict_tournament.py [--sims 10000]
Writes models/dreamleague_prediction.json.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RATINGS_PATH = ROOT / "models" / "team_ratings.json"
OUT_PATH = ROOT / "models" / "dreamleague_prediction.json"

TOURNAMENT = {
    "name": "DreamLeague Season 30",
    "dates": "2026-12-02 to 2026-12-13",
    "location": "Online (Europe)",
    "prize_pool_usd": 750000,
    "format": "Swiss stage: 6 rounds, all Bo3, top 8 advance; "
              "Playoffs: 8-team double elimination, Bo3, Bo5 grand final",
}

# The 24 confirmed participants (ESL's published list, 1 Dec 2026) mapped
# to their OpenDota team name in team_ratings.json (None = no data).
PARTICIPANTS: dict[str, str | None] = {
    "Aurora Gaming": "Aurora Gaming",
    "CyberHero": "CyberHero",
    "DO KONCA": "DO KONCA",
    "Froglings": "Froglings",
    "GamerLegion": "GamerLegion",
    "HULIGANI": "HULIGANI",
    "IC x Insanity": "Inner Circle x Insanity",
    "LEGION": "LEGION",
    "LGD Gaming": "LGD Gaming",
    "Natus Vincere": "Natus Vincere",
    "OG": "OG",
    "PARIVISION": "PARIVISION",
    "PlayTime": "PlayTime",
    "RISE": None,
    "Team Liquid": "Team Liquid",
    "Team Lynx": "Team Lynx",
    "Team Nemesis": "Team Nemesis",
    "Team Resilience": "Team Resilience",
    "Team Spirit": "Team Spirit",
    "Team Tidebound": None,
    "Team Yandex": "Team Yandex",
    "Xtreme Gaming": "Xtreme Gaming",
    "Yellow Submarine": "Yellow Submarine",
    "1w Team": "1win",
}

DEFAULT_ELO = 1500.0


def game_prob(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(ra - rb) / 400.0))


def series_prob(p_game: float, wins_needed: int) -> float:
    """Probability of winning a best-of-(2n-1) series given game prob p."""
    if wins_needed == 2:  # Bo3
        p = p_game
        return p * p * (3.0 - 2.0 * p)
    if wins_needed == 3:  # Bo5
        p, q = p_game, 1.0 - p_game
        return p ** 3 * (1.0 + 3.0 * q + 6.0 * q * q)
    raise ValueError(wins_needed)


def play_series(rng: random.Random, pa_series: float) -> bool:
    """True if team A wins the series."""
    return rng.random() < pa_series


def swiss_pairings(order: list[str], played: set[frozenset],
                   rng: random.Random) -> list[tuple[str, str]]:
    """Pair adjacent teams in `order`, swapping to avoid rematches."""
    pool = list(order)
    pairs = []
    while len(pool) >= 2:
        a = pool.pop(0)
        idx = 0
        # find the first opponent a has not played; small lookahead swap
        for j, cand in enumerate(pool):
            if frozenset((a, cand)) not in played:
                idx = j
                break
        b = pool.pop(idx)
        pairs.append((a, b))
    return pairs


def simulate_once(teams: list[str], elo: dict[str, float],
                  rng: random.Random) -> dict[str, int]:
    """Return final placement (1..24) per team for one simulated run."""
    wins: Counter = Counter()
    losses: Counter = Counter()
    opponents: dict[str, list[str]] = defaultdict(list)
    played: set[frozenset] = set()

    def buchholz(t: str) -> int:
        return sum(wins[o] for o in opponents[t])

    # ---- Swiss stage: 6 rounds ----
    order = list(teams)
    rng.shuffle(order)  # round 1: no published draw -> random pairing
    for rnd in range(6):
        if rnd > 0:
            order = sorted(teams,
                           key=lambda t: (-wins[t], -buchholz(t), -elo[t]))
        for a, b in swiss_pairings(order, played, rng):
            played.add(frozenset((a, b)))
            opponents[a].append(b)
            opponents[b].append(a)
            p = series_prob(game_prob(elo[a], elo[b]), 2)
            if play_series(rng, p):
                wins[a] += 1
                losses[b] += 1
            else:
                wins[b] += 1
                losses[a] += 1

    ranked = sorted(teams,
                    key=lambda t: (-wins[t], -buchholz(t), -elo[t]))
    placement: dict[str, int] = {}
    for i, t in enumerate(ranked[8:], start=9):
        placement[t] = i
    seeds = ranked[:8]  # seeds 1..8

    def series(a: str, b: str, n: int = 2) -> str:
        p = series_prob(game_prob(elo[a], elo[b]), n)
        return a if play_series(rng, p) else b

    def loser(a: str, b: str, w: str) -> str:
        return b if w == a else a

    # ---- Playoffs: 8-team double elimination ----
    s = seeds
    ub_qf = [(s[0], s[7]), (s[3], s[4]), (s[1], s[6]), (s[2], s[5])]
    ub_qf_w, ub_qf_l = [], []
    for a, b in ub_qf:
        w = series(a, b)
        ub_qf_w.append(w)
        ub_qf_l.append(loser(a, b, w))
    # LB round 1: QF losers, cross-paired
    lb1 = [(ub_qf_l[0], ub_qf_l[3]), (ub_qf_l[1], ub_qf_l[2])]
    lb1_w, lb1_l = [], []
    for a, b in lb1:
        w = series(a, b)
        lb1_w.append(w)
        lb1_l.append(loser(a, b, w))
    for t in lb1_l:
        placement[t] = 7  # 7th-8th
    # UB semifinals
    ub_sf = [(ub_qf_w[0], ub_qf_w[1]), (ub_qf_w[2], ub_qf_w[3])]
    ub_sf_w, ub_sf_l = [], []
    for a, b in ub_sf:
        w = series(a, b)
        ub_sf_w.append(w)
        ub_sf_l.append(loser(a, b, w))
    # LB round 2: LB1 winners vs UB SF losers
    lb2 = [(lb1_w[0], ub_sf_l[1]), (lb1_w[1], ub_sf_l[0])]
    lb2_w, lb2_l = [], []
    for a, b in lb2:
        w = series(a, b)
        lb2_w.append(w)
        lb2_l.append(loser(a, b, w))
    for t in lb2_l:
        placement[t] = 5  # 5th-6th
    # UB final
    ub_f_w = series(ub_sf_w[0], ub_sf_w[1])
    ub_f_l = loser(ub_sf_w[0], ub_sf_w[1], ub_f_w)
    # LB round 3
    lb3_w = series(lb2_w[0], lb2_w[1])
    placement[loser(lb2_w[0], lb2_w[1], lb3_w)] = 4
    # LB final
    lb_f_w = series(lb3_w, ub_f_l)
    placement[loser(lb3_w, ub_f_l, lb_f_w)] = 3
    # Grand final (Bo5, no bracket reset)
    champ = series(ub_f_w, lb_f_w, 3)
    placement[champ] = 1
    placement[loser(ub_f_w, lb_f_w, champ)] = 2
    return placement


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=10_000)
    args = ap.parse_args()

    ratings = json.loads(RATINGS_PATH.read_text())
    by_name = {t["team"]: t for t in ratings["teams"]}

    elo: dict[str, float] = {}
    info: dict[str, dict] = {}
    for display, od_name in PARTICIPANTS.items():
        row = by_name.get(od_name) if od_name else None
        if row:
            elo[display] = row["elo"]
            info[display] = {"elo": row["elo"], "matches": row["matches"],
                             "win_rate": row["win_rate"],
                             "recent_win_rate": row["recent_win_rate"],
                             "no_data": False}
        else:
            elo[display] = DEFAULT_ELO
            info[display] = {"elo": DEFAULT_ELO, "matches": 0,
                             "win_rate": None, "recent_win_rate": None,
                             "no_data": True}

    teams = list(PARTICIPANTS)
    rng = random.Random(20261202)
    title = Counter()
    playoffs = Counter()
    top4 = Counter()
    placement_sum = Counter()
    placement_modes: dict[str, Counter] = defaultdict(Counter)
    for _ in range(args.sims):
        result = simulate_once(teams, elo, rng)
        for t, place in result.items():
            placement_sum[t] += place
            placement_modes[t][place] += 1
            if place == 1:
                title[t] += 1
            if place <= 8:
                playoffs[t] += 1
            if place <= 4:
                top4[t] += 1

    n = args.sims
    table = []
    for t in teams:
        mode_place, _ = placement_modes[t].most_common(1)[0]
        table.append({
            "team": t,
            **info[t],
            "title_prob": round(title[t] / n, 4),
            "playoff_prob": round(playoffs[t] / n, 4),
            "top4_prob": round(top4[t] / n, 4),
            "expected_placement": round(placement_sum[t] / n, 2),
            "most_likely_placement": mode_place,
        })
    table.sort(key=lambda r: -r["title_prob"])

    # Head-to-head series (Bo3) probabilities among the 8 highest-rated.
    top8 = sorted(teams, key=lambda t: -elo[t])[:8]
    h2h = {a: {b: round(series_prob(game_prob(elo[a], elo[b]), 2), 3)
               for b in top8 if b != a} for a in top8}

    payload = {
        "tournament": TOURNAMENT,
        "participants_confirmed": 24,
        "fixtures_published": False,
        "fixtures_note": "No official Swiss draw/fixtures were published "
                         "as of 1 Dec 2026, so there are no fixed fixtures "
                         "to predict; the table below comes from a full "
                         "Monte Carlo simulation of the published format, "
                         "plus Bo3 head-to-head probabilities for the "
                         "eight highest-rated teams.",
        "assumptions": [
            "Round 1 Swiss pairings drawn at random (no published draw).",
            "Swiss ranking: series wins, then Buchholz, then Elo; ESL's "
            "play-in tiebreaker bracket for the last seed is not simulated.",
            "Playoff seeding 1v8 / 4v5 / 2v7 / 3v6; no grand-final "
            "bracket reset.",
            "Team Tidebound and RISE have no team-id league matches in "
            "the 180-day window and enter at the 1500 default Elo.",
        ],
        "simulations": n,
        "ratings_source": "models/team_ratings.json",
        "teams": table,
        "head_to_head_bo3_top8": h2h,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))

    print(f"{TOURNAMENT['name']} — {TOURNAMENT['dates']} — "
          f"{len(teams)} teams, {n} simulations\n")
    print(f"{'Team':<28} {'Elo':>7} {'Games':>5} {'Title':>7} "
          f"{'Playoffs':>8} {'Top4':>6} {'ExpPl':>6} {'Likely':>6}")
    for r in table:
        flag = " (no data)" if r["no_data"] else ""
        print(f"{r['team']:<28} {r['elo']:>7.1f} {r['matches']:>5} "
              f"{r['title_prob']:>6.1%} {r['playoff_prob']:>8.1%} "
              f"{r['top4_prob']:>6.1%} {r['expected_placement']:>6.2f} "
              f"{r['most_likely_placement']:>6}{flag}")
    print(f"\nSnapshot written to {OUT_PATH}")


if __name__ == "__main__":
    main()
