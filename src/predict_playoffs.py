"""Playoff prediction for DreamLeague Season 30.

Takes the pre-tournament Elo ratings (models/team_ratings.json, same
ratings used by predict_tournament.py), updates them with every map of
the six-round Swiss group stage using the repo's own Elo method
(K=32 per game, chronological by round), then Monte Carlo-simulates
the actual double-elimination playoff bracket 10,000 times.

Group stage (verified 8 Dec 2026; GosuGamers full results list,
cross-checked against Dot Esports rounds 1-5 and Field Level Media
final standings — all 24 teams' series and map records reconcile):
    1. Team Yandex 6-0 (12-0)      5. Xtreme Gaming 4-2 (9-4)
    2. Team Liquid 5-1 (10-4)      6. Team Spirit 4-2 (8-4)
    3. Natus Vincere 4-2 (9-5)     7. LGD Gaming 4-2 (8-7)
    4. 1w Team 4-2 (9-7)           8. DO KONCA 4-2 (9-4)
    PARIVISION, the defending champions and a pre-tournament favourite
    (16.1% title odds), finished 3-3 and were eliminated.

Playoff bracket (upper-bracket quarter-finals, 9-10 Dec 2026):
    QF1: 1 Team Yandex vs 8 DO KONCA
    QF2: 4 1w Team vs 5 Xtreme Gaming
    QF3: 2 Team Liquid vs 7 LGD Gaming
    QF4: 3 Natus Vincere vs 6 Team Spirit
    All series Bo3 except the grand final (Bo5, no bracket reset).

Method notes:
    * Per-game win probability from Elo, series probability from the
      game probability (same formulas as predict_tournament.py).
    * Elo update: each map is one game, K=32, processed round by round
      in listed order; a 2-1 series is processed W-L-W. This mirrors
      team_ratings.py exactly, so the update is the same method the
      base ratings were built with.
    * Lower-bracket cross-pairing follows the convention already used
      in predict_tournament.py: LB round 1 pairs the QF losers
      cross-half (LQF1 vs LQF4, LQF2 vs LQF3); LB round 2 pairs each
      LB-round-1 winner against the UB semi-final loser from the
      opposite half.

Run:  python src/predict_playoffs.py [--sims 10000]
Writes models/playoff_prediction.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from predict_tournament import (  # noqa: E402
    PARTICIPANTS,
    game_prob,
    series_prob,
)

ROOT = Path(__file__).resolve().parent.parent
RATINGS_PATH = ROOT / "models" / "team_ratings.json"
OUT_PATH = ROOT / "models" / "playoff_prediction.json"

DEFAULT_ELO = 1500.0
K_FACTOR = 32.0  # same K as team_ratings.py (per game)

# Final group-stage seeds (1..8) from the verified standings.
SEEDS = [
    "Team Yandex",
    "Team Liquid",
    "Natus Vincere",
    "1w Team",
    "Xtreme Gaming",
    "Team Spirit",
    "LGD Gaming",
    "DO KONCA",
]

# Upper-bracket quarter-finals as published (seed numbers).
UB_QF = [(1, 8), (4, 5), (2, 7), (3, 6)]

# All 72 group-stage series, (winner, loser, winner maps, loser maps),
# in round order. Sources: Dot Esports (rounds 1-5), GosuGamers (full
# list incl. round 6), Field Level Media (final standings).
GROUP_STAGE: list[list[tuple[str, str, int, int]]] = [
    [  # Round 1 — 2 Dec
        ("Team Nemesis", "Xtreme Gaming", 2, 1),
        ("DO KONCA", "LEGION", 2, 0),
        ("LGD Gaming", "Team Resilience", 2, 1),
        ("Team Yandex", "HULIGANI", 2, 0),
        ("OG", "Team Tidebound", 2, 0),
        ("RISE", "GamerLegion", 2, 1),
        ("Team Spirit", "IC x Insanity", 2, 0),
        ("1w Team", "Froglings", 2, 1),
        ("Natus Vincere", "Yellow Submarine", 2, 0),
        ("PARIVISION", "Team Lynx", 2, 0),
        ("Team Liquid", "CyberHero", 2, 0),
        ("PlayTime", "Aurora Gaming", 2, 1),
    ],
    [  # Round 2 — 3 Dec
        ("OG", "DO KONCA", 2, 1),
        ("PARIVISION", "RISE", 2, 0),
        ("Team Spirit", "Team Nemesis", 2, 0),
        ("Xtreme Gaming", "IC x Insanity", 2, 0),
        ("Team Liquid", "LGD Gaming", 2, 0),
        ("Natus Vincere", "1w Team", 2, 1),
        ("Aurora Gaming", "HULIGANI", 2, 0),
        ("GamerLegion", "Team Lynx", 2, 0),
        ("Team Yandex", "PlayTime", 2, 0),
        ("CyberHero", "Team Resilience", 2, 1),
        ("Yellow Submarine", "Froglings", 2, 0),
        ("LEGION", "Team Tidebound", 2, 1),
    ],
    [  # Round 3 — 4 Dec
        ("Natus Vincere", "Team Spirit", 2, 0),
        ("Xtreme Gaming", "DO KONCA", 2, 0),
        ("Aurora Gaming", "RISE", 2, 1),
        ("HULIGANI", "Team Lynx", 2, 0),
        ("Team Liquid", "OG", 2, 1),
        ("LEGION", "Team Nemesis", 2, 0),
        ("PlayTime", "GamerLegion", 2, 0),
        ("1w Team", "CyberHero", 2, 0),
        ("Team Yandex", "PARIVISION", 2, 0),
        ("LGD Gaming", "Yellow Submarine", 2, 1),
        ("Team Tidebound", "Froglings", 2, 1),
        ("IC x Insanity", "Team Resilience", 2, 1),
    ],
    [  # Round 4 — 5 Dec
        ("OG", "Aurora Gaming", 2, 0),
        ("Team Liquid", "LEGION", 2, 0),
        ("Xtreme Gaming", "PlayTime", 2, 0),
        ("HULIGANI", "RISE", 2, 0),
        ("LGD Gaming", "Team Spirit", 2, 0),
        ("Team Yandex", "Natus Vincere", 2, 0),
        ("Team Nemesis", "Team Tidebound", 2, 0),
        ("Team Lynx", "Team Resilience", 2, 1),
        ("1w Team", "PARIVISION", 2, 1),
        ("DO KONCA", "IC x Insanity", 2, 0),
        ("CyberHero", "Yellow Submarine", 2, 1),
        ("GamerLegion", "Froglings", 2, 1),
    ],
    [  # Round 5 — 6 Dec
        ("Natus Vincere", "Xtreme Gaming", 2, 0),
        ("Team Yandex", "Team Liquid", 2, 0),
        ("PlayTime", "Team Nemesis", 2, 0),
        ("RISE", "Team Tidebound", 2, 1),
        ("PARIVISION", "Aurora Gaming", 2, 0),
        ("1w Team", "OG", 2, 1),
        ("DO KONCA", "HULIGANI", 2, 0),
        ("Yellow Submarine", "Team Lynx", 2, 1),
        ("Team Spirit", "LEGION", 2, 0),
        ("CyberHero", "LGD Gaming", 2, 0),
        ("GamerLegion", "IC x Insanity", 2, 0),
        ("Froglings", "Team Resilience", 2, 0),
    ],
    [  # Round 6 — 7 Dec
        ("Team Liquid", "Natus Vincere", 2, 1),
        ("Team Yandex", "1w Team", 2, 0),
        ("DO KONCA", "PlayTime", 2, 0),
        ("RISE", "Team Lynx", 2, 0),
        ("Team Spirit", "OG", 2, 0),
        ("Team Nemesis", "GamerLegion", 2, 1),
        ("Yellow Submarine", "Aurora Gaming", 2, 0),
        ("Team Tidebound", "Team Resilience", 2, 1),
        ("LGD Gaming", "PARIVISION", 2, 1),
        ("Xtreme Gaming", "CyberHero", 2, 0),
        ("LEGION", "HULIGANI", 2, 0),
        ("Froglings", "IC x Insanity", 2, 0),
    ],
]

# Expected final series records, for the self-check below.
EXPECTED_SERIES_WINS = {
    "Team Yandex": 6, "Team Liquid": 5, "Natus Vincere": 4, "1w Team": 4,
    "Xtreme Gaming": 4, "Team Spirit": 4, "LGD Gaming": 4, "DO KONCA": 4,
    "PlayTime": 3, "OG": 3, "PARIVISION": 3, "LEGION": 3, "CyberHero": 3,
    "Team Nemesis": 3, "Yellow Submarine": 3, "RISE": 3, "GamerLegion": 3,
    "Aurora Gaming": 2, "HULIGANI": 2, "Froglings": 2, "Team Tidebound": 2,
    "IC x Insanity": 1, "Team Lynx": 1, "Team Resilience": 0,
}


def load_base_elo() -> dict[str, float]:
    ratings = json.loads(RATINGS_PATH.read_text())
    by_name = {t["team"]: t for t in ratings["teams"]}
    elo: dict[str, float] = {}
    for display, od_name in PARTICIPANTS.items():
        row = by_name.get(od_name) if od_name else None
        elo[display] = row["elo"] if row else DEFAULT_ELO
    return elo


def update_elo_with_group_stage(elo: dict[str, float]) -> dict[str, int]:
    """Apply K=32 per-map Elo updates for all 72 group-stage series.

    Returns series wins per team (for the self-check).
    """
    series_wins: Counter = Counter()
    for rnd in GROUP_STAGE:
        for winner, loser, w_maps, l_maps in rnd:
            series_wins[winner] += 1
            # Game order inside a series: W-L-W for a 2-1, W-W for a 2-0.
            games = (
                [winner, winner] if l_maps == 0
                else [winner, loser, winner]
            )
            assert len(games) == w_maps + l_maps
            for game_winner in games:
                game_loser = loser if game_winner == winner else winner
                ea = game_prob(elo[game_winner], elo[game_loser])
                elo[game_winner] += K_FACTOR * (1.0 - ea)
                elo[game_loser] += K_FACTOR * (0.0 - (1.0 - ea))
    return dict(series_wins)


def simulate_playoffs(seeds: list[str], elo: dict[str, float],
                      rng: random.Random) -> tuple[dict[str, int], tuple[str, str]]:
    """One double-elimination bracket. Returns placements and the GF pair."""
    s = seeds
    placement: dict[str, int] = {}

    def series(a: str, b: str, n: int = 2) -> str:
        p = series_prob(game_prob(elo[a], elo[b]), n)
        return a if rng.random() < p else b

    def loser(a: str, b: str, w: str) -> str:
        return b if w == a else a

    # UB quarter-finals: 1v8, 4v5, 2v7, 3v6
    ub_qf = [(s[a - 1], s[b - 1]) for a, b in UB_QF]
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
    # UB semi-finals
    ub_sf = [(ub_qf_w[0], ub_qf_w[1]), (ub_qf_w[2], ub_qf_w[3])]
    ub_sf_w, ub_sf_l = [], []
    for a, b in ub_sf:
        w = series(a, b)
        ub_sf_w.append(w)
        ub_sf_l.append(loser(a, b, w))
    # LB round 2: LB1 winners vs UB SF losers (opposite half)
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
    gf_pair = tuple(sorted((ub_f_w, lb_f_w)))
    return placement, gf_pair


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=10_000)
    args = ap.parse_args()

    base_elo = load_base_elo()
    elo = dict(base_elo)
    series_wins = update_elo_with_group_stage(elo)

    # Self-check: encoded results must reproduce the published standings.
    mismatch = {
        k: (series_wins.get(k, 0), v)
        for k, v in EXPECTED_SERIES_WINS.items()
        if series_wins.get(k, 0) != v
    }
    assert not mismatch, (
        "Group-stage data does not match published standings: "
        f"{mismatch}"
    )
    total_maps = sum(w + l for rnd in GROUP_STAGE for _, _, w, l in rnd)
    assert total_maps == 169, f"expected 169 maps, got {total_maps}"
    print(f"Group stage encoded: 72 series, {total_maps} maps — "
          f"standings check passed.")

    rng = random.Random(20261208)
    n = args.sims
    title = Counter()
    second = Counter()
    grand_final = Counter()
    top4 = Counter()
    placement_sum = Counter()
    placement_modes: dict[str, Counter] = defaultdict(Counter)
    gf_pairs: Counter = Counter()
    for _ in range(n):
        result, gf_pair = simulate_playoffs(SEEDS, elo, rng)
        gf_pairs[gf_pair] += 1
        for t, place in result.items():
            placement_sum[t] += place
            placement_modes[t][place] += 1
            if place == 1:
                title[t] += 1
            if place == 2:
                second[t] += 1
            if place <= 2:
                grand_final[t] += 1
            if place <= 4:
                top4[t] += 1

    table = []
    for i, t in enumerate(SEEDS, start=1):
        mode_place, _ = placement_modes[t].most_common(1)[0]
        table.append({
            "team": t,
            "seed": i,
            "group_stage_record": f"{series_wins[t]}-"
                                  f"{6 - series_wins[t]}",
            "elo_pre_tournament": round(base_elo[t], 1),
            "elo_updated": round(elo[t], 1),
            "title_prob": round(title[t] / n, 4),
            "grand_final_prob": round(grand_final[t] / n, 4),
            "runner_up_prob": round(second[t] / n, 4),
            "top4_prob": round(top4[t] / n, 4),
            "expected_placement": round(placement_sum[t] / n, 2),
            "most_likely_placement": mode_place,
        })
    table.sort(key=lambda r: -r["title_prob"])

    top_pair, top_pair_n = gf_pairs.most_common(1)[0]
    champion = table[0]["team"]
    runner_up = max(table, key=lambda r: r["runner_up_prob"])["team"]

    payload = {
        "tournament": {
            "name": "DreamLeague Season 30",
            "dates": "2026-12-02 to 2026-12-13",
            "location": "Online (Europe)",
            "prize_pool_usd": 750000,
            "format": "Swiss stage: 6 rounds, all Bo3, top 8 advance; "
                      "Playoffs: 8-team double elimination, Bo3, Bo5 grand final",
        },
        "group_stage": {
            "checked_at": "2026-12-08T02:55:00Z",
            "standings_source": "GosuGamers (full results + final "
                                "standings), cross-checked against Dot "
                                "Esports (rounds 1-5) and Field Level "
                                "Media (final standings + QF pairings)",
            "seeds": {str(i + 1): t for i, t in enumerate(SEEDS)},
            "note": "PARIVISION, defending champions and a pre-tournament "
                    "favourite (16.1% title odds), finished 3-3 and were "
                    "eliminated; Team Yandex went 6-0 without dropping a map.",
        },
        "bracket": {
            "source": "Field Level Media (UB QF pairings, 9 Dec) + "
                      "GosuGamers final standings (seeds 1-8); Liquipedia "
                      "page returned HTTP 403 from this network (as in "
                      "Phase 4), bracket layout is the standard 1v8 / 4v5 "
                      "/ 2v7 / 3v6",
            "upper_qf": [
                {"match": "QF1", "teams": [SEEDS[0], SEEDS[7]]},
                {"match": "QF2", "teams": [SEEDS[3], SEEDS[4]]},
                {"match": "QF3", "teams": [SEEDS[1], SEEDS[6]]},
                {"match": "QF4", "teams": [SEEDS[2], SEEDS[5]]},
            ],
            "format": "All series Bo3 except the grand final (Bo5, no "
                      "bracket reset). Lower-bracket cross-pairing follows "
                      "the convention in src/predict_tournament.py.",
        },
        "method": {
            "ratings": "Pre-tournament Elo from models/team_ratings.json, "
                       "updated with all 72 group-stage series (169 maps) "
                       "at K=32 per map — the same method team_ratings.py "
                       "uses, applied chronologically by round.",
            "simulation": "Monte Carlo over the actual 8-team "
                          "double-elimination bracket (fixed seeds, no "
                          "re-simulated Swiss).",
            "simulations": n,
            "seed": 20261208,
        },
        "prediction": {
            "champion": champion,
            "runner_up": runner_up,
            "most_likely_grand_final": list(top_pair),
            "most_likely_grand_final_prob": round(top_pair_n / n, 4),
        },
        "teams": table,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))

    print("\nDreamLeague Season 30 — playoff prediction "
          f"({n} simulations, Elo updated with group stage)\n")
    print(f"{'Team':<16} {'Seed':>4} {'Elo':>7} {'dElo':>6} "
          f"{'Title':>7} {'GrFinal':>7} {'2nd':>6} {'Top4':>6}")
    for r in table:
        d = r["elo_updated"] - r["elo_pre_tournament"]
        print(f"{r['team']:<16} {r['seed']:>4} {r['elo_updated']:>7.1f} "
              f"{d:>+6.1f} {r['title_prob']:>6.1%} "
              f"{r['grand_final_prob']:>6.1%} {r['runner_up_prob']:>5.1%} "
              f"{r['top4_prob']:>5.1%}")
    print(f"\nChampion pick: {champion} "
          f"({table[0]['title_prob']:.1%}); runner-up pick: {runner_up} "
          f"({max(table, key=lambda r: r['runner_up_prob'])['runner_up_prob']:.1%})")
    print(f"Most likely grand final: {' vs '.join(top_pair)} "
          f"({top_pair_n / n:.1%})")
    print(f"\nSnapshot written to {OUT_PATH}")


if __name__ == "__main__":
    main()
