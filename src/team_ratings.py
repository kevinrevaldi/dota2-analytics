"""Compute team Elo ratings from recent professional matches.

Reads the `team_matches` table (built by fetch_team_matches.py, ~180 days
of league matches with team ids), processes every game in chronological
order, and updates Elo after each game:

    expected A = 1 / (1 + 10 ** (-(Ra - Rb) / 400))
    Ra += K * (score - expected),  K = 32, start = 1500

Writes models/team_ratings.json (committed, so the dashboard and the
tournament predictor can use the ratings without touching the DB).

Run:  python src/team_ratings.py
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dota2.db"
OUT_PATH = ROOT / "models" / "team_ratings.json"

START_ELO = 1500.0
K_FACTOR = 32.0
RECENT_N = 20  # matches used for the "recent form" win rate

# OpenDota sometimes records the same organisation under a temporary
# event name. PARIVISION played The International 2026 as "TEAM VISION"
# (reported by multiple outlets), so those games belong to PARIVISION.
NAME_ALIASES = {
    "TEAM VISION": "PARIVISION",
}


def expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(ra - rb) / 400.0))


def main() -> None:
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("""
        SELECT start_time, radiant_name, dire_name, radiant_win
        FROM team_matches
        WHERE radiant_name IS NOT NULL AND dire_name IS NOT NULL
        ORDER BY start_time ASC, match_id ASC
    """).fetchall()
    con.close()

    elo: dict[str, float] = defaultdict(lambda: START_ELO)
    played: dict[str, int] = defaultdict(int)
    wins: dict[str, int] = defaultdict(int)
    recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=RECENT_N))

    for _ts, radiant, dire, radiant_win in rows:
        radiant = NAME_ALIASES.get(radiant, radiant)
        dire = NAME_ALIASES.get(dire, dire)
        if radiant == dire:
            continue
        ra, rb = elo[radiant], elo[dire]
        ea = expected(ra, rb)
        score_a = 1.0 if radiant_win else 0.0
        elo[radiant] = ra + K_FACTOR * (score_a - ea)
        elo[dire] = rb + K_FACTOR * ((1.0 - score_a) - (1.0 - ea))
        played[radiant] += 1
        played[dire] += 1
        wins[radiant] += int(bool(radiant_win))
        wins[dire] += int(not radiant_win)
        recent[radiant].append(1 if radiant_win else 0)
        recent[dire].append(0 if radiant_win else 1)

    teams = [{
        "team": name,
        "elo": round(elo[name], 1),
        "matches": played[name],
        "wins": wins[name],
        "win_rate": round(wins[name] / played[name], 3),
        "recent_win_rate": round(sum(recent[name]) / len(recent[name]), 3),
    } for name in played]
    teams.sort(key=lambda t: -t["elo"])

    payload = {
        "method": "Elo, start 1500, K=32, per game, chronological order",
        "source_table": "team_matches (OpenDota Explorer, league matches "
                        "with team ids, last ~180 days)",
        "matches_processed": len(rows),
        "window_start": rows[0][0] if rows else None,
        "window_end": rows[-1][0] if rows else None,
        "teams": teams,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"{len(rows)} matches, {len(teams)} teams rated -> {OUT_PATH}")
    print("Top 10:")
    for t in teams[:10]:
        print(f"  {t['team']:<28} {t['elo']:>7.1f}  "
              f"{t['matches']:>3} games, WR {t['win_rate']:.1%}")


if __name__ == "__main__":
    main()
