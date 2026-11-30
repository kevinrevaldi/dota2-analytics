"""Build the SQLite database (data/dota2.db) from the raw OpenDota snapshots.

Tables:
  heroes       one row per hero
  hero_stats   per-hero aggregates (pub + pro pick/ban/win)
  leagues      one row per league/tournament
  pro_matches  recent professional matches with teams, league and winner

Run after fetch_data.py:  python src/build_db.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "dota2.db"


def load(name: str):
    return json.loads((RAW / name).read_text(encoding="utf-8"))


def build() -> None:
    heroes = load("heroes.json")
    hero_stats = load("hero_stats.json")
    leagues = load("leagues.json")
    pro_matches = load("pro_matches.json")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    cur.execute("""
        CREATE TABLE heroes (
            id INTEGER PRIMARY KEY,
            name TEXT, localized_name TEXT, primary_attr TEXT,
            attack_type TEXT, roles TEXT
        )""")
    cur.executemany(
        "INSERT INTO heroes VALUES (?,?,?,?,?,?)",
        [(h["id"], h["name"], h["localized_name"], h["primary_attr"],
          h["attack_type"], ",".join(h["roles"])) for h in heroes],
    )

    cur.execute("""
        CREATE TABLE hero_stats (
            hero_id INTEGER PRIMARY KEY,
            pro_pick INTEGER, pro_ban INTEGER, pro_win INTEGER,
            pub_pick INTEGER, pub_win INTEGER
        )""")
    cur.executemany(
        "INSERT INTO hero_stats VALUES (?,?,?,?,?,?)",
        [(s["id"], s.get("pro_pick", 0), s.get("pro_ban", 0), s.get("pro_win", 0),
          s.get("pub_pick", 0), s.get("pub_win", 0)) for s in hero_stats],
    )

    cur.execute("""
        CREATE TABLE leagues (
            league_id INTEGER PRIMARY KEY,
            name TEXT, tier TEXT
        )""")
    cur.executemany(
        "INSERT OR IGNORE INTO leagues VALUES (?,?,?)",
        [(l["leagueid"], l.get("name"), l.get("tier")) for l in leagues],
    )

    cur.execute("""
        CREATE TABLE pro_matches (
            match_id INTEGER PRIMARY KEY,
            start_time INTEGER, duration INTEGER,
            radiant_team_id INTEGER, radiant_name TEXT,
            dire_team_id INTEGER, dire_name TEXT,
            radiant_win INTEGER, league_id INTEGER, league_name TEXT,
            series_id INTEGER, series_type INTEGER
        )""")
    cur.executemany(
        "INSERT OR IGNORE INTO pro_matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [(m["match_id"], m["start_time"], m["duration"],
          m.get("radiant_team_id"), m.get("radiant_name"),
          m.get("dire_team_id"), m.get("dire_name"),
          1 if m["radiant_win"] else 0,
          m.get("leagueid"), m.get("league_name"),
          m.get("series_id"), m.get("series_type")) for m in pro_matches],
    )

    con.commit()
    for table in ("heroes", "hero_stats", "leagues", "pro_matches"):
        count = cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table}: {count} rows")
    con.close()
    print(f"Database written to {DB_PATH}")


if __name__ == "__main__":
    build()
