"""Fetch recent professional team matches via the OpenDota Explorer API.

Phase 4 needs team-vs-team results (not drafts) to build Elo ratings.
One Explorer query joins matches to the teams table, so a page returns
thousands of matches at once. Pages walk backwards by start_time until
the ~180-day window is covered.

Stored in the `team_matches` table of data/dota2.db (data stays local,
gitignored like the other raw tables).

Run:  python src/fetch_team_matches.py
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dota2.db"
EXPLORER = "https://api.opendota.com/api/explorer"
WINDOW_DAYS = 180
PAGE_ROWS = 20000

SQL = """
SELECT m.match_id, m.start_time, m.radiant_win,
       m.radiant_team_id, rt.name AS radiant_name,
       m.dire_team_id, dt.name AS dire_name, m.leagueid
FROM matches m
LEFT JOIN teams rt ON rt.team_id = m.radiant_team_id
LEFT JOIN teams dt ON dt.team_id = m.dire_team_id
WHERE m.leagueid IS NOT NULL
  AND m.radiant_team_id IS NOT NULL AND m.dire_team_id IS NOT NULL
  AND m.start_time < {cursor} AND m.start_time >= {floor}
ORDER BY m.start_time DESC
LIMIT {limit}
"""


def fetch_page(cursor: int, floor: int, attempts: int = 3) -> list[dict]:
    sql = SQL.format(cursor=cursor, floor=floor, limit=PAGE_ROWS)
    for attempt in range(attempts):
        try:
            resp = requests.get(EXPLORER, params={"sql": sql}, timeout=120)
            resp.raise_for_status()
            return resp.json().get("rows", [])
        except requests.RequestException as exc:
            print(f"  page attempt {attempt + 1}: {exc.__class__.__name__}")
            time.sleep(5 * (attempt + 1))
    return []


def main() -> None:
    now = int(time.time())
    floor = now - WINDOW_DAYS * 86400
    matches: dict[int, dict] = {}
    cursor = now + 86400  # start just past "now"
    while True:
        rows = fetch_page(cursor, floor)
        if not rows:
            print("No more rows returned; stopping.")
            break
        for r in rows:
            matches[r["match_id"]] = r
        cursor = min(r["start_time"] for r in rows)
        print(f"page done: {len(rows)} rows, {len(matches)} matches so far")
        if len(rows) < PAGE_ROWS:
            break
        time.sleep(1.0)

    ordered = sorted(matches.values(), key=lambda r: r["start_time"])
    print(f"Collected {len(ordered)} team matches in the last {WINDOW_DAYS} days")
    if ordered:
        print(f"window: {ordered[0]['start_time']} .. {ordered[-1]['start_time']}")

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("DROP TABLE IF EXISTS team_matches")
    cur.execute("""
        CREATE TABLE team_matches (
            match_id INTEGER PRIMARY KEY,
            start_time INTEGER, radiant_win INTEGER,
            radiant_team_id INTEGER, radiant_name TEXT,
            dire_team_id INTEGER, dire_name TEXT,
            leagueid INTEGER
        )""")
    cur.executemany(
        "INSERT INTO team_matches VALUES (?,?,?,?,?,?,?,?)",
        [(r["match_id"], r["start_time"], 1 if r["radiant_win"] else 0,
          r["radiant_team_id"], r["radiant_name"],
          r["dire_team_id"], r["dire_name"], r["leagueid"])
         for r in ordered])
    con.commit()
    print(f"team_matches rows: {cur.execute('SELECT COUNT(*) FROM team_matches').fetchone()[0]}")
    con.close()


if __name__ == "__main__":
    main()
