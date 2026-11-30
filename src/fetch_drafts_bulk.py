"""Bulk-fetch pro match drafts via the OpenDota Explorer (SQL) API.

The per-match route (fetch_drafts.py) yielded only 289 drafts — too few to
learn from. The Explorer API exposes the picks_bans table directly, so one
query returns the picks of ~2,000 league matches at once. This script pages
backwards by start_time until TARGET_MATCHES drafts are collected (or the
API stops returning rows) and stores them in the `drafts_bulk` table of
data/dota2.db, same schema as `drafts`.

Run:  python src/fetch_drafts_bulk.py
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dota2.db"
EXPLORER = "https://api.opendota.com/api/explorer"
TARGET_MATCHES = 6000
PAGE_ROWS = 20000  # 10 pick rows per match -> ~2,000 matches per page

SQL = """
SELECT pb.match_id, pb.hero_id, pb.team, m.radiant_win, m.start_time
FROM picks_bans pb
JOIN matches m ON pb.match_id = m.match_id
WHERE m.leagueid IS NOT NULL AND pb.is_pick = true
  AND m.start_time < {cursor}
ORDER BY m.start_time DESC
LIMIT {limit}
"""


def fetch_page(cursor: int, attempts: int = 3) -> list[dict]:
    sql = SQL.format(cursor=cursor, limit=PAGE_ROWS)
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
    drafts: dict[int, dict] = {}
    cursor = 9999999999  # far future: start from the newest matches
    while len(drafts) < TARGET_MATCHES:
        rows = fetch_page(cursor)
        if not rows:
            print("No more rows returned; stopping.")
            break
        for r in rows:
            d = drafts.setdefault(r["match_id"], {
                "start_time": r["start_time"],
                "radiant_win": 1 if r["radiant_win"] else 0,
                "radiant": [], "dire": []})
            (d["radiant"] if r["team"] == 0 else d["dire"]).append(r["hero_id"])
        cursor = min(r["start_time"] for r in rows)
        print(f"page done: {len(rows)} pick rows, {len(drafts)} matches so far")
        time.sleep(1.0)

    valid = {mid: d for mid, d in drafts.items()
             if len(d["radiant"]) == 5 and len(d["dire"]) == 5}
    print(f"Collected {len(valid)} complete 5v5 drafts "
          f"({len(drafts) - len(valid)} incomplete dropped)")

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    cur.execute("DROP TABLE IF EXISTS drafts_bulk")
    cur.execute("""
        CREATE TABLE drafts_bulk (
            match_id INTEGER PRIMARY KEY,
            start_time INTEGER, radiant_win INTEGER,
            radiant_picks TEXT, dire_picks TEXT
        )""")
    cur.executemany(
        "INSERT INTO drafts_bulk VALUES (?,?,?,?,?)",
        [(mid, d["start_time"], d["radiant_win"],
          ",".join(map(str, d["radiant"])), ",".join(map(str, d["dire"])))
         for mid, d in sorted(valid.items(), key=lambda kv: kv[1]["start_time"])])
    con.commit()
    print(f"drafts_bulk rows: {cur.execute('SELECT COUNT(*) FROM drafts_bulk').fetchone()[0]}")
    con.close()


if __name__ == "__main__":
    main()
