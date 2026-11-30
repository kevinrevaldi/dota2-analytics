"""Fetch per-match draft details (picks) for the tracked pro matches.

For every match in pro_matches, GET /matches/{match_id} from OpenDota and
keep the parsed picks_bans. Individual responses are cached under
data/raw/details/ so re-runs are cheap and resumable. Matches without a
parsed draft are skipped (counted at the end).

Output: table `drafts` in data/dota2.db with one row per match:
match_id, start_time, radiant_win, radiant_picks (5 hero ids, comma-sep),
dire_picks (5 hero ids, comma-sep).

Run:  python src/fetch_drafts.py
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dota2.db"
CACHE_DIR = ROOT / "data" / "raw" / "details"
BASE = "https://api.opendota.com/api"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "dota2-analytics-portfolio/0.1"})


def fetch_match(match_id: int, attempts: int = 3) -> dict | None:
    cache = CACHE_DIR / f"{match_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for attempt in range(attempts):
        try:
            resp = SESSION.get(f"{BASE}/matches/{match_id}", timeout=60)
            resp.raise_for_status()
            payload = resp.json()
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(payload), encoding="utf-8")
            time.sleep(1.0)  # ~1 req/s, well inside the free-tier limits
            return payload
        except requests.RequestException as exc:
            print(f"  match {match_id} attempt {attempt + 1}: {exc.__class__.__name__}")
            time.sleep(5 * (attempt + 1))
    return None


def extract_draft(detail: dict) -> tuple[list[int], list[int]] | None:
    """picks_bans entries: is_pick True, team 0 = Radiant, 1 = Dire."""
    picks_bans = detail.get("picks_bans")
    if not picks_bans:
        return None
    radiant = [p["hero_id"] for p in picks_bans if p["is_pick"] and p["team"] == 0]
    dire = [p["hero_id"] for p in picks_bans if p["is_pick"] and p["team"] == 1]
    if len(radiant) != 5 or len(dire) != 5:
        return None
    return radiant, dire


def main() -> None:
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT match_id, start_time, radiant_win FROM pro_matches "
        "ORDER BY start_time").fetchall()
    print(f"{len(rows)} pro matches to inspect")

    cur = con.cursor()
    cur.execute("DROP TABLE IF EXISTS drafts")
    cur.execute("""
        CREATE TABLE drafts (
            match_id INTEGER PRIMARY KEY,
            start_time INTEGER, radiant_win INTEGER,
            radiant_picks TEXT, dire_picks TEXT
        )""")

    kept = skipped = failed = 0
    for i, (match_id, start_time, radiant_win) in enumerate(rows, 1):
        detail = fetch_match(match_id)
        if detail is None:
            failed += 1
            continue
        draft = extract_draft(detail)
        if draft is None:
            skipped += 1
            continue
        radiant, dire = draft
        cur.execute("INSERT INTO drafts VALUES (?,?,?,?,?)",
                    (match_id, start_time, radiant_win,
                     ",".join(map(str, radiant)), ",".join(map(str, dire))))
        kept += 1
        if i % 50 == 0:
            con.commit()
            print(f"  {i}/{len(rows)} inspected — kept {kept}, "
                  f"no-draft {skipped}, failed {failed}")
    con.commit()
    print(f"Done. drafts kept: {kept}; skipped (unparsed/no draft): {skipped}; "
          f"failed: {failed}")
    con.close()


if __name__ == "__main__":
    main()
