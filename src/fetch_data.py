"""Fetch Dota 2 professional-scene data from the OpenDota API.

Downloads raw JSON snapshots into data/raw/:
  - heroes.json      hero metadata (id, name, roles, primary attribute)
  - hero_stats.json  per-hero aggregates, including pro pick/ban/win counts
  - leagues.json     league/tournament metadata
  - pro_matches.json recent professional matches (paginated, ~300 rows)

The OpenDota API is free and needs no key for these endpoints.
Run:  python src/fetch_data.py [--pages N]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

BASE = "https://api.opendota.com/api"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "dota2-analytics-portfolio/0.1"})


def get(path: str, params: dict | None = None, attempts: int = 4) -> list | dict:
    """GET with retries — /heroStats in particular can be slow to generate."""
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            resp = SESSION.get(f"{BASE}{path}", params=params, timeout=120)
            resp.raise_for_status()
            time.sleep(0.5)  # stay polite with the free API
            return resp.json()
        except requests.RequestException as exc:
            last_exc = exc
            wait = 5 * (attempt + 1)
            print(f"  {path} attempt {attempt + 1} failed ({exc.__class__.__name__}); "
                  f"retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"GET {path} failed after {attempts} attempts") from last_exc


def save(name: str, payload) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / name
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def fetch_pro_matches(pages: int) -> list[dict]:
    """Recent pro matches, paginating backwards with less_than_match_id."""
    matches: list[dict] = []
    less_than: int | None = None
    for page in range(pages):
        params = {"less_than_match_id": less_than} if less_than else None
        batch = get("/proMatches", params=params)
        if not batch:
            break
        matches.extend(batch)
        less_than = min(m["match_id"] for m in batch)
        print(f"  proMatches page {page + 1}: +{len(batch)} (total {len(matches)})")
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch OpenDota raw data")
    parser.add_argument("--pages", type=int, default=3,
                        help="proMatches pages to fetch (100 matches each)")
    args = parser.parse_args()

    print("Fetching heroes ...")
    save("heroes.json", get("/heroes"))
    print("Fetching heroStats ...")
    save("hero_stats.json", get("/heroStats"))
    print("Fetching leagues ...")
    save("leagues.json", get("/leagues"))
    print("Fetching proMatches ...")
    save("pro_matches.json", fetch_pro_matches(args.pages))
    print(f"Done. Raw files in {RAW_DIR}")


if __name__ == "__main__":
    main()
