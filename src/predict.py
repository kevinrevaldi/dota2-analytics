"""Predict Radiant win probability from a draft (Phase 2 demo).

Usage:
  python src/predict.py --radiant "Magnus,Monkey King,Chen,Earthshaker,Kez" \
                        --dire "Batrider,Beastmaster,Shadow Demon,Bane,Lina"

Hero names are the in-game localized names, comma-separated, exactly 5 each.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dota2.db"
MODEL_PATH = ROOT / "models" / "draft_predictor.joblib"


def hero_lookup() -> dict[str, int]:
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT localized_name, id FROM heroes").fetchall()
    con.close()
    return {name.lower(): hid for name, hid in rows}


def parse_side(text: str, lookup: dict[str, int]) -> list[int]:
    ids = []
    for raw in text.split(","):
        key = raw.strip().lower()
        if key not in lookup:
            raise SystemExit(f"Unknown hero name: {raw!r}")
        ids.append(lookup[key])
    if len(ids) != 5:
        raise SystemExit(f"Need exactly 5 heroes per side, got {len(ids)}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Radiant win probability")
    parser.add_argument("--radiant", required=True, help="5 hero names, comma-separated")
    parser.add_argument("--dire", required=True, help="5 hero names, comma-separated")
    args = parser.parse_args()

    lookup = hero_lookup()
    radiant = parse_side(args.radiant, lookup)
    dire = parse_side(args.dire, lookup)
    if set(radiant) & set(dire):
        raise SystemExit("A hero cannot be on both sides")

    bundle = joblib.load(MODEL_PATH)
    model, feature_cols = bundle["model"], bundle["feature_cols"]
    row = {c: 0 for c in feature_cols}
    for h in radiant:
        row[f"r_{h}"] = 1
    for h in dire:
        row[f"d_{h}"] = 1
    X = pd.DataFrame([row])[feature_cols]
    proba = float(model.predict_proba(X)[0, 1])
    print(f"Radiant win probability: {proba * 100:.1f}%")
    print(f"Dire win probability:    {(1 - proba) * 100:.1f}%")


if __name__ == "__main__":
    main()
