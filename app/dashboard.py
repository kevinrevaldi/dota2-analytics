"""Dota 2 Pro Meta Dashboard — dota2-analytics portfolio.

Reads data/dota2.db (built by src/build_db.py from OpenDota snapshots) and
shows: current pro hero meta (pick/ban), pro win rates, tournament coverage
and team form over the tracked professional matches. The last section shows
the Phase 4 DreamLeague Season 30 prediction from the committed snapshot
models/dreamleague_prediction.json (Elo ratings + Monte Carlo simulation,
see src/predict_tournament.py).

Run:  streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dota2.db"
PREDICTION_PATH = ROOT / "models" / "dreamleague_prediction.json"

st.set_page_config(page_title="Dota 2 Pro Meta Dashboard", layout="wide")


@st.cache_data(ttl=600)
def load(query: str) -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql_query(query, con)
    finally:
        con.close()


st.title("Dota 2 Pro Meta Dashboard")
st.caption("Data: OpenDota API — recent professional matches and hero statistics.")

matches = load("SELECT * FROM pro_matches")
heroes = load("""
    SELECT h.localized_name AS hero, h.primary_attr, h.attack_type,
           s.pro_pick, s.pro_ban, s.pro_win, s.pub_pick, s.pub_win
    FROM hero_stats s JOIN heroes h ON h.id = s.hero_id
""")
heroes["contested"] = heroes["pro_pick"] + heroes["pro_ban"]
heroes["pro_winrate"] = (heroes["pro_win"] / heroes["pro_pick"] * 100).round(1)

# --- KPI row -------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Pro matches tracked", f"{len(matches):,}")
c2.metric("Heroes", f"{heroes['hero'].nunique()}")
c3.metric("Leagues in sample", f"{matches['league_name'].nunique()}")
c4.metric("Radiant win rate", f"{matches['radiant_win'].mean() * 100:.1f}%")

# --- Hero meta ------------------------------------------------------------
st.header("Pro hero meta (pick + ban)")
meta = heroes.sort_values("contested", ascending=False).head(15)
st.bar_chart(meta.set_index("hero")["contested"])
st.dataframe(
    meta[["hero", "primary_attr", "pro_pick", "pro_ban", "contested", "pro_winrate"]]
    .rename(columns={"primary_attr": "attr", "pro_pick": "pick", "pro_ban": "ban",
                     "pro_winrate": "pro WR %"}),
    width="stretch", hide_index=True,
)

st.header("Pro win rate vs contest rate")
picked = heroes[heroes["pro_pick"] >= 5].sort_values("pro_winrate", ascending=False)
st.dataframe(
    picked[["hero", "pro_pick", "pro_ban", "pro_winrate"]]
    .rename(columns={"pro_pick": "pick", "pro_ban": "ban", "pro_winrate": "pro WR %"}),
    width="stretch", hide_index=True,
)

# --- Tournament coverage & team form --------------------------------------
st.header("Tournament coverage (tracked matches)")
by_league = (matches.groupby("league_name").size()
             .sort_values(ascending=False).head(10)
             .rename("matches"))
st.bar_chart(by_league)

st.header("Team form (min. 5 matches)")
radiant = matches[["radiant_name", "radiant_win"]].rename(
    columns={"radiant_name": "team", "radiant_win": "win"})
dire = matches.assign(win=1 - matches["radiant_win"])[["dire_name", "win"]].rename(
    columns={"dire_name": "team"})
team_form = (pd.concat([radiant, dire]).groupby("team")["win"]
             .agg(["count", "mean"]).rename(columns={"count": "matches", "mean": "winrate"})
             .query("matches >= 5").sort_values("winrate", ascending=False))
team_form["winrate"] = (team_form["winrate"] * 100).round(1)
st.dataframe(team_form.rename(columns={"winrate": "win %"}),
             width="stretch")

st.header("Latest pro matches")
recent = matches.sort_values("start_time", ascending=False).head(20).copy()
recent["date"] = pd.to_datetime(recent["start_time"], unit="s").dt.strftime("%Y-%m-%d")
recent["winner"] = recent.apply(
    lambda r: r["radiant_name"] if r["radiant_win"] == 1 else r["dire_name"], axis=1)
recent["duration_min"] = (recent["duration"] / 60).round(1)
st.dataframe(
    recent[["date", "league_name", "radiant_name", "dire_name", "winner", "duration_min"]]
    .rename(columns={"league_name": "league", "radiant_name": "radiant",
                     "dire_name": "dire", "duration_min": "duration (min)"}),
    width="stretch", hide_index=True,
)

# --- DreamLeague prediction (Phase 4) --------------------------------------
st.header("DreamLeague Prediction")
if PREDICTION_PATH.exists():
    pred = json.loads(PREDICTION_PATH.read_text())
    tour = pred["tournament"]
    st.subheader(f"{tour['name']} — {tour['dates']}")
    st.caption(
        f"{tour['location']} · Prize pool ${tour['prize_pool_usd']:,} · "
        f"{tour['format']} · {pred['simulations']:,} Monte Carlo simulations "
        "on Elo ratings from the last ~180 days of pro matches. "
        "Probabilities are model estimates, not certainties."
    )
    pred_df = pd.DataFrame(pred["teams"])
    pred_df["title %"] = (pred_df["title_prob"] * 100).round(1)
    pred_df["playoffs %"] = (pred_df["playoff_prob"] * 100).round(1)
    pred_df["top 4 %"] = (pred_df["top4_prob"] * 100).round(1)
    pred_df["win %"] = (pred_df["win_rate"] * 100).round(1)
    pred_df["recent win %"] = (pred_df["recent_win_rate"] * 100).round(1)
    st.bar_chart(pred_df.head(10).set_index("team")["title %"])
    st.dataframe(
        pred_df[["team", "elo", "matches", "win %", "recent win %",
                  "title %", "playoffs %", "top 4 %",
                  "expected_placement", "most_likely_placement"]]
        .rename(columns={"elo": "Elo", "matches": "games",
                         "expected_placement": "expected place",
                         "most_likely_placement": "most likely place"}),
        width="stretch", hide_index=True,
    )
    st.caption(
        "Placement 5 = 5th-6th and 7 = 7th-8th (shared playoff placements). "
        "Teams flagged in the JSON snapshot with no_data (Team Tidebound, "
        "RISE) had no team-id league matches in the rating window and enter "
        "at the 1500 default Elo."
    )
    h2h = pd.DataFrame(pred["head_to_head_bo3_top8"]).T
    st.subheader("Head-to-head: Bo3 series win probability (top 8 by Elo)")
    st.dataframe((h2h * 100).round(1), width="stretch")
    results = pred.get("results_so_far")
    if results:
        st.subheader("Results so far — validation")
        st.caption(results["note"])
        for day in results["days"]:
            st.markdown(f"**{day['date']} — {day['round']}**")
            st.dataframe(
                pd.DataFrame(day["results"])[["team", "opponent", "score"]],
                width="stretch", hide_index=True,
            )
        st.caption(
            f"Four pre-tournament favourites: {results['favorites_record']}."
        )
else:
    st.info("Prediction snapshot not found — run src/predict_tournament.py.")
