"""Dota 2 Pro Meta Dashboard — Phase 1 of the dota2-analytics portfolio.

Reads data/dota2.db (built by src/build_db.py from OpenDota snapshots) and
shows: current pro hero meta (pick/ban), pro win rates, tournament coverage
and team form over the tracked professional matches.

Run:  streamlit run app/dashboard.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "dota2.db"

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
