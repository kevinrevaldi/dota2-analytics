# Dota 2 Pro Scene Analytics

A portfolio project that turns professional Dota 2 tournament data into
analysis: hero meta, team form, draft-based win prediction, a
patch-notes RAG assistant, and Elo + Monte Carlo tournament prediction.

Data comes from the free [OpenDota API](https://docs.opendota.com/) — no API
key required for the endpoints used here.

## Phase 1 — Data pipeline & meta dashboard (done)

- `src/fetch_data.py` downloads raw JSON snapshots from OpenDota
  (heroes, hero statistics, leagues, and ~300 recent professional matches).
- `src/build_db.py` loads the snapshots into a SQLite database
  (`data/dota2.db`) with tables `heroes`, `hero_stats`, `leagues`,
  `pro_matches`.
- `app/dashboard.py` is a Streamlit dashboard over that database:
  tracked-match KPIs, the current pro hero meta (pick + ban), pro win rates,
  tournament coverage, team form, and the latest pro matches.

### Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/fetch_data.py --pages 3   # refresh raw data
python src/build_db.py               # rebuild data/dota2.db
streamlit run app/dashboard.py
```

## Phase 2 — Draft win predictor (done)

Predicts Radiant win probability from the 10 drafted heroes alone.

- `src/fetch_drafts.py` pulls per-match drafts for the tracked matches
  (289 usable drafts). `src/fetch_drafts_bulk.py` scales this up through
  the OpenDota Explorer SQL API: **7,965 complete pro drafts** in the
  `drafts_bulk` table.
- `src/train_predictor.py` trains logistic regression, random forest and
  gradient boosting on a chronological 80/20 split (train on older matches,
  test on the newest 1,593) and saves the best model plus
  `models/metrics.json`.
- `src/predict.py` scores a draft from the command line:

```bash
python src/predict.py --radiant "Magnus,Monkey King,Chen,Earthshaker,Kez" \
                      --dire "Batrider,Beastmaster,Shadow Demon,Bane,Lina"
# Radiant win probability: 63.3%
```

**Honest results.** On the small 289-match set every model scored at or
below the majority baseline (ROC-AUC ≈ 0.47–0.50) — no learnable signal.
On the 7,965-match set the random forest reached **52.7% accuracy /
0.530 ROC-AUC** vs a 50.3% baseline: a real but modest edge, in line with
published draft-only models. The draft is only one ingredient of a match;
player execution is the rest — which is exactly what the numbers show.
Strongest Radiant-side heroes by logistic coefficient: Keeper of the
Light, Lone Druid, Bane, Treant Protector, Bounty Hunter.

## Phase 3 — Patch & meta RAG assistant (done)

A retrieval-augmented assistant over patch notes and hero/item data — the
same architecture as my undergraduate thesis (LangChain + ChromaDB +
FastAPI), applied to a new domain.

- `rag/ingest.py` builds the corpus: 518 documents — 127 heroes with their
  abilities and 368 items from dotaconstants (odota), plus the Liquipedia
  patch notes for 7.37–7.39 split by section.
- `rag/build_index.py` chunks the corpus (800/120) and indexes it into a
  persistent Chroma store — **1,376 chunks**. Embeddings default to a local
  ONNX all-MiniLM-L6-v2 (no API key needed); setting
  `EMBEDDING_BACKEND=gemini` switches to gemini-embedding-001, the model
  used in the thesis.
- `rag/app.py` serves `GET /health` and `POST /ask`. With a
  `GEMINI_API_KEY` or `GROQ_API_KEY` set, answers are generated
  (gemini-2.5-flash / llama-3.3-70b-versatile) grounded in the retrieved
  passages; without a key it runs in retrieval-only mode and returns the
  passages with their sources. `rag/ask.py` is a CLI demo of the same
  retrieval.

```bash
python rag/ingest.py && python rag/build_index.py
uvicorn rag.app:app --port 8000
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What does Black King Bar do?"}'
```

**Honest notes.** Retrieval quality with the small local embedding model
is decent but imperfect — near-identical names (Black King Bar vs Monkey
King Bar) can outrank the exact item. That is an embedding-model limit,
not a pipeline bug, and it is exactly the kind of thing the Gemini
embedding backend improves.

## Phase 4 — DreamLeague team winner prediction (done)

Predicts the next DreamLeague tournament before it starts: team Elo
ratings from recent pro play, then a Monte Carlo simulation of the actual
tournament format.

**The tournament.** DreamLeague Season 30, online (Europe),
2–13 December 2026, 24 teams, $750,000 — the next DreamLeague after
1 Dec 2026. Format: a six-round Swiss stage (all series Bo3, top 8
advance) into an 8-team double-elimination playoff (Bo3, Bo5 grand
final). All 24 participants were confirmed before the start (15 invited,
6 via closed qualifiers, and CyberHero, IC x Insanity and Froglings via
Division 2 Series 5; HULIGANI took a fourth slot after ESL revoked
Astra Invicta's invitation over roster changes). Tournament facts were
verified on 1 Dec 2026 from ESL's published field as reported by
multiple outlets mirroring Liquipedia data — the Liquipedia page itself
returned HTTP 403 from this network, so details were cross-checked
across sources instead of read from a single page.

- `src/fetch_team_matches.py` pulls league matches with team ids from
  the OpenDota Explorer API for the last ~180 days into the
  `team_matches` table (**3,148 games**, 447 teams).
- `src/team_ratings.py` computes Elo ratings (start 1500, K = 32,
  per game, chronological) plus match counts and recent-form win rates,
  and writes `models/team_ratings.json`. One name merge is applied:
  PARIVISION played The International 2026 as "TEAM VISION", so those
  games count for PARIVISION.
- `src/predict_tournament.py` turns Elo into win probabilities
  (P(A beats B) = 1 / (1 + 10^(−(Ra−Rb)/400))), derives series
  probabilities for Bo3/Bo5, and simulates the full tournament
  **10,000 times**, writing `models/dreamleague_prediction.json` with
  title odds, playoff/top-4 probabilities, expected and most likely
  placements, and a Bo3 head-to-head matrix for the eight highest-rated
  teams. The dashboard's "DreamLeague Prediction" section renders that
  snapshot.

```bash
python src/fetch_team_matches.py   # refresh team_matches (optional)
python src/team_ratings.py         # rebuild models/team_ratings.json
python src/predict_tournament.py   # ratings, odds table, snapshot JSON
```

**Top title favorites (1 Dec 2026 snapshot):** Team Yandex 29.2%,
Team Liquid 24.0%, Team Spirit 23.2%, PARIVISION 16.1% — then a long
tail (everyone else ≤ 1.5%).

**Validation so far (checked 8 Dec 2026).** The four favourites are 18–6
in series and 38–14 in maps after all six rounds. Rounds 1–2: all four went
2–0 (8 series, 16–0 maps). Day 1 (2 Dec): Yandex 2–0 HULIGANI, Liquid
2–0 CyberHero, Spirit 2–0 Inner Circle x Insanity, PARIVISION 2–0 Team
Lynx. Day 2 / Round 2 (3 Dec): Spirit 2–0 Team Nemesis, PARIVISION 2–0
RISE, Liquid 2–0 LGD Gaming (Game 2: Malr1ne's mid Pudge comeback from
a 21k deficit), Yandex 2–0 PlayTime. Round 3 (4 Dec) broke the perfect
run — the two all-favourite clashes both went to the higher-rated side:
Yandex 2–0 PARIVISION and Liquid 2–1 OG, while Natus Vincere upset
Spirit 2–0. Round 4 (5 Dec) split 2–2: Yandex stayed perfect with 2–0
over NaVi and Liquid swept LEGION 2–0, but LGD Gaming upset Spirit 2–0
and 1w Team beat PARIVISION 2–1. Round 5 (6 Dec) went 3–1: Yandex beat
Liquid 2–0 in the clash of the two 4–0 teams and is now the only
unbeaten team, while PARIVISION swept Aurora 2–0 and Spirit swept
LEGION 2–0. Standings after Round 5: Yandex 5–0 (10–0 maps), Liquid
4–1 (8–3), Spirit 3–2 (6–4), PARIVISION 3–2 (7–4). Round 6 (7 Dec)
went 3–1: Yandex swept 1w 2–0 to finish a perfect 6–0 without dropping
a map, Liquid rallied past NaVi 2–1, and Spirit swept OG 2–0 — but
PARIVISION lost 1–2 to LGD Gaming after winning game 1 and were
eliminated at 3–3, so the defending champions miss the playoffs.
Final group-stage standings: Yandex 6–0 (12–0 maps), Liquid 5–1
(10–4), then six teams at 4–2 — NaVi, 1w, Xtreme, Spirit, LGD and
DO KONCA. Round 6 recorded from GosuGamers' full results list,
corroborated by Field Level Media's final standings. Round 5 recorded
from rdy.gg, corroborated by the 7 Dec title-chance movement on
ensitics.io (Yandex up to 48%) and its Round 6 fixture list; hawk.live
still showed 6 Dec as 0:0 at check time. Round 4 cross-checked across
Dota2ProTracker, esportsinsider and
whichchannel.tv (earlier rounds across esportnow, Dota2ProTracker,
cybersports.live and PandaScore), recorded in
`models/dreamleague_prediction.json` under `results_so_far`, and shown
in the dashboard's DreamLeague section.

**Playoff prediction (8 Dec 2026, before the first quarter-final).**
Group stage done, bracket set — so the pre-tournament simulation is
replaced by a playoff-only one. `src/predict_playoffs.py` takes the
same Elo ratings, updates them with all 72 group-stage series
(169 maps, K = 32 per map — the same method `team_ratings.py` uses,
applied chronologically by round; the encoded results reconcile
exactly with the published final standings), then simulates the actual
8-team double-elimination bracket 10,000 times. Seeds: 1 Yandex, 2
Liquid, 3 NaVi, 4 1w, 5 Xtreme, 6 Spirit, 7 LGD, 8 DO KONCA.
Upper-bracket quarter-finals: Yandex vs DO KONCA, 1w vs Xtreme,
Liquid vs LGD, NaVi vs Spirit (9–10 Dec); all series Bo3, grand final
Bo5 on 13 Dec, no bracket reset.

| Team | Seed | Elo (pre → updated) | Title | Grand final | Runner-up |
| --- | --- | --- | --- | --- | --- |
| Team Yandex | 1 | 1810.9 → 1928.1 | **72.6%** | 88.9% | 16.4% |
| Team Liquid | 2 | 1798.3 → 1819.9 | 15.1% | 48.7% | **33.6%** |
| Team Spirit | 6 | 1800.1 → 1784.5 | 6.3% | 27.8% | 21.4% |
| Natus Vincere | 3 | 1685.1 → 1754.1 | 3.3% | 17.3% | 14.1% |
| 1w Team | 4 | 1691.2 → 1725.5 | 1.9% | 10.0% | 8.1% |
| Xtreme Gaming | 5 | 1595.4 → 1671.7 | 0.5% | 3.4% | 2.9% |
| LGD Gaming | 7 | 1592.8 → 1661.7 | 0.3% | 3.3% | 3.0% |
| DO KONCA | 8 | 1494.6 → 1612.6 | 0.1% | 0.6% | 0.5% |

**Model pick: Team Yandex juara, Team Liquid runner-up; grand final
paling mungkin Yandex vs Liquid (41.3%).** Yandex went from 29.2%
pre-tournament title odds to 72.6% on a perfect 6–0, 12–0-map group
stage — the biggest Elo jump in the field (+117.2), ahead of DO KONCA
(+118.0 from a low base) and Xtreme (+76.3). Spirit is the only
playoff team whose rating fell (−15.6) after losing 2–0 to both NaVi
and LGD. Full snapshot in `models/playoff_prediction.json`.

Bracket source note: Liquipedia was attempted first on 8 Dec 2026
but its page sits behind a Cloudflare Turnstile check that failed 7
verification attempts, so no data was read from Liquipedia. The
bracket and seeds come from Field Level Media (QF pairings) and
GosuGamers (final standings), which agree exactly, cross-checked
against talkesport and Dot Esports. Sensitivity: with a gentler
K = 16 update the pick is unchanged but the margins narrow —
Yandex 59.2% title, Liquid 21.1%, Spirit 13.1% — so treat the exact
percentages as K-sensitive, not gospel. The lower-bracket
cross-pairing follows the convention already used in
`src/predict_tournament.py`.

**Playoff validation — FINAL (checked 14 Dec 2026).** The predicted
grand final happened; the trophy went the other way. Final day
(13 Dec): Liquid reverse-swept 1w 2–1 in the lower bracket final,
then reverse-swept Yandex 3–2 in the Bo5 grand final to win
DreamLeague Season 30. Yandex won the first two maps to reach
**20–0 in maps** for the tournament — one game from a clean sweep
of the entire event — before Liquid took three straight (61, 39
and 47 minutes), with Wisper's Invoker (15/3/20 in game 3, 7/0/19
in game 5) and miCKe's carry play closing it out. It is the second
straight final Liquid have won 3–2 over Yandex (BLAST Slam IX,
29 Nov). Earlier rounds: quarter-finals 1w 2–0 Xtreme, Yandex 2–0
DO KONCA, NaVi 2–0 Spirit (9 Dec), Liquid 2–0 LGD (10 Dec); upper
semi-finals (10 Dec) Yandex 2–0 1w, Liquid 2–1 NaVi; lower bracket
(11 Dec) DO KONCA 2–0 Xtreme, Spirit 2–1 LGD, DO KONCA 2–0 NaVi;
penultimate day (12 Dec) 1w 2–1 Spirit, Yandex 2–0 Liquid in the
upper final, 1w 2–0 DO KONCA. Final placements: **1st Liquid,
2nd Yandex, 3rd 1w, 4th DO KONCA, 5th–6th NaVi and Spirit,
7th–8th Xtreme and LGD.**

**Verdict.** Grand-final pairing: **correct** — Yandex vs Liquid
was the model's most likely final (41.3%). Champion and runner-up
picks: **swapped** — the model had Yandex champion at 72.6% title
odds and Liquid runner-up at 33.6%; Liquid took the title (15.1%
title odds) and Yandex finished second (16.4% runner-up odds).
Final direction record: **9–5 in series (64%)** — the misses are
NaVi over Spirit in the quarter-finals (the closest Elo pairing,
1754 vs 1785), both DO KONCA wins on 11 Dec (the seed-8,
lowest-Elo team at 1612.6 beat Xtreme 1671.7 and NaVi 1754.1 back
to back), 1w over Spirit on 12 Dec (1725.5 vs 1784.5), and Liquid
over Yandex in the grand final. Placement reads: Spirit and NaVi
landed on their modal 5th–6th and LGD on 7th–8th; 1w (3rd) and
especially DO KONCA (4th, from a 7.4% top-four probability)
overperformed — three of the four highest top-four-probability
teams (Yandex, Liquid, 1w) made the top four, with DO KONCA taking
Spirit's projected slot. Honest read: the K = 32 Elo update priced
Yandex's perfect group stage heavily, and Yandex still came one
map from sweeping the whole event, but a single Elo number cannot
see head-to-head finals form — Liquid had beaten Yandex 3–2 in a
grand final two weeks earlier, and did it again. Results recorded
from GosuGamers' Day 2–4 and grand-final reports, cross-checked
against esports.gg, StatRadar, esportnow, esportsinsider, rdy.gg,
Hotspawn and dotascore, in `models/playoff_prediction.json` under
`validation`.

**Assumptions.** No official Swiss draw/fixtures were published yet, so
there are no fixed fixtures to predict: round 1 pairings are drawn at
random, later rounds pair teams on equal records (ordered by Buchholz,
then Elo) avoiding rematches where a simple swap allows it. Final Swiss
ranking is wins → Buchholz → Elo; ESL's play-in tiebreaker bracket for
the last playoff seed is not simulated. Playoff seeding is now the
confirmed 1v8 / 4v5 / 2v7 / 3v6 bracket (see Playoff prediction above),
with no grand-final bracket reset.
Team Tidebound and RISE have no team-id league matches in the 180-day
window, so they enter at the 1500 default Elo and are flagged
`no_data`.

**Honest limits.** The ratings only see recent league results — not
roster changes after the window, ping/region effects, or current patch
form — and some teams have small samples (Team Resilience 38 games,
DO KONCA 17). Elo differences compress a whole series into one number,
and the simulation's favorites reflect that: the top four hold ~92% of
the title probability, which says as much about the model as about the
teams. Treat every number as a model estimate, never a certainty — the
Phase 2 draft model, trained on far more data, only reached 52.7%
accuracy.

## Notes

- `hero_stats` pro pick/ban/win figures are OpenDota's rolling recent-window
  aggregates, so treat the meta view as a snapshot, not all-time totals.
- Raw snapshots and the SQLite file live under `data/` and are regenerated
  by the pipeline; they are not committed.
