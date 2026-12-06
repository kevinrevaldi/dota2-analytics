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

**Validation so far (checked 6 Dec 2026).** The four favourites are 12–4
in series and 25–9 in maps after four rounds. Rounds 1–2: all four went
2–0 (8 series, 16–0 maps). Day 1 (2 Dec): Yandex 2–0 HULIGANI, Liquid
2–0 CyberHero, Spirit 2–0 Inner Circle x Insanity, PARIVISION 2–0 Team
Lynx. Day 2 / Round 2 (3 Dec): Spirit 2–0 Team Nemesis, PARIVISION 2–0
RISE, Liquid 2–0 LGD Gaming (Game 2: Malr1ne's mid Pudge comeback from
a 21k deficit), Yandex 2–0 PlayTime. Round 3 (4 Dec) broke the perfect
run — the two all-favourite clashes both went to the higher-rated side:
Yandex 2–0 PARIVISION and Liquid 2–1 OG, while Natus Vincere upset
Spirit 2–0. Round 4 (5 Dec) split 2–2: Yandex stayed perfect with 2–0
over NaVi and Liquid swept LEGION 2–0, but LGD Gaming upset Spirit 2–0
and 1w Team beat PARIVISION 2–1. Standings after Round 4: Yandex 4–0
(8–0 maps), Liquid 4–0 (8–1), Spirit 2–2 (4–4), PARIVISION 2–2 (5–4).
Round 4 cross-checked across Dota2ProTracker, esportsinsider and
whichchannel.tv (earlier rounds across esportnow, Dota2ProTracker,
cybersports.live and PandaScore), recorded in
`models/dreamleague_prediction.json` under `results_so_far`, and shown
in the dashboard's DreamLeague section.

**Assumptions.** No official Swiss draw/fixtures were published yet, so
there are no fixed fixtures to predict: round 1 pairings are drawn at
random, later rounds pair teams on equal records (ordered by Buchholz,
then Elo) avoiding rematches where a simple swap allows it. Final Swiss
ranking is wins → Buchholz → Elo; ESL's play-in tiebreaker bracket for
the last playoff seed is not simulated. Playoff seeding assumes the
standard 1v8 / 4v5 / 2v7 / 3v6 layout and no grand-final bracket reset.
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
