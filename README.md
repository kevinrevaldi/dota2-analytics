# Dota 2 Pro Scene Analytics

A portfolio project that turns professional Dota 2 tournament data into
analysis: hero meta, team form, draft-based win prediction, and a
patch-notes RAG assistant.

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

## Notes

- `hero_stats` pro pick/ban/win figures are OpenDota's rolling recent-window
  aggregates, so treat the meta view as a snapshot, not all-time totals.
- Raw snapshots and the SQLite file live under `data/` and are regenerated
  by the pipeline; they are not committed.
