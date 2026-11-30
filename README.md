# Dota 2 Pro Scene Analytics

A portfolio project that turns professional Dota 2 tournament data into
analysis: hero meta, team form, and (in later phases) draft-based win
prediction and a patch-notes RAG assistant.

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

## Roadmap

- **Phase 3 — Patch & meta RAG assistant.** A retrieval-augmented chatbot
  (LangChain + ChromaDB + FastAPI) over official patch notes and hero/item
  documentation — the same architecture as my undergraduate thesis, applied
  to a new domain.

## Notes

- `hero_stats` pro pick/ban/win figures are OpenDota's rolling recent-window
  aggregates, so treat the meta view as a snapshot, not all-time totals.
- Raw snapshots and the SQLite file live under `data/` and are regenerated
  by the pipeline; they are not committed.
