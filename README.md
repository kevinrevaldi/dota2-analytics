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

## Roadmap

- **Phase 2 — Draft win predictor.** Fetch parsed match details (drafts)
  and train a classifier that estimates win probability from the 10 drafted
  heroes; evaluate against held-out tournament matches.
- **Phase 3 — Patch & meta RAG assistant.** A retrieval-augmented chatbot
  (LangChain + ChromaDB + FastAPI) over official patch notes and hero/item
  documentation — the same architecture as my undergraduate thesis, applied
  to a new domain.

## Notes

- `hero_stats` pro pick/ban/win figures are OpenDota's rolling recent-window
  aggregates, so treat the meta view as a snapshot, not all-time totals.
- Raw snapshots and the SQLite file live under `data/` and are regenerated
  by the pipeline; they are not committed.
