"""Train and evaluate the draft win predictor (Phase 2).

Dataset: table `drafts` in data/dota2.db (from fetch_drafts.py).
Features: for each of the heroes, two indicator columns — picked by Radiant,
picked by Dire (2 x n_heroes features). Label: radiant_win.

Split: chronological — the oldest 80% of matches train, the newest 20% are
held out as the test set, mirroring how the model would be used live.

Models compared: majority-class baseline, logistic regression,
random forest, gradient boosting. The best model by test ROC-AUC is saved
to models/draft_predictor.joblib together with models/metrics.json.

Run:  python src/train_predictor.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "dota2.db"
MODEL_DIR = ROOT / "models"


def load_dataset(table: str) -> tuple[pd.DataFrame, list[int], dict[int, str]]:
    con = sqlite3.connect(DB_PATH)
    drafts = pd.read_sql_query(f"SELECT * FROM {table} ORDER BY start_time", con)
    heroes = pd.read_sql_query("SELECT id, localized_name FROM heroes", con)
    con.close()
    hero_ids = sorted(heroes["id"].tolist())
    names = dict(zip(heroes["id"], heroes["localized_name"]))

    rows = []
    for _, r in drafts.iterrows():
        radiant = [int(x) for x in r["radiant_picks"].split(",")]
        dire = [int(x) for x in r["dire_picks"].split(",")]
        row = {f"r_{h}": 0 for h in hero_ids} | {f"d_{h}": 0 for h in hero_ids}
        for h in radiant:
            row[f"r_{h}"] = 1
        for h in dire:
            row[f"d_{h}"] = 1
        row["radiant_win"] = int(r["radiant_win"])
        rows.append(row)
    return pd.DataFrame(rows), hero_ids, names


def evaluate(name: str, y_true, y_pred, y_proba) -> dict:
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "log_loss": round(float(log_loss(y_true, y_proba)), 4),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Train the draft win predictor")
    parser.add_argument("--table", default="drafts_bulk",
                        choices=["drafts", "drafts_bulk"],
                        help="drafts table to train on (default: drafts_bulk)")
    args = parser.parse_args()
    df, hero_ids, names = load_dataset(args.table)
    feature_cols = [c for c in df.columns if c != "radiant_win"]
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    X_train, y_train = train[feature_cols], train["radiant_win"]
    X_test, y_test = test[feature_cols], test["radiant_win"]
    print(f"dataset: {len(df)} matches | train {len(train)} | test {len(test)}")

    results = []

    majority = int(y_train.mean() >= 0.5)
    results.append(evaluate("baseline_majority", y_test,
                            np.full(len(y_test), majority),
                            np.full(len(y_test), float(y_train.mean()))))

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, C=0.1),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        results.append(evaluate(name, y_test, model.predict(X_test), proba))
        fitted[name] = model

    table = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    print(table.to_string(index=False))

    best_name = table.iloc[0]["model"]
    if best_name == "baseline_majority":
        print("Baseline won — no model saved; the draft signal is too weak "
              "in this sample.")
        return
    best = fitted[best_name]

    # Hero influence from the logistic model (interpretable coefficients),
    # regardless of which model won overall.
    lr = fitted["logistic_regression"]
    coefs = pd.Series(lr.coef_[0], index=feature_cols)
    influence = []
    for h in hero_ids:
        net = coefs.get(f"r_{h}", 0) - coefs.get(f"d_{h}", 0)
        influence.append({"hero": names.get(h, str(h)), "net_coefficient": round(float(net), 3)})
    top = sorted(influence, key=lambda d: d["net_coefficient"], reverse=True)[:10]
    bottom = sorted(influence, key=lambda d: d["net_coefficient"])[:10]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best, "feature_cols": feature_cols, "hero_ids": hero_ids},
                MODEL_DIR / "draft_predictor.joblib")
    metrics = {
        "dataset_table": args.table,
        "dataset_matches": int(len(df)),
        "train_matches": int(len(train)),
        "test_matches": int(len(test)),
        "split": "chronological 80/20",
        "results": results,
        "best_model": best_name,
        "strongest_radiant_heroes": top,
        "weakest_radiant_heroes": bottom,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                            encoding="utf-8")
    print(f"Saved best model ({best_name}) to {MODEL_DIR}")


if __name__ == "__main__":
    main()
