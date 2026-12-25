"""Evaluate a subset chosen only from the training fold.

This closes the gap between the target-informed oracle and a deployable fixed
policy.  It selects one of the 26 candidates by training-fold mean error, then
evaluates that frozen choice on the held-out validation fold.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "research-data" / "realdenseface-counterfactual-view-oracle.json"
OUTPUT = ROOT / "research-data" / "realdenseface-train-selected-view-policy.json"


def main() -> None:
    doc = json.loads(INPUT.read_text(encoding="utf-8"))
    result = {"protocol": "Select candidate by train-fold mean; evaluate unchanged on validation.", "metrics": {}}
    for metric in ("ratioApePercent", "vertexRmseMm"):
        train_rows = doc["datasets"]["train"]["rows"]
        val_rows = doc["datasets"]["validation"]["rows"]
        ids = sorted({item["id"] for row in train_rows for item in row["evaluated"]})
        train_scores = {
            candidate: float(np.mean([next(x[metric] for x in row["evaluated"] if x["id"] == candidate)
                                      for row in train_rows]))
            for candidate in ids
        }
        selected = min(train_scores, key=train_scores.get)
        baseline = np.asarray([next(x[metric] for x in row["evaluated"] if x["id"] == "0-1-2-3-4")
                               for row in val_rows])
        selected_values = np.asarray([next(x[metric] for x in row["evaluated"] if x["id"] == selected)
                                      for row in val_rows])
        result["metrics"][metric] = {
            "selectedCandidate": selected,
            "trainMeanByCandidate": train_scores,
            "validationBaselineMean": float(baseline.mean()),
            "validationSelectedMean": float(selected_values.mean()),
            "validationAbsoluteImprovement": float(baseline.mean() - selected_values.mean()),
            "validationRelativeImprovementPercent": float(100 * (baseline.mean() - selected_values.mean()) / baseline.mean()),
            "validationSubjectsImproved": int(np.sum(selected_values < baseline)),
            "validationValues": selected_values.tolist(),
        }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
