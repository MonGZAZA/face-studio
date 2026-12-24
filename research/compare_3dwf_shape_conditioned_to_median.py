"""Paired outer-fold comparison of shape-conditioned and median 3DWF corrections."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MEDIAN = DATA / "3dwf-multiobjective-sensor-shape-correction.json"
CONDITIONED = DATA / "3dwf-shape-conditioned-sensor-correction.json"
OUTPUT = DATA / "3dwf-shape-conditioned-vs-median-paired.json"
METRICS = ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
           "oppositeMouthCornerErrorPercentIod", "meshToScanMeanPercentIod",
           "scanToMeshMeanPercentIod")


def main() -> None:
    median = json.loads(MEDIAN.read_text(encoding="utf-8"))
    conditioned = json.loads(CONDITIONED.read_text(encoding="utf-8"))
    ids = sorted(median["perSubject"], key=int)
    if ids != sorted(conditioned["perSubject"], key=int):
        raise ValueError("Outer-fold subject sets differ")
    results = {}
    for index, metric in enumerate(METRICS):
        delta = np.asarray([
            conditioned["perSubject"][sid]["results"]["2.0"]["metrics"][metric]
            - median["perSubject"][sid]["weights"]["2.0"]["topologyGated"][metric]
            for sid in ids
        ])
        rng = np.random.default_rng(20261290 + index)
        boot = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
        results[metric] = {
            "conditionedMinusMedianMean": float(delta.mean()),
            "pairedSubjectBootstrap95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "conditionedBetter": int((delta < 0).sum()),
            "conditionedWorse": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
        }
    output = {
        "dataset": "3DWF paired RGB and low-resolution Kinect 2K point clouds",
        "n": len(ids),
        "comparison": "shape-conditioned linear kernel ridge residual vs fold-local median residual; both weight-2, nested, topology-gated candidates",
        "metrics": results,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
