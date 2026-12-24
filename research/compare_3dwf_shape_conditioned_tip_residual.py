"""Paired outer-fold comparisons for the 3DWF shape-conditioned tip model."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MODEL = DATA / "3dwf-shape-conditioned-tip-residual.json"
SHAPE = DATA / "3dwf-shape-conditioned-sensor-correction.json"
GLOBAL_TIP = DATA / "3dwf-shape-conditioned-with-tip-correction.json"
MEDIAN_TIP = DATA / "3dwf-nested-local-nose-tip-correction.json"
OUTPUT = DATA / "3dwf-shape-conditioned-tip-comparisons.json"
METRICS = ("symmetricMeanPercentIod", "noseTipErrorPercentIod",
           "oppositeMouthCornerErrorPercentIod", "meshToScanMeanPercentIod",
           "scanToMeshMeanPercentIod")


def paired(candidate: list[float], reference: list[float], seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(reference)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusReference": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "candidateBetter": int((delta < 0).sum()),
            "candidateWorse": int((delta > 0).sum()),
            "ties": int((delta == 0).sum())}


def main() -> None:
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    shape = json.loads(SHAPE.read_text(encoding="utf-8"))
    global_tip = json.loads(GLOBAL_TIP.read_text(encoding="utf-8"))["results"]["2.0"]
    median_tip = json.loads(MEDIAN_TIP.read_text(encoding="utf-8"))
    ids = sorted(model["perSubject"], key=int)
    refs = {
        "shapeConditionedSurfaceOnly": {
            sid: shape["perSubject"][sid]["results"]["2.0"]["metrics"] for sid in ids},
        "shapeConditionedSurfacePlusMedianTip": {
            sid: global_tip["perSubject"][sid]["candidate"] for sid in ids},
        "medianSurfacePlusMedianTip": {
            str(row["subject"]): row["candidate"] for row in median_tip["rows"]},
    }
    output = {"dataset": model["dataset"], "n": len(ids),
              "candidate": "shape-conditioned surface residual plus shape-conditioned nose-tip residual",
              "comparisons": {}}
    for name, ref in refs.items():
        output["comparisons"][name] = {
            metric: paired(
                [model["perSubject"][sid]["candidate"][metric] for sid in ids],
                [ref[sid][metric] for sid in ids],
                20261300 + len(output["comparisons"]) * 10 + index,
            ) for index, metric in enumerate(METRICS)
        }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
