"""Score regional counterfactual utility on the existing RealDenseFace candidates."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "research-data"
REGIONS = {
    "nose": [168, 6, 197, 195, 5, 4, 1, 2, 94, 129, 358, 98, 327],
    "eyes": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
             263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "mouth": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0,
              37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415,
              310, 311, 312, 13, 82, 81, 80, 191],
    "jaw": [175, 199, 200, 18, 152, 172, 397, 58, 288],
}

def rmse(vertices, target, ids):
    d = vertices[np.asarray(ids)] - target[np.asarray(ids)]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))) * 10)

def run(doc, targets):
    rows = []
    for subject in doc["datasets"]["train"]["rows"] if "train" in doc["datasets"] else doc["datasets"]["validation"]["rows"]:
        sid = str(subject["subject"]); target = np.asarray(targets[sid]["targetPositionsCm"], float).reshape(-1, 3)
        candidates = []
        for c in subject["predictions"]:
            v = np.asarray(c["positionsCm"], float).reshape(-1, 3)
            candidates.append({"id": c["id"], "views": c["views"], "errors": {r: rmse(v, target, ids) for r, ids in REGIONS.items()},
                               "whole": float(np.sqrt(np.mean(np.sum((v-target)**2, axis=1))) * 10)})
        baseline = next(c for c in candidates if c["id"] == "baseline")
        picks = {r: min(candidates, key=lambda c: c["errors"][r]) for r in REGIONS}
        rows.append({"subject": int(sid), "baseline": baseline, "regionalOracle": {r: picks[r] for r in REGIONS},
                     "oracleCandidateIds": {r: picks[r]["id"] for r in REGIONS}})
    summary = {"subjects": len(rows), "baseline": {}, "regionalOracle": {}, "differentRegionPickFraction": {}}
    for r in REGIONS:
        base = np.asarray([x["baseline"]["errors"][r] for x in rows]); oracle = np.asarray([x["regionalOracle"][r]["errors"][r] for x in rows])
        summary["baseline"][r] = float(base.mean()); summary["regionalOracle"][r] = float(oracle.mean());
        summary["regionalOracle"][r + "GainMm"] = float(base.mean() - oracle.mean())
    pairs = []
    for x in rows:
        ids = [x["oracleCandidateIds"][r] for r in REGIONS]
        pairs.append(len(set(ids)) > 1)
    summary["differentRegionPickFraction"] = float(np.mean(pairs))
    return summary, rows

def main():
    target_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    train_targets = {str(r["subject"]): r for r in target_doc["datasets"]["train"]["rows"]}
    valid_targets = {str(r["subject"]): r for r in target_doc["datasets"]["validation"]["rows"]}
    out = {"protocol": "Target-informed diagnostic only; region RMSE over fixed MediaPipe landmark groups; selection is not deployable", "regions": REGIONS, "splits": {}}
    for split, targets in (("train", train_targets), ("validation", valid_targets)):
        doc = json.loads((DATA / f"realdenseface-{ 'train' if split == 'train' else 'validation'}-alternative-five.json").read_text())
        summary, rows = run(doc, targets); out["splits"][split] = {"summary": summary, "rows": rows}
        print(split, json.dumps(summary, indent=2))
    path = DATA / "realdenseface-regional-counterfactual-utility.json"; path.write_text(json.dumps(out, indent=2) + "\n"); print(path)

if __name__ == "__main__": main()
