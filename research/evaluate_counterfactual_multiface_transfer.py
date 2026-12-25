"""Transfer the locked RealDenseFace selector to independent Multiface photos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from train_counterfactual_view_selector import ANCHORS, build_rows, feature_vector, fit_model, mesh_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"


def main() -> None:
    dataset = sys.argv[1] if len(sys.argv) > 1 else "multiface-expansion"
    train_doc = json.loads((DATA / "realdenseface-train-alternative-five.json").read_text())
    target_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    targets = {str(r["subject"]): r for r in target_doc["datasets"]["train"]["rows"]}
    train_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(
        (DATA / "realdenseface-train-alt-face-studio-landmarks.json").read_text())["rows"] if r["detected"]}
    train_x, train_ratio, train_geom, train_groups, train_ids, _ = build_rows(train_doc, targets, train_lm)
    model = fit_model("extra_trees")
    model.fit(train_x, train_ratio)
    external = json.loads((DATA / f"{dataset}/counterfactual-five.json").read_text())
    landmark_rows = json.loads((DATA / f"{dataset}/eight-view-landmarks.json").read_text())["rows"]
    landmark_map = {(int(r["subject"]), int(r["view"])): r for r in landmark_rows}
    if dataset in {"multiface-fresh-v1", "multiface-fresh-v2"}:
        ref_rows = json.loads((DATA / dataset / "reference-ratios.json").read_text())["rows"]
        references = {str(r["subject"]): r for r in ref_rows}
        get_reference = lambda sid: float(references[sid]["reference"]["ratio"])
    else:
        cross_key = "multiface_heldout_cameras" if dataset == "multiface-holdout" else "multiface_expansion_cameras"
        references = json.loads((DATA / "cross-dataset-ratios.json").read_text())[cross_key]
        get_reference = lambda sid: float(references[sid]["reference"]["measurements"][2])
    rows = []
    for subject in external["rows"]:
        sid = str(subject["subject"])
        reference_ratio = get_reference(sid)
        candidates = []
        features = []
        for candidate in subject["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
            predicted = mesh_ratio(vertices)
            candidates.append({"id": candidate["id"], "views": candidate["views"], "ratio": predicted,
                               "apePercent": abs(predicted / reference_ratio - 1) * 100})
            features.append(feature_vector(vertices, candidate["views"], landmark_map, int(sid), candidate.get("meanResidualCm")))
        predictions = model.predict(np.asarray(features))
        selected = int(np.argmin(predictions))
        baseline = next(i for i, c in enumerate(candidates) if c["id"] == "baseline")
        oracle = int(np.argmin([c["apePercent"] for c in candidates]))
        rows.append({"subject": int(sid), "referenceRatio": reference_ratio,
                     "baseline": candidates[baseline], "selected": candidates[selected],
                     "oracle": candidates[oracle], "candidateCount": len(candidates)})
    base = np.asarray([r["baseline"]["apePercent"] for r in rows]); selected = np.asarray([r["selected"]["apePercent"] for r in rows]); oracle = np.asarray([r["oracle"]["apePercent"] for r in rows])
    report = {"protocol": "ExtraTrees locked by RealDenseFace grouped train CV; transferred without Multiface labels. Ratio reference is the existing three-camera input-exclusive triangulation.",
              "subjects": len(rows), "baselineRatioApePercent": float(base.mean()),
              "selectedRatioApePercent": float(selected.mean()), "oracleRatioApePercent": float(oracle.mean()),
              "selectedAbsoluteImprovementPp": float(base.mean() - selected.mean()),
              "selectedRelativeImprovementPercent": float(100 * (base.mean() - selected.mean()) / base.mean()),
              "subjectsImproved": int(np.sum(selected < base)), "rows": rows}
    output = DATA / f"{dataset}/counterfactual-selector-transfer.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ('subjects','baselineRatioApePercent','selectedRatioApePercent','oracleRatioApePercent','selectedAbsoluteImprovementPp','selectedRelativeImprovementPercent','subjectsImproved')}, indent=2))
    print(output)


if __name__ == "__main__": main()
