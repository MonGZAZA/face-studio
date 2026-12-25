"""Frozen external transfer test for the detector-only regional mesh blend.

The utility models, mask radius and blend strength are learned/frozen on
RealDenseFace.  Multiface is used only for inference and ratio references.
References are input-exclusive landmark triangulations, not registered dense
scan surfaces; this script therefore reports ratio transfer only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluate_regional_visibility_mesh_blend import blend
from evaluate_visibility_utility_predictability import candidate_features, load_split, model
from score_regional_counterfactual_utility import REGIONS
from train_counterfactual_view_selector import mesh_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
REGION_ORDER = ("nose", "mouth", "jaw")
FROZEN_RADIUS = 0.5
FROZEN_STRENGTH = 1.0


def load_external(path: Path):
    doc = json.loads((path / "counterfactual-five.json").read_text())
    lm_doc = json.loads((path / "eight-view-landmarks.json").read_text())
    lm = {(int(r["subject"]), int(r["view"])): r for r in lm_doc["rows"] if r["detected"]}
    refs = {}
    ref_path = path / "reference-ratios.json"
    if ref_path.exists():
        for row in json.loads(ref_path.read_text())["rows"]:
            refs[int(row["subject"])] = float(row["reference"]["ratio"])
    else:
        cross = json.loads((DATA / "cross-dataset-ratios.json").read_text())
        key = "multiface_expansion_cameras" if "expansion" in path.name else "multiface_heldout_cameras"
        for sid, row in cross[key].items():
            refs[int(sid)] = float(row["reference"]["measurements"][2])
    rows = []
    for row in doc["rows"]:
        sid = int(row["subject"])
        if sid not in refs:
            continue
        candidates = {c["id"]: np.asarray(c["positionsCm"], float).reshape(-1, 3)
                      for c in row["predictions"]}
        if "baseline" not in candidates or any((sid, int(v)) not in lm
                                                for v in row["predictions"][0]["views"]):
            continue
        rows.append({"subject": sid, "identity": row.get("identity"), "candidates": candidates,
                     "views_by_id": {c["id"]: c["views"] for c in row["predictions"]},
                     "landmarks": lm, "targetRatio": refs[sid]})
    return rows


def fit_models():
    x, y, groups, ids = load_split("train", "detector")
    return {region: (lambda r=region: (lambda m: (m.fit(x[r], y[r]), m)[1])(model()))()
            for region in REGIONS}


def evaluate(path: Path, fitted):
    rows = load_external(path)
    scored = []
    for item in rows:
        base = item["candidates"]["baseline"]
        picks = {}
        pred_scores = {}
        for region in REGION_ORDER:
            ids = list(item["candidates"])
            feats = np.asarray([candidate_features(item["views_by_id"][cid], item["landmarks"], {},
                                                   item["subject"], "detector")[region] for cid in ids])
            pred = fitted[region].predict(feats)
            pick = ids[int(np.argmin(pred))]
            picks[region] = pick
            pred_scores[region] = float(np.min(pred))
        chosen = {region: item["candidates"][picks[region]] for region in REGION_ORDER}
        candidate = blend(base, chosen, FROZEN_RADIUS, FROZEN_STRENGTH)
        target = item["targetRatio"]
        base_err = abs(mesh_ratio(base) / target - 1.0) * 100.0
        cand_err = abs(mesh_ratio(candidate) / target - 1.0) * 100.0
        scored.append({"subject": item["subject"], "identity": item["identity"],
                       "targetRatio": target, "baselineRatio": mesh_ratio(base),
                       "candidateRatio": mesh_ratio(candidate),
                       "baselineErrorPercent": base_err, "candidateErrorPercent": cand_err,
                       "gainPp": base_err - cand_err, "selected": picks,
                       "predictedUtility": pred_scores})
    return scored


def main():
    fitted = fit_models()
    cohorts = ["multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"]
    report = {"protocol": "RealDenseFace-trained detector-only utility transfer; frozen radius=.5 IOD, strength=1.0; ratio references input-exclusive triangulations; no external labels used for selection",
              "trainingSource": "realdenseface", "regionsRefined": list(REGION_ORDER),
              "frozenRadiusIod": FROZEN_RADIUS, "frozenStrength": FROZEN_STRENGTH, "cohorts": {}}
    for cohort in cohorts:
        rows = evaluate(DATA / cohort, fitted)
        if not rows:
            continue
        base = np.asarray([r["baselineErrorPercent"] for r in rows])
        cand = np.asarray([r["candidateErrorPercent"] for r in rows])
        report["cohorts"][cohort] = {"subjects": len(rows),
            "baselineRatioMapePercent": float(base.mean()),
            "candidateRatioMapePercent": float(cand.mean()),
            "gainPp": float((base-cand).mean()),
            "improvedSubjects": int(np.sum(cand < base)), "rows": rows}
    out = DATA / "multiface-detector-regional-blend-transfer.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)); print(out)


if __name__ == "__main__":
    main()
