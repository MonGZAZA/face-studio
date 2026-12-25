"""Train independent target-free regional utility predictors on RealDenseFace."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from train_counterfactual_view_selector import feature_vector
from score_regional_counterfactual_utility import REGIONS, rmse

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "research-data"

def load_landmarks(path):
    return {(int(r["subject"]), int(r["view"])): r for r in json.loads(path.read_text())["rows"] if r["detected"]}

def rows(doc, targets, lm):
    xs, ys, groups, ids, verts = [], {r: [] for r in REGIONS}, [], [], []
    source = doc["datasets"]["train"]["rows"] if "train" in doc["datasets"] else doc["datasets"]["validation"]["rows"]
    for subject in source:
        sid = int(subject["subject"]); target = np.asarray(targets[str(sid)]["targetPositionsCm"], float).reshape(-1, 3)
        for c in subject["predictions"]:
            v = np.asarray(c["positionsCm"], float).reshape(-1, 3)
            xs.append(feature_vector(v, c["views"], lm, sid, c.get("meanResidualCm")))
            for region, ids_region in REGIONS.items(): ys[region].append(rmse(v, target, ids_region))
            groups.append(sid); ids.append(c["id"]); verts.append(v)
    return np.asarray(xs), {r: np.asarray(y) for r, y in ys.items()}, np.asarray(groups), ids, verts

def select(pred, y, groups, ids):
    picked = {}
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid); picked[sid] = ix[int(np.argmin(pred[ix]))]
    base = {sid: next(i for i, (g, cid) in enumerate(zip(groups, ids)) if g == sid and cid == "baseline") for sid in set(groups)}
    a = np.asarray([y[i] for i in picked.values()]); b = np.asarray([y[i] for i in base.values()])
    return {"selectedMeanMm": float(a.mean()), "baselineMeanMm": float(b.mean()), "gainMm": float(b.mean()-a.mean()),
            "relativeGainPercent": float(100*(b.mean()-a.mean())/b.mean()), "subjectsImproved": int(np.sum(a < b)),
            "selectedErrorsMm": {str(s): float(y[i]) for s, i in picked.items()},
            "baselineErrorsMm": {str(s): float(y[i]) for s, i in base.items()},
            "selectedCandidates": {str(s): ids[i] for s, i in picked.items()}}

def main():
    targets_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    tr_targets = {str(r["subject"]): r for r in targets_doc["datasets"]["train"]["rows"]}
    va_targets = {str(r["subject"]): r for r in targets_doc["datasets"]["validation"]["rows"]}
    tr_doc = json.loads((DATA / "realdenseface-train-alternative-five.json").read_text())
    va_doc = json.loads((DATA / "realdenseface-validation-alternative-five.json").read_text())
    tr_lm = load_landmarks(DATA / "realdenseface-train-alt-face-studio-landmarks.json")
    va_lm = load_landmarks(DATA / "realdenseface-validation-24-face-studio-landmarks.json")
    tx, ty, tg, ti, _ = rows(tr_doc, tr_targets, tr_lm); vx, vy, vg, vi, _ = rows(va_doc, va_targets, va_lm)
    weights = np.asarray([1 / np.sum(tg == s) for s in tg])
    report = {"protocol": "Independent ExtraTrees regional utility predictors; train labels use 232 identities, validation is 11 unseen identities; references are not features", "regions": {}}
    for region in REGIONS:
        model = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8, random_state=20261218, n_jobs=-1)
        model.fit(tx, ty[region], sample_weight=weights)
        report["regions"][region] = select(model.predict(vx), vy[region], vg, vi)
    # Relative utility labels remove each subject's absolute difficulty: y is
    # candidate regional error minus that subject's baseline regional error.
    relative_report = {}
    for region in REGIONS:
        tr_delta = ty[region].copy(); va_delta = vy[region].copy()
        for g, arr in ((tg, tr_delta), (vg, va_delta)):
            for sid in set(g):
                ix = np.flatnonzero(g == sid); base = next(i for i in ix if (ti if g is tg else vi)[i] == "baseline")
                arr[ix] -= arr[base]
        model = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8, random_state=20261218, n_jobs=-1)
        model.fit(tx, tr_delta, sample_weight=weights)
        relative_report[region] = select(model.predict(vx), vy[region], vg, vi)
    report["relativeUtility"] = relative_report
    path = DATA / "realdenseface-regional-counterfactual-selector-results.json"; path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)); print(path)

if __name__ == "__main__": main()
