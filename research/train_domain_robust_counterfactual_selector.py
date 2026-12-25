"""Evaluate a domain-robust, scale/translation-normalized selector variant."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from train_counterfactual_view_selector import build_rows, fit_model, mesh_ratio

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)


def robust_feature(vertices: np.ndarray, views: list[int], landmark_map: dict[tuple[int, int], dict], subject: int,
                   mean_residual_cm: float | None = None) -> np.ndarray:
    anchor = vertices[ANCHORS]
    scale = max(float(np.linalg.norm(anchor[2] - anchor[3])), 1e-8)
    normalized = (vertices - vertices.mean(axis=0)) / scale
    feature = [mesh_ratio(vertices), float(np.linalg.norm(anchor[0] - anchor[1]) / scale)]
    for axis in range(3):
        feature += [float(normalized[:, axis].std()), float(normalized[:, axis].min()),
                    float(normalized[:, axis].max()), float(np.percentile(normalized[:, axis], 10)),
                    float(np.percentile(normalized[:, axis], 90))]
    per_view = []
    for view in views:
        points = np.asarray(landmark_map[(int(subject), int(view))]["landmarks"], dtype=float)[:468]
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        xspan, yspan = max(float(np.ptp(x)), 1e-8), max(float(np.ptp(y)), 1e-8)
        zspan = max(float(np.ptp(z)), 1e-8)
        xn, yn, zn = (x - x.min()) / xspan, (y - y.min()) / yspan, (z - z.min()) / zspan
        per_view.append([float(xn.std()), float(yn.std()), float(zn.std()), float(xn.mean()), float(yn.mean()),
                         float(np.percentile(zn, 10)), float(np.percentile(zn, 90)), xspan / yspan])
    pv = np.asarray(per_view)
    feature += pv.mean(axis=0).tolist() + pv.std(axis=0).tolist() + pv.min(axis=0).tolist() + pv.max(axis=0).tolist()
    feature.append(float(mean_residual_cm) if mean_residual_cm is not None else 0.0)
    return np.asarray(feature, dtype=float)


def rows_for_doc(doc, target_map, landmark_map, include_geometry=True):
    source = doc["datasets"]["train"]["rows"] if "train" in doc["datasets"] else doc["datasets"]["validation"]["rows"]
    xs, ratio, geom, groups, ids = [], [], [], [], []
    for subject in source:
        sid = int(subject["subject"])
        target = target_map.get(str(subject["subject"]))
        target_vertices = np.asarray(target["targetPositionsCm"], dtype=float).reshape(-1, 3) if target and include_geometry else None
        for candidate in subject["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
            xs.append(robust_feature(vertices, candidate["views"], landmark_map, sid, candidate.get("meanResidualCm")))
            ratio.append(abs(mesh_ratio(vertices) / float(subject["referenceRatio"]) - 1) * 100)
            geom.append(float(np.sqrt(np.mean(np.sum((vertices - target_vertices) ** 2, axis=1))) * 10) if target_vertices is not None else np.nan)
            groups.append(sid); ids.append(candidate["id"])
    return np.asarray(xs), np.asarray(ratio), np.asarray(geom), np.asarray(groups), ids


def select(pred, labels, groups, ids):
    picks = {}
    for sid in sorted(set(groups)):
        idx = np.flatnonzero(groups == sid); picks[sid] = idx[int(np.argmin(pred[idx]))]
    return picks


def score(pred, labels, groups, ids):
    picks = select(pred, labels, groups, ids)
    base = {sid: next(i for i, (g, cid) in enumerate(zip(groups, ids)) if g == sid and cid == "baseline") for sid in set(groups)}
    s, b = np.asarray([labels[i] for i in picks.values()]), np.asarray([labels[i] for i in base.values()])
    return {"selectedMean": float(s.mean()), "baselineMean": float(b.mean()),
            "absoluteImprovement": float(b.mean() - s.mean()), "relativeImprovementPercent": float(100 * (b.mean() - s.mean()) / b.mean()),
            "subjectsImproved": int(np.sum(s < b)), "selectedIds": {k: sum(ids[i] == k for i in picks.values()) for k in sorted({ids[i] for i in picks.values()})}}


def main() -> None:
    train_doc = json.loads((DATA / "realdenseface-train-alternative-five.json").read_text())
    target_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    target_train = {str(r["subject"]): r for r in target_doc["datasets"]["train"]["rows"]}
    train_lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads((DATA / "realdenseface-train-alt-face-studio-landmarks.json").read_text())["rows"] if r["detected"]}
    x, y, _, g, ids = rows_for_doc(train_doc, target_train, train_lm)
    model = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8, random_state=20261218, n_jobs=-1)
    oof = np.full(len(x), np.nan)
    for tr, te in GroupKFold(5).split(x, y, g):
        fold = ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8, random_state=20261218, n_jobs=-1)
        fold.fit(x[tr], y[tr]); oof[te] = fold.predict(x[te])
    cv = score(oof, y, g, ids)
    model.fit(x, y)
    report = {"protocol": "Scale/translation-normalized candidate features; ExtraTrees locked without independent-domain labels.", "trainGroupedCv": cv, "external": {}}
    for dataset in ("realdenseface", "multiface-expansion", "multiface-holdout"):
        if dataset == "realdenseface":
            doc = json.loads((DATA / "realdenseface-validation-alternative-five.json").read_text()); targets = {str(r["subject"]): r for r in target_doc["datasets"]["validation"]["rows"]}; lm_path = DATA / "realdenseface-validation-24-face-studio-landmarks.json"
            lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads(lm_path.read_text())["rows"] if r["detected"]}
            ex, ey, eg, egroups, eids = rows_for_doc(doc, targets, lm)
            report["external"][dataset] = score(model.predict(ex), ey, egroups, eids)
        else:
            transfer = json.loads((DATA / f"{dataset}/counterfactual-five.json").read_text())
            lm = {(int(r["subject"]), int(r["view"])): r for r in json.loads((DATA / f"{dataset}/eight-view-landmarks.json").read_text())["rows"] if r["detected"]}
            ref_key = "multiface_heldout_cameras" if dataset == "multiface-holdout" else "multiface_expansion_cameras"
            refs = json.loads((DATA / "cross-dataset-ratios.json").read_text())[ref_key]
            xs, labels, groups, eids = [], [], [], []
            for subject in transfer["rows"]:
                sid = int(subject["subject"]); truth = float(refs[str(sid)]["reference"]["measurements"][2])
                for candidate in subject["predictions"]:
                    vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3); xs.append(robust_feature(vertices, candidate["views"], lm, sid, candidate.get("meanResidualCm"))); labels.append(abs(mesh_ratio(vertices) / truth - 1) * 100); groups.append(sid); eids.append(candidate["id"])
            report["external"][dataset] = score(model.predict(np.asarray(xs)), np.asarray(labels), np.asarray(groups), eids)
    out = DATA / "domain-robust-counterfactual-selector-results.json"; out.write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2)); print(out)


if __name__ == "__main__": main()
