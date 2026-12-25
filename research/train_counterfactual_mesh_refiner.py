"""Train and evaluate a first mesh-refinement prototype after view selection.

This is the E8 gate, not the final learned graph network.  A multi-output ridge
predicts a vertex residual from the selected five-photo Face Studio mesh.  The
regularization is selected by grouped subject CV on the 232-subject training
fold.  A topology guard uses only the input mesh and fixed Face Studio
triangles; it never reads the validation scan.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_counterfactual_view_selector import (
    DATA, TARGETS, TRAIN, VALID, TRAIN_LM, VALID_LM, build_rows, fit_model,
    mesh_ratio, select_and_score,
)

ROOT = Path(__file__).resolve().parents[1]
MESHES = DATA / "realdenseface-face-studio-meshes.json"


def load_mesh_rows(doc, targets):
    split = "train" if "train" in doc["datasets"] else "validation"
    x, y, groups, ids, vertices = [], [], [], [], []
    for subject in doc["datasets"][split]["rows"]:
        sid = int(subject["subject"])
        target = np.asarray(targets[str(sid)]["targetPositionsCm"], float).reshape(-1, 3)
        for candidate in subject["predictions"]:
            mesh = np.asarray(candidate["positionsCm"], float).reshape(-1, 3)
            x.append(mesh.ravel()); y.append((target - mesh).ravel())
            groups.append(sid); ids.append(candidate["id"]); vertices.append(mesh)
    return np.asarray(x), np.asarray(y), np.asarray(groups), ids, vertices


def rmse_mm(mesh, target):
    return float(np.sqrt(np.mean(np.sum((mesh - target) ** 2, axis=1))) * 10)


def ratio_ape(mesh, reference):
    return float(abs(mesh_ratio(mesh) / reference - 1) * 100)


def topology_guard(base, candidate, triangles):
    """Return the largest safe interpolation scale using input-only geometry."""
    tri = np.asarray(triangles, dtype=np.int64)
    base_cross = np.cross(base[tri[:, 1]] - base[tri[:, 0]], base[tri[:, 2]] - base[tri[:, 0]])
    base_area = np.linalg.norm(base_cross, axis=1)
    base_sign = np.sign(base_cross[:, 2])
    base_sign[base_sign == 0] = 1
    for scale in np.linspace(1.0, 0.0, 101):
        mesh = base + scale * (candidate - base)
        cross = np.cross(mesh[tri[:, 1]] - mesh[tri[:, 0]], mesh[tri[:, 2]] - mesh[tri[:, 0]])
        area = np.linalg.norm(cross, axis=1)
        sign = np.sign(cross[:, 2]); sign[sign == 0] = 1
        ratio = area / np.maximum(base_area, 1e-12)
        if np.all(sign == base_sign) and np.all(ratio > 0.10) and np.all(ratio < 10.0):
            return mesh, float(scale), {"flips": int(np.sum(sign != base_sign)),
                                       "minAreaRatio": float(ratio.min()), "maxAreaRatio": float(ratio.max())}
    return base.copy(), 0.0, {"flips": 0, "minAreaRatio": 1.0, "maxAreaRatio": 1.0}


def smooth_delta(delta, triangles, amount=0.25):
    n = len(delta); neighbours = [set() for _ in range(n)]
    for a, b, c in np.asarray(triangles, dtype=np.int64):
        neighbours[a].update((b, c)); neighbours[b].update((a, c)); neighbours[c].update((a, b))
    out = delta.copy()
    for i, nb in enumerate(neighbours):
        if nb:
            out[i] = (1 - amount) * delta[i] + amount * np.mean(delta[list(nb)], axis=0)
    return out


def main():
    target_doc = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_targets = {str(r["subject"]): r for r in target_doc["datasets"]["train"]["rows"]}
    valid_targets = {str(r["subject"]): r for r in target_doc["datasets"]["validation"]["rows"]}
    train_doc = json.loads(TRAIN.read_text(encoding="utf-8")); valid_doc = json.loads(VALID.read_text(encoding="utf-8"))
    tx, ty, tg, tids, _ = load_mesh_rows(train_doc, train_targets)
    vx, vy, vg, vids, vvertices = load_mesh_rows(valid_doc, valid_targets)
    # Grouped CV selects alpha by the actual corrected mesh error, not row-wise
    # error, so the repeated counterfactuals of one identity cannot dominate.
    alphas = [1.0, 10.0, 100.0, 1000.0]
    cv = {}
    for alpha in alphas:
        fold_scores = []
        for tr, te in GroupKFold(5).split(tx, ty, tg):
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(tx[tr], ty[tr])
            pred = tx[te] + model.predict(tx[te])
            vals = [rmse_mm(pred[i].reshape(-1, 3),
                            np.asarray(train_targets[str(tg[te[i]])]["targetPositionsCm"]).reshape(-1, 3))
                    for i in range(len(te))]
            fold_scores.append(float(np.mean(vals)))
        cv[str(alpha)] = {"foldMeanRowRmseMm": float(np.mean(fold_scores)), "folds": fold_scores}
    alpha = min(alphas, key=lambda a: cv[str(a)]["foldMeanRowRmseMm"])
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)); model.fit(tx, ty)

    # Lock the ratio utility selector from train data only.
    train_lm = {(int(r["subject"]), int(r["view"])): r for r in
                json.loads(TRAIN_LM.read_text(encoding="utf-8"))["rows"] if r["detected"]}
    valid_lm = {(int(r["subject"]), int(r["view"])): r for r in
                json.loads(VALID_LM.read_text(encoding="utf-8"))["rows"] if r["detected"]}
    fx, fyr, fyg, fg, fids, _ = build_rows(train_doc, train_targets, train_lm)
    vx_feat, vyr, vyg, vg_feat, vids_feat, _ = build_rows(valid_doc, valid_targets, valid_lm)
    selector = fit_model("extra_trees"); selector.fit(fx, fyr)
    selected = select_and_score(selector.predict(vx_feat), vyr, vg_feat, vids_feat)
    triangles = np.asarray(json.loads(MESHES.read_text(encoding="utf-8"))["triangles"], dtype=np.int64).reshape(-1, 3)
    rows = []; raw_ratio = []; corrected_ratio = []; raw_geom = []; corrected_geom = []
    for sid, idx in selected.items():
        # build_rows order is identical to load_mesh_rows order.
        base = vvertices[idx]
        target = np.asarray(valid_targets[str(sid)]["targetPositionsCm"], float).reshape(-1, 3)
        ref = next(float(r["referenceRatio"]) for r in valid_doc["datasets"]["validation"]["rows"] if int(r["subject"]) == sid)
        proposed = base + model.predict(base.ravel()[None, :])[0].reshape(-1, 3)
        guarded, scale, quality = topology_guard(base, proposed, triangles)
        smooth = base + smooth_delta(proposed - base, triangles)
        smooth_guarded, smooth_scale, smooth_quality = topology_guard(base, smooth, triangles)
        raw_ratio.append(ratio_ape(base, ref)); corrected_ratio.append(ratio_ape(guarded, ref))
        raw_geom.append(rmse_mm(base, target)); corrected_geom.append(rmse_mm(guarded, target))
        rows.append({"subject": int(sid), "candidate": vids[idx],
                     "rawRatioApePercent": raw_ratio[-1], "correctedRatioApePercent": corrected_ratio[-1],
                     "rawGeometryRmseMm": raw_geom[-1], "correctedGeometryRmseMm": corrected_geom[-1],
                     "topologyScale": scale, "topology": quality,
                     "smoothTopologyScale": smooth_scale, "smoothTopology": smooth_quality})
    report = {"protocol": "Train-fold-only Ridge mesh residual refiner after locked ratio utility selection; input-only topology guard; 11-subject validation",
              "alphaSelected": alpha, "alphaCv": cv, "subjects": len(rows), "rows": rows,
              "rawRatioApePercent": float(np.mean(raw_ratio)), "correctedRatioApePercent": float(np.mean(corrected_ratio)),
              "ratioGainPp": float(np.mean(raw_ratio) - np.mean(corrected_ratio)),
              "rawGeometryRmseMm": float(np.mean(raw_geom)), "correctedGeometryRmseMm": float(np.mean(corrected_geom)),
              "geometryGainMm": float(np.mean(raw_geom) - np.mean(corrected_geom)),
              "topologyFailures": int(sum(r["topology"]["flips"] for r in rows)),
              "topologyScaleMin": float(min(r["topologyScale"] for r in rows))}
    out = DATA / "realdenseface-counterfactual-mesh-refiner-results.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2)); print(out)


if __name__ == "__main__": main()
