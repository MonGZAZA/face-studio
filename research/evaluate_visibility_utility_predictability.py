"""Evaluate explicit visibility/occlusion descriptors for regional utility.

This is a target-free control for the counterfactual view-utility experiment.
The descriptors use only detector landmarks, estimated camera pose and
per-view landmark depth statistics. Scan geometry is used only for labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from score_regional_counterfactual_utility import REGIONS, rmse
from evaluate_counterfactual_utility_predictability import load_rows as load_full_rows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SEED = 20261224


def load_landmarks(path: Path):
    return {(int(r["subject"]), int(r["view"])): r
            for r in json.loads(path.read_text())["rows"] if r["detected"]}


def load_camera_map(path: Path):
    manifest = json.loads(path.read_text())
    out = {}
    for row in manifest["rows"]:
        for photo in row["photos"]:
            ext = np.asarray(photo["extrinsics"], dtype=float)
            R, t = ext[:, :3], ext[:, 3]
            center = -R.T @ t
            norm = max(float(np.linalg.norm(center)), 1e-8)
            direction = center / norm
            yaw = np.arctan2(direction[0], direction[2])
            pitch = np.arctan2(direction[1], np.hypot(direction[0], direction[2]))
            out[(int(row["subject"]), int(photo["view"]))] = {
                "yaw": float(yaw), "pitch": float(pitch), "distance": float(norm)
            }
    return out


def detector_pose(points: np.ndarray) -> dict:
    """Phone-ready pose/scale proxy computed only from detected landmarks."""
    p = points[:468]
    face_x, face_y = p[:, 0], p[:, 1]
    face_width = max(float(face_x.ptp()), 1e-6)
    face_height = max(float(face_y.ptp()), 1e-6)
    left_eye = p[[33, 133]].mean(axis=0)
    right_eye = p[[263, 362]].mean(axis=0)
    left_width = float(np.linalg.norm(p[33, :2] - p[133, :2]))
    right_width = float(np.linalg.norm(p[263, :2] - p[362, :2]))
    eye_sum = max(left_width + right_width, 1e-6)
    nose = p[[1, 4, 6]].mean(axis=0)
    eye_mid = (left_eye + right_eye) / 2.0
    # Signs are arbitrary but fixed; the proxy is invariant to camera metadata.
    yaw = float(np.clip((right_width - left_width) / eye_sum +
                        (nose[0] - face_x.mean()) / face_width, -1., 1.))
    pitch = float(np.clip((nose[1] - eye_mid[1]) / face_height, -1., 1.))
    return {"yaw": yaw, "pitch": pitch, "distance": 1.0 / face_width}


def view_region_features(points: np.ndarray, region_ids: list[int], camera: dict) -> np.ndarray:
    face = points[:468]
    region = face[np.asarray(region_ids, dtype=int)]
    center = region.mean(axis=0)
    # MediaPipe z is detector-relative; it is used only as a local depth
    # disagreement/occlusion cue, never as a scan-derived target.
    z = region[:, 2]
    x, y = region[:, 0], region[:, 1]
    face_x, face_y = face[:, 0], face[:, 1]
    width = max(float(face_x.ptp()), 1e-6)
    height = max(float(face_y.ptp()), 1e-6)
    inside = ((x >= face_x.min()) & (x <= face_x.max()) &
              (y >= face_y.min()) & (y <= face_y.max()))
    yaw, pitch = camera["yaw"], camera["pitch"]
    return np.asarray([
        np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch),
        np.log(max(camera["distance"], 1e-8)),
        float(center[0]), float(center[1]), float(x.ptp() / width),
        float(y.ptp() / height), float(z.mean()), float(z.std()),
        float(z.ptp()), float(np.median(z)), float(inside.mean()),
        float(np.mean(np.abs(x - face_x.mean()) / width)),
    ], dtype=float)


def candidate_features(views, lm, camera_map, subject, pose_mode: str = "calibrated"):
    out = {}
    for region, ids in REGIONS.items():
        rows = []
        for view in views:
            points = np.asarray(lm[(int(subject), int(view))]["landmarks"], dtype=float)
            camera = (camera_map[(int(subject), int(view))] if pose_mode == "calibrated"
                      else detector_pose(points))
            rows.append(view_region_features(points, ids, camera))
        a = np.asarray(rows)
        out[region] = np.r_[a.mean(axis=0), a.std(axis=0), a.min(axis=0), a.max(axis=0)]
    return out


def load_split(split: str, pose_mode: str = "calibrated"):
    name = "train" if split == "train" else "validation"
    doc = json.loads((DATA / f"realdenseface-{name}-alternative-five.json").read_text())
    target_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    targets = {str(r["subject"]): r for r in target_doc["datasets"][name]["rows"]}
    lm = load_landmarks(DATA / ("realdenseface-train-alt-face-studio-landmarks.json" if split == "train"
                                else "realdenseface-validation-24-face-studio-landmarks.json"))
    camera_map = load_camera_map(DATA / ("realdenseface-av256-train-alt/input-manifest.json" if split == "train"
                                         else "realdenseface-av256-validation-24/input-manifest.json"))
    xs = {r: [] for r in REGIONS}; ys = {r: [] for r in REGIONS}
    groups, ids = [], []
    for subject in doc["datasets"][name]["rows"]:
        sid = int(subject["subject"])
        target = np.asarray(targets[str(sid)]["targetPositionsCm"], dtype=float).reshape(-1, 3)
        for candidate in subject["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
            feat = candidate_features(candidate["views"], lm, camera_map, sid, pose_mode)
            for region, landmark_ids in REGIONS.items():
                xs[region].append(feat[region])
                ys[region].append(rmse(vertices, target, landmark_ids))
            groups.append(sid); ids.append(candidate["id"])
    return ({r: np.asarray(v, dtype=float) for r, v in xs.items()},
            {r: np.asarray(v, dtype=float) for r, v in ys.items()},
            np.asarray(groups), ids)


def model():
    return ExtraTreesRegressor(n_estimators=400, min_samples_leaf=8, max_features=.8,
                               random_state=SEED, n_jobs=-1)


def fit_oof(x, y, groups):
    pred = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(x, y, groups):
        m = model(); m.fit(x[train], y[train]); pred[test] = m.predict(x[test])
    return pred


def selection(pred, truth, groups, ids):
    rows = []
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        base = next(i for i in ix if ids[i] == "baseline")
        chosen = ix[int(np.argmin(pred[ix]))]
        rows.append({"subject": int(sid), "baseline": float(truth[base]),
                     "selected": float(truth[chosen]), "selected_id": ids[chosen]})
    b = np.asarray([r["baseline"] for r in rows]); s = np.asarray([r["selected"] for r in rows])
    return {"subjects": len(rows), "baseline_mean_mm": float(b.mean()),
            "selected_mean_mm": float(s.mean()), "selected_gain_mm": float((b-s).mean()),
            "selected_subjects_improved": int(np.sum(s < b)), "rows": rows}


def main():
    tx, ty, tg, ti = load_split("train")
    vx, vy, vg, vi = load_split("validation")
    full_tx, _, _, _, full_ty, full_tg, full_ti = load_full_rows("train")
    full_vx, _, _, _, full_vy, full_vg, full_vi = load_full_rows("validation")
    if not (np.array_equal(tg, full_tg) and np.array_equal(vg, full_vg)
            and ti == full_ti and vi == full_vi):
        raise RuntimeError("candidate ordering differs between utility loaders")
    report = {
        "protocol": "Five-fold subject-disjoint OOF visibility/occlusion utility prediction; scan labels never enter features",
        "seed": SEED, "train_subjects": int(len(set(tg))), "validation_subjects": int(len(set(vg))),
        "regions": {}
    }
    for region in REGIONS:
        oof = fit_oof(tx[region], ty[region], tg)
        m = model(); m.fit(tx[region], ty[region]); vp = m.predict(vx[region])
        combined_train = np.concatenate([full_tx, tx[region]], axis=1)
        combined_val = np.concatenate([full_vx, vx[region]], axis=1)
        combined_oof = fit_oof(combined_train, full_ty[region], full_tg)
        combined_model = model(); combined_model.fit(combined_train, full_ty[region])
        combined_pred = combined_model.predict(combined_val)
        report["regions"][region] = {
            "feature_dimension": int(tx[region].shape[1]),
            "train_oof_spearman": float(spearmanr(oof, ty[region]).statistic),
            "validation_spearman": float(spearmanr(vp, vy[region]).statistic),
            "validation_selection": selection(vp, vy[region], vg, vi),
            "combined_feature_dimension": int(combined_train.shape[1]),
            "combined_train_oof_spearman": float(spearmanr(combined_oof, full_ty[region]).statistic),
            "combined_validation_spearman": float(spearmanr(combined_pred, full_vy[region]).statistic),
            "combined_validation_selection": selection(combined_pred, full_vy[region], full_vg, full_vi),
        }
    out = DATA / "realdenseface-visibility-utility-predictability.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2)); print(out)


if __name__ == "__main__":
    main()
