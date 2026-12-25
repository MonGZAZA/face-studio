"""Measure whether signed regional counterfactual utility is predictable.

This is the first-milestone audit for the revised research plan.  Labels are
scan-derived candidate regional errors, but features never include the scan.
All model selection and OOF predictions are grouped by identity so that the
many five-view candidates from one person cannot leak across folds.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from train_counterfactual_view_selector import feature_vector
from score_regional_counterfactual_utility import REGIONS, rmse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SEED = 20261218


def load_landmarks(path: Path):
    return {(int(r["subject"]), int(r["view"])): r
            for r in json.loads(path.read_text())["rows"] if r["detected"]}


def load_rows(split: str):
    doc = json.loads((DATA / f"realdenseface-{'train' if split == 'train' else 'validation'}-alternative-five.json").read_text())
    target_doc = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text())
    targets = {str(r["subject"]): r for r in target_doc["datasets"][split]["rows"]}
    lm = load_landmarks(DATA / ("realdenseface-train-alt-face-studio-landmarks.json" if split == "train"
                                else "realdenseface-validation-24-face-studio-landmarks.json"))
    manifest = json.loads((DATA / ("realdenseface-av256-train-alt/input-manifest.json" if split == "train"
                                  else "realdenseface-av256-validation-24/input-manifest.json")).read_text())
    camera_map = {(int(row["subject"]), int(photo["view"])): photo
                  for row in manifest["rows"] for photo in row["photos"]}
    image_root = DATA / ("realdenseface-av256-train-alt/captures" if split == "train"
                         else "realdenseface-av256-validation-24/captures")
    xs, local_xs, camera_xs, ys, groups, ids = [], [], [], {region: [] for region in REGIONS}, [], []
    image_xs = []
    for subject in doc["datasets"][split]["rows"]:
        sid = int(subject["subject"])
        target = np.asarray(targets[str(sid)]["targetPositionsCm"], dtype=float).reshape(-1, 3)
        for candidate in subject["predictions"]:
            vertices = np.asarray(candidate["positionsCm"], dtype=float).reshape(-1, 3)
            xs.append(feature_vector(vertices, candidate["views"], lm, sid, candidate.get("meanResidualCm")))
            local_xs.append(eye_local_feature_vector(vertices, candidate["views"], lm, sid,
                                                     candidate.get("meanResidualCm")))
            camera_xs.append(camera_eye_feature_vector(vertices, candidate["views"], lm, camera_map,
                                                       sid, candidate.get("meanResidualCm")))
            image_xs.append(image_eye_feature_vector(candidate["views"], lm, sid, image_root))
            for region, landmark_ids in REGIONS.items():
                ys[region].append(rmse(vertices, target, landmark_ids))
            groups.append(sid); ids.append(candidate["id"])
    return (np.asarray(xs), np.asarray(local_xs), np.asarray(camera_xs), np.asarray(image_xs),
            {k: np.asarray(v) for k, v in ys.items()}, np.asarray(groups), ids)


def eye_local_feature_vector(vertices, views, landmark_map, subject, mean_residual_cm=None):
    """Local, target-free eye evidence, retained separately from global features.

    The original feature vector aggregates all 468 landmarks and can hide which
    view actually supports the canthi.  These features keep per-view eye spans,
    inter-canthal distance, depth spread and candidate-mesh eye geometry.
    """
    eye_ids = np.asarray(REGIONS["eyes"], dtype=int)
    per_view = []
    for view in views:
        points = np.asarray(landmark_map[(int(subject), int(view))]["landmarks"], dtype=float)[:468]
        e = points[eye_ids]
        x, y, z = e[:, 0], e[:, 1], e[:, 2]
        # Face-local geometry in normalized image coordinates; no scan labels.
        left_inner, right_inner = points[133], points[362]
        left_outer, right_outer = points[33], points[263]
        per_view.append([x.ptp(), y.ptp(), z.std(), z.ptp(),
                         float(np.linalg.norm(left_inner[:2] - right_inner[:2])),
                         float(np.linalg.norm(left_outer[:2] - left_inner[:2])),
                         float(np.linalg.norm(right_outer[:2] - right_inner[:2])),
                         float(np.mean(x)), float(np.mean(y))])
    pv = np.asarray(per_view, dtype=float)
    # Mean/std preserve both support and disagreement across the five photos.
    out = np.r_[pv.mean(axis=0), pv.std(axis=0), pv.min(axis=0), pv.max(axis=0)]
    # Candidate mesh eye geometry is another scan-free cue.
    mesh = np.asarray(vertices, dtype=float)
    out = np.r_[out,
                np.linalg.norm(mesh[133] - mesh[362]),
                np.linalg.norm(mesh[33] - mesh[263]),
                np.std(mesh[eye_ids, 2]),
                float(mean_residual_cm or 0.0)]
    return out


def camera_eye_feature_vector(vertices, views, landmark_map, camera_map, subject, mean_residual_cm=None):
    """Eye-local features plus calibrated camera pose and support asymmetry.

    Camera metadata is available before inference only for this controlled
    RealDenseFace diagnostic. The feature set is therefore an experiment, not
    yet a phone-ready production feature.
    """
    per_view = []
    for view in views:
        points = np.asarray(landmark_map[(int(subject), int(view))]["landmarks"], dtype=float)[:468]
        photo = camera_map[(int(subject), int(view))]
        ext = np.asarray(photo["extrinsics"], dtype=float)
        R, t = ext[:, :3], ext[:, 3]
        center = -R.T @ t
        norm = max(float(np.linalg.norm(center)), 1e-6)
        direction = center / norm
        yaw = np.arctan2(direction[0], direction[2])
        pitch = np.arctan2(direction[1], np.hypot(direction[0], direction[2]))
        e = points[np.asarray(REGIONS["eyes"], dtype=int)]
        left_inner, right_inner = points[133], points[362]
        left_outer, right_outer = points[33], points[263]
        left_width = np.linalg.norm(left_outer[:2] - left_inner[:2])
        right_width = np.linalg.norm(right_outer[:2] - right_inner[:2])
        inter = np.linalg.norm(left_inner[:2] - right_inner[:2])
        # Relative eye support: size, side-to-side imbalance, and pose are all
        # computed from the input photo/rig only, never from the scan target.
        per_view.append([np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch),
                         np.log(norm), float(e[:, 0].ptp()), float(e[:, 1].ptp()),
                         float(e[:, 2].std()), float(inter), float(left_width),
                         float(right_width), float((left_width - right_width) / (inter + 1e-6))])
    pv = np.asarray(per_view, dtype=float)
    out = np.r_[pv.mean(axis=0), pv.std(axis=0), pv.min(axis=0), pv.max(axis=0)]
    mesh = np.asarray(vertices, dtype=float)
    eye_ids = np.asarray(REGIONS["eyes"], dtype=int)
    return np.r_[out, np.linalg.norm(mesh[133] - mesh[362]), np.linalg.norm(mesh[33] - mesh[263]),
                 np.std(mesh[eye_ids, 2]), float(mean_residual_cm or 0.0)]


def image_eye_feature_vector(views, landmark_map, subject, image_root):
    """Target-free RGB eye-crop quality/occlusion descriptors."""
    rows = []
    eye_ids = np.asarray(REGIONS["eyes"], dtype=int)
    for view in views:
        row = landmark_map[(int(subject), int(view))]
        image = cv2.imread(str(image_root / str(subject) / f"{int(view)}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(image_root / str(subject) / f"{int(view)}.png")
        h, w = image.shape[:2]
        points = np.asarray(row["landmarks"], dtype=float)[:468]
        e = points[eye_ids]
        x0 = max(0, int(np.floor(e[:, 0].min() * w - .08 * w)))
        x1 = min(w, int(np.ceil(e[:, 0].max() * w + .08 * w)))
        y0 = max(0, int(np.floor(e[:, 1].min() * h - .06 * h)))
        y1 = min(h, int(np.ceil(e[:, 1].max() * h + .06 * h)))
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            rows.append([0.] * 10); continue
        lap = cv2.Laplacian(crop, cv2.CV_64F)
        gx = cv2.Sobel(crop, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(crop, cv2.CV_64F, 0, 1, ksize=3)
        left = points[[33, 133]]; right = points[[263, 362]]
        # Pixel descriptors plus geometry-normalized support and eye-side
        # balance; all are computed from the input image and detector only.
        rows.append([float(crop.mean()), float(crop.std()), float(lap.var()),
                     float(np.mean(np.hypot(gx, gy))), float(np.mean(crop < 35)),
                     float(np.mean(crop > 220)), float(crop.shape[1] / max(crop.shape[0], 1)),
                     float(np.linalg.norm(left[0] - left[1])),
                     float(np.linalg.norm(right[0] - right[1])),
                     float(np.linalg.norm(left.mean(axis=0) - right.mean(axis=0)))])
    matrix = np.asarray(rows, dtype=float)
    return np.r_[matrix.mean(axis=0), matrix.std(axis=0), matrix.min(axis=0), matrix.max(axis=0)]


def model():
    return ExtraTreesRegressor(n_estimators=350, min_samples_leaf=8, max_features=.8,
                               random_state=SEED, n_jobs=-1)


def subject_summary(pred, truth, groups, ids):
    rows = []
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        base = next(i for i in ix if ids[i] == "baseline")
        selected = ix[int(np.argmin(pred[ix]))]
        oracle = ix[int(np.argmin(truth[ix]))]
        rows.append({"subject": int(sid), "baseline": float(truth[base]),
                     "selected": float(truth[selected]), "oracle": float(truth[oracle]),
                     "selected_id": ids[selected]})
    selected = np.asarray([r["selected"] for r in rows]); baseline = np.asarray([r["baseline"] for r in rows])
    oracle = np.asarray([r["oracle"] for r in rows])
    return {"subjects": len(rows), "baseline_mean": float(baseline.mean()),
            "selected_mean": float(selected.mean()), "oracle_mean": float(oracle.mean()),
            "selected_gain_mm": float(baseline.mean() - selected.mean()),
            "oracle_gain_mm": float(baseline.mean() - oracle.mean()),
            "selected_subjects_improved": int(np.sum(selected < baseline)),
            "rows": rows}


def ranking_metrics(pred, truth, groups):
    pair_correct = []; correlations = []
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        if len(ix) > 1:
            p = pred[ix]; y = truth[ix]
            # Lower error is better; equal ranks are counted as half-correct.
            dp = p[:, None] - p[None, :]
            dy = y[:, None] - y[None, :]
            mask = np.triu(np.ones((len(ix), len(ix)), dtype=bool), 1)
            pair_correct.extend((np.sign(dp[mask]) == np.sign(dy[mask])).astype(float).tolist())
            correlations.append(float(spearmanr(p, y).statistic) if np.ptp(y) else 0.0)
    return {"pairwise_order_accuracy": float(np.mean(pair_correct)),
            "subject_spearman_mean": float(np.mean(correlations))}


def fit_oof(x, y, groups, feature_mask=None, shuffle=False):
    if feature_mask is None:
        feature_mask = np.ones(x.shape[1], dtype=bool)
    xx = x[:, feature_mask]
    pred = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=5).split(xx, y, groups):
        yy = y[train].copy()
        if shuffle:
            rng = np.random.default_rng(SEED + int(train[0]))
            rng.shuffle(yy)
        m = model(); m.fit(xx[train], yy); pred[test] = m.predict(xx[test])
    return pred


def relative_labels(y, groups, ids):
    out = np.asarray(y, dtype=float).copy()
    for sid in sorted(set(groups)):
        ix = np.flatnonzero(groups == sid)
        base = next(i for i in ix if ids[i] == "baseline")
        out[ix] -= out[base]
    return out


def evaluate(split_x, split_y, split_groups, split_ids, region, feature_mask, label):
    y = split_y[region]
    pred = fit_oof(split_x, y, split_groups, feature_mask=feature_mask, shuffle=(label == "shuffled"))
    report = {"feature_set": label, "region": region,
              "spearman_all_candidates": float(spearmanr(pred, y).statistic),
              **ranking_metrics(pred, y, split_groups),
              "selection": subject_summary(pred, y, split_groups, split_ids)}
    return report


def main():
    tx, tx_local, tx_camera, tx_image, ty, tg, ti = load_rows("train")
    vx, vx_local, vx_camera, vx_image, vy, vg, vi = load_rows("validation")
    # First three features are the candidate ratio/anchor lengths.  Feature 52
    # is the target-free cross-view residual.  The full vector is the proposed
    # candidate representation; controls isolate cheap cues and shuffled labels.
    masks = {
        "full": np.ones(tx.shape[1], dtype=bool),
        "mesh_anchor_only": np.r_[np.ones(3, dtype=bool), np.zeros(tx.shape[1] - 3, dtype=bool)],
        "residual_only": np.r_[np.zeros(tx.shape[1] - 1, dtype=bool), True],
    }
    report = {"protocol": "Five-fold subject-disjoint OOF regional utility prediction; 232 train identities and 11 locked validation identities; scan labels never enter features",
              "feature_dimension": int(tx.shape[1]), "train_subjects": int(len(set(tg))),
              "validation_subjects": int(len(set(vg))), "regions": {}, "seed": SEED}
    tx_camera_image = np.concatenate([tx_camera, tx_image], axis=1)
    vx_camera_image = np.concatenate([vx_camera, vx_image], axis=1)
    for region in REGIONS:
        report["regions"][region] = {}
        for label, mask in masks.items():
            # Train-fold OOF predictability and locked validation transfer.
            oof = evaluate(tx, ty, tg, ti, region, mask, label)
            xx = tx[:, mask]; vv = vx[:, mask]
            m = model(); m.fit(xx, ty[region]); pred = m.predict(vv)
            locked = {"spearman_all_candidates": float(spearmanr(pred, vy[region]).statistic),
                      **ranking_metrics(pred, vy[region], vg),
                      "selection": subject_summary(pred, vy[region], vg, vi)}
            report["regions"][region][label] = {"train_oof": oof, "validation": locked}
        # Eye-local features are deliberately evaluated for every region: this
        # tests whether preserving local evidence helps the eye without giving
        # the model any reference geometry.
        local_oof = evaluate(tx_local, ty, tg, ti, region,
                             np.ones(tx_local.shape[1], dtype=bool), "eye_local")
        lm = model(); lm.fit(tx_local, ty[region]); lp = lm.predict(vx_local)
        report["regions"][region]["eye_local"] = {
            "train_oof": local_oof,
            "validation": {"spearman_all_candidates": float(spearmanr(lp, vy[region]).statistic),
                            **ranking_metrics(lp, vy[region], vg),
                            "selection": subject_summary(lp, vy[region], vg, vi)}}
        camera_oof = evaluate(tx_camera, ty, tg, ti, region,
                              np.ones(tx_camera.shape[1], dtype=bool), "camera_eye")
        cm = model(); cm.fit(tx_camera, ty[region]); cp = cm.predict(vx_camera)
        report["regions"][region]["camera_eye"] = {
            "train_oof": camera_oof,
            "validation": {"spearman_all_candidates": float(spearmanr(cp, vy[region]).statistic),
                            **ranking_metrics(cp, vy[region], vg),
                            "selection": subject_summary(cp, vy[region], vg, vi)}}
        # Signed contribution target: candidate error relative to that subject's
        # baseline. The baseline label is used only while fitting the training
        # fold; at validation/inference the model predicts the signed change.
        tr_rel = relative_labels(ty[region], tg, ti)
        rel_oof = fit_oof(tx, tr_rel, tg, feature_mask=masks["full"])
        rel_model = model(); rel_model.fit(tx, tr_rel); rel_pred = rel_model.predict(vx)
        report["regions"][region]["full_relative"] = {
            "train_oof": {"spearman_all_candidates": float(spearmanr(rel_oof, tr_rel).statistic),
                          **ranking_metrics(rel_oof, tr_rel, tg)},
            "validation": {"spearman_all_candidates": float(spearmanr(rel_pred, vy[region]).statistic),
                            **ranking_metrics(rel_pred, vy[region], vg),
                            "selection": subject_summary(rel_pred, vy[region], vg, vi)}}
        image_oof = evaluate(tx_image, ty, tg, ti, region,
                             np.ones(tx_image.shape[1], dtype=bool), "image_eye")
        im = model(); im.fit(tx_image, ty[region]); ip = im.predict(vx_image)
        report["regions"][region]["image_eye"] = {
            "train_oof": image_oof,
            "validation": {"spearman_all_candidates": float(spearmanr(ip, vy[region]).statistic),
                            **ranking_metrics(ip, vy[region], vg),
                            "selection": subject_summary(ip, vy[region], vg, vi)}}
        ci_oof = evaluate(tx_camera_image, ty, tg, ti, region,
                          np.ones(tx_camera_image.shape[1], dtype=bool), "camera_image")
        cim = model(); cim.fit(tx_camera_image, ty[region]); cip = cim.predict(vx_camera_image)
        report["regions"][region]["camera_image"] = {
            "train_oof": ci_oof,
            "validation": {"spearman_all_candidates": float(spearmanr(cip, vy[region]).statistic),
                            **ranking_metrics(cip, vy[region], vg),
                            "selection": subject_summary(cip, vy[region], vg, vi)}}
        # Negative control: shuffled train labels, same architecture/budget.
        report["regions"][region]["shuffled"] = {"train_oof": evaluate(tx, ty, tg, ti, region, masks["full"], "shuffled")}
    out = DATA / "realdenseface-counterfactual-utility-predictability.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({r: {k: {"oof": round(v["train_oof"]["spearman_all_candidates"], 3),
                              "val": round(v.get("validation", {}).get("spearman_all_candidates", float("nan")), 3),
                              "val_gain": round(v.get("validation", {}).get("selection", {}).get("selected_gain_mm", float("nan")), 3)}
                         for k, v in d.items() if k != "shuffled"} for r, d in report["regions"].items()}, indent=2))
    print(out)


if __name__ == "__main__":
    main()
