"""Test whether axis-specific RTMPose uncertainty improves five-view ratio triangulation.

The existing weighted triangulation averages horizontal and vertical SimCC
spread. This experiment preserves each axis separately, selects only the
anisotropy strength with subject-held-out AST-Face folds, and freezes that
choice before scoring Pan Shot.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from ratio_geometry import dlt, project, renderer_cameras
from ratio_rtmpose import FaceLandmarks
from score_eye_width import face_bounds
from score_rtmpose_robust_multiview import measure
from dense_ply_io import read_ply
from ratio_multiview_refinement import photo_correspondences
from ratio_uv_anchors import estimate_uv_cameras

KEYPOINTS = (55, 59, 64, 68)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def observations_and_spread(detector, frames, bounds):
    observations, spreads = [], []
    for frame, box in zip(frames, bounds, strict=True):
        horizontal, vertical, origin, grid_scale = detector.distributions(frame, np.asarray(box))
        view_points, view_spreads = [], []
        for keypoint in KEYPOINTS:
            axes = (horizontal[keypoint], vertical[keypoint])
            point, sigma = [], []
            for logits in axes:
                logits = np.asarray(logits, dtype=float)
                peak = int(np.argmax(logits))
                # RTMPose SimCC logits have a long low-probability tail: a
                # full-vector moment is nearly uniform and saturates the old
                # 20-bin clamp for every point. Measure local peak width in a
                # fixed +/-16-bin window so the estimate reflects the actual
                # coordinate peak rather than the irrelevant tail.
                low, high = max(0, peak - 16), min(len(logits), peak + 17)
                coordinates = np.arange(low, high, dtype=float)
                local = logits[low:high]
                weights = np.exp(local - local.max())
                sd = np.sqrt(np.sum(weights * (coordinates - peak) ** 2) / np.sum(weights))
                point.append(peak / grid_scale)
                sigma.append(np.clip(sd, 4.0, 20.0) / grid_scale)
            view_points.append(np.asarray(point) + origin)
            view_spreads.append(sigma)
        observations.append(view_points)
        spreads.append(view_spreads)
    return np.asarray(observations), np.asarray(spreads)


def anisotropic_point(projections, observations, spread_xy, alpha):
    projections = np.asarray(projections, dtype=float)
    observations = np.asarray(observations, dtype=float)
    spread_xy = np.asarray(spread_xy, dtype=float)
    valid = np.isfinite(observations).all(axis=1) & np.isfinite(spread_xy).all(axis=1)
    p, q, s = projections[valid], observations[valid], spread_xy[valid]
    if len(p) < 2:
        raise ValueError("at least two valid view observations are required")
    initial = dlt(p, q)
    geometric = np.sqrt(np.maximum(s[:, 0] * s[:, 1], 1e-6))
    ratio_xy = np.maximum(s[:, 0] / np.maximum(s[:, 1], 1e-6), 1e-3)
    effective = np.column_stack((geometric * ratio_xy ** (alpha / 2),
                                 geometric / ratio_xy ** (alpha / 2)))

    def residual(point):
        projected = project(p, point[None])[..., 0, :]
        return ((projected - q) / np.maximum(effective, 1e-3)).ravel()

    fit = least_squares(residual, initial, loss="soft_l1", f_scale=2.0, max_nfev=200)
    return fit.x if fit.success and np.isfinite(fit.x).all() else initial


def ratios_for_subject(projections, points, spreads, alpha):
    xyz = np.asarray([anisotropic_point(projections, points[:, i], spreads[:, i], alpha)
                      for i in range(4)])
    return measure(xyz)


def mape(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1)) * 100)


def score_ast(data, detector):
    baseline = json.loads((data / "ast-face-five-photo-ratio-baseline.json").read_text())
    settings = baseline["settings"]
    size = int(settings["imageSize"])
    focal = size / (2 * np.tan(np.deg2rad(settings["verticalFovDeg"]) / 2))
    intrinsics = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1.0]])
    run = data / "dense-benchmark/uvfacefusion/all"
    rows = []
    for row in baseline["rows"]:
        subject = int(row["subject"])
        frames = [cv2.imread(str(data / "ratio-original-frames" / str(subject) / f"{i}.png"))
                  for i in range(5)]
        if any(frame is None for frame in frames):
            raise FileNotFoundError(f"missing AST-Face image for subject {subject}")
        sizes = [frame.shape[1::-1] for frame in frames]
        bounds = face_bounds(run / "subjects" / str(subject), sizes)
        points, spreads = observations_and_spread(detector, frames, bounds)
        cameras = renderer_cameras(row["views"], settings["distanceCm"])
        projections = np.asarray([intrinsics @ camera for camera in cameras])
        rows.append({"subject": subject, "truth": float(row["reference"]["ratio"]),
                     "direct": ratios_for_subject(projections, points, spreads, 0.0),
                     "predictions": {str(a): ratios_for_subject(projections, points, spreads, a) for a in ALPHAS}})
        if len(rows) % 20 == 0:
            print(f"AST-Face {len(rows)}/{len(baseline['rows'])}", flush=True)
    return rows


def score_pan(data, detector):
    capture = data / "pan-shot-final"
    manifest = json.loads((capture / "input-manifest.json").read_text())
    refs = json.loads((capture / "reference-results.json").read_text())["subjects"]
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    run = data / "dense-benchmark/uvfacefusion/pan-shot-final-all"
    rows = []
    for item in manifest["rows"]:
        subject = str(item["subject"])
        reference = refs[subject]
        if "ratio" not in reference:
            continue
        frames = [cv2.imread(str(capture / "captures" / subject / f"{i}.png")) for i in range(5)]
        sizes = [frame.shape[1::-1] for frame in frames]
        folder = run / "subjects" / subject
        vertices, topology = read_ply(folder / "result.ply")
        if not np.array_equal(topology, faces):
            raise ValueError(f"unexpected topology for Pan Shot subject {subject}")
        ids, pixels = photo_correspondences(folder, template, uvs, frames)
        projections, _ = estimate_uv_cameras(vertices[ids], pixels, sizes)
        bounds = face_bounds(folder, sizes)
        points, spreads = observations_and_spread(detector, frames, bounds)
        rows.append({"subject": subject, "truth": float(reference["ratio"]),
                     "direct": ratios_for_subject(projections, points, spreads, 0.0),
                     "predictions": {str(a): ratios_for_subject(projections, points, spreads, a) for a in ALPHAS}})
    return rows


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    ast = score_ast(data, detector)
    folds = json.loads((data / "ratio-comparison-exact/results.json").read_text())["folds"]
    by_subject = {row["subject"]: row for row in ast}
    cv_errors = {str(alpha): [] for alpha in ALPHAS}
    cv_predictions = {str(alpha): {} for alpha in ALPHAS}
    for fold in folds:
        held = {int(subject) for subject in fold}
        train = [row for row in ast if row["subject"] not in held]
        test = [row for row in ast if row["subject"] in held]
        for alpha in ALPHAS:
            key = str(alpha)
            log_bias = np.median([np.log(row["truth"] / row["predictions"][key]) for row in train])
            for row in test:
                prediction = row["predictions"][key] * np.exp(log_bias)
                cv_predictions[key][row["subject"]] = float(prediction)
                cv_errors[key].append(abs(prediction / row["truth"] - 1) * 100)
    selected = min(ALPHAS, key=lambda a: np.mean(cv_errors[str(a)]))
    full_biases = {str(alpha): float(np.median([np.log(row["truth"] / row["predictions"][str(alpha)]) for row in ast]))
                   for alpha in ALPHAS}
    pan = score_pan(data, detector)
    raw_pan = np.asarray([row["predictions"][str(selected)] for row in pan])
    truth_pan = np.asarray([row["truth"] for row in pan])
    corrected_pan = raw_pan * np.exp(full_biases[str(selected)])
    rng = np.random.default_rng(2718)
    pan_isotropic = np.asarray([row["predictions"]["0.0"] * np.exp(full_biases["0.0"]) for row in pan])
    pan_delta = (np.abs(corrected_pan / truth_pan - 1) - np.abs(pan_isotropic / truth_pan - 1)) * 100
    pan_bootstrap = pan_delta[rng.integers(len(pan_delta), size=(10000, len(pan_delta)))].mean(axis=1)
    deltas = []
    for alpha in ALPHAS:
        key = str(alpha)
        # AST CV deltas are paired on exactly the same held-out subjects.
        ordered = sorted(cv_predictions[key])
        baseline_pred = np.asarray([cv_predictions["0.0"][s] for s in ordered])
        candidate_pred = np.asarray([cv_predictions[key][s] for s in ordered])
        truth = np.asarray([by_subject[s]["truth"] for s in ordered])
        diff = (np.abs(candidate_pred / truth - 1) - np.abs(baseline_pred / truth - 1)) * 100
        samples = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(axis=1)
        deltas.append({"alpha": alpha, "difference_vs_isotropic_pp": float(diff.mean()),
                       "bootstrap_ci95_pp": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]})
    result = {
        "method": "RTMPose SimCC anisotropic uncertainty in five-view 3D endpoint triangulation",
        "protocol": "alpha selected by fixed subject-held-out AST-Face folds; AST fold calibration fitted only on each training fold; Pan Shot scored after freezing alpha and full-AST calibration",
        "ast_subjects": len(ast), "selected_alpha": selected,
        "ast_cv_mape_percent_by_alpha": {key: float(np.mean(value)) for key, value in cv_errors.items()},
        "ast_cv_paired_differences": deltas,
        "ast_cv_isotropic_mape_percent": float(np.mean(cv_errors["0.0"])),
        "ast_cv_selected_mape_percent": float(np.mean(cv_errors[str(selected)])),
        "ast_full_fit_log_bias_by_alpha": full_biases,
        "pan_subjects": len(pan), "pan_isotropic_raw_mape_percent": mape([r["predictions"]["0.0"] for r in pan], truth_pan),
        "pan_selected_raw_mape_percent": mape(raw_pan, truth_pan),
        "pan_calibrated_mape_percent_by_alpha": {
            str(alpha): mape([r["predictions"][str(alpha)] * np.exp(full_biases[str(alpha)]) for r in pan], truth_pan)
            for alpha in ALPHAS},
        "pan_selected_calibrated_mape_percent": mape(corrected_pan, truth_pan),
        "pan_selected_minus_isotropic_calibrated_pp": float(pan_delta.mean()),
        "pan_selected_minus_isotropic_bootstrap_ci95_pp": [float(np.quantile(pan_bootstrap, .025)),
                                                            float(np.quantile(pan_bootstrap, .975))],
        "pan_rows": [{"subject": row["subject"], "truth": row["truth"],
                      "isotropic": row["predictions"]["0.0"], "selected": row["predictions"][str(selected)],
                      "isotropic_calibrated": float(row["predictions"]["0.0"] * np.exp(full_biases["0.0"])),
                      "selected_calibrated": float(row["predictions"][str(selected)] * np.exp(full_biases[str(selected)]))}
                     for row in pan],
    }
    path = data / "rtmpose-anisotropic-uncertainty.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
