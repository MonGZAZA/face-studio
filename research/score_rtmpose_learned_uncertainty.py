"""Learn RTMPose endpoint uncertainty from scan-projected landmarks.

Unlike raw SimCC spread, the uncertainty target here is measured 2-D error
against projected registered AST-Face scan landmarks. Models are fit and
selected by subject inside each outer fold. The frozen full-AST model is then
transferred to Pan Shot, where only 3-D ratio references are used for scoring.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from dense_ply_io import read_ply
from ratio_geometry import dlt, project, renderer_cameras
from ratio_multiview_refinement import photo_correspondences
from ratio_rtmpose import FaceLandmarks
from ratio_uv_anchors import estimate_uv_cameras
from score_eye_width import face_bounds
from score_rtmpose_robust_multiview import measure

KEYPOINTS = (55, 59, 64, 68)
TARGET_VERTICES = (358, 129, 362, 133)
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def detect_with_features(detector, frames, bounds):
    points, features = [], []
    for frame, (low, high) in zip(frames, bounds, strict=True):
        horizontal, vertical, origin, grid_scale = detector.distributions(frame, np.asarray((low, high)))
        center = (np.asarray(low) + np.asarray(high)) / 2
        span = max(float(np.max(np.asarray(high) - np.asarray(low))), 1.0)
        view_points, view_features = [], []
        for keypoint in KEYPOINTS:
            axis_rows = []
            coordinate = []
            for axis, logits_raw in enumerate((horizontal[keypoint], vertical[keypoint])):
                logits = np.asarray(logits_raw, dtype=float)
                peak = int(np.argmax(logits))
                lo, hi = max(0, peak - 16), min(len(logits), peak + 17)
                local = logits[lo:hi]
                weights = np.exp(local - local.max())
                grid = np.arange(lo, hi, dtype=float)
                sd = np.sqrt(np.sum(weights * (grid - peak) ** 2) / np.sum(weights))
                probabilities = weights / weights.sum()
                entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12))) / np.log(max(len(probabilities), 2))
                top2 = np.partition(local, -2)[-2:]
                gap = float(top2.max() - top2.min())
                coordinate.append(peak / grid_scale + origin[axis])
                axis_rows.append((float(sd), float(entropy), float(logits[peak]), gap))
            view_points.append(coordinate)
            relative = (np.asarray(coordinate) - center) / span
            view_features.append([*axis_rows[0], *axis_rows[1], *relative])
        points.append(view_points)
        features.append(view_features)
    return np.asarray(points), np.asarray(features, dtype=float)


def fit_ridge(x, y, penalty):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    design = np.c_[np.ones(len(z)), z]
    regularizer = np.diag(np.r_[0.0, np.full(z.shape[1], penalty)])
    beta = np.linalg.solve(design.T @ design + regularizer, design.T @ y)
    return mean, scale, beta


def predict_ridge(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def fit_uncertainty(train, features, abs_errors):
    subjects = sorted(train)
    inner_folds = [set(subjects[i::3]) for i in range(3)]
    scores = {}
    for penalty in LAMBDAS:
        errors = []
        for held in inner_folds:
            fitting = sorted(set(subjects) - held)
            for endpoint in range(4):
                for axis in range(2):
                    x = features[fitting, :, endpoint, :].reshape(-1, features.shape[-1])
                    y = np.log1p(abs_errors[fitting, :, endpoint, axis].reshape(-1))
                    model = fit_ridge(x, y, penalty)
                    vx = features[sorted(held), :, endpoint, :].reshape(-1, features.shape[-1])
                    vy = np.log1p(abs_errors[sorted(held), :, endpoint, axis].reshape(-1))
                    errors.extend((predict_ridge(model, vx) - vy) ** 2)
        scores[penalty] = float(np.mean(errors))
    selected = min(LAMBDAS, key=lambda p: scores[p])
    fitted = {}
    train = sorted(train)
    for endpoint in range(4):
        for axis in range(2):
            x = features[train, :, endpoint, :].reshape(-1, features.shape[-1])
            y = np.log1p(abs_errors[train, :, endpoint, axis].reshape(-1))
            fitted[(endpoint, axis)] = fit_ridge(x, y, selected)
    return fitted, selected, {str(k): v for k, v in scores.items()}


def predict_sigmas(models, features):
    n = len(features)
    sigmas = np.empty((n, features.shape[1], 4, 2), dtype=float)
    for endpoint in range(4):
        x = features[:, :, endpoint, :].reshape(-1, features.shape[-1])
        for axis in range(2):
            predicted_log_error = predict_ridge(models[(endpoint, axis)], x)
            sigmas[:, :, endpoint, axis] = np.maximum(np.expm1(predicted_log_error).reshape(n, -1), 1.0)
    return np.clip(sigmas, 1.0, 40.0)


def fit_weighted_point(projections, observations, sigma_xy):
    p, q, sigma = np.asarray(projections), np.asarray(observations), np.asarray(sigma_xy)
    initial = dlt(p, q)

    def residual(point):
        projected = project(p, point[None])[..., 0, :]
        return ((projected - q) / np.maximum(sigma, 1.0)).ravel()

    fit = least_squares(residual, initial, loss="soft_l1", f_scale=2.0, max_nfev=200)
    return fit.x if fit.success and np.isfinite(fit.x).all() else initial


def ratio_from(projections, points, sigma):
    xyz = np.asarray([fit_weighted_point(projections, points[:, i], sigma[:, i]) for i in range(4)])
    return measure(xyz)


def oof_training_ratios(train_ids, ast, features, abs_errors, by_subject, method):
    """Return calibration predictions where every subject is excluded from fitting."""
    ids = sorted(train_ids)
    result = {}
    for held in [set(ids[i::3]) for i in range(3)]:
        fit_subjects = set(ids) - held
        fit_indices = np.asarray(sorted(by_subject[s] for s in fit_subjects))
        held_ids = sorted(held)
        held_indices = [by_subject[s] for s in held_ids]
        if method == "learned-per-view-error":
            models, _, _ = fit_uncertainty(fit_indices, features, abs_errors)
            sigma = predict_sigmas(models, features[held_indices])
        elif method == "training-constant-axis-error":
            constant = np.maximum(abs_errors[fit_indices].mean(axis=(0, 1)), 1.0)
            sigma = np.broadcast_to(constant, (len(held_indices), 5, 4, 2))
        else:
            sigma = np.ones((len(held_indices), 5, 4, 2))
        for local, subject in enumerate(held_ids):
            row = ast[by_subject[subject]]
            result[subject] = ratio_from(row["projections"], row["points"], sigma[local])
    return result


def collect_ast(data, detector):
    manifest = json.loads((data / "ast-face-five-photo-ratio-baseline.json").read_text())
    settings = manifest["settings"]
    image_size = int(settings["imageSize"])
    focal = image_size / (2 * np.tan(np.deg2rad(settings["verticalFovDeg"]) / 2))
    intrinsics = np.array([[focal, 0, image_size / 2], [0, focal, image_size / 2], [0, 0, 1.0]])
    meshes = np.fromfile(data / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3)
    run = data / "dense-benchmark/uvfacefusion/all"
    records = []
    for row in manifest["rows"]:
        subject = int(row["subject"])
        frames = [cv2.imread(str(data / "ratio-original-frames" / str(subject) / f"{i}.png")) for i in range(5)]
        if any(frame is None for frame in frames):
            raise FileNotFoundError(f"missing AST-Face frame for subject {subject}")
        sizes = [frame.shape[1::-1] for frame in frames]
        points, features = detect_with_features(detector, frames, face_bounds(run / "subjects" / str(subject), sizes))
        cameras = renderer_cameras(row["views"], settings["distanceCm"])
        projections = np.asarray([intrinsics @ camera for camera in cameras])
        truth_mesh = meshes[subject].astype(float)
        truth_mesh[:, :2] -= truth_mesh[:, :2].mean(0)
        target_pixels = project(projections, truth_mesh[list(TARGET_VERTICES)])
        errors = points - target_pixels
        records.append({"subject": subject, "truth_ratio": float(row["reference"]["ratio"]),
                        "projections": projections, "points": points, "features": features,
                        "abs_errors": np.abs(errors), "ratio_truth_points": target_pixels})
        if len(records) % 20 == 0:
            print(f"AST-Face {len(records)}/{len(manifest['rows'])}", flush=True)
    return records


def collect_pan(data, detector):
    root = data / "pan-shot-final"
    manifest = json.loads((root / "input-manifest.json").read_text())
    refs = json.loads((root / "reference-results.json").read_text())["subjects"]
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    run = data / "dense-benchmark/uvfacefusion/pan-shot-final-all"
    records = []
    for row in manifest["rows"]:
        subject = str(row["subject"])
        reference = refs[subject]
        if "ratio" not in reference:
            continue
        frames = [cv2.imread(str(root / "captures" / subject / f"{i}.png")) for i in range(5)]
        sizes = [frame.shape[1::-1] for frame in frames]
        folder = run / "subjects" / subject
        vertices, topology = read_ply(folder / "result.ply")
        if not np.array_equal(topology, faces):
            raise ValueError(f"unexpected UVFaceFusion topology for Pan Shot {subject}")
        ids, pixels = photo_correspondences(folder, template, uvs, frames)
        projections, _ = estimate_uv_cameras(vertices[ids], pixels, sizes)
        points, features = detect_with_features(detector, frames, face_bounds(folder, sizes))
        records.append({"subject": subject, "truth_ratio": float(reference["ratio"]),
                        "projections": projections, "points": points, "features": features})
    return records


def mape(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1)) * 100)


def main(root=Path("research-data")):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    ast = collect_ast(data, detector)
    features = np.asarray([r["features"] for r in ast])
    abs_errors = np.asarray([r["abs_errors"] for r in ast])
    truth = np.asarray([r["truth_ratio"] for r in ast])
    folds = json.loads((data / "ratio-comparison-exact/results.json").read_text())["folds"]
    by_subject = {r["subject"]: i for i, r in enumerate(ast)}
    methods = {"robust-unweighted": {}, "training-constant-axis-error": {}, "learned-per-view-error": {}}
    uncertainty_oof = {"training-constant-axis-error": {}, "learned-per-view-error": {}}
    selected_lambdas, fold_calibration = [], {name: {} for name in methods}
    for fold in folds:
        test_subjects = {int(s) for s in fold if int(s) in by_subject}
        train_subjects = set(by_subject) - test_subjects
        train_ids = sorted(by_subject[s] for s in train_subjects)
        test_ids = sorted(by_subject[s] for s in test_subjects)
        train_indices = np.asarray(train_ids)
        test_indices = np.asarray(test_ids)
        models, penalty, inner_scores = fit_uncertainty(train_indices, features, abs_errors)
        selected_lambdas.append({"fold_subjects": sorted(test_subjects), "lambda": penalty, "inner_log_mse": inner_scores})
        predicted_sigma = predict_sigmas(models, features[test_indices])
        train_constant = np.maximum(abs_errors[train_indices].mean(axis=(0, 1)), 1.0)
        predictions = {name: [] for name in methods}
        for local, global_index in enumerate(test_indices):
            row = ast[global_index]
            unit = np.ones((5, 4, 2), dtype=float)
            constant = np.broadcast_to(train_constant, (5, 4, 2))
            predictions["robust-unweighted"].append(ratio_from(row["projections"], row["points"], unit))
            predictions["training-constant-axis-error"].append(ratio_from(row["projections"], row["points"], constant))
            predictions["learned-per-view-error"].append(ratio_from(row["projections"], row["points"], predicted_sigma[local]))
            subject = row["subject"]
            uncertainty_oof["training-constant-axis-error"][subject] = constant
            uncertainty_oof["learned-per-view-error"][subject] = predicted_sigma[local]
        train_subject_list = [ast[i]["subject"] for i in train_ids]
        for name, values in predictions.items():
            train_oof = oof_training_ratios(train_subject_list, ast, features, abs_errors, by_subject, name)
            train_prediction = np.asarray([train_oof[s] for s in train_subject_list])
            train_truth = np.asarray([ast[by_subject[s]]["truth_ratio"] for s in train_subject_list])
            bias = float(np.median(np.log(train_truth / train_prediction)))
            fold_calibration[name].update({str(ast[i]["subject"]): float(value * np.exp(bias))
                                           for i, value in zip(test_ids, values, strict=True)})
            methods[name].update({str(ast[i]["subject"]): float(value) for i, value in zip(test_ids, values, strict=True)})
    oof_truth = np.asarray([ast[by_subject[int(s)]]["truth_ratio"] for s in sorted(methods["robust-unweighted"], key=int)])
    ast_oof = {name: mape([fold_calibration[name][s] for s in sorted(fold_calibration[name], key=int)], oof_truth)
               for name in methods}
    uncertainty_scores = {}
    for name, subject_values in uncertainty_oof.items():
        subject_order = sorted(subject_values)
        predicted = np.asarray([subject_values[s] for s in subject_order])
        actual = np.asarray([ast[by_subject[s]]["abs_errors"] for s in subject_order])
        predicted_log, actual_log = np.log1p(predicted.ravel()), np.log1p(actual.ravel())
        uncertainty_scores[name] = {
            "log_error_rmse": float(np.sqrt(np.mean((predicted_log - actual_log) ** 2))),
            "log_error_correlation": float(np.corrcoef(predicted_log, actual_log)[0, 1]),
            "mean_predicted_over_actual_abs_error": float(predicted.mean() / max(actual.mean(), 1e-8)),
        }

    full_models, full_lambda, full_cv = fit_uncertainty(np.arange(len(ast)), features, abs_errors)
    train_constant = np.maximum(abs_errors.mean(axis=(0, 1)), 1.0)
    pan = collect_pan(data, detector)
    pan_truth = np.asarray([r["truth_ratio"] for r in pan])
    pan_rows = []
    pan_pred = {name: [] for name in methods}
    for row in pan:
        unit = np.ones((5, 4, 2))
        constant = np.broadcast_to(train_constant, (5, 4, 2))
        sigma = predict_sigmas(full_models, row["features"][None])[0]
        pan_pred["robust-unweighted"].append(ratio_from(row["projections"], row["points"], unit))
        pan_pred["training-constant-axis-error"].append(ratio_from(row["projections"], row["points"], constant))
        pan_pred["learned-per-view-error"].append(ratio_from(row["projections"], row["points"], sigma))
    pan_calibrated = {}
    for name in methods:
        values = np.asarray(pan_pred[name])
        training_values = np.asarray(list(methods[name].values()), dtype=float)
        training_truth = np.asarray([ast[by_subject[int(s)]]['truth_ratio'] for s in methods[name]])
        bias = float(np.median(np.log(training_truth / training_values)))
        corrected = values * np.exp(bias)
        pan_calibrated[name] = {"ratio_mape_percent": mape(corrected, pan_truth), "log_bias": bias,
                                "predictions": corrected.tolist()}
    pan_rows = [{"subject": row["subject"], "truth": row["truth_ratio"],
                 **{method: float(preds[i]) for method, preds in pan_pred.items()}}
                for i, row in enumerate(pan)]
    output = {
        "method": "scan-supervised per-endpoint, per-axis RTMPose uncertainty calibration",
        "target": "absolute 2-D endpoint detection error against projected registered AST-Face scans",
        "protocol": "fixed subject-held-out AST folds; ridge penalty selected by inner subject folds; Pan Shot receives frozen full-AST uncertainty and ratio calibration",
        "ast_subjects": len(ast), "ast_held_out_subjects": len(methods["robust-unweighted"]),
        "fold_selected_lambdas": selected_lambdas, "full_fit_lambda": full_lambda, "full_fit_inner_scores": full_cv,
        "ast_oof_calibrated_mape_percent": ast_oof,
        "ast_oof_pixel_uncertainty_quality": uncertainty_scores,
        "pan_subjects": len(pan), "pan_raw_mape_percent": {name: mape(pan_pred[name], pan_truth) for name in methods},
        "pan_ast_calibrated_mape_percent": {name: pan_calibrated[name]["ratio_mape_percent"] for name in methods},
        "pan_selected_calibration": pan_calibrated,
        "pan_rows": pan_rows,
        "limitation": "AST-Face views are controlled renders; Pan Shot contains nine real-photo subjects and is an exploratory transfer check, not a population estimate.",
    }
    (data / "rtmpose-learned-uncertainty.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: output[key] for key in ("ast_subjects", "ast_held_out_subjects", "ast_oof_calibrated_mape_percent",
                                                   "pan_subjects", "pan_raw_mape_percent", "pan_ast_calibrated_mape_percent")}, indent=2))


if __name__ == "__main__":
    main()
