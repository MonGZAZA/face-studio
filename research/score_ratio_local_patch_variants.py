"""Compare higher-resolution and edge-aware local endpoint refiners.

All variants use the same frozen five-photo AST-Face inputs, scan-projected
endpoint targets, fixed subject folds, inner-fold ridge selection and
triangulation. The experiment changes only the local image descriptor.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve

from ratio_experiment import inputs, metrics, PENALTIES
from ratio_geometry import estimate_cameras, project, ratio, refine_points, renderer_cameras, triangulate
from score_dense_benchmark import compare


def crop_descriptor(frame, points, span, side, edges=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    step = span * 0.22 / side
    output = []
    for x, y in points:
        matrix = np.float32([[step, 0, x - step * (side - 1) / 2],
                             [0, step, y - step * (side - 1) / 2]])
        patch = cv2.warpAffine(gray, matrix, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT101).astype(np.float32)
        normalized = (patch - patch.mean()) / max(float(patch.std()), 12.0)
        features = [normalized.ravel()]
        if edges:
            dx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
            edge_side = side // 2
            features.extend(cv2.resize(axis, (edge_side, edge_side), interpolation=cv2.INTER_AREA).ravel()
                            for axis in (dx, dy))
        output.append(np.concatenate(features))
    return np.asarray(output)


def fit_dual(features, target, subjects, penalty):
    x = features[subjects].reshape(-1, features.shape[-1])
    y = target[subjects].transpose(0, 1, 2, 3).reshape(len(x), 2)
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.02)
    z = (x - mean) / scale
    y_mean = y.mean(0)
    alpha = solve(z @ z.T + penalty * np.eye(len(z)), y - y_mean, assume_a="pos")
    return mean, scale, z.T @ alpha, y_mean


def predict_one(features, models):
    return np.stack([((features[:, endpoint] - mean) / scale) @ coef + intercept
                     for endpoint, (mean, scale, coef, intercept) in enumerate(models)], axis=1)


def fit_all(features, target, subjects, penalty):
    models = []
    for endpoint in range(4):
        # fit_dual expects endpoint-specific feature rows and 2-D offsets.
        x = features[:, :, endpoint:endpoint + 1, :]
        y = target[:, :, endpoint:endpoint + 1, :]
        model = fit_dual(x, y, subjects, penalty)
        models.append(model)
    return models


def fit_predict(features, target, subjects, test, penalty):
    models = fit_all(features, target, subjects, penalty)
    return np.stack([predict_one(features[index], models) for index in test])


def main(root=Path("research-data")):
    data = Path(root)
    baseline_path = data / "ast-face-five-photo-ratio-baseline.json"
    manifest, renders = inputs(data)
    replay = json.loads((data / "ast-face-five-photo-ratio-replay.json").read_text())
    if replay["manifestSha256"] != renders["manifestSha256"]:
        raise ValueError("replay landmarks do not match frozen render manifest")
    exact = {int(row["subject"]): row for row in replay["rows"]}
    spec, width = manifest["settings"], int(manifest["settings"]["imageSize"])
    focal = width / (2 * np.tan(np.deg2rad(spec["verticalFovDeg"] / 2)))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, width / 2], [0, 0, 1.0]])
    target_ids = np.asarray(renders["ratioPoints"], dtype=int)
    anchors = [i for i in renders["rigid"] if i not in target_ids and i not in (98, 327)]
    canonical = np.asarray(renders["canonical"]).reshape(-1, 3)
    meshes = np.fromfile(data / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3)
    variants = {"pose-only": None, "pose+12-gray": (12, False), "pose+24-gray": (24, False),
                "pose+24-gray+edges": (24, True)}
    observations, camera_rows, pose_rows, offsets, spans, truth, baseline = [], [], [], [], [], [], []
    variant_rows = {name: [] for name in variants if descriptor is not None
                    for descriptor in [variants[name]]}
    active_subjects, active_indices = [], []
    cv2.setNumThreads(1)
    for index, (row, item) in enumerate(zip(manifest["rows"], renders["output"], strict=True)):
        subject = int(row["subject"])
        fresh = exact[subject]
        if "missing" in fresh:
            continue
        detected = np.asarray(fresh["landmarks"]).reshape(5, 468, 3)[..., :2] * width
        cv2.setRNGSeed(2718 + subject)
        cameras = estimate_cameras(intrinsics, canonical[anchors], detected[:, anchors])
        local = detected[:, target_ids]
        span = np.maximum(np.linalg.norm(detected[:, 33] - detected[:, 263], axis=-1), width * 0.08)
        known = renderer_cameras(row["views"], spec["distanceCm"])
        mesh = meshes[subject].astype(float)
        mesh[:, :2] -= mesh[:, :2].mean(0)
        reference_pixels = project(intrinsics @ known, mesh[target_ids])
        transform = np.diag([1, -1, -1]) @ cameras[..., :3]
        yaw = np.arctan2(transform[:, 0, 2], transform[:, 0, 0])
        pitch = np.arctan2(transform[:, 2, 1], transform[:, 1, 1])
        pose = np.stack([yaw, pitch, yaw ** 2, pitch * yaw, span / width], axis=-1)
        per_variant = {name: [] for name in variant_rows}
        for view in range(5):
            path = data / "ratio-original-frames" / str(subject) / f"{view}.png"
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != fresh["sha256"][view]:
                raise ValueError(f"frozen frame changed: {path}")
            frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            for name, (side, edges) in ((key, val) for key, val in variants.items() if val is not None):
                per_variant[name].append(crop_descriptor(frame, local[view], span[view], side, edges))
        active_indices.append(len(observations))
        active_subjects.append(subject)
        observations.append(local)
        camera_rows.append(cameras)
        pose_rows.append(np.repeat(pose[:, None, :], 4, axis=1))
        offsets.append((reference_pixels - local) / span[:, None, None])
        spans.append(span)
        truth.append(float(row["reference"]["ratio"]))
        baseline.append(float(fresh["ratio"]))
        for name in variant_rows:
            variant_rows[name].append(per_variant[name])
    observations = np.asarray(observations)
    cameras = np.asarray(camera_rows)
    pose = np.asarray(pose_rows)
    offsets = np.asarray(offsets)
    spans = np.asarray(spans)
    truth = np.asarray(truth)
    baseline = np.asarray(baseline)
    active_subjects = np.asarray(active_subjects)
    features = {"pose-only": pose}
    for name, rows in variant_rows.items():
        features[name] = np.concatenate((pose, np.asarray(rows)), axis=-1)

    old_result_path = data / "ratio-comparison-exact/local-refiner.json"
    old = json.loads(old_result_path.read_text())
    fold_subjects = old["folds"]
    folds = [np.asarray([int(subject) for subject in row]) for row in fold_subjects]
    index_by_subject = {int(subject): i for i, subject in enumerate(active_subjects)}
    folds = [np.asarray([index_by_subject[s] for s in fold if s in index_by_subject]) for fold in folds]

    method_predictions = {name: np.empty(len(active_subjects)) for name in features}
    chosen_lambdas, endpoint_errors = {}, {}
    for name, vectors in features.items():
        selected, errors = [], np.empty((len(active_subjects), 5, 4))
        for fold_index, test in enumerate(folds):
            train = np.concatenate([part for i, part in enumerate(folds) if i != fold_index])
            inner = np.array_split(train, 3)
            scores = []
            for penalty in PENALTIES:
                held_error = []
                for inner_index, validation in enumerate(inner):
                    fitting = np.concatenate([part for i, part in enumerate(inner) if i != inner_index])
                    predicted = fit_predict(vectors, offsets, fitting, validation, penalty)
                    held_error.extend(np.linalg.norm(predicted - offsets[validation], axis=-1).ravel() *
                                      np.repeat(spans[validation], 4, axis=1).ravel())
                scores.append(float(np.mean(held_error)))
            penalty = PENALTIES[int(np.argmin(scores))]
            selected.append(float(penalty))
            predicted = fit_predict(vectors, offsets, train, test, penalty)
            errors[test] = np.linalg.norm(predicted - offsets[test], axis=-1) * spans[test, :, None]
            for local_index, global_index in enumerate(test):
                corrected = observations[global_index] + predicted[local_index] * spans[global_index, :, None, None]
                initial = triangulate(intrinsics, cameras[global_index], corrected)
                method_predictions[name][global_index] = ratio(refine_points(intrinsics, cameras[global_index], corrected, initial))
        chosen_lambdas[name] = selected
        endpoint_errors[name] = errors.mean(axis=(0, 1)).tolist()

    result = {
        "dataset": "AST-Face five-photo controlled render replay",
        "protocol": "same 96 subject-held-out folds as ratio_local_refiner; inner-fold ridge selection; four projected scan endpoints",
        "subjects": active_subjects.tolist(), "folds": [[active_subjects[i].item() for i in fold] for fold in folds],
        "selected_lambdas": chosen_lambdas,
        "methods": {name: compare(prediction, baseline, truth) for name, prediction in method_predictions.items()},
        "mean_2d_endpoint_error_px": endpoint_errors,
        "predictions": {name: values.tolist() for name, values in method_predictions.items()},
        "descriptor_dimensions": {name: int(value.shape[-1]) for name, value in features.items()},
    }
    destination = data / "ratio-comparison-exact/local-patch-variants.json"
    destination.write_text(json.dumps(result, indent=2) + "\n")
    for name, values in result["methods"].items():
        print(f"{name}: {values['method']['mape']:.3f}% MAPE; endpoint error {np.mean(endpoint_errors[name]):.3f}px")


if __name__ == "__main__":
    main()
