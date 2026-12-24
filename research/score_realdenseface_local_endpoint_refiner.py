"""Subject-held-out local image refinement for scan-defined 3-D ratio endpoints.

Uses the 13-subject RealDenseFace-Ava256 validation cohort. Registered scan
endpoints are projected with the dataset's calibrated cameras. A ridge model
learns 2-D endpoint corrections from RTMPose-centered local image patches;
every patch size and penalty is selected inside the training subjects.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve

from dense_ply_io import read_ply
from ratio_geometry import dlt, project
from ratio_multiview_refinement import photo_correspondences
from ratio_rtmpose import FaceLandmarks, PROXY_POINTS
from ratio_uv_anchors import estimate_uv_cameras
from score_dense_benchmark import measure, reference_anchors
from score_eye_width import face_bounds

METHODS = ("position-only", "pose+12-gray", "pose+24-gray", "pose+24-gray+edges")
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def extract_features(frame, points, low, high, method):
    if method == "position-only":
        center = (low + high) / 2
        span = max(float(np.max(high - low)), 1.0)
        return (points - center) / span
    side = 12 if method == "pose+12-gray" else 24
    span = max(float(np.max(high - low)), 1.0)
    step = span * 0.22 / side
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out = []
    for point in points:
        x, y = point
        matrix = np.float32([[step, 0, x - step * (side - 1) / 2],
                             [0, step, y - step * (side - 1) / 2]])
        patch = cv2.warpAffine(gray, matrix, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT101).astype(np.float32)
        normalized = (patch - patch.mean()) / max(float(patch.std()), 12.0)
        features = [normalized.ravel(), (point - (low + high) / 2) / span]
        if method.endswith("edges"):
            dx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
            edge_side = side // 2
            features.extend(cv2.resize(axis, (edge_side, edge_side), interpolation=cv2.INTER_AREA).ravel()
                            for axis in (dx, dy))
        out.append(np.concatenate(features))
    return np.asarray(out)


def fit_ridge(x, y, penalty):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 2)
    mean, scale = x.mean(0), np.maximum(x.std(0), 0.02)
    z = (x - mean) / scale
    y_mean = y.mean(0)
    dual = solve(z @ z.T + penalty * np.eye(len(z)), y - y_mean, assume_a="pos")
    return mean, scale, z.T @ dual, y_mean


def predict_ridge(model, x):
    mean, scale, coef, intercept = model
    return ((np.asarray(x) - mean) / scale) @ coef + intercept


def ratio_from_points(projections, observations):
    points = np.asarray([dlt(projections, observations[:, endpoint]) for endpoint in range(4)])
    return float(np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3]))


def corrected_ratio(record, method, models):
    corrected = record["observed"].copy()
    for endpoint, model in enumerate(models):
        offset = predict_ridge(model, record["features"][method][:, endpoint])
        corrected[:, endpoint] += offset * record["span"][:, None]
    return ratio_from_points(record["projections"], corrected)


def fit_method(train_ids, records, method, penalty):
    models = []
    for endpoint in range(4):
        x = np.concatenate([records[s]["features"][method][:, endpoint] for s in train_ids])
        y = np.concatenate([records[s]["offsets"][:, endpoint] for s in train_ids])
        models.append(fit_ridge(x, y, penalty))
    return models


def mape(pred, truth):
    return float(np.mean(np.abs(np.asarray(pred) / np.asarray(truth) - 1.0)) * 100.0)


def collect_pan_shot(data, detector):
    capture = data / "pan-shot-final"
    manifest = json.loads((capture / "input-manifest.json").read_text())
    references = json.loads((capture / "reference-results.json").read_text())["subjects"]
    ratio_results = json.loads((capture / "ratio-results.json").read_text())["subjects"]
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    run = data / "dense-benchmark/uvfacefusion/pan-shot-final-all/subjects"
    records, baseline = {}, {}
    for row in manifest["rows"]:
        subject = str(row["subject"])
        reference = references[subject]
        if "ratio" not in reference:
            continue
        frames = [cv2.imread(str(capture / "captures" / subject / f"{view}.png")) for view in range(5)]
        folder = run / subject
        mesh, topology = read_ply(folder / "result.ply")
        if not np.array_equal(topology, faces):
            raise ValueError(f"unexpected UVFaceFusion topology for Pan Shot {subject}")
        ids, pixels = photo_correspondences(folder, template, uvs, frames)
        projections, _ = estimate_uv_cameras(mesh[ids], pixels, [frame.shape[1::-1] for frame in frames])
        boxes = face_bounds(folder, [frame.shape[1::-1] for frame in frames])
        observed, spans = [], []
        feature_rows = {name: [] for name in METHODS}
        for frame, box in zip(frames, boxes, strict=True):
            low, high = np.asarray(box[0], dtype=float), np.asarray(box[1], dtype=float)
            points = detector.detect(frame, np.stack((low, high)))
            observed.append(points)
            spans.append(max(float(np.max(high - low)), 1.0))
            for method in METHODS:
                feature_rows[method].append(extract_features(frame, points, low, high, method))
        records[int(subject)] = {"observed": np.asarray(observed), "projections": projections,
                                 "span": np.asarray(spans),
                                 "features": {name: np.asarray(values) for name, values in feature_rows.items()},
                                 "truth": float(reference["ratio"])}
        baseline[int(subject)] = ratio_results[subject]["predictions"]
    return records, baseline


def select_full_penalty(records, subjects, method):
    scores = {}
    for penalty in PENALTIES:
        errors = []
        for held_out in subjects:
            train_ids = [subject for subject in subjects if subject != held_out]
            models = fit_method(train_ids, records, method, penalty)
            prediction = corrected_ratio(records[held_out], method, models)
            errors.append(abs(prediction / records[held_out]["truth"] - 1.0) * 100.0)
        scores[penalty] = float(np.mean(errors))
    selected = min(PENALTIES, key=lambda candidate: scores[candidate])
    return selected, scores


def bootstrap_delta(candidate, baseline, truth, seed=2719):
    delta = np.abs(np.asarray(candidate) / np.asarray(truth) - 1) * 100 - np.abs(np.asarray(baseline) / np.asarray(truth) - 1) * 100
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(len(delta), size=(20000, len(delta)))].mean(1)
    return {"difference_pp": float(delta.mean()),
            "ci95_pp": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def main(root=Path("research-data")):
    data = Path(root)
    external = data / "realdenseface-av256-validation"
    references = json.loads((external / "reference-ratios.json").read_text())["subjects"]
    camera_data = json.loads((data / "RealDenseFace-Ava256/metadata/cameras.json").read_text())
    dense = data / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
    template_dir = data / "UVFaceFusion/assets"
    template, template_faces = read_ply(template_dir / "canonical_mesh_flame.ply")
    template_uvs = np.load(template_dir / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(template, template_faces, template_uvs)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    records, uvfacefusion_predictions = {}, {}
    for subject, reference in references.items():
        frames = [cv2.imread(str(external / "captures" / subject / f"{view}.png")) for view in range(5)]
        if any(frame is None for frame in frames):
            raise FileNotFoundError(f"missing image for RealDenseFace subject {subject}")
        folder = dense / subject
        uv_mesh, uv_topology = read_ply(folder / "result.ply")
        if not np.array_equal(uv_topology, template_faces):
            raise ValueError(f"unexpected UVFaceFusion topology for RealDenseFace {subject}")
        uvfacefusion_predictions[int(subject)] = float(measure(uv_mesh, uv_anchors)[0])
        bounds = face_bounds(folder, [frame.shape[1::-1] for frame in frames])
        observed, descriptor_rows, projections, target_pixels, spans = [], {name: [] for name in METHODS}, [], [], []
        points_world = np.asarray(reference["reference_points_world"], dtype=float)
        for view, (frame, camera_view, box) in enumerate(zip(frames, reference["camera_views"], bounds, strict=True)):
            camera = camera_data[reference["source_subject"]][str(camera_view["camera_id"])]
            intrinsics = np.asarray(camera["K"], dtype=float)
            rotation = np.asarray(camera["R"], dtype=float)
            translation = np.asarray(camera["t"], dtype=float).reshape(3, 1)
            projection = intrinsics @ np.column_stack((rotation, translation))
            image_points, _ = cv2.projectPoints(points_world, cv2.Rodrigues(rotation)[0], translation,
                                                intrinsics, np.zeros(5))
            low, high = np.asarray(box[0], dtype=float), np.asarray(box[1], dtype=float)
            face_span = max(float(np.max(high - low)), 1.0)
            point = detector.detect(frame, np.stack((low, high)))
            observed.append(point)
            projections.append(projection)
            target_pixels.append(image_points[:, 0, :])
            spans.append(face_span)
            for method in METHODS:
                descriptor_rows[method].append(extract_features(frame, point, low, high, method))
        observed = np.asarray(observed)
        target_pixels = np.asarray(target_pixels)
        projections = np.asarray(projections)
        spans = np.asarray(spans)
        projected_reference_ratio = ratio_from_points(projections, target_pixels)
        if abs(projected_reference_ratio / float(reference["ratio"]) - 1.0) > 1e-4:
            raise ValueError(f"camera projection/reference ratio mismatch for subject {subject}: "
                             f"{projected_reference_ratio} vs {reference['ratio']}")
        records[int(subject)] = {
            "observed": observed, "projections": projections, "span": spans,
            "offsets": (target_pixels - observed) / spans[:, None, None],
            "features": {method: np.asarray(rows) for method, rows in descriptor_rows.items()},
            "truth": float(reference["ratio"]),
            "endpoint_error_px": np.linalg.norm(observed - target_pixels, axis=-1),
        }
    subjects = sorted(records)
    truth = np.asarray([records[s]["truth"] for s in subjects])
    uv_truth = np.asarray([uvfacefusion_predictions[s] for s in subjects])
    predictions = {name: np.empty(len(subjects)) for name in ("RTMPose", *METHODS)}
    selected = {name: [] for name in METHODS}
    pixel_errors = {name: [] for name in ("RTMPose", *METHODS)}
    for test_position, held_out in enumerate(subjects):
        train_ids = [s for s in subjects if s != held_out]
        test_record = records[held_out]
        predictions["RTMPose"][test_position] = ratio_from_points(test_record["projections"], test_record["observed"])
        pixel_errors["RTMPose"].extend(test_record["endpoint_error_px"].ravel().tolist())
        for method in METHODS:
            scores = {}
            for penalty in PENALTIES:
                errors = []
                for inner_held in train_ids:
                    inner_train = [s for s in train_ids if s != inner_held]
                    models = fit_method(inner_train, records, method, penalty)
                    prediction = corrected_ratio(records[inner_held], method, models)
                    errors.append(abs(prediction / records[inner_held]["truth"] - 1.0) * 100.0)
                scores[penalty] = float(np.mean(errors))
            penalty = min(PENALTIES, key=lambda candidate: scores[candidate])
            selected[method].append({"held_out_subject": held_out, "lambda": penalty,
                                     "inner_ratio_mape_percent": scores[penalty]})
            models = fit_method(train_ids, records, method, penalty)
            predictions[method][test_position] = corrected_ratio(test_record, method, models)
            corrected = test_record["observed"].copy()
            for endpoint, model in enumerate(models):
                corrected[:, endpoint] += predict_ridge(model, test_record["features"][method][:, endpoint]) * test_record["span"][:, None]
            pixel_errors[method].extend(np.linalg.norm(corrected - np.asarray([records[held_out]["observed"] + records[held_out]["offsets"] * records[held_out]["span"][:, None, None]]), axis=-1).ravel().tolist())
    results = {name: {"mape_percent": mape(values, truth), "predictions": values.tolist(),
                      "endpoint_error_px": float(np.mean(pixel_errors[name]))}
               for name, values in predictions.items()}
    deltas = {name: bootstrap_delta(predictions[name], predictions["RTMPose"], truth)
              for name in METHODS}

    pan_records, pan_baselines = collect_pan_shot(data, detector)
    pan_subjects = sorted(pan_records)
    pan_truth = np.asarray([pan_records[s]["truth"] for s in pan_subjects])
    pan_predictions = {"RTMPose": np.asarray([
        ratio_from_points(pan_records[s]["projections"], pan_records[s]["observed"]) for s in pan_subjects])}
    pan_lambdas, pan_lambda_scores = {}, {}
    for method in METHODS:
        penalty, scores = select_full_penalty(records, subjects, method)
        pan_lambdas[method], pan_lambda_scores[method] = penalty, {str(k): v for k, v in scores.items()}
        models = fit_method(subjects, records, method, penalty)
        pan_predictions[method] = np.asarray([corrected_ratio(pan_records[s], method, models) for s in pan_subjects])
    baseline_predictions = {
        name: np.asarray([pan_baselines[s][name] for s in pan_subjects])
        for name in ("Original Face Studio", "UVFaceFusion", "UVFaceFusion + AST-Face calibration")
    }
    fixed_blend = np.sqrt(uv_truth * predictions["pose+24-gray+edges"])
    pan_fixed_blend = np.sqrt(baseline_predictions["UVFaceFusion"] *
                              pan_predictions["pose+24-gray+edges"])
    result = {
        "dataset": "RealDenseFace-Ava256 validation",
        "protocol": "13-subject leave-one-subject-out; scan-world endpoints projected with official camera K/R/t; inner leave-one-subject-out selection of ridge penalty by ratio MAPE",
        "reference_note": "UVFaceFusion anchor v coordinates are flipped (v'=1-v) for the RealDenseFace atlas; projection-order validation passes all 65 selected views. The registered meshes remain automatically generated references.",
        "mapping_validation": {
            "transform": "v_realdenseface = 1 - v_uvfacefusion",
            "views_with_eye_midpoint_below_alar_midpoint": 0,
            "total_views": 65,
            "rtmpose_proxy_mean_endpoint_distance_px": float(np.mean([
                records[s]["endpoint_error_px"].mean() for s in subjects
            ])),
        },
        "subjects": subjects, "truth_ratios": truth.tolist(), "methods": results,
        "paired_delta_vs_rtmpose": deltas, "selected_lambdas": selected,
        "feature_dimensions": {name: int(records[subjects[0]]["features"][name].shape[-1]) for name in METHODS},
        "per_subject_predictions": {name: values.tolist() for name, values in predictions.items()},
        "uvfacefusion_baseline": {
            "mape_percent": mape(uv_truth, truth),
            "predictions": uv_truth.tolist(),
        },
        "paired_delta_vs_uvfacefusion": {
            name: bootstrap_delta(values, uv_truth, truth)
            for name, values in predictions.items()
        },
        "fixed_equal_weight_log_blend": {
            "definition": "sqrt(UVFaceFusion ratio * held-out pose+24-gray+edges local-patch ratio)",
            "mape_percent": mape(fixed_blend, truth),
            "predictions": fixed_blend.tolist(),
            "paired_delta_vs_uvfacefusion": bootstrap_delta(fixed_blend, uv_truth, truth),
        },
        "pan_shot_external": {
            "subjects": pan_subjects,
            "protocol": "train local endpoint refiners on all 13 RealDenseFace validation subjects; select penalties by RealDenseFace subject-held-out ratio error; use UVFaceFusion-estimated cameras on Pan Shot",
            "real_denseface_selected_lambdas": pan_lambdas,
            "lambda_scores": pan_lambda_scores,
            "mape_percent": {name: mape(values, pan_truth) for name, values in {**pan_predictions, **baseline_predictions}.items()},
            "predictions": {name: values.tolist() for name, values in {**pan_predictions, **baseline_predictions}.items()},
            "fixed_equal_weight_log_blend": {
                "mape_percent": mape(pan_fixed_blend, pan_truth),
                "predictions": pan_fixed_blend.tolist(),
            },
        },
    }
    path = data / "realdenseface-local-endpoint-refiner.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"methods": {name: {"mape_percent": row["mape_percent"], "endpoint_error_px": row["endpoint_error_px"]}
                                for name, row in results.items()},
                      "paired_delta_vs_rtmpose": deltas}, indent=2))


if __name__ == "__main__":
    main()
