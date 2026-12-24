"""Compare landmark-offset and direct ratio-error heads across held-out cohorts."""
import json
from pathlib import Path

import cv2
import numpy as np

import score_endpoint_offset_head as endpoint
import score_endpoint_yaw_ordered as yaw
from ast_label_sensitivity import reference_definitions
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors


def fit_ratio_head(features, targets, lam):
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.c_[np.ones(len(features)), (features - mean) / scale]
    penalty = np.diag([0.0] + [lam] * features.shape[1])
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
    return mean, scale, weights


def predict_ratio_head(model, features):
    mean, scale, weights = model
    return np.c_[np.ones(len(features)), (features - mean) / scale] @ weights


def errors(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / truth - 1.0) * 100.0))


def geometric_blend(first, second, weight):
    return np.exp((1.0 - weight) * np.log(np.maximum(first, 1e-8)) +
                  weight * np.log(np.maximum(second, 1e-8)))


def feature_distance(feature, training_features):
    mean = training_features.mean(axis=0)
    scale = training_features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return float(np.sqrt(np.mean(((feature - mean) / scale) ** 2)))


def main(root=Path("research-data"), model_only=False):
    data = Path(root)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy")
    anchors = reference_anchors(template, faces, uvs)
    endpoint.base_case = lambda *args: yaw.yaw_base(*args)

    real = endpoint.make_real_rows(data, detector, template, faces, uvs, anchors)
    features = np.asarray([row["feature"] for row in real])
    targets = np.log(np.asarray([row["truth_ratio"] / row["raw"] for row in real]))
    lambdas = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    cv = {}
    endpoint_oof_errors = []
    for lam in lambdas:
        errors_by_subject = []
        for index, row in enumerate(real):
            train = [i for i in range(len(real)) if i != index]
            model = fit_ratio_head(features[train], targets[train], lam)
            log_delta = predict_ratio_head(model, features[index:index + 1])[0]
            prediction = row["raw"] * np.exp(log_delta)
            errors_by_subject.append(abs(prediction / row["truth_ratio"] - 1.0) * 100.0)
            if lam == 0.01:
                geometric_model = endpoint.ridge_fit(
                    features[train],
                    np.asarray([real[i]["target_delta"] for i in train]),
                    0.01,
                )
                geometric_prediction = endpoint.corrected_ratios(geometric_model, [row])[0]
                endpoint_oof_errors.append(abs(geometric_prediction / row["truth_ratio"] - 1.0) * 100.0)
        cv[str(lam)] = {"mean_mape_percent": float(np.mean(errors_by_subject)),
                        "subject_errors_percent": [float(value) for value in errors_by_subject]}
    chosen = min(lambdas, key=lambda lam: cv[str(lam)]["mean_mape_percent"])
    direct_model = fit_ratio_head(features, targets, chosen)
    if model_only:
        mean, scale, beta = direct_model
        print(json.dumps({"model_type": "direct_log_ratio_ridge",
                          "training_subjects": len(real),
                          "lambda": float(chosen),
                          "feature_mean": mean.tolist(),
                          "feature_scale": scale.tolist(),
                          "weights_with_intercept": beta.tolist()}, indent=2))
        return
    endpoint_model = endpoint.ridge_fit(features, np.asarray([row["target_delta"] for row in real]), 0.01)

    # Fit an abstention threshold from source-only out-of-fold distances and errors.
    oof_distances, oof_log_magnitudes, oof_raw, oof_corrected, source_oof_truth = [], [], [], [], []
    for index, row in enumerate(real):
        train = [i for i in range(len(real)) if i != index]
        fold_model = fit_ratio_head(features[train], targets[train], chosen)
        oof_distances.append(feature_distance(row["feature"], features[train]))
        oof_raw.append(row["raw"])
        log_delta = float(predict_ratio_head(fold_model, features[index:index + 1])[0])
        oof_log_magnitudes.append(abs(log_delta))
        oof_corrected.append(row["raw"] * np.exp(log_delta))
        source_oof_truth.append(row["truth_ratio"])
    oof_distances = np.asarray(oof_distances)
    oof_raw = np.asarray(oof_raw)
    oof_corrected = np.asarray(oof_corrected)
    source_oof_truth = np.asarray(source_oof_truth)
    oof_log_magnitudes = np.asarray(oof_log_magnitudes)
    thresholds = sorted({0.0, *oof_distances.tolist(), float("inf")})
    gate_scores = {}
    for threshold in thresholds:
        gated = np.where(oof_distances <= threshold, oof_corrected, oof_raw)
        gate_scores[str(threshold)] = errors(gated, source_oof_truth)
    gate_threshold = min(thresholds, key=lambda value: (gate_scores[str(value)], value))
    magnitude_thresholds = sorted({0.0, *oof_log_magnitudes.tolist(), float("inf")})
    magnitude_gate_scores = {}
    for threshold in magnitude_thresholds:
        gated = np.where(oof_log_magnitudes <= threshold, oof_corrected, oof_raw)
        magnitude_gate_scores[str(threshold)] = errors(gated, source_oof_truth)
    magnitude_threshold = min(magnitude_thresholds,
                              key=lambda value: (magnitude_gate_scores[str(value)], value))

    original_by_key = {}
    for dataset in ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2"):
        replay = data / dataset / "face-studio-replay.json"
        if replay.exists():
            original_by_key.update({(dataset, str(row["subject"])): float(row["ratio"])
                                    for row in json.loads(replay.read_text())["rows"] if "ratio" in row})
    blend_indices = [i for i, row in enumerate(real) if (row["dataset"], row["subject"]) in original_by_key]
    blend_real = [real[i] for i in blend_indices]
    blend_features = features[blend_indices]
    blend_targets = targets[blend_indices]
    oof_direct = []
    for index, row in enumerate(blend_real):
        train = [i for i in range(len(blend_real)) if i != index]
        inner_scores = {}
        for lam in lambdas:
            inner_errors = []
            for inner_index in train:
                inner_train = [i for i in train if i != inner_index]
                inner_model = fit_ratio_head(blend_features[inner_train], blend_targets[inner_train], lam)
                inner_log_delta = predict_ratio_head(inner_model, blend_features[inner_index:inner_index + 1])[0]
                inner_prediction = blend_real[inner_index]["raw"] * np.exp(inner_log_delta)
                inner_errors.append(abs(inner_prediction / blend_real[inner_index]["truth_ratio"] - 1.0) * 100.0)
            inner_scores[lam] = float(np.mean(inner_errors))
        fold_lambda = min(lambdas, key=lambda lam: inner_scores[lam])
        fold_model = fit_ratio_head(blend_features[train], blend_targets[train], fold_lambda)
        log_delta = predict_ratio_head(fold_model, blend_features[index:index + 1])[0]
        oof_direct.append(row["raw"] * np.exp(log_delta))
    oof_direct = np.asarray(oof_direct)
    oof_original = np.asarray([original_by_key[(row["dataset"], row["subject"])] for row in blend_real])
    oof_truth = np.asarray([row["truth_ratio"] for row in blend_real])
    blend_weights = np.linspace(0.0, 1.0, 21)
    blend_cv = {f"{weight:.2f}": errors(geometric_blend(oof_original, oof_direct, weight), oof_truth)
                for weight in blend_weights}
    chosen_blend = min(blend_weights, key=lambda weight: blend_cv[f"{weight:.2f}"])

    output = {"training_subjects": len(real), "chosen_lambda": float(chosen), "leave_one_out": cv,
              "blend_selection_subjects": len(blend_real), "blend_lambda_nested_by_subject": True,
              "chosen_face_studio_blend_weight": float(chosen_blend), "blend_leave_one_out": blend_cv,
              "source_only_distance_gate": {"threshold": float(gate_threshold),
                  "oof_mape_percent": gate_scores[str(gate_threshold)],
                  "always_uvfacefusion_oof_mape_percent": errors(oof_raw, source_oof_truth),
                  "always_correction_oof_mape_percent": errors(oof_corrected, source_oof_truth),
                  "threshold_scores": gate_scores},
              "source_only_correction_magnitude_gate": {"threshold": float(magnitude_threshold),
                  "oof_mape_percent": magnitude_gate_scores[str(magnitude_threshold)],
                  "always_uvfacefusion_oof_mape_percent": errors(oof_raw, source_oof_truth),
                  "always_correction_oof_mape_percent": errors(oof_corrected, source_oof_truth),
                  "threshold_scores": magnitude_gate_scores},
              "cohorts": {"multiface-oof": {
                  "subjects": len(real),
                  "face_studio_blend_subjects": len(blend_real),
                  "face_studio_mape_percent": errors(oof_original, oof_truth),
                  "uvfacefusion_mape_percent": errors([row["raw"] for row in real], np.asarray([row["truth_ratio"] for row in real])),
                  "endpoint_head_mape_percent": float(np.mean(endpoint_oof_errors)),
                  "direct_ratio_head_mape_percent": cv[str(chosen)]["mean_mape_percent"],
                  "frozen_blend_mape_percent": blend_cv[f"{chosen_blend:.2f}"]}}
              }

    pan = endpoint.make_pan_rows(data, detector, template, faces, uvs, anchors)
    pan_features = np.asarray([row["feature"] for row in pan])
    pan_log_correction = predict_ratio_head(direct_model, pan_features)
    direct_pan = np.asarray([row["raw"] for row in pan]) * np.exp(pan_log_correction)
    pan_distances = np.asarray([feature_distance(row["feature"], features) for row in pan])
    gated_pan = np.where(pan_distances <= gate_threshold, direct_pan, np.asarray([row["raw"] for row in pan]))
    magnitude_gated_pan = np.where(np.abs(pan_log_correction) <= magnitude_threshold,
                                   direct_pan, np.asarray([row["raw"] for row in pan]))
    endpoint_pan = endpoint.corrected_ratios(endpoint_model, pan)
    truth = np.asarray([row["truth_ratio"] for row in pan])
    ratio_results = json.loads((data / "pan-shot-final/ratio-results.json").read_text())["subjects"]
    original = np.asarray([ratio_results[row["subject"]]["predictions"]["Original Face Studio"] for row in pan])
    blended_pan = geometric_blend(original, direct_pan, chosen_blend)
    output["cohorts"]["pan-shot-final"] = {
        "subjects": len(pan), "face_studio_mape_percent": errors(original, truth),
        "endpoint_head_mape_percent": errors(endpoint_pan, truth),
        "direct_ratio_head_mape_percent": errors(direct_pan, truth),
        "frozen_blend_mape_percent": errors(blended_pan, truth),
        "distance_gated_mape_percent": errors(gated_pan, truth),
        "distance_gate_correction_subjects": int(np.sum(pan_distances <= gate_threshold)),
        "magnitude_gated_mape_percent": errors(magnitude_gated_pan, truth),
        "magnitude_gate_correction_subjects": int(np.sum(np.abs(pan_log_correction) <= magnitude_threshold)),
    }

    fresh_refs = json.loads((data / "pan-shot-fresh/reference-results.json").read_text())["subjects"]
    fresh_replay = json.loads((data / "pan-shot-fresh/face-studio-replay.json").read_text())["rows"]
    fresh_original = {str(row["subject"]): float(row["ratio"]) for row in fresh_replay}
    fresh_rows = []
    for subject, reference in fresh_refs.items():
        if reference.get("ratio") is None or subject not in fresh_original:
            continue
        try:
            row = yaw.yaw_base(data, "pan-shot-fresh", subject, detector, template, faces, uvs, anchors)
        except (ValueError, FileNotFoundError):
            continue
        fresh_rows.append((row, float(reference["ratio"]), fresh_original[subject], reference["ratio_interval"]))
    fresh_x = np.asarray([row["feature"] for row, _, _, _ in fresh_rows])
    fresh_truth = np.asarray([target for _, target, _, _ in fresh_rows])
    fresh_raw = np.asarray([row["raw"] for row, _, _, _ in fresh_rows])
    fresh_app = np.asarray([baseline for _, _, baseline, _ in fresh_rows])
    fresh_intervals = np.asarray([interval for _, _, _, interval in fresh_rows])
    fresh_log_correction = predict_ratio_head(direct_model, fresh_x)
    fresh_direct = fresh_raw * np.exp(fresh_log_correction)
    fresh_distances = np.asarray([feature_distance(row["feature"], features) for row, _, _, _ in fresh_rows])
    fresh_gated = np.where(fresh_distances <= gate_threshold, fresh_direct, fresh_raw)
    fresh_magnitude_gated = np.where(np.abs(fresh_log_correction) <= magnitude_threshold,
                                     fresh_direct, fresh_raw)
    fresh_endpoint = endpoint.corrected_ratios(endpoint_model, [row for row, _, _, _ in fresh_rows])
    fresh_blend = geometric_blend(fresh_app, fresh_direct, chosen_blend)
    output["cohorts"]["pan-shot-fresh"] = {
        "subjects": len(fresh_rows), "face_studio_mape_percent": errors(fresh_app, fresh_truth),
        "uvfacefusion_mape_percent": errors(fresh_raw, fresh_truth),
        "endpoint_head_mape_percent": errors(fresh_endpoint, fresh_truth),
        "direct_ratio_head_mape_percent": errors(fresh_direct, fresh_truth),
        "frozen_blend_mape_percent": errors(fresh_blend, fresh_truth),
        "distance_gated_mape_percent": errors(fresh_gated, fresh_truth),
        "distance_gate_correction_subjects": int(np.sum(fresh_distances <= gate_threshold)),
        "magnitude_gated_mape_percent": errors(fresh_magnitude_gated, fresh_truth),
        "magnitude_gate_correction_subjects": int(np.sum(np.abs(fresh_log_correction) <= magnitude_threshold)),
    }

    # Pool the two disjoint phone cohorts while preserving each scan's interval uncertainty.
    final_intervals = np.asarray([ratio_results[row["subject"]]["reference"]["ratio_interval"] for row in pan])
    all_intervals = np.vstack((final_intervals, fresh_intervals))
    all_app = np.r_[original, fresh_app]
    all_uv = np.r_[[row["raw"] for row in pan], fresh_raw]
    all_endpoint = np.r_[endpoint_pan, fresh_endpoint]
    all_direct = np.r_[direct_pan, fresh_direct]
    all_gated = np.r_[gated_pan, fresh_gated]
    all_magnitude_gated = np.r_[magnitude_gated_pan, fresh_magnitude_gated]
    all_blend = np.r_[blended_pan, fresh_blend]
    all_truth = np.r_[truth, fresh_truth]
    rng = np.random.default_rng(20261222)
    sampled = rng.uniform(all_intervals[:, 0], all_intervals[:, 1], size=(20000, len(all_intervals)))
    app_errors = np.abs(all_app[None, :] / sampled - 1.0) * 100.0
    uv_errors = np.abs(all_uv[None, :] / sampled - 1.0) * 100.0
    endpoint_errors = np.abs(all_endpoint[None, :] / sampled - 1.0) * 100.0
    direct_errors = np.abs(all_direct[None, :] / sampled - 1.0) * 100.0
    gated_errors = np.abs(all_gated[None, :] / sampled - 1.0) * 100.0
    magnitude_gated_errors = np.abs(all_magnitude_gated[None, :] / sampled - 1.0) * 100.0
    blend_errors = np.abs(all_blend[None, :] / sampled - 1.0) * 100.0
    direct_minus_app = direct_errors.mean(axis=1) - app_errors.mean(axis=1)
    direct_minus_uv = direct_errors.mean(axis=1) - uv_errors.mean(axis=1)
    gated_minus_app = gated_errors.mean(axis=1) - app_errors.mean(axis=1)
    magnitude_gated_minus_app = magnitude_gated_errors.mean(axis=1) - app_errors.mean(axis=1)
    blend_minus_app = blend_errors.mean(axis=1) - app_errors.mean(axis=1)
    subject_delta = np.abs(all_direct / all_truth - 1.0) * 100.0 - np.abs(all_app / all_truth - 1.0) * 100.0
    subject_rng = np.random.default_rng(20261231)
    subject_indices = subject_rng.integers(0, len(subject_delta), size=(20000, len(subject_delta)))
    subject_delta_boot = subject_delta[subject_indices].mean(axis=1)
    output["cohorts"]["combined-pan-shot"] = {
        "subjects": len(all_intervals), "face_studio_mape_percent": errors(all_app, all_truth),
        "uvfacefusion_mape_percent": errors(all_uv, all_truth),
        "endpoint_head_mape_percent": errors(all_endpoint, all_truth),
        "direct_ratio_head_mape_percent": errors(all_direct, all_truth),
        "frozen_blend_mape_percent": errors(all_blend, all_truth),
        "distance_gated_mape_percent": errors(all_gated, all_truth),
        "magnitude_gated_mape_percent": errors(all_magnitude_gated, all_truth),
        "reference_interval_direct_minus_face_studio_mean_pp": float(np.mean(direct_minus_app)),
        "reference_interval_direct_minus_face_studio_ci95_pp": [float(np.quantile(direct_minus_app, .025)), float(np.quantile(direct_minus_app, .975))],
        "reference_interval_direct_minus_uvfacefusion_mean_pp": float(np.mean(direct_minus_uv)),
        "reference_interval_direct_minus_uvfacefusion_ci95_pp": [float(np.quantile(direct_minus_uv, .025)), float(np.quantile(direct_minus_uv, .975))],
        "reference_interval_blend_minus_face_studio_mean_pp": float(np.mean(blend_minus_app)),
        "reference_interval_blend_minus_face_studio_ci95_pp": [float(np.quantile(blend_minus_app, .025)), float(np.quantile(blend_minus_app, .975))],
        "reference_interval_gate_minus_face_studio_mean_pp": float(np.mean(gated_minus_app)),
        "reference_interval_gate_minus_face_studio_ci95_pp": [float(np.quantile(gated_minus_app, .025)), float(np.quantile(gated_minus_app, .975))],
        "reference_interval_magnitude_gate_minus_face_studio_mean_pp": float(np.mean(magnitude_gated_minus_app)),
        "reference_interval_magnitude_gate_minus_face_studio_ci95_pp": [float(np.quantile(magnitude_gated_minus_app, .025)), float(np.quantile(magnitude_gated_minus_app, .975))],
        "subject_bootstrap_direct_minus_face_studio_mean_pp": float(np.mean(subject_delta)),
        "subject_bootstrap_direct_minus_face_studio_ci95_pp": [float(np.quantile(subject_delta_boot, .025)), float(np.quantile(subject_delta_boot, .975))],
        "subject_bootstrap_direct_wins": int(np.sum(subject_delta < 0)),
        "subject_rows": [
            {"dataset": row["dataset"], "subject": str(row["subject"]),
             "truth_ratio_midpoint": float(all_truth[index]),
             "reference_interval": [float(value) for value in all_intervals[index]],
             "face_studio_ratio": float(all_app[index]),
             "uvfacefusion_ratio": float(all_uv[index]),
             "direct_ratio_head_ratio": float(all_direct[index]),
             "face_studio_error_percent": float(abs(all_app[index] / all_truth[index] - 1) * 100),
             "direct_ratio_head_error_percent": float(abs(all_direct[index] / all_truth[index] - 1) * 100)}
            for index, row in enumerate(pan + [entry[0] for entry in fresh_rows])
        ],
    }

    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    for dataset, key in (("stirling-public", "stirling_public"), ("cafca-sample", "cafca_synthetic")):
        rows = []
        for subject, entry in cross[key].items():
            try:
                row = yaw.yaw_base(data, dataset, subject, detector, template, faces, uvs, anchors)
            except (ValueError, FileNotFoundError):
                continue
            rows.append((row, float(entry["reference"]["measurements"][2])))
        raw = np.asarray([row["raw"] for row, _ in rows])
        truth = np.asarray([target for _, target in rows])
        x = np.asarray([row["feature"] for row, _ in rows])
        direct = raw * np.exp(predict_ratio_head(direct_model, x))
        geometric = endpoint.corrected_ratios(endpoint_model, [row for row, _ in rows])
        output["cohorts"][dataset] = {
            "subjects": len(rows), "uvfacefusion_mape_percent": errors(raw, truth),
            "endpoint_head_mape_percent": errors(geometric, truth),
            "direct_ratio_head_mape_percent": errors(direct, truth),
        }

    # Same-input AST-Face test checks whether real-scan supervision transfers back
    # to the stronger synthetic benchmark used for the official model comparison.
    ast_truth, _, _, _ = reference_definitions(data)
    ast_replay = {str(row["subject"]): float(row["ratio"])
                  for row in json.loads((data / "ast-face-five-photo-ratio-replay.json").read_text())["rows"]
                  if "ratio" in row}
    ast_manifest = json.loads((data / "ast-face-five-photo-ratio-baseline.json").read_text())["rows"]
    ast_run = data / "dense-benchmark/uvfacefusion/all/subjects"
    ast_rows = []
    for manifest_row in ast_manifest:
        subject = int(manifest_row["subject"])
        frames = [cv2.imread(str(data / "ratio-original-frames" / str(subject) / f"{view}.png"))
                  for view in range(5)]
        row = yaw.yaw_feature_case(
            frames, ast_run / str(subject), detector, template, faces, uvs, anchors, "ast-face", subject
        )
        ast_rows.append((row, float(ast_truth[subject]), ast_replay.get(str(subject))))
    ast_x = np.asarray([row["feature"] for row, _, _ in ast_rows])
    ast_raw = np.asarray([row["raw"] for row, _, _ in ast_rows])
    ast_log_correction = predict_ratio_head(direct_model, ast_x)
    ast_prediction = ast_raw * np.exp(ast_log_correction)
    ast_distances = np.asarray([feature_distance(feature, features) for feature in ast_x])
    ast_gated = np.where(ast_distances <= gate_threshold, ast_prediction, ast_raw)
    ast_magnitude_gated = np.where(np.abs(ast_log_correction) <= magnitude_threshold, ast_prediction, ast_raw)
    ast_reference = np.asarray([target for _, target, _ in ast_rows])
    paired = np.asarray([app is not None for _, _, app in ast_rows])
    ast_app = np.asarray([app for _, _, app in ast_rows if app is not None])
    ast_app_truth = ast_reference[paired]
    direct_err = np.abs(ast_prediction / ast_reference - 1.0) * 100.0
    ast_gated_error = np.abs(ast_gated / ast_reference - 1.0) * 100.0
    ast_magnitude_gated_error = np.abs(ast_magnitude_gated / ast_reference - 1.0) * 100.0
    uv_err = np.abs(ast_raw / ast_reference - 1.0) * 100.0
    app_err = np.abs(ast_app / ast_app_truth - 1.0) * 100.0
    rng = np.random.default_rng(20261222)
    def paired_ci(delta):
        draws = rng.choice(delta, size=(20000, len(delta)), replace=True).mean(axis=1)
        return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]
    ast_output = {
        "subjects": len(ast_rows), "face_studio_matched_subjects": int(paired.sum()),
        "uvfacefusion_mape_percent": errors(ast_raw, ast_reference),
        "direct_ratio_head_mape_percent": errors(ast_prediction, ast_reference),
        "distance_gated_mape_percent": errors(ast_gated, ast_reference),
        "distance_gate_correction_subjects": int(np.sum(ast_distances <= gate_threshold)),
        "magnitude_gated_mape_percent": errors(ast_magnitude_gated, ast_reference),
        "magnitude_gate_correction_subjects": int(np.sum(np.abs(ast_log_correction) <= magnitude_threshold)),
        "face_studio_mape_percent": errors(ast_app, ast_app_truth),
        "direct_minus_uvfacefusion_mean_pp": float(np.mean(direct_err - uv_err)),
        "direct_minus_uvfacefusion_ci95_pp": paired_ci(direct_err - uv_err),
        "direct_minus_face_studio_mean_pp": float(np.mean(direct_err[paired] - app_err)),
        "direct_minus_face_studio_ci95_pp": paired_ci(direct_err[paired] - app_err),
        "gated_minus_uvfacefusion_mean_pp": float(np.mean(ast_gated_error - uv_err)),
        "gated_minus_uvfacefusion_ci95_pp": paired_ci(ast_gated_error - uv_err),
        "magnitude_gated_minus_uvfacefusion_mean_pp": float(np.mean(ast_magnitude_gated_error - uv_err)),
        "magnitude_gated_minus_uvfacefusion_ci95_pp": paired_ci(ast_magnitude_gated_error - uv_err),
    }
    output["cohorts"]["ast-face"] = ast_output

    # Nested group-fold fit tests the same direct head when trained in-domain.
    folds = json.loads((data / "ratio-comparison-exact/results.json").read_text())["folds"]
    ast_by_subject = {int(row[0]["subject"]): (row[0], row[1], row[2]) for row in ast_rows}
    fold_sets = [{int(subject) for subject in fold} for fold in folds]
    nested_predictions = {}
    fold_calibrated_predictions = {}
    nested_lambdas = []
    for outer_index, outer_test in enumerate(fold_sets):
        outer_train = sorted(set(ast_by_subject) - outer_test)
        inner_scores = {}
        for lam in lambdas:
            inner_errors = []
            for inner_index, inner_test_all in enumerate(fold_sets):
                if inner_index == outer_index:
                    continue
                inner_test = sorted(set(outer_train) & inner_test_all)
                inner_train = sorted(set(outer_train) - set(inner_test))
                if not inner_test or not inner_train:
                    continue
                inner_x = np.asarray([ast_by_subject[subject][0]["feature"] for subject in inner_train])
                inner_y = np.log(np.asarray([ast_by_subject[subject][1] / ast_by_subject[subject][0]["raw"]
                                             for subject in inner_train]))
                inner_model = fit_ratio_head(inner_x, inner_y, lam)
                validation_x = np.asarray([ast_by_subject[subject][0]["feature"] for subject in inner_test])
                validation_raw = np.asarray([ast_by_subject[subject][0]["raw"] for subject in inner_test])
                validation_truth = np.asarray([ast_by_subject[subject][1] for subject in inner_test])
                validation_prediction = validation_raw * np.exp(predict_ratio_head(inner_model, validation_x))
                inner_errors.extend((np.abs(validation_prediction / validation_truth - 1.0) * 100.0).tolist())
            inner_scores[lam] = float(np.mean(inner_errors))
        fold_lambda = min(lambdas, key=lambda lam: inner_scores[lam])
        nested_lambdas.append(float(fold_lambda))
        train_x = np.asarray([ast_by_subject[subject][0]["feature"] for subject in outer_train])
        train_y = np.log(np.asarray([ast_by_subject[subject][1] / ast_by_subject[subject][0]["raw"]
                                     for subject in outer_train]))
        model = fit_ratio_head(train_x, train_y, fold_lambda)
        fold_multiplier = float(np.exp(np.median(np.log(np.asarray([ast_by_subject[subject][1] /
                                                                    ast_by_subject[subject][0]["raw"]
                                                                    for subject in outer_train])))))
        test_subjects = sorted(outer_test & set(ast_by_subject))
        test_x = np.asarray([ast_by_subject[subject][0]["feature"] for subject in test_subjects])
        test_raw = np.asarray([ast_by_subject[subject][0]["raw"] for subject in test_subjects])
        for subject, prediction in zip(test_subjects, test_raw * np.exp(predict_ratio_head(model, test_x)), strict=True):
            nested_predictions[subject] = float(prediction)
        for subject in test_subjects:
            fold_calibrated_predictions[subject] = float(ast_by_subject[subject][0]["raw"] * fold_multiplier)
    nested_subjects = sorted(nested_predictions)
    nested_truth = np.asarray([ast_by_subject[subject][1] for subject in nested_subjects])
    nested_raw = np.asarray([ast_by_subject[subject][0]["raw"] for subject in nested_subjects])
    nested_direct = np.asarray([nested_predictions[subject] for subject in nested_subjects])
    nested_calibrated = np.asarray([fold_calibrated_predictions[subject] for subject in nested_subjects])
    nested_app_mask = np.asarray([ast_by_subject[subject][2] is not None for subject in nested_subjects])
    nested_app = np.asarray([ast_by_subject[subject][2] for subject in nested_subjects if ast_by_subject[subject][2] is not None])
    nested_app_truth = nested_truth[nested_app_mask]
    nested_direct_error = np.abs(nested_direct / nested_truth - 1.0) * 100.0
    nested_calibrated_error = np.abs(nested_calibrated / nested_truth - 1.0) * 100.0
    nested_raw_error = np.abs(nested_raw / nested_truth - 1.0) * 100.0
    nested_app_error = np.abs(nested_app / nested_app_truth - 1.0) * 100.0
    output["cohorts"]["ast-face-nested"] = {
        "subjects": len(nested_subjects), "face_studio_matched_subjects": int(nested_app_mask.sum()),
        "outer_fold_lambdas": nested_lambdas,
        "uvfacefusion_mape_percent": errors(nested_raw, nested_truth),
        "fold_calibrated_uvfacefusion_mape_percent": errors(nested_calibrated, nested_truth),
        "direct_ratio_head_mape_percent": errors(nested_direct, nested_truth),
        "face_studio_mape_percent": errors(nested_app, nested_app_truth),
        "direct_minus_uvfacefusion_mean_pp": float(np.mean(nested_direct_error - nested_raw_error)),
        "direct_minus_uvfacefusion_ci95_pp": paired_ci(nested_direct_error - nested_raw_error),
        "direct_minus_fold_calibrated_uvfacefusion_mean_pp": float(np.mean(nested_direct_error - nested_calibrated_error)),
        "direct_minus_fold_calibrated_uvfacefusion_ci95_pp": paired_ci(nested_direct_error - nested_calibrated_error),
        "direct_minus_face_studio_mean_pp": float(np.mean(nested_direct_error[nested_app_mask] - nested_app_error)),
        "direct_minus_face_studio_ci95_pp": paired_ci(nested_direct_error[nested_app_mask] - nested_app_error),
        "rows": [{"subject": subject, "truth": float(ast_by_subject[subject][1]),
                  "uvfacefusion": float(ast_by_subject[subject][0]["raw"]),
                  "fold_calibrated_uvfacefusion": float(fold_calibrated_predictions[subject]),
                  "direct_ratio_head": float(nested_predictions[subject]),
                  "face_studio": ast_by_subject[subject][2]}
                 for subject in nested_subjects],
    }

    destination = data / "endpoint-direct-ratio-head.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-only", action="store_true",
                        help="Print only the fitted direct-ratio model parameters without writing benchmark output")
    args = parser.parse_args()
    main(model_only=args.model_only)
