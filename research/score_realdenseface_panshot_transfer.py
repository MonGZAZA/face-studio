"""Test scan pretraining plus one phone capture set on the other phone set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


LAMBDAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def fit(features, targets, weights, lam):
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.c_[np.ones(len(features)), (features - mean) / scale]
    root_w = np.sqrt(np.asarray(weights))[:, None]
    penalty = np.diag([0.0] + [lam] * features.shape[1])
    beta = np.linalg.solve((design * root_w).T @ (design * root_w) + penalty,
                          (design * root_w).T @ (targets[:, None] * root_w))
    return mean, scale, beta[:, 0]


def predict(model, features, raw):
    mean, scale, beta = model
    design = np.c_[np.ones(len(features)), (features - mean) / scale]
    return raw * np.exp(design @ beta)


def balanced_weights(scan_count, phone_count):
    return np.r_[np.full(scan_count, 0.5 / scan_count),
                 np.full(phone_count, 0.5 / phone_count)]


def select_phone_lambda(scan_x, scan_y, phone_x, phone_y, phone_raw):
    scores = {}
    for lam in LAMBDAS:
        predictions = []
        for held in range(len(phone_x)):
            keep = [index for index in range(len(phone_x)) if index != held]
            fit_x = np.concatenate((scan_x, phone_x[keep]))
            fit_y = np.r_[scan_y, phone_y[keep]]
            weights = balanced_weights(len(scan_x), len(keep))
            model = fit(fit_x, fit_y, weights, lam)
            predictions.append(predict(model, phone_x[held:held + 1], phone_raw[held:held + 1])[0])
        truth = phone_raw * np.exp(phone_y)
        scores[str(lam)] = float(np.mean(np.abs(np.asarray(predictions) / truth - 1) * 100))
    chosen = min(LAMBDAS, key=lambda lam: (scores[str(lam)], lam))
    return chosen, scores


def phone_oof_predictions(scan_x, scan_y, phone_x, phone_y, phone_raw, lam):
    predictions = np.zeros(len(phone_x))
    for held in range(len(phone_x)):
        keep = [index for index in range(len(phone_x)) if index != held]
        fit_x = np.concatenate((scan_x, phone_x[keep]))
        fit_y = np.r_[scan_y, phone_y[keep]]
        model = fit(fit_x, fit_y, balanced_weights(len(scan_x), len(keep)), lam)
        predictions[held] = predict(model, phone_x[held:held + 1], phone_raw[held:held + 1])[0]
    return predictions


def geometric_blend(app, adapted, weight):
    return np.exp((1.0 - weight) * np.log(np.maximum(app, 1e-8)) +
                  weight * np.log(np.maximum(adapted, 1e-8)))


def select_intercept_shrinkage(scan_model, phone_x, phone_y, phone_raw):
    """Select a scalar domain-bias correction using source-capture LOSO only."""
    base_correction = np.log(predict(scan_model, phone_x, phone_raw) / phone_raw)
    residual = phone_y - base_correction
    candidates = np.linspace(0.0, 1.5, 31)
    scores = {}
    for strength in candidates:
        predictions = []
        for held in range(len(phone_x)):
            keep = np.arange(len(phone_x)) != held
            offset = float(np.mean(residual[keep])) * strength
            predictions.append(phone_raw[held] * np.exp(base_correction[held] + offset))
        truth = phone_raw * np.exp(phone_y)
        scores[f"{strength:.2f}"] = float(np.mean(np.abs(np.asarray(predictions) / truth - 1) * 100))
    chosen = min(candidates, key=lambda strength: (scores[f"{strength:.2f}"], strength))
    return float(chosen), scores


def low_shot_intercept_curve(scan_model, source_x, source_y, source_raw,
                             target_x, target_raw, target_truth, target_app, strength,
                             repeats=2000):
    """Estimate held-capture performance as the number of labeled phone calibrators grows."""
    source_base = predict(scan_model, source_x, source_raw)
    residual = source_y - np.log(source_base / source_raw)
    target_base = predict(scan_model, target_x, target_raw)
    rng = np.random.default_rng(20261222)
    target_app_mape = float(np.mean(np.abs(target_app / target_truth - 1) * 100))
    rows = []
    for count in range(1, len(residual) + 1):
        scores = np.empty(repeats, dtype=float)
        for repeat in range(repeats):
            chosen = rng.choice(len(residual), size=count, replace=False)
            offset = strength * float(residual[chosen].mean())
            prediction = target_base * np.exp(offset)
            scores[repeat] = float(np.mean(np.abs(prediction / target_truth - 1) * 100))
        rows.append({"labeled_phone_subjects": count,
                     "median_mape_percent": float(np.median(scores)),
                     "mape_5th_to_95th_percent": [float(np.quantile(scores, .05)),
                                                   float(np.quantile(scores, .95))],
                     "fraction_of_calibrations_beating_face_studio": float(np.mean(scores < target_app_mape))})
    return {"face_studio_mape_percent": target_app_mape, "calibration_counts": rows}


def interval_compare(prediction, app, raw, intervals, truth):
    rng = np.random.default_rng(20261231)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(50000, len(truth)))
    model_error = np.abs(prediction[None, :] / sampled - 1) * 100
    app_error = np.abs(app[None, :] / sampled - 1) * 100
    raw_error = np.abs(raw[None, :] / sampled - 1) * 100
    app_delta = (model_error - app_error).mean(axis=1)
    raw_delta = (model_error - raw_error).mean(axis=1)
    paired_subject_delta = (np.abs(prediction / truth - 1) - np.abs(app / truth - 1)) * 100
    bootstrap_indices = rng.integers(0, len(truth), size=(50000, len(truth)))
    subject_bootstrap = paired_subject_delta[bootstrap_indices].mean(axis=1)
    return {
        "model_mape_percent": float(np.mean(np.abs(prediction / truth - 1) * 100)),
        "face_studio_mape_percent": float(np.mean(np.abs(app / truth - 1) * 100)),
        "raw_uvfacefusion_mape_percent": float(np.mean(np.abs(raw / truth - 1) * 100)),
        "model_minus_face_studio_interval_mean_pp": float(app_delta.mean()),
        "model_minus_face_studio_interval_ci95_pp": [float(np.quantile(app_delta, .025)),
                                                      float(np.quantile(app_delta, .975))],
        "model_minus_face_studio_subject_bootstrap_ci95_pp": [
            float(np.quantile(subject_bootstrap, .025)), float(np.quantile(subject_bootstrap, .975))],
        "subjects_model_beats_face_studio": int(np.sum(paired_subject_delta < 0)),
        "subjects_compared": int(len(truth)),
        "model_minus_raw_interval_mean_pp": float(raw_delta.mean()),
        "model_minus_raw_interval_ci95_pp": [float(np.quantile(raw_delta, .025)),
                                              float(np.quantile(raw_delta, .975))],
    }


def main(root=Path("research-data"), save_output=True, compact=False,
         output_name="realdenseface-panshot-cross-capture-adaptation.json"):
    data = Path(root)
    caches = sorted(data.glob("realdenseface-243-train-pan-transfer-features-*.npz"),
                    key=lambda path: path.stat().st_mtime)
    if not caches:
        raise FileNotFoundError("Run score_realdenseface_243_train.py --save-feature-cache first")
    with np.load(caches[-1], allow_pickle=False) as archive:
        scan_x = archive["train_x"].copy()
        scan_raw = archive["train_raw"].copy()
        scan_truth = archive["train_truth"].copy()
        scan_y = np.log(scan_truth / scan_raw)
        pan_x, pan_y = archive["pan_x"].copy(), np.log(archive["pan_truth"] / archive["pan_raw"])
        pan_raw, pan_truth = archive["pan_raw"].copy(), archive["pan_truth"].copy()
        pan_app = archive["pan_app"].copy()
        pan_subject = archive["pan_subject"].astype(str)
        pan_dataset = archive["pan_dataset"].astype(str)

    interval_map = {}
    for dataset, path in (("pan-shot-final", data / "pan-shot-final/ratio-results.json"),
                          ("pan-shot-fresh", data / "pan-shot-fresh/reference-results.json")):
        refs = json.loads(path.read_text(encoding="utf-8"))["subjects"]
        for subject, row in refs.items():
            reference = row.get("reference", row)
            if reference.get("ratio_interval") is not None:
                interval_map[(dataset, str(subject))] = reference["ratio_interval"]
    intervals = np.asarray([interval_map[(dataset, subject)]
                            for dataset, subject in zip(pan_dataset, pan_subject, strict=True)])

    scan_scores = {}
    folds = np.array_split(np.random.default_rng(20261230).permutation(len(scan_x)), 5)
    for lam in LAMBDAS:
        predictions = np.zeros(len(scan_x))
        for test_ids in folds:
            train_ids = np.asarray([index for index in range(len(scan_x)) if index not in set(test_ids)])
            model = fit(scan_x[train_ids], scan_y[train_ids], np.ones(len(train_ids)), lam)
            predictions[test_ids] = predict(model, scan_x[test_ids], scan_raw[test_ids])
        scan_scores[str(lam)] = float(np.mean(np.abs(predictions / scan_truth - 1) * 100))
    scan_lambda = min(LAMBDAS, key=lambda lam: (scan_scores[str(lam)], lam))
    scan_model = fit(scan_x, scan_y, np.ones(len(scan_x)), scan_lambda)
    scan_predictions = predict(scan_model, pan_x, pan_raw)

    cross = {}
    for source, target in (("pan-shot-final", "pan-shot-fresh"), ("pan-shot-fresh", "pan-shot-final")):
        source_ids = np.flatnonzero(pan_dataset == source)
        target_ids = np.flatnonzero(pan_dataset == target)
        chosen, scores = select_phone_lambda(scan_x, scan_y, pan_x[source_ids], pan_y[source_ids],
                                             pan_raw[source_ids])
        source_oof = phone_oof_predictions(scan_x, scan_y, pan_x[source_ids], pan_y[source_ids],
                                           pan_raw[source_ids], chosen)
        source_truth = pan_truth[source_ids]
        source_app = pan_app[source_ids]
        blend_weights = np.linspace(0.0, 1.0, 21)
        blend_scores = {f"{weight:.2f}": float(np.mean(np.abs(
            geometric_blend(source_app, source_oof, weight) / source_truth - 1) * 100))
            for weight in blend_weights}
        blend_weight = min(blend_weights, key=lambda weight: (blend_scores[f"{weight:.2f}"], weight))
        fit_x = np.concatenate((scan_x, pan_x[source_ids]))
        fit_y = np.r_[scan_y, pan_y[source_ids]]
        model = fit(fit_x, fit_y, balanced_weights(len(scan_x), len(source_ids)), chosen)
        adapted = predict(model, pan_x[target_ids], pan_raw[target_ids])
        blended = geometric_blend(pan_app[target_ids], adapted, blend_weight)
        intercept_strength, intercept_scores = select_intercept_shrinkage(
            scan_model, pan_x[source_ids], pan_y[source_ids], pan_raw[source_ids])
        target_base = predict(scan_model, pan_x[target_ids], pan_raw[target_ids])
        source_residual = pan_y[source_ids] - np.log(
            predict(scan_model, pan_x[source_ids], pan_raw[source_ids]) / pan_raw[source_ids])
        intercept_adapted = target_base * np.exp(intercept_strength * float(source_residual.mean()))
        low_shot = low_shot_intercept_curve(
            scan_model, pan_x[source_ids], pan_y[source_ids], pan_raw[source_ids],
            pan_x[target_ids], pan_raw[target_ids], pan_truth[target_ids],
            pan_app[target_ids], intercept_strength)
        cross[f"{source}_to_{target}"] = {
            "scan_training_subjects": int(len(scan_x)), "phone_adaptation_subjects": int(len(source_ids)),
            "held_out_phone_subjects": int(len(target_ids)), "selected_lambda": float(chosen),
            "source_capture_loso_lambda_scores_percent": scores,
            "source_capture_oof_adapted_mape_percent": float(np.mean(np.abs(source_oof / source_truth - 1) * 100)),
            "selected_face_studio_blend_weight": float(blend_weight),
            "source_capture_oof_blend_scores_percent": blend_scores,
            "adapted_scan_plus_phone": interval_compare(adapted, pan_app[target_ids], pan_raw[target_ids],
                                                         intervals[target_ids], pan_truth[target_ids]),
            "face_studio_adaptive_blend": interval_compare(blended, pan_app[target_ids], pan_raw[target_ids],
                                                            intervals[target_ids], pan_truth[target_ids]),
            "scan_head_with_phone_intercept": interval_compare(
                intercept_adapted, pan_app[target_ids], pan_raw[target_ids],
                intervals[target_ids], pan_truth[target_ids]),
            "selected_phone_intercept_strength": intercept_strength,
            "source_capture_loso_intercept_scores_percent": intercept_scores,
            "low_shot_phone_intercept_transfer": low_shot,
            "scan_only_direct_head": interval_compare(scan_predictions[target_ids], pan_app[target_ids],
                                                       pan_raw[target_ids], intervals[target_ids], pan_truth[target_ids]),
            "rows": [{"subject": str(pan_subject[index]), "prediction": float(adapted[position]),
                      "face_studio": float(pan_app[index]), "raw_uvfacefusion": float(pan_raw[index]),
                      "truth": float(pan_truth[index])}
                     for position, index in enumerate(target_ids)],
        }

    output = {
        "protocol": "RealDenseFace scan-supervised direct log-ratio head, balanced with labels from one Pan Shot capture set; lambda selected by LOSO only within that source phone set; evaluation on the other capture set.",
        "feature_cache": caches[-1].name, "scan_training_subjects": int(len(scan_x)),
        "phone_capture_subjects": {name: int(np.sum(pan_dataset == name))
                                   for name in ("pan-shot-final", "pan-shot-fresh")},
        "scan_only_selected_lambda": float(scan_lambda), "scan_only_subject_5fold_mape_percent": scan_scores,
        "cross_capture_transfer": cross,
        "caveats": ["Pan Shot has only two small capture sets; the transfer test is preliminary.",
                    "RealDenseFace and Pan Shot references use different acquisition protocols.",
                    "Scan-only and adapted controls use direct ratio heads; compare them within this experiment, not as replacements for the endpoint MLP."]
    }
    destination = data / output_name
    if save_output:
        destination.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    if compact:
        summary = {key: {"selected_lambda": result["selected_lambda"],
                         "selected_face_studio_blend_weight": result["selected_face_studio_blend_weight"],
                         "adapted": result["adapted_scan_plus_phone"],
                         "blended": result["face_studio_adaptive_blend"],
                         "scan_head_with_phone_intercept": result["scan_head_with_phone_intercept"],
                         "selected_phone_intercept_strength": result["selected_phone_intercept_strength"],
                         "low_shot_phone_intercept_transfer": result["low_shot_phone_intercept_transfer"],
                         "scan_only": result["scan_only_direct_head"]}
                   for key, result in cross.items()}
        print(json.dumps({"scan_training_subjects": len(scan_x),
                          "scan_only_selected_lambda": float(scan_lambda),
                          "cross_capture_transfer": summary}, indent=2))
    else:
        print(json.dumps({"scan_only_selected_lambda": scan_lambda,
                          "cross_capture_transfer": {key: {name: value for name, value in result.items()
                                                            if name != "rows"}
                                                       for key, result in cross.items()}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout-only", action="store_true",
                        help="Print the comparison without replacing the saved preview output")
    parser.add_argument("--compact", action="store_true",
                        help="Print only the held-out MAPE and reference-interval comparison summary")
    parser.add_argument("--output-name", default="realdenseface-panshot-cross-capture-adaptation.json",
                        help="Output JSON filename; use a new name to preserve earlier previews")
    args = parser.parse_args()
    main(save_output=not args.stdout_only, compact=args.compact, output_name=args.output_name)
