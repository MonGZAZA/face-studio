"""Evaluate a ratio correction from exact Face Studio MediaPipe/fusion features."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from score_contour_fresh_v2 import triangulate


LAMBDA_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
BASE_TRAINING_SETS = ("multiface-holdout", "multiface-expansion",
                      "multiface-fresh-v1", "multiface-fresh-v2")
SUPPLEMENTARY_TRAINING_SETS = ("stirling-public", "cafca-sample")


def fit(x, y, lam):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    penalty = np.diag(np.r_[0.0, np.full(x.shape[1], lam)])
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return mean, scale, beta


def predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def feature_distance(feature, training_features):
    mean = training_features.mean(axis=0)
    scale = training_features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return float(np.sqrt(np.mean(((feature - mean) / scale) ** 2)))


def mape(prediction, truth):
    return float(np.mean(np.abs(np.asarray(prediction) / np.asarray(truth) - 1.0) * 100.0))


def load_replay(data, dataset):
    rows = json.loads((data / dataset / "face-studio-production-app-native.json").read_text())["rows"]
    output = {}
    for row in rows:
        estimate = row.get("estimates", {}).get("Five views, scan settings")
        features = row.get("fusionFeatures", [])
        if estimate and estimate.get("ratio") is not None and len(features) == 41:
            output[str(row["subject"])] = {
                "ratio": float(estimate["ratio"]), "fusionFeatures": features,
                "correctedRatio": estimate.get("correctedRatio"),
            }
    return output


def training_truths(data):
    cross = json.loads((data / "cross-dataset-ratios.json").read_text())
    truths = {}
    for dataset, table_name in (("multiface-holdout", "multiface_heldout_cameras"),
                                ("multiface-expansion", "multiface_expansion_cameras")):
        table = cross[table_name]
        for subject, row in table.items():
            truths[(dataset, str(subject))] = float(row["reference"]["measurements"][2])

    for dataset in ("multiface-fresh-v1", "multiface-fresh-v2"):
        root = data / dataset
        manifest = json.loads((root / "input-manifest.json").read_text())
        marks = json.loads((root / "reference-marks.json").read_text())
        for item in manifest["rows"]:
            subject = str(item["subject"])
            annotation_marks = [marks[item["identity"]][row["camera"]]
                                for row in item["annotation_photos"]]
            points = triangulate(item["annotation_photos"], annotation_marks)
            ratio = np.linalg.norm(points[0] - points[1]) / np.linalg.norm(points[2] - points[3])
            truths[(dataset, subject)] = float(ratio)
    for dataset, table_name in (("stirling-public", "stirling_public"),
                                ("cafca-sample", "cafca_synthetic")):
        for subject, row in cross[table_name].items():
            truths[(dataset, str(subject))] = float(row["reference"]["measurements"][2])
    return truths


def pan_truths(data):
    output = {}
    for dataset, path in (("pan-shot-final", data / "pan-shot-final/ratio-results.json"),
                          ("pan-shot-fresh", data / "pan-shot-fresh/reference-results.json")):
        subjects = json.loads(path.read_text())["subjects"]
        for subject, row in subjects.items():
            reference = row.get("reference", row)
            if reference.get("ratio") is None or reference.get("ratio_interval") is None:
                continue
            output[(dataset, str(subject))] = {
                "truth": float(reference["ratio"]),
                "interval": [float(value) for value in reference["ratio_interval"]],
            }
    return output


def interval_compare(corrected, app, intervals, truth):
    rng = np.random.default_rng(20261222)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(50000, len(truth)))
    delta = (np.abs(corrected[None, :] / sampled - 1) -
             np.abs(app[None, :] / sampled - 1)) * 100
    midpoint_delta = (np.abs(corrected / truth - 1) - np.abs(app / truth - 1)) * 100
    subject_rng = np.random.default_rng(20261223)
    indices = subject_rng.integers(0, len(truth), size=(50000, len(truth)))
    subject_boot = midpoint_delta[indices].mean(axis=1)
    return {"mean_delta_pp": float(delta.mean()),
            "reference_interval_ci95_pp": [float(np.quantile(delta.mean(axis=1), .025)),
                                            float(np.quantile(delta.mean(axis=1), .975))],
            "midpoint_subject_bootstrap_ci95_pp": [float(np.quantile(subject_boot, .025)),
                                                    float(np.quantile(subject_boot, .975))],
            "subjects_corrected_better_at_midpoint": int(np.sum(
                np.abs(corrected / truth - 1) < np.abs(app / truth - 1))),
            "subjects": int(len(truth))}


def main(root=Path("research-data"), export_ts=None, include_supplementary=False):
    data = Path(root)
    training_sets = BASE_TRAINING_SETS + (SUPPLEMENTARY_TRAINING_SETS if include_supplementary else ())
    truths = training_truths(data)
    train_rows = []
    for dataset in training_sets:
        for subject, row in load_replay(data, dataset).items():
            truth = truths.get((dataset, subject))
            if truth is not None:
                train_rows.append({"dataset": dataset, "subject": subject,
                                   "features": row["fusionFeatures"],
                                   "app": float(row["ratio"]), "truth": truth})
    if len(train_rows) < 4:
        raise ValueError(f"Only {len(train_rows)} valid labeled app training subjects")
    x = np.asarray([row["features"] for row in train_rows], dtype=float)
    app_train = np.asarray([row["app"] for row in train_rows])
    y = np.log(np.asarray([row["truth"] for row in train_rows]) / app_train)

    cv = {}
    for lam in LAMBDA_GRID:
        predictions = np.empty(len(train_rows))
        for held in range(len(train_rows)):
            keep = np.arange(len(train_rows)) != held
            model = fit(x[keep], y[keep], lam)
            predictions[held] = app_train[held] * np.exp(predict(model, x[held:held + 1])[0])
        cv[str(lam)] = mape(predictions, np.asarray([row["truth"] for row in train_rows]))
    selected = min(LAMBDA_GRID, key=lambda lam: (cv[str(lam)], lam))
    oof = np.empty(len(train_rows))
    oof_distance = np.empty(len(train_rows))
    for held in range(len(train_rows)):
        keep = np.arange(len(train_rows)) != held
        model = fit(x[keep], y[keep], selected)
        oof[held] = app_train[held] * np.exp(predict(model, x[held:held + 1])[0])
        oof_distance[held] = feature_distance(x[held], x[keep])
    oof_magnitude = np.abs(np.log(oof / app_train))
    distance_thresholds = sorted({0.0, *oof_distance.tolist(), float("inf")})
    magnitude_thresholds = sorted({0.0, *oof_magnitude.tolist(), float("inf")})
    distance_gate_scores = {
        str(threshold): mape(np.where(oof_distance <= threshold, oof, app_train),
                             np.asarray([row["truth"] for row in train_rows]))
        for threshold in distance_thresholds
    }
    magnitude_gate_scores = {
        str(threshold): mape(np.where(oof_magnitude <= threshold, oof, app_train),
                             np.asarray([row["truth"] for row in train_rows]))
        for threshold in magnitude_thresholds
    }
    distance_threshold = min(distance_thresholds,
                             key=lambda value: (distance_gate_scores[str(value)], value))
    magnitude_threshold = min(magnitude_thresholds,
                              key=lambda value: (magnitude_gate_scores[str(value)], value))
    model = fit(x, y, selected)
    if export_ts is not None:
        mean, scale, beta = model
        source = ("/** Research-only ridge correction trained on exact Face Studio MediaPipe/fusion features. */\n"
                  "export const appNativeRatioCorrectionModel = {\n"
                  f"  trainingSubjects: {len(train_rows)},\n"
                  f"  ridgeLambda: {float(selected)},\n"
                  f"  featureMean: {json.dumps(mean.tolist())},\n"
                  f"  featureScale: {json.dumps(scale.tolist())},\n"
                  f"  weightsWithIntercept: {json.dumps(beta.tolist())},\n"
                  "} as const;\n")
        Path(export_ts).write_text(source, encoding="utf-8")

    phone_truth = pan_truths(data)
    phone_rows = []
    for dataset in ("pan-shot-final", "pan-shot-fresh"):
        for subject, row in load_replay(data, dataset).items():
            reference = phone_truth.get((dataset, subject))
            if reference is not None:
                phone_rows.append({"dataset": dataset, "subject": subject,
                                   "features": row["fusionFeatures"], "app": float(row["ratio"]),
                                   "correctedRatio": row["correctedRatio"],
                                   **reference})
    if not phone_rows:
        raise ValueError("No eligible Pan Shot subjects have app features and reference ratios")
    phone_x = np.asarray([row["features"] for row in phone_rows], dtype=float)
    phone_app = np.asarray([row["app"] for row in phone_rows])
    phone_truth_values = np.asarray([row["truth"] for row in phone_rows])
    phone_pred = phone_app * np.exp(predict(model, phone_x))
    phone_ts = np.asarray([row["correctedRatio"] for row in phone_rows], dtype=float)
    phone_log_correction = predict(model, phone_x)
    phone_distance = np.asarray([feature_distance(feature, x) for feature in phone_x])
    distance_gated = np.where(phone_distance <= distance_threshold, phone_pred, phone_app)
    magnitude_gated = np.where(np.abs(phone_log_correction) <= magnitude_threshold, phone_pred, phone_app)
    scalar_oof = np.empty(len(train_rows))
    for held in range(len(train_rows)):
        keep = np.arange(len(train_rows)) != held
        scalar_oof[held] = app_train[held] * np.exp(float(y[keep].mean()))
    scalar_phone = phone_app * np.exp(float(y.mean()))
    phone_intervals = np.asarray([row["interval"] for row in phone_rows])

    output = {
        "protocol": "Ridge on Face Studio MediaPipe per-view nose/inner-eye residuals after Face Studio fusion; subject-disjoint leave-one-out selects lambda on Multiface; Pan Shot remains held out.",
        "feature_definition": "log(Face Studio ratio) plus five views sorted by fused yaw, each containing x/y residual for alar-right, alar-left, inner-eye-right, inner-eye-left, normalized by the MediaPipe face-landmark bounding-box span",
        "training_subjects": len(train_rows),
        "training_sets": {name: sum(row["dataset"] == name for row in train_rows) for name in training_sets},
        "training_app_oof_mape_percent": mape(app_train, np.asarray([row["truth"] for row in train_rows])),
        "training_correction_oof_mape_percent": mape(oof, np.asarray([row["truth"] for row in train_rows])),
        "training_scalar_bias_oof_mape_percent": mape(scalar_oof, np.asarray([row["truth"] for row in train_rows])),
        "training_selected_lambda": float(selected), "training_cv_mape_percent": cv,
        "training_only_gates": {
            "feature_distance_threshold": float(distance_threshold),
            "feature_distance_oof_mape_percent": distance_gate_scores[str(distance_threshold)],
            "correction_magnitude_threshold": float(magnitude_threshold),
            "correction_magnitude_oof_mape_percent": magnitude_gate_scores[str(magnitude_threshold)],
        },
        "phone_subjects": len(phone_rows),
        "phone_app_mape_percent": mape(phone_app, phone_truth_values),
        "phone_corrected_mape_percent": mape(phone_pred, phone_truth_values),
        "phone_scalar_bias_mape_percent": mape(scalar_phone, phone_truth_values),
        "typescript_corrected_mape_percent": mape(phone_ts, phone_truth_values),
        "typescript_python_max_abs_ratio_difference": float(np.max(np.abs(phone_ts - phone_pred))),
        "phone_feature_distance_gated_mape_percent": mape(distance_gated, phone_truth_values),
        "phone_correction_magnitude_gated_mape_percent": mape(magnitude_gated, phone_truth_values),
        "phone_distance_gate_corrected_subjects": int(np.sum(phone_distance <= distance_threshold)),
        "phone_magnitude_gate_corrected_subjects": int(np.sum(np.abs(phone_log_correction) <= magnitude_threshold)),
        "phone_interval_comparison": interval_compare(phone_pred, phone_app, phone_intervals, phone_truth_values),
        "phone_capture_sets": {name: {
            "subjects": sum(row["dataset"] == name for row in phone_rows),
            "app_mape_percent": mape(np.asarray([r["app"] for r in phone_rows if r["dataset"] == name]),
                                     np.asarray([r["truth"] for r in phone_rows if r["dataset"] == name])),
            "corrected_mape_percent": mape(phone_pred[np.asarray([r["dataset"] == name for r in phone_rows])],
                                            np.asarray([r["truth"] for r in phone_rows if r["dataset"] == name])),
        } for name in ("pan-shot-final", "pan-shot-fresh")},
        "phone_predictions": [{"dataset": row["dataset"], "subject": row["subject"],
                               "app": row["app"], "corrected": float(phone_pred[index]),
                               "truth": row["truth"]}
                              for index, row in enumerate(phone_rows)],
        "training_predictions": [{"dataset": row["dataset"], "subject": row["subject"],
                                  "app": row["app"], "corrected_oof": float(oof[index]),
                                  "truth": row["truth"]}
                                 for index, row in enumerate(train_rows)],
    }
    if export_ts is not None:
        print(json.dumps({"exported_model": str(export_ts), "training_subjects": len(train_rows),
                          "selected_lambda": float(selected),
                          "training_oof_mape_percent": output["training_correction_oof_mape_percent"],
                          "phone_mape_percent": output["phone_corrected_mape_percent"]}, indent=2))
    else:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-ts", type=Path,
                        help="Write the fitted research model as a TypeScript source module")
    parser.add_argument("--include-supplementary", action="store_true",
                        help="Include Stirling and CAFCA in training; Pan Shot remains held out")
    args = parser.parse_args()
    main(export_ts=args.export_ts, include_supplementary=args.include_supplementary)
