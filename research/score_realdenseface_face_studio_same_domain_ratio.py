"""Train source-only ratio calibrators on RealDenseFace scans and test held-out subjects."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
RECORDS = DATA / "realdenseface-face-studio-all-ratios.json"
TRAIN_REF = DATA / "realdenseface-av256-train" / "reference-ratios.json"
VAL_REF = DATA / "realdenseface-av256-validation" / "reference-ratios.json"
PREVIOUS = DATA / "dense-benchmark" / "realdenseface-face-studio-ratio-comparison.json"
OUTPUT = DATA / "dense-benchmark" / "realdenseface-face-studio-same-domain-ratio.json"


def mape(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction / truth - 1)) * 100)


def fit_model(name: str, x: np.ndarray, y: np.ndarray, view: np.ndarray | None = None) -> dict:
    if name == "raw":
        return {"kind": "identity"}
    if name == "median_scale":
        return {"kind": name, "scale": float(np.exp(np.median(np.log(y / x))))}
    if name == "mean_log_scale":
        return {"kind": name, "scale": float(np.exp(np.mean(np.log(y / x))))}
    if name == "linear":
        slope, intercept = np.polyfit(x, y, 1)
        return {"kind": name, "slope": float(slope), "intercept": float(intercept)}
    if name == "log_linear":
        slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
        return {"kind": name, "slope": float(slope), "intercept": float(intercept)}
    if name.startswith(("view_ridge:", "component_ridge:", "combined_ridge:")):
        if view is None:
            raise ValueError("ridge features missing")
        penalty = float(name.split(":", 1)[1])
        mean = view.mean(axis=0)
        scale = view.std(axis=0)
        scale[scale < 1e-8] = 1
        z = (view - mean) / scale
        design = np.column_stack((np.ones(len(z)), z))
        regularizer = np.eye(design.shape[1]) * penalty
        regularizer[0, 0] = 0
        beta = np.linalg.solve(design.T @ design + regularizer, design.T @ np.log(y))
        return {"kind": "ridge", "penalty": penalty, "mean": mean.tolist(), "scale": scale.tolist(), "beta": beta.tolist()}
    raise ValueError(name)


def predict(model: dict, x: np.ndarray, view: np.ndarray | None = None) -> np.ndarray:
    kind = model["kind"]
    if kind == "identity":
        return x.copy()
    if kind in ("median_scale", "mean_log_scale"):
        return x * model["scale"]
    if kind == "linear":
        return model["intercept"] + model["slope"] * x
    if kind == "log_linear":
        return np.exp(model["intercept"] + model["slope"] * np.log(x))
    if kind == "ridge":
        if view is None:
            raise ValueError("ridge features missing")
        z = (view - np.asarray(model["mean"])) / np.asarray(model["scale"])
        return np.exp(np.column_stack((np.ones(len(z)), z)) @ np.asarray(model["beta"]))
    raise ValueError(kind)


def paired_ci(delta: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [.025, .975])]


def main() -> None:
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    train_gt = json.loads(TRAIN_REF.read_text(encoding="utf-8"))["subjects"]
    val_gt = json.loads(VAL_REF.read_text(encoding="utf-8"))["subjects"]
    train = records["train"]["rows"]
    valid = records["validation"]["rows"]
    train_ids = np.asarray([int(row["subject"]) for row in train])
    train_x = np.asarray([float(row["measurements"]["ratio"]) for row in train])
    train_ast_x = np.asarray([float(row["measurements"]["astRatioSelectedCorrection"]["ratio"]) for row in train])
    train_view = np.log(np.asarray([row["perViewRatios"] for row in train], dtype=float))
    train_geometry = np.log(np.asarray([[row["measurements"]["noseLengthOverInnerCanthal"],
                                         row["measurements"]["nasalHeightOverInnerCanthal"],
                                         row["measurements"]["noseDepthOverInnerCanthal"]] for row in train], dtype=float))
    train_features = {"view_ridge": train_view, "component_ridge": train_geometry,
                      "combined_ridge": np.column_stack((train_view, train_geometry))}
    train_y = np.asarray([float(train_gt[str(subject)]["ratio"]) for subject in train_ids])
    val_ids = np.asarray([int(row["subject"]) for row in valid])
    val_x = np.asarray([float(row["measurements"]["ratio"]) for row in valid])
    val_ast_x = np.asarray([float(row["measurements"]["astRatioSelectedCorrection"]["ratio"]) for row in valid])
    val_view = np.log(np.asarray([row["perViewRatios"] for row in valid], dtype=float))
    val_geometry = np.log(np.asarray([[row["measurements"]["noseLengthOverInnerCanthal"],
                                       row["measurements"]["nasalHeightOverInnerCanthal"],
                                       row["measurements"]["noseDepthOverInnerCanthal"]] for row in valid], dtype=float))
    val_features = {"view_ridge": val_view, "component_ridge": val_geometry,
                    "combined_ridge": np.column_stack((val_view, val_geometry))}
    val_y = np.asarray([float(val_gt[str(subject)]["ratio"]) for subject in val_ids])

    candidates = ("raw", "median_scale", "mean_log_scale", "linear", "log_linear",
                  *(f"{family}:{penalty}" for family in ("view_ridge", "component_ridge", "combined_ridge")
                    for penalty in ("0.01", "0.1", "1", "10", "100")))
    oof = {}
    for name in candidates:
        predictions = np.full(len(train), np.nan)
        for fold in range(5):
            train_mask = train_ids % 5 != fold
            valid_mask = train_ids % 5 == fold
            family = name.split(":", 1)[0] if "_ridge:" in name else None
            features = train_features[family] if family else None
            model = fit_model(name, train_x[train_mask], train_y[train_mask], features[train_mask] if features is not None else None)
            predictions[valid_mask] = predict(model, train_x[valid_mask], features[valid_mask] if features is not None else None)
        oof[name] = {"mapePercent": mape(predictions, train_y), "predictions": predictions}
    selected = min(candidates, key=lambda name: oof[name]["mapePercent"])
    selected_family = selected.split(":", 1)[0] if "_ridge:" in selected else None
    selected_train_features = train_features[selected_family] if selected_family else None
    selected_val_features = val_features[selected_family] if selected_family else None
    model = fit_model(selected, train_x, train_y, selected_train_features)
    calibrated = predict(model, val_x, selected_val_features)
    component_transfer = fit_model("component_ridge:1", train_x, train_y, train_geometry)
    validation_candidate_mape = {"raw": mape(val_x, val_y)}
    for name in candidates[1:]:
        family = name.split(":", 1)[0] if "_ridge:" in name else None
        feature_train = None if family is None else train_features[family]
        val_feature = None if family is None else val_features[family]
        fitted = fit_model(name, train_x, train_y, feature_train)
        validation_candidate_mape[name] = mape(predict(fitted, val_x, val_feature), val_y)
    ast_candidates = ("raw", "median_scale", "mean_log_scale", "linear", "log_linear")
    ast_oof = {}
    for name in ast_candidates:
        predictions = np.full(len(train), np.nan)
        for fold in range(5):
            train_mask = train_ids % 5 != fold
            valid_mask = train_ids % 5 == fold
            fitted = fit_model(name, train_ast_x[train_mask], train_y[train_mask])
            predictions[valid_mask] = predict(fitted, train_ast_x[valid_mask])
        ast_oof[name] = {"mapePercent": mape(predictions, train_y), "predictions": predictions}
    ast_selected = min(ast_candidates, key=lambda name: ast_oof[name]["mapePercent"])
    ast_model = fit_model(ast_selected, train_ast_x, train_y)
    ast_calibrated = predict(ast_model, val_ast_x)
    blend_weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    ast_oof_raw = train_ast_x
    ast_oof_cal = ast_oof[ast_selected]["predictions"]
    blend_cv = {weight: mape(np.exp((1 - weight) * np.log(ast_oof_raw) + weight * np.log(ast_oof_cal)), train_y)
                for weight in blend_weights}
    blend_weight = min(blend_weights, key=lambda weight: blend_cv[weight])
    ast_blend = np.exp((1 - blend_weight) * np.log(val_ast_x) + blend_weight * np.log(ast_calibrated))

    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    uv_by_id = {int(row["subject"]): float(row["predictedRatios"]["UVFaceFusion"]) for row in previous["rows"]}
    common = np.asarray([subject in uv_by_id for subject in val_ids])
    uv = np.asarray([uv_by_id[int(subject)] for subject in val_ids[common]])
    truth_common = val_y[common]
    calibrated_common = calibrated[common]
    uv_errors = np.abs(uv / truth_common - 1) * 100
    calibrated_errors = np.abs(calibrated_common / truth_common - 1) * 100
    delta = calibrated_errors - uv_errors
    validation = {"subjects": val_ids.tolist(), "n": int(len(val_ids)),
                  "rawFaceStudioMapePercent": mape(val_x, val_y),
                  "selectedCalibrator": selected, "calibratorParameters": {k: v for k, v in model.items() if k != "kind"},
                  "validationCandidateMapePercent": validation_candidate_mape,
                  "preselectedComponentTransferModel": component_transfer,
                  "calibratedFaceStudioMapePercent": mape(calibrated, val_y),
                  "uvFaceFusionMapePercent": mape(uv, truth_common),
                  "calibratedMinusUVFaceFusionMapeDeltaPp": float(delta.mean()),
                  "calibratedMinusUVFaceFusionPairedSubjectBootstrapCi95Pp": paired_ci(delta, 20261226),
                  "calibratedRatios": calibrated.tolist(),
                  "astShapeCorrectedRawMapePercent": mape(val_ast_x, val_y),
                  "astShapeCorrectedCalibrator": ast_selected,
                  "astShapeCorrectedTrainingCvMapePercent": {name: item["mapePercent"] for name, item in ast_oof.items()},
                  "astShapeCorrectedCalibratedMapePercent": mape(ast_calibrated, val_y),
                  "astShapeCorrectedCalibratedRatios": ast_calibrated.tolist(),
                  "astShapeBlendWeightSelectedByTrainingOof": blend_weight,
                  "astShapeBlendTrainingCvMapePercent": {str(weight): score for weight, score in blend_cv.items()},
                  "astShapeBlendValidationMapePercent": mape(ast_blend, val_y),
                  "astShapeBlendRatios": ast_blend.tolist()}
    output = {"dataset": "RealDenseFace-Ava256", "training": "official 243-subject registered-scan split; 232 with complete Face Studio five-view detection",
              "evaluation": "official 13-subject validation split; same exact five images as UVFaceFusion; 11 complete Face Studio intersections",
              "reference": "scan-derived alar and inner-eye anchors transferred through the public UV atlas; not clinical annotations",
              "features": "Face Studio five-view fused ratio; ridge candidates use five individual-view log ratios, nasal length/height/depth normalized by inner-canthal distance, or both feature groups",
              "selection": "choose identity, scalar, affine/log-affine, or standardized feature ridge calibrator by deterministic five-fold subject-held-out training MAPE; refit on all usable training subjects; separately repeat scalar/affine selection on AST-shape-corrected training ratios; no validation references used for selection",
              "trainingSubjects": len(train), "excludedTrainingSubjects": records["train"]["excludedSubjects"],
              "trainingCvMapePercent": {name: row["mapePercent"] for name, row in oof.items()},
              "selectedModel": selected, "validation": validation,
              "limitations": ["This calibration changes the reported ratio only; the 3D mesh remains the uncalibrated Face Studio mesh.",
                              "Only 11 validation subjects have all five views detected.",
                              "Scan-derived UV-atlas ratio marks are not manual clinical annotations."]}
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("trainingSubjects", "excludedTrainingSubjects", "trainingCvMapePercent", "selectedModel", "validation")}, indent=2))


if __name__ == "__main__":
    main()
