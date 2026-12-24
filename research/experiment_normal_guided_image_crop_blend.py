"""Test whether five-view image crops improve the normal-guided alar estimate.

The crop model predicts a log ratio residual over UVFaceFusion. Subject-folded
predictions select the residual strength and are compared with the existing
normal-calibration/UV blend before any validation scan is scored.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from score_realdenseface_shape_correction_surface import similarity_transform


DATA = Path("research-data")
BASE = DATA / "skullptor-normal-estimator"
TRAIN_REPORT = BASE / "normal-guided-mesh-train-finalproj-area.json"
VALIDATION_REPORT = BASE / "normal-guided-mesh-validation-finalproj-area.json"
TRAIN_CROPS = DATA / "realdenseface-av256-train" / "face-studio-production-crop-model.json"
VALIDATION_CROPS = DATA / "realdenseface-av256-validation" / "face-studio-production-crop-model.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
FS = DATA / "realdenseface-face-studio-meshes.json"
OUT = BASE / "normal-guided-image-crop-blend.json"
MESH_DIR = BASE / "normal-guided-image-crop-meshes"
LAMBDAS = (10., 100., 1000., 10000., 100000.)
ALPHAS = np.linspace(0., 1., 21)
SIGMA_IOD = .5
NORMAL_BLEND = .3


def ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .015)
    z = (x - mean) / scale
    bias = float(y.mean())
    dual = np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y - bias)
    return mean, scale, z.T @ dual, bias


def ridge_predict(model, x: np.ndarray) -> np.ndarray:
    mean, scale, weights, bias = model
    return bias + ((x - mean) / scale) @ weights


def folds_for(n: int, count: int = 5):
    return np.arange(n) % count


def select_lambda(x: np.ndarray, target: np.ndarray, folds: np.ndarray) -> tuple[float, dict]:
    scores = {}
    for penalty in LAMBDAS:
        errors = []
        for fold in np.unique(folds):
            fit = folds != fold
            hold = folds == fold
            model = ridge_fit(x[fit], target[fit], penalty)
            errors.extend(np.abs(ridge_predict(model, x[hold]) - target[hold]).tolist())
        scores[penalty] = float(np.mean(errors))
    selected = min(LAMBDAS, key=lambda value: (scores[value], value))
    return selected, {str(k): v for k, v in scores.items()}


def paired_ci(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta, (50000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusBaseline": float(delta.mean()),
            "ci95": [float(v) for v in np.quantile(samples, [.025, .975])],
            "candidateBetter": int((delta < 0).sum())}


def eye_locked_local_shift(base: np.ndarray, desired_ratio: float, sigma_iod: float) -> np.ndarray:
    """Apply an RBF field matching alar displacements while fixing both eye anchors."""
    points = np.asarray(base, dtype=np.float64).reshape(468, 3).copy()
    alar_left, alar_right, eye_left, eye_right = alar.ANCHORS
    width = np.linalg.norm(points[alar_left] - points[alar_right])
    eye = np.linalg.norm(points[eye_left] - points[eye_right])
    axis = (points[alar_left] - points[alar_right]) / max(width, 1e-9)
    delta = desired_ratio * eye - width
    sigma = max(sigma_iod * eye, 1e-8)
    anchors = points[alar.ANCHORS]
    distances2 = np.sum((anchors[:, None, :] - anchors[None, :, :]) ** 2, axis=2)
    kernel = np.exp(-.5 * distances2 / sigma ** 2)
    constraints = np.asarray([.5 * delta, -.5 * delta, 0., 0.])
    coefficients = np.linalg.solve(kernel, constraints)
    vertex_distances2 = np.sum((points[:, None, :] - anchors[None, :, :]) ** 2, axis=2)
    field = np.exp(-.5 * vertex_distances2 / sigma ** 2) @ coefficients
    return points + field[:, None] * axis


def crop_map(path: Path) -> dict[int, np.ndarray]:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return {int(row["subject"]): np.asarray(row["imageCropFeatures"], dtype=np.float64)
            for row in rows if len(row.get("imageCropFeatures", [])) == 640}


def main() -> None:
    train = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))["rows"]
    validation = json.loads(VALIDATION_REPORT.read_text(encoding="utf-8"))["rows"]
    fs = json.loads(FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    train_crops, validation_crops = crop_map(TRAIN_CROPS), crop_map(VALIDATION_CROPS)
    train = [row for row in train if int(row["subject"]) in train_crops]
    tx = np.stack([train_crops[int(row["subject"])] for row in train])
    has_validation_crop = np.asarray([int(row["subject"]) in validation_crops for row in validation])
    vx = np.stack([validation_crops.get(int(row["subject"]), np.zeros(tx.shape[1])) for row in validation])
    normal_x = np.asarray([row["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for row in train])
    normal_vx = np.asarray([row["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for row in validation])
    uv = np.asarray([row["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for row in train])
    uv_v = np.asarray([row["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for row in validation])
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]
    train_targets = {int(r["subject"]): r for r in target_data["train"]["rows"]}
    validation_targets = {int(r["subject"]): r for r in target_data["validation"]["rows"]}
    y = np.asarray([train_targets[int(row["subject"])]["referenceRatio"] for row in train])
    vy = np.asarray([validation_targets[int(row["subject"])]["referenceRatio"] for row in validation])

    folds = folds_for(len(train))
    normal_oof = np.zeros(len(train))
    crop_oof_log_residual = np.zeros(len(train))
    fold_lambdas, inner_scores = [], []
    target_log_residual = np.log(y / uv)
    for fold in np.unique(folds):
        fit, hold = folds != fold, folds == fold
        normal_model = alar.fit_linear(normal_x[fit], y[fit])
        normal_oof[hold] = alar.predict_linear(normal_model, normal_x[hold])
        inner_folds = folds_for(int(fit.sum()))
        penalty, scores = select_lambda(tx[fit], target_log_residual[fit], inner_folds)
        crop_model = ridge_fit(tx[fit], target_log_residual[fit], penalty)
        crop_oof_log_residual[hold] = ridge_predict(crop_model, tx[hold])
        fold_lambdas.append(float(penalty))
        inner_scores.append(scores)

    base_oof = NORMAL_BLEND * normal_oof + (1. - NORMAL_BLEND) * uv
    train_base_meshes = [np.asarray(row["normalGuidedPositionsMm"], dtype=np.float64) for row in train]
    base_oof_actual = np.asarray([alar.ratio(eye_locked_local_shift(mesh, float(base_oof[i]), SIGMA_IOD))
                                  for i, mesh in enumerate(train_base_meshes)])
    alpha_scores = {}
    for alpha in ALPHAS:
        desired = base_oof * np.exp(alpha * crop_oof_log_residual)
        warped = [eye_locked_local_shift(train_base_meshes[i], float(desired[i]), SIGMA_IOD)
                  for i in range(len(train))]
        quality = [alar.mesh_quality(train_base_meshes[i], warped[i], faces)
                   for i in range(len(train))]
        safe = not any(any(item.values()) for item in quality)
        actual = np.asarray([alar.ratio(mesh) for mesh in warped])
        alpha_scores[float(alpha)] = float(np.mean(np.abs(actual / y - 1) * 100)) if safe else float("inf")
    selected_alpha = min(ALPHAS, key=lambda alpha: (alpha_scores[float(alpha)], alpha))
    train_desired = base_oof * np.exp(selected_alpha * crop_oof_log_residual)
    train_oof = np.asarray([alar.ratio(eye_locked_local_shift(train_base_meshes[i], float(train_desired[i]), SIGMA_IOD))
                            for i in range(len(train))])

    normal_model = alar.fit_linear(normal_x, y)
    full_lambda, full_lambda_scores = select_lambda(tx, target_log_residual, folds)
    crop_model = ridge_fit(tx, target_log_residual, full_lambda)
    normal_v = alar.predict_linear(normal_model, normal_vx)
    base_v = NORMAL_BLEND * normal_v + (1. - NORMAL_BLEND) * uv_v
    crop_v_log_residual = ridge_predict(crop_model, vx)
    # No crop evidence means abstain from the learned residual for that subject.
    crop_v_log_residual[~has_validation_crop] = 0.
    adjusted_v = base_v * np.exp(selected_alpha * crop_v_log_residual)
    base_oof_ape = np.abs(base_oof_actual / y - 1) * 100
    candidate_oof_ape = np.abs(train_oof / y - 1) * 100
    validation_ape = None  # filled from the actual corrected mesh vertices below
    uv_validation_ape = np.abs(uv_v / vy - 1) * 100

    candidates = {int(row["subject"]): eye_locked_local_shift(np.asarray(row["normalGuidedPositionsMm"]),
                                                         float(adjusted_v[i]), SIGMA_IOD)
                  for i, row in enumerate(validation)}
    candidate_actual_ratio = np.asarray([alar.ratio(candidates[int(row["subject"])]) for row in validation])
    base_actual_ratio = np.asarray([
        alar.ratio(eye_locked_local_shift(np.asarray(row["normalGuidedPositionsMm"]), float(base_v[i]), SIGMA_IOD))
        for i, row in enumerate(validation)])
    validation_ape = np.abs(candidate_actual_ratio / vy - 1) * 100
    baseline_validation_ape = np.abs(base_actual_ratio / vy - 1) * 100
    surfaces = alar.load_surfaces(validation, validation_targets, faces,
                                  np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64))
    surface_rows = alar.score_surfaces(validation, candidates, faces, surfaces)
    baseline_surface_rows = alar.score_surfaces(
        validation,
        {int(row["subject"]): eye_locked_local_shift(np.asarray(row["normalGuidedPositionsMm"]),
             float(NORMAL_BLEND * normal_v[i] + (1. - NORMAL_BLEND) * uv_v[i]), SIGMA_IOD)
         for i, row in enumerate(validation)}, faces, surfaces)
    candidate_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in surface_rows])
    base_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in baseline_surface_rows])
    candidate_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in surface_rows])
    base_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in baseline_surface_rows])

    old = json.loads((BASE / "normal-guided-local-alar-correction.json").read_text(encoding="utf-8"))["validation"]
    old_by_subject = {int(r["subject"]): r for r in old["rows"]}
    old_surface_by_subject = {int(r["subject"]): r for r in old["surfaceRows"]}
    measurement_keys = ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")
    candidate_measurements, previous_measurements, target_measurements = [], [], []
    result_rows = []
    for i, row in enumerate(validation):
        subject = int(row["subject"])
        candidate = candidates[subject]
        base = eye_locked_local_shift(np.asarray(row["normalGuidedPositionsMm"]), float(base_v[i]), SIGMA_IOD)
        target_row = validation_targets[subject]
        canonical = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        anchor_target = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = similarity_transform(canonical[alar.ANCHORS], anchor_target)
        canonical_candidate = (candidate - translation) @ rotation.T / scale
        candidate_measurement = alar.measurements(canonical_candidate)
        candidate_measurements.append(candidate_measurement)
        previous_measurements.append(old_by_subject[subject]["candidateMeasurements"])
        target_measurements.append(row["mapped_scan_measurements"])
        quality = alar.mesh_quality(np.asarray(row["normalGuidedPositionsMm"]), candidate, faces)
        MESH_DIR.mkdir(parents=True, exist_ok=True)
        write_ply(MESH_DIR / f"realdenseface-validation-{subject:03d}.ply",
                  SimpleNamespace(vertices=candidate, triangles=faces))
        result_rows.append({"subject": subject, "baseRatio": float(base_actual_ratio[i]),
                            "cropResidualLog": float(crop_v_log_residual[i]),
                            "candidateRatio": float(candidate_actual_ratio[i]),
                            "referenceRatio": float(vy[i]),
                            "baseApePercent": float(baseline_validation_ape[i]),
                            "uvApePercent": float(uv_validation_ape[i]),
                            "candidateApePercent": float(validation_ape[i]),
                            "candidateMeasurements": candidate_measurement,
                            "previousHybridMeasurements": old_by_subject[subject]["candidateMeasurements"],
                            "targetMeasurements": row["mapped_scan_measurements"],
                            "quality": quality})
    prior_actual_ratio = np.asarray([
        old_by_subject[int(r["subject"])]["candidateMeasurements"]["noseWidthOverInnerCanthal"]
        for r in validation])
    prior_alar = np.abs(prior_actual_ratio / vy - 1) * 100
    candidate_mae = {key: np.asarray([abs(candidate_measurements[i][key] - target_measurements[i][key])
                                      for i in range(len(validation))]) for key in measurement_keys}
    previous_mae = {key: np.asarray([abs(previous_measurements[i][key] - target_measurements[i][key])
                                     for i in range(len(validation))]) for key in measurement_keys}
    previous_whole = np.asarray([old_surface_by_subject[int(row["subject"])]
                                 ["wholeSurface"]["mean_mm"] for row in validation])
    previous_region = np.asarray([old_surface_by_subject[int(row["subject"])]
                                  ["faceRegionSurface"]["mean_mm"] for row in validation])
    result = {
        "method": "subject-folded ridge on five-view crop features predicts a log ratio residual over UVFaceFusion; a four-anchor RBF warp moves the alar points to the target ratio and fixes both inner-canthal points",
        "trainingSubjects": len(train), "validationSubjects": len(validation),
        "selection": {"normalBlendWeight": NORMAL_BLEND, "normalCalibration": "five subject folds",
                      "cropLambdaCandidates": list(LAMBDAS), "outerFoldCropLambdas": fold_lambdas,
                      "fullFitLambda": full_lambda, "fullFitInnerMaeScores": full_lambda_scores,
                      "selectedCropResidualFraction": float(selected_alpha),
                      "validationSubjectsWithCropFeatures": int(has_validation_crop.sum()),
                      "selectedBy": "minimum five-fold subject-held-out ratio MAPE over the predeclared alpha grid"},
        "trainingOofRatioMapePercent": {"normalUvBaseline": float(base_oof_ape.mean()),
                                        "imageCropAugmented": float(candidate_oof_ape.mean()),
                                        "alphaScores": {str(k): v for k, v in alpha_scores.items()}},
        "validation": {"baseRatioMapePercent": float(baseline_validation_ape.mean()),
                       "uvFaceFusionRatioMapePercent": float(uv_validation_ape.mean()),
                       "candidateRatioMapePercent": float(validation_ape.mean()),
                       "previousHybridActualMeshRatioMapePercent": float(prior_alar.mean()),
                       "candidateMinusBasePp": paired_ci(validation_ape, baseline_validation_ape, 20280201),
                       "candidateMinusUvFaceFusionPp": paired_ci(validation_ape, uv_validation_ape, 20280202),
                       "candidateMinusPreviousHybridPp": paired_ci(validation_ape, prior_alar, 20280203),
                       "wholeSurfaceBaseMeanMm": float(base_whole.mean()),
                       "wholeSurfaceCandidateMeanMm": float(candidate_whole.mean()),
                       "wholeSurfaceCandidateMinusBase": paired_ci(candidate_whole, base_whole, 20280204),
                       "faceRegionBaseMeanMm": float(base_region.mean()),
                       "faceRegionCandidateMeanMm": float(candidate_region.mean()),
                       "faceRegionCandidateMinusBase": paired_ci(candidate_region, base_region, 20280205),
                       "previousHybridWholeSurfaceMeanMm": float(previous_whole.mean()),
                       "candidateMinusPreviousHybridWholeSurface": paired_ci(candidate_whole, previous_whole, 20280206),
                       "previousHybridFaceRegionMeanMm": float(previous_region.mean()),
                       "candidateMinusPreviousHybridFaceRegion": paired_ci(candidate_region, previous_region, 20280207),
                       "nasalMeasurementMaeMm": {key: float(candidate_mae[key].mean()) for key in measurement_keys},
                       "nasalMeasurementMaeCandidateMinusPreviousHybrid": {
                           key: paired_ci(candidate_mae[key], previous_mae[key], 20280210 + i)
                           for i, key in enumerate(measurement_keys)},
                       "meshQualityTotals": {key: int(sum(row["quality"][key] for row in result_rows))
                                             for key in result_rows[0]["quality"]},
                       "rows": result_rows, "surfaceRows": surface_rows},
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "trainRatioMape": result["trainingOofRatioMapePercent"],
                      "validation": {k: v for k, v in result["validation"].items()
                                     if not isinstance(v, (dict, list))}}, indent=2))


if __name__ == "__main__":
    main()
