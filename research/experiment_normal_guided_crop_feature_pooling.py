"""Compare raw and view-pooled crop features for alar residual prediction."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment_normal_guided_image_crop_blend as exp
import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply


OUT = exp.BASE / "normal-guided-crop-feature-pooling.json"
MESH_DIR = exp.BASE / "normal-guided-crop-feature-pooling-meshes"


def variants(matrix: np.ndarray) -> dict[str, np.ndarray]:
    views = matrix.reshape(len(matrix), 5, 4, 32)
    mean = views.mean(axis=1).reshape(len(matrix), -1)
    mean_std = np.concatenate((mean, views.std(axis=1).reshape(len(matrix), -1)), axis=1)
    return {"raw_640": matrix, "view_mean_128": mean, "view_mean_std_256": mean_std}


def evaluate_variant(name, tx, vx, train, validation, normal_oof, normal_val, uv, uv_val, y, vy, faces,
                     train_targets, validation_targets, validation_crop_mask):
    folds = exp.folds_for(len(train))
    log_residual = np.log(y / uv)
    crop_oof = np.zeros(len(train))
    lambdas = []
    for fold in np.unique(folds):
        fit, hold = folds != fold, folds == fold
        penalty, _ = exp.select_lambda(tx[fit], log_residual[fit], exp.folds_for(int(fit.sum())))
        model = exp.ridge_fit(tx[fit], log_residual[fit], penalty)
        crop_oof[hold] = exp.ridge_predict(model, tx[hold])
        lambdas.append(float(penalty))

    base_oof = exp.NORMAL_BLEND * normal_oof + (1. - exp.NORMAL_BLEND) * uv
    train_meshes = [np.asarray(row["normalGuidedPositionsMm"], dtype=np.float64) for row in train]
    base_actual = np.asarray([alar.ratio(exp.eye_locked_local_shift(mesh, float(base_oof[i]), exp.SIGMA_IOD))
                              for i, mesh in enumerate(train_meshes)])
    alpha_scores = {}
    for alpha in exp.ALPHAS:
        desired = base_oof * np.exp(alpha * crop_oof)
        actual = np.asarray([alar.ratio(exp.eye_locked_local_shift(train_meshes[i], float(desired[i]), exp.SIGMA_IOD))
                             for i in range(len(train))])
        safe = all(not any(alar.mesh_quality(train_meshes[i], exp.eye_locked_local_shift(
                            train_meshes[i], float(desired[i]), exp.SIGMA_IOD), faces).values())
                   for i in range(len(train)))
        alpha_scores[float(alpha)] = float(np.mean(np.abs(actual / y - 1) * 100)) if safe else float("inf")
    alpha = min(exp.ALPHAS, key=lambda value: (alpha_scores[float(value)], value))
    candidate_oof = base_oof * np.exp(alpha * crop_oof)
    candidate_oof_actual = np.asarray([
        alar.ratio(exp.eye_locked_local_shift(train_meshes[i], float(candidate_oof[i]), exp.SIGMA_IOD))
        for i in range(len(train))])

    full_lambda, lambda_scores = exp.select_lambda(tx, log_residual, folds)
    model = exp.ridge_fit(tx, log_residual, full_lambda)
    crop_val = exp.ridge_predict(model, vx)
    crop_val[~validation_crop_mask] = 0.
    base_val = exp.NORMAL_BLEND * normal_val + (1. - exp.NORMAL_BLEND) * uv_val
    desired_val = base_val * np.exp(alpha * crop_val)
    candidates = {int(row["subject"]): exp.eye_locked_local_shift(
                    np.asarray(row["normalGuidedPositionsMm"]), float(desired_val[i]), exp.SIGMA_IOD)
                  for i, row in enumerate(validation)}
    actual_val = np.asarray([alar.ratio(candidates[int(row["subject"])]) for row in validation])
    val_ape = np.abs(actual_val / vy - 1) * 100
    base_val_actual = np.asarray([alar.ratio(exp.eye_locked_local_shift(
        np.asarray(row["normalGuidedPositionsMm"]), float(base_val[i]), exp.SIGMA_IOD))
        for i, row in enumerate(validation)])
    base_val_ape = np.abs(base_val_actual / vy - 1) * 100

    surfaces = alar.load_surfaces(validation, validation_targets, faces,
                                  np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64))
    surface_rows = alar.score_surfaces(validation, candidates, faces, surfaces)
    base_surface_rows = alar.score_surfaces(validation,
        {int(row["subject"]): exp.eye_locked_local_shift(np.asarray(row["normalGuidedPositionsMm"]),
          float(base_val[i]), exp.SIGMA_IOD) for i, row in enumerate(validation)}, faces, surfaces)
    whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in surface_rows])
    base_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in base_surface_rows])
    region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in surface_rows])
    base_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in base_surface_rows])
    quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    for row in validation:
        q = alar.mesh_quality(np.asarray(row["normalGuidedPositionsMm"]), candidates[int(row["subject"])], faces)
        for key in quality:
            quality[key] += q[key]
    return {
        "featureDimension": int(tx.shape[1]), "outerFoldLambdas": lambdas,
        "fullFitLambda": float(full_lambda), "fullFitLambdaScores": lambda_scores,
        "selectedResidualFraction": float(alpha), "alphaScoresActualMeshRatioMape": {str(k): v for k, v in alpha_scores.items()},
        "trainingOofMapeBase": float(np.mean(np.abs(base_actual / y - 1) * 100)),
        "trainingOofMapeCandidate": float(np.mean(np.abs(candidate_oof_actual / y - 1) * 100)),
        "validationMapeBase": float(base_val_ape.mean()), "validationMapeCandidate": float(val_ape.mean()),
        "validationMapeMinusBase": exp.paired_ci(val_ape, base_val_ape, 20280231),
        "wholeSurfaceBaseMeanMm": float(base_whole.mean()), "wholeSurfaceCandidateMeanMm": float(whole.mean()),
        "wholeSurfaceMinusBase": exp.paired_ci(whole, base_whole, 20280232),
        "faceRegionBaseMeanMm": float(base_region.mean()), "faceRegionCandidateMeanMm": float(region.mean()),
        "faceRegionMinusBase": exp.paired_ci(region, base_region, 20280233),
        "quality": quality, "subjects": [int(row["subject"]) for row in validation],
        "candidateRatios": actual_val.tolist(), "candidateMeshes": candidates,
        "candidateSurfaceRows": surface_rows,
    }


def main() -> None:
    train = json.loads(exp.TRAIN_REPORT.read_text(encoding="utf-8"))["rows"]
    validation = json.loads(exp.VALIDATION_REPORT.read_text(encoding="utf-8"))["rows"]
    train_raw, validation_raw = exp.crop_map(exp.TRAIN_CROPS), exp.crop_map(exp.VALIDATION_CROPS)
    train = [r for r in train if int(r["subject"]) in train_raw]
    train_variants = variants(np.stack([train_raw[int(r["subject"])] for r in train]))
    val_mask = np.asarray([int(r["subject"]) in validation_raw for r in validation])
    validation_values = np.stack([validation_raw.get(int(r["subject"]), np.zeros(640)) for r in validation])
    val_variants = variants(validation_values)
    normal_x = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in train])
    normal_vx = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in validation])
    uv = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in train])
    uv_val = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in validation])
    target_data = json.loads(exp.TARGETS.read_text(encoding="utf-8"))["datasets"]
    train_targets = {int(r["subject"]): r for r in target_data["train"]["rows"]}
    validation_targets = {int(r["subject"]): r for r in target_data["validation"]["rows"]}
    y = np.asarray([train_targets[int(r["subject"])]["referenceRatio"] for r in train])
    vy = np.asarray([validation_targets[int(r["subject"])]["referenceRatio"] for r in validation])
    folds = exp.folds_for(len(train))
    normal_oof = np.zeros(len(train))
    for fold in np.unique(folds):
        fit, hold = folds != fold, folds == fold
        model = alar.fit_linear(normal_x[fit], y[fit])
        normal_oof[hold] = alar.predict_linear(model, normal_x[hold])
    normal_model = alar.fit_linear(normal_x, y)
    normal_val = alar.predict_linear(normal_model, normal_vx)
    fs = json.loads(exp.FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)

    results = {}
    for name, tx in train_variants.items():
        results[name] = evaluate_variant(name, tx, val_variants[name], train, validation, normal_oof,
            normal_val, uv, uv_val, y, vy, faces, train_targets, validation_targets, val_mask)
    selected = min(results, key=lambda name: (results[name]["trainingOofMapeCandidate"], name))
    selected_result = results[selected]
    previous = json.loads((exp.BASE / "normal-guided-local-alar-correction.json").read_text(encoding="utf-8"))["validation"]
    previous_rows = {int(row["subject"]): row for row in previous["rows"]}
    previous_surfaces = {int(row["subject"]): row for row in previous["surfaceRows"]}
    for result in results.values():
        predicted = np.asarray(result["candidateRatios"])
        previous_ratio = np.asarray([previous_rows[subject]["candidateMeasurements"]["noseWidthOverInnerCanthal"]
                                     for subject in result["subjects"]])
        previous_ape = np.abs(previous_ratio / vy - 1) * 100
        uv_ape = np.abs(uv_val / vy - 1) * 100
        candidate_ape = np.abs(predicted / vy - 1) * 100
        old_whole = np.asarray([previous_surfaces[subject]["wholeSurface"]["mean_mm"]
                                for subject in result["subjects"]])
        old_region = np.asarray([previous_surfaces[subject]["faceRegionSurface"]["mean_mm"]
                                 for subject in result["subjects"]])
        current_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in result["candidateSurfaceRows"]])
        current_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in result["candidateSurfaceRows"]])
        result["validationMapeUVFaceFusion"] = float(uv_ape.mean())
        result["validationMapePreviousHybridActual"] = float(previous_ape.mean())
        result["validationMapeMinusUVFaceFusion"] = exp.paired_ci(candidate_ape, uv_ape, 20280241)
        result["validationMapeMinusPreviousHybrid"] = exp.paired_ci(candidate_ape, previous_ape, 20280242)
        result["wholeSurfacePreviousHybridMeanMm"] = float(old_whole.mean())
        result["wholeSurfaceMinusPreviousHybrid"] = exp.paired_ci(current_whole, old_whole, 20280243)
        result["faceRegionPreviousHybridMeanMm"] = float(old_region.mean())
        result["faceRegionMinusPreviousHybrid"] = exp.paired_ci(current_region, old_region, 20280244)
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for subject, mesh in selected_result["candidateMeshes"].items():
        write_ply(MESH_DIR / f"realdenseface-validation-{int(subject):03d}.ply",
                  SimpleNamespace(vertices=mesh, triangles=faces))
    output = {"protocol": "Feature representation and residual strength selected by train-only subject-folded ratio MAPE; validation scans are held out and scored for each predeclared pooling variant",
              "trainingSubjects": len(train), "validationSubjects": len(validation),
              "validationSubjectsWithCrops": int(val_mask.sum()), "selectedFeatureRepresentation": selected,
              "variants": {name: {k: v for k, v in result.items() if k not in ("candidateMeshes", "candidateSurfaceRows")}
                           for name, result in results.items()}}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
        "scores": {name: {key: result[key] for key in ("trainingOofMapeBase", "trainingOofMapeCandidate",
                   "validationMapeBase", "validationMapeCandidate", "validationMapeMinusBase",
                   "validationMapePreviousHybridActual", "validationMapeMinusPreviousHybrid",
                   "validationMapeUVFaceFusion", "validationMapeMinusUVFaceFusion",
                   "wholeSurfaceMinusPreviousHybrid", "faceRegionMinusPreviousHybrid", "quality")}
                   for name, result in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
