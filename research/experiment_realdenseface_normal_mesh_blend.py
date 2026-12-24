"""Train-select a geometry blend of scratch-normal and DINO-normal meshes."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment_normal_guided_crop_feature_pooling as pooling
import experiment_normal_guided_image_crop_blend as exp
import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply


BASE = exp.BASE
SCRATCH_TRAIN = BASE / "normal-guided-mesh-train-finalproj-area.json"
SCRATCH_VAL = BASE / "normal-guided-mesh-validation-finalproj-area.json"
DINO_TRAIN = BASE / "normal-guided-mesh-train-dino-finalproj.json"
DINO_VAL = BASE / "normal-guided-mesh-validation-dino-finalproj.json"
TARGETS = json.loads(exp.TARGETS.read_text(encoding="utf-8"))["datasets"]
TRAIN_TARGETS = {int(r["subject"]): r for r in TARGETS["train"]["rows"]}
VAL_TARGETS = {int(r["subject"]): r for r in TARGETS["validation"]["rows"]}
OUT = BASE / "normal-guided-scratch-dino-mesh-blend.json"
MESH_DIR = BASE / "normal-guided-scratch-dino-mesh-blend-meshes"
ALPHAS = np.linspace(0., 1., 11)


def rows(path):
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def make_ratios(data_rows, targets, normal_blend):
    x = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in data_rows])
    uv = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in data_rows])
    y = np.asarray([targets[int(r["subject"])]["referenceRatio"] for r in data_rows])
    return x, uv, y


def calibrated_prediction(rows_data, target_rows, blend, sigma, folds=None):
    x, uv, y = make_ratios(rows_data, target_rows, blend)
    if folds is None:
        model = alar.fit_linear(x, y)
        predicted = alar.predict_linear(model, x)
        return blend * predicted + (1. - blend) * uv
    prediction = np.zeros(len(rows_data))
    for fold in np.unique(folds):
        fit, hold = folds != fold, folds == fold
        model = alar.fit_linear(x[fit], y[fit])
        prediction[hold] = alar.predict_linear(model, x[hold])
    return blend * prediction + (1. - blend) * uv


def bootstrap(candidate, baseline, seed):
    delta = np.asarray(candidate) - np.asarray(baseline)
    draws = np.random.default_rng(seed).choice(delta, (50000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusBaseline": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "candidateBetter": int((delta < 0).sum())}


def main():
    scratch_train = {int(r["subject"]): r for r in rows(SCRATCH_TRAIN)}
    dino_train = {int(r["subject"]): r for r in rows(DINO_TRAIN)}
    scratch_val = {int(r["subject"]): r for r in rows(SCRATCH_VAL)}
    dino_val = {int(r["subject"]): r for r in rows(DINO_VAL)}
    train_ids = sorted(scratch_train.keys() & dino_train.keys())
    validation_ids = sorted(scratch_val.keys() & dino_val.keys())
    train_s = [scratch_train[i] for i in train_ids]
    train_d = [dino_train[i] for i in train_ids]
    val_s = [scratch_val[i] for i in validation_ids]
    val_d = [dino_val[i] for i in validation_ids]
    train_target_rows = {i: TRAIN_TARGETS[i] for i in train_ids}
    validation_target_rows = {i: VAL_TARGETS[i] for i in validation_ids}
    folds = exp.folds_for(len(train_ids))
    scratch_target = calibrated_prediction(train_s, train_target_rows, .30, .50, folds)
    dino_target = calibrated_prediction(train_d, train_target_rows, .40, .15, folds)
    scratch_val_target = calibrated_prediction(val_s, validation_target_rows, .30, .50)
    dino_val_target = calibrated_prediction(val_d, validation_target_rows, .40, .15)
    scratch_train_mesh = {sid: exp.eye_locked_local_shift(
        np.asarray(scratch_train[sid]["normalGuidedPositionsMm"]), float(scratch_target[i]), .50)
        for i, sid in enumerate(train_ids)}
    dino_train_mesh = {sid: exp.eye_locked_local_shift(
        np.asarray(dino_train[sid]["normalGuidedPositionsMm"]), float(dino_target[i]), .15)
        for i, sid in enumerate(train_ids)}
    scratch_val_mesh = {sid: exp.eye_locked_local_shift(
        np.asarray(scratch_val[sid]["normalGuidedPositionsMm"]), float(scratch_val_target[i]), .50)
        for i, sid in enumerate(validation_ids)}
    dino_val_mesh = {sid: exp.eye_locked_local_shift(
        np.asarray(dino_val[sid]["normalGuidedPositionsMm"]), float(dino_val_target[i]), .15)
        for i, sid in enumerate(validation_ids)}

    fs = json.loads(exp.FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    region_faces = np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64)
    train_surfaces = alar.load_surfaces(train_s, train_target_rows, faces, region_faces)
    validation_surfaces = alar.load_surfaces(val_s, validation_target_rows, faces, region_faces)

    sweep = []
    for alpha in ALPHAS:
        candidate = {sid: (1. - alpha) * scratch_train_mesh[sid] + alpha * dino_train_mesh[sid]
                     for sid in train_ids}
        surface_rows = alar.score_surfaces(train_s, candidate, faces, train_surfaces)
        ratio_errors = np.asarray([abs(alar.ratio(candidate[sid]) / train_target_rows[sid]["referenceRatio"] - 1) * 100
                                   for sid in train_ids])
        whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in surface_rows])
        region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in surface_rows])
        quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
        for sid in train_ids:
            q = alar.mesh_quality(np.asarray(scratch_train[sid]["normalGuidedPositionsMm"]), candidate[sid], faces)
            for key in quality:
                quality[key] += q[key]
        sweep.append({"dinoMeshWeight": float(alpha), "wholeSurfaceMeanMm": float(whole.mean()),
                      "faceRegionMeanMm": float(region.mean()), "actualMeshRatioMapePercent": float(ratio_errors.mean()),
                      "quality": quality, "qualitySafe": not any(quality.values()),
                      "surfaceRows": surface_rows})
    base = sweep[0]
    safe = [r for r in sweep if r["qualitySafe"]]
    for row in safe:
        row["balancedRelativeScore"] = float(np.mean([
            row["wholeSurfaceMeanMm"] / base["wholeSurfaceMeanMm"],
            row["faceRegionMeanMm"] / base["faceRegionMeanMm"],
            row["actualMeshRatioMapePercent"] / max(base["actualMeshRatioMapePercent"], 1e-9)]))
    selected = min(safe, key=lambda r: (r["balancedRelativeScore"], r["dinoMeshWeight"]))

    alpha = selected["dinoMeshWeight"]
    validation_candidate = {sid: (1. - alpha) * scratch_val_mesh[sid] + alpha * dino_val_mesh[sid]
                            for sid in validation_ids}
    validation_surface_rows = alar.score_surfaces(val_s, validation_candidate, faces, validation_surfaces)
    validation_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in validation_surface_rows])
    validation_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in validation_surface_rows])
    validation_truth = np.asarray([validation_target_rows[sid]["referenceRatio"] for sid in validation_ids])
    validation_ratio = np.asarray([alar.ratio(validation_candidate[sid]) for sid in validation_ids])
    validation_ape = np.abs(validation_ratio / validation_truth - 1) * 100
    scratch_surface_rows = alar.score_surfaces(val_s, scratch_val_mesh, faces, validation_surfaces)
    scratch_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in scratch_surface_rows])
    scratch_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in scratch_surface_rows])
    scratch_ratio = np.asarray([alar.ratio(scratch_val_mesh[sid]) for sid in validation_ids])
    scratch_ape = np.abs(scratch_ratio / validation_truth - 1) * 100
    dino_surface_rows = alar.score_surfaces(val_d, dino_val_mesh, faces, validation_surfaces)
    dino_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in dino_surface_rows])
    dino_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in dino_surface_rows])
    dino_ratio = np.asarray([alar.ratio(dino_val_mesh[sid]) for sid in validation_ids])
    dino_ape = np.abs(dino_ratio / validation_truth - 1) * 100

    MESH_DIR.mkdir(parents=True, exist_ok=True)
    quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    for sid in validation_ids:
        q = alar.mesh_quality(np.asarray(scratch_val[sid]["normalGuidedPositionsMm"]), validation_candidate[sid], faces)
        for key in quality:
            quality[key] += q[key]
        write_ply(MESH_DIR / f"realdenseface-validation-{sid:03d}.ply",
                  SimpleNamespace(vertices=validation_candidate[sid], triangles=faces))
    result = {"method": "train-selected convex blend of eye-locked ratio-calibrated scratch-normal and DINO-normal mesh predictions",
        "trainingSubjects": len(train_ids), "validationSubjects": len(validation_ids),
        "selection": {"protocol": "Five-fold train ratio calibration; blend weight selected on train scans by equal relative weighting of whole-surface, face-region, and actual mesh-ratio errors, subject to zero triangle-quality failures.",
                      "selectedDinoMeshWeight": alpha, "balancedRelativeScore": selected["balancedRelativeScore"],
                      "trainSweep": [{k: v for k, v in r.items() if k != "surfaceRows"} for r in sweep]},
        "validation": {"ratioMapeScratchPercent": float(scratch_ape.mean()),
            "ratioMapeDinoPercent": float(dino_ape.mean()), "ratioMapeBlendPercent": float(validation_ape.mean()),
            "blendMinusScratchRatioPp": bootstrap(validation_ape, scratch_ape, 20281301),
            "blendMinusDinoRatioPp": bootstrap(validation_ape, dino_ape, 20281302),
            "wholeSurfaceScratchMeanMm": float(scratch_whole.mean()), "wholeSurfaceDinoMeanMm": float(dino_whole.mean()),
            "wholeSurfaceBlendMeanMm": float(validation_whole.mean()),
            "blendMinusScratchWholeSurface": bootstrap(validation_whole, scratch_whole, 20281303),
            "faceRegionScratchMeanMm": float(scratch_region.mean()), "faceRegionDinoMeanMm": float(dino_region.mean()),
            "faceRegionBlendMeanMm": float(validation_region.mean()),
            "blendMinusScratchFaceRegion": bootstrap(validation_region, scratch_region, 20281304),
            "quality": quality, "surfaceRows": validation_surface_rows}}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selectedDinoMeshWeight": alpha,
        "validation": {k: v for k, v in result["validation"].items() if not isinstance(v, list)}}, indent=2))


if __name__ == "__main__":
    main()
