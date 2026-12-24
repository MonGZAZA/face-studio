"""Train-select ratio correction for generic-DINOv2 normal-guided meshes."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment_normal_guided_crop_feature_pooling as pooling
import experiment_normal_guided_image_crop_blend as exp
import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from score_realdenseface_shape_correction_surface import similarity_transform


BASE = exp.BASE
TRAIN = BASE / "generic-dinov2-normal-guided-mesh-train-44.json"
VALIDATION = BASE / "generic-dinov2-normal-guided-mesh-validation.json"
OUT = BASE / "generic-dinov2-ratio-recalibration.json"
MESH_DIR = BASE / "generic-dinov2-ratio-recalibrated-meshes"
TRAIN_MESH_DIR = BASE / "generic-dinov2-ratio-recalibrated-train-meshes"
SIGMAS = (.15, .30, .50, .75)
BETAS = (.50, .75, 1.0)
BLENDS = tuple(np.linspace(0., 1., 11))


def bootstrap(candidate, baseline, seed):
    delta = np.asarray(candidate) - np.asarray(baseline)
    draws = np.random.default_rng(seed).choice(delta, (50000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusBaseline": float(delta.mean()),
            "ci95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "candidateBetter": int((delta < 0).sum())}


def main():
    train = json.loads(TRAIN.read_text(encoding="utf-8"))["rows"]
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))["rows"]
    targets = json.loads(exp.TARGETS.read_text(encoding="utf-8"))["datasets"]
    train_targets = {int(r["subject"]): r for r in targets["train"]["rows"]}
    validation_targets = {int(r["subject"]): r for r in targets["validation"]["rows"]}
    x = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in train])
    uv = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in train])
    y = np.asarray([train_targets[int(r["subject"])]["referenceRatio"] for r in train])
    vx = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in validation])
    vuv = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in validation])
    vy = np.asarray([validation_targets[int(r["subject"])]["referenceRatio"] for r in validation])
    folds = exp.folds_for(len(train))
    calibrated_oof = np.zeros(len(train))
    for fold in np.unique(folds):
        fit, hold = folds != fold, folds == fold
        model = alar.fit_linear(x[fit], y[fit])
        calibrated_oof[hold] = alar.predict_linear(model, x[hold])

    fs = json.loads(exp.FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    train_meshes = {int(r["subject"]): np.asarray(r["normalGuidedPositionsMm"], dtype=np.float64) for r in train}
    train_surface = []
    sweep = []
    for sigma in SIGMAS:
        for beta in BETAS:
            for blend in BLENDS:
                desired = x + beta * (blend * calibrated_oof + (1. - blend) * uv - x)
                candidates = {int(row["subject"]): exp.eye_locked_local_shift(
                    train_meshes[int(row["subject"])], float(desired[i]), sigma)
                    for i, row in enumerate(train)}
                quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
                for row in train:
                    subject = int(row["subject"])
                    q = alar.mesh_quality(train_meshes[subject], candidates[subject], faces)
                    for key in quality:
                        quality[key] += q[key]
                actual = np.asarray([alar.ratio(candidates[int(row["subject"])]) for row in train])
                sweep.append({"sigmaIOD": sigma, "correctionFraction": beta, "normalRatioBlend": float(blend),
                              "actualMeshRatioMapePercent": float(np.mean(np.abs(actual / y - 1) * 100)),
                              "quality": quality, "qualitySafe": not any(quality.values())})
    safe = [r for r in sweep if r["qualitySafe"]]
    if not safe:
        raise RuntimeError("No eye-locked generic-DINOv2 ratio correction passed the mesh-quality gate")
    selected = min(safe, key=lambda r: (r["actualMeshRatioMapePercent"], r["sigmaIOD"], r["correctionFraction"]))

    train_target = x + selected["correctionFraction"] * (
        selected["normalRatioBlend"] * calibrated_oof + (1. - selected["normalRatioBlend"]) * uv - x)
    train_meshes = {int(row["subject"]): exp.eye_locked_local_shift(
        np.asarray(row["normalGuidedPositionsMm"]), float(train_target[i]), selected["sigmaIOD"])
        for i, row in enumerate(train)}
    TRAIN_MESH_DIR.mkdir(parents=True, exist_ok=True)
    for subject, mesh in train_meshes.items():
        write_ply(TRAIN_MESH_DIR / f"realdenseface-train-{subject:03d}.ply",
                  SimpleNamespace(vertices=mesh, triangles=faces))

    full_model = alar.fit_linear(x, y)
    val_calibrated = alar.predict_linear(full_model, vx)
    val_target = vx + selected["correctionFraction"] * (
        selected["normalRatioBlend"] * val_calibrated + (1. - selected["normalRatioBlend"]) * vuv - vx)
    validation_meshes = {int(row["subject"]): exp.eye_locked_local_shift(
        np.asarray(row["normalGuidedPositionsMm"]), float(val_target[i]), selected["sigmaIOD"])
        for i, row in enumerate(validation)}
    candidate_ratio = np.asarray([alar.ratio(validation_meshes[int(r["subject"])]) for r in validation])
    before_ape = np.abs(vx / vy - 1) * 100
    uv_ape = np.abs(vuv / vy - 1) * 100
    candidate_ape = np.abs(candidate_ratio / vy - 1) * 100
    surfaces = alar.load_surfaces(validation, validation_targets, faces,
        np.load(alar.ASSETS, allow_pickle=False)["key_region_faces"].astype(np.int64))
    surface_rows = alar.score_surfaces(validation, validation_meshes, faces, surfaces)
    base_surface_rows = [{"subject": int(r["subject"]),
        "wholeSurface": r["normal_guided"], "faceRegionSurface": r["face_region_normal_guided"]}
        for r in validation]
    whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in surface_rows])
    base_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in base_surface_rows])
    region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in surface_rows])
    base_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in base_surface_rows])
    face_studio_whole = np.asarray([r["face_studio_baseline"]["mean_mm"] for r in validation])
    face_studio_region = np.asarray([r["face_studio_face_region"]["mean_mm"] for r in validation])
    face_studio_ape = np.asarray([r["face_studio_nose_width_ratio_ape_percent"] for r in validation])
    metric_keys = ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")
    measurements, target_measurements = [], []
    quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    fs_rows = {int(r["subject"]): r for r in fs["rows"]}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, row in enumerate(validation):
        subject = int(row["subject"])
        candidate = validation_meshes[subject]
        target_row = validation_targets[subject]
        canonical = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        anchor_target = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = similarity_transform(canonical[alar.ANCHORS], anchor_target)
        canonical_candidate = (candidate - translation) @ rotation.T / scale
        measured = alar.measurements(canonical_candidate)
        measurements.append(measured)
        target_measurements.append(row["mapped_scan_measurements"])
        q = alar.mesh_quality(np.asarray(row["normalGuidedPositionsMm"]), candidate, faces)
        for key in quality:
            quality[key] += q[key]
        write_ply(MESH_DIR / f"realdenseface-validation-{subject:03d}.ply",
                  SimpleNamespace(vertices=candidate, triangles=faces))
        rows.append({"subject": subject, "rawDinoRatio": float(vx[i]), "uvFaceFusionRatio": float(vuv[i]),
                     "calibratedTargetRatio": float(val_target[i]), "actualMeshRatio": float(candidate_ratio[i]),
                     "referenceRatio": float(vy[i]), "measurements": measured,
                     "targetMeasurements": row["mapped_scan_measurements"], "quality": q})
    measurement_mae = {key: np.asarray([abs(measurements[i][key] - target_measurements[i][key])
                                         for i in range(len(validation))]) for key in metric_keys}
    output = {"method": "train-fold affine calibration of generic-DINOv2-refined mesh width ratio, blended with UVFaceFusion, realized by an eye-locked radial-basis warp",
        "trainingSubjects": len(train), "validationSubjects": len(validation),
        "selection": {"protocol": "Five-fold subject-held-out affine calibration; sigma, correction fraction and blend selected on actual training mesh ratio MAPE subject to zero triangle-quality violations.",
                      "selected": selected, "calibrationSlopeIntercept": full_model.tolist()},
        "trainingOofRawGenericDinoV2RatioMapePercent": float(np.mean(np.abs(x / y - 1) * 100)),
        "trainingOofUvFaceFusionMapePercent": float(np.mean(np.abs(uv / y - 1) * 100)),
        "trainingOofSelectedCorrectionMapePercent": selected["actualMeshRatioMapePercent"],
        "validation": {"rawGenericDinoV2RatioMapePercent": float(before_ape.mean()),
            "uvFaceFusionRatioMapePercent": float(uv_ape.mean()),
            "candidateActualMeshRatioMapePercent": float(candidate_ape.mean()),
            "candidateMinusGenericDinoV2RatioPp": bootstrap(candidate_ape, before_ape, 20281231),
            "candidateMinusUvFaceFusionPp": bootstrap(candidate_ape, uv_ape, 20281232),
            "candidateMinusFaceStudioRatioPp": bootstrap(candidate_ape, face_studio_ape, 20281235),
            "wholeSurfaceGenericDinoV2MeanMm": float(base_whole.mean()), "wholeSurfaceCandidateMeanMm": float(whole.mean()),
            "wholeSurfaceCandidateMinusGenericDinoV2": bootstrap(whole, base_whole, 20281233),
            "wholeSurfaceFaceStudioMeanMm": float(face_studio_whole.mean()),
            "wholeSurfaceCandidateMinusFaceStudio": bootstrap(whole, face_studio_whole, 20281236),
            "faceRegionGenericDinoV2MeanMm": float(base_region.mean()), "faceRegionCandidateMeanMm": float(region.mean()),
            "faceRegionCandidateMinusGenericDinoV2": bootstrap(region, base_region, 20281234),
            "faceRegionFaceStudioMeanMm": float(face_studio_region.mean()),
            "faceRegionCandidateMinusFaceStudio": bootstrap(region, face_studio_region, 20281237),
            "nasalMeasurementMaeMm": {key: float(value.mean()) for key, value in measurement_mae.items()},
            "meshQualityTotals": quality, "rows": rows, "surfaceRows": surface_rows}}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "training": {k: output[k] for k in
        ("trainingOofRawGenericDinoV2RatioMapePercent", "trainingOofUvFaceFusionMapePercent", "trainingOofSelectedCorrectionMapePercent")},
        "selection": selected, "validation": {k: v for k, v in output["validation"].items()
                      if not isinstance(v, (dict, list))}}, indent=2))


if __name__ == "__main__":
    main()

