"""Train-select a smooth ratio correction on top of normal-guided meshes.

All ratio-calibration and local-field settings are selected on RealDenseFace
training identities. The held-out validation set is scored once after selection.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dense_ply_io import write_ply
from score_realdenseface_shape_correction_surface import sample_surface, surface_metrics, similarity_transform


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASE = DATA / "skullptor-normal-estimator"
TRAIN_REPORT = BASE / "normal-guided-mesh-train-finalproj-area.json"
VALIDATION_REPORT = BASE / "normal-guided-mesh-validation-finalproj-area.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
REGISTRATIONS = DATA / "RealDenseFace-Ava256" / "registrations"
ASSETS = DATA / "dense-weights" / "realdenseface-flame-assets.npz"
FS = DATA / "realdenseface-face-studio-meshes.json"
OUT = BASE / "normal-guided-local-alar-correction.json"
MESH_DIR = BASE / "normal-guided-local-alar-meshes"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
SIGMAS_IOD = (0.15, 0.30, 0.50)
BETAS = (0.50, 0.75, 1.0)


def ratio(points: np.ndarray) -> float:
    p = np.asarray(points, dtype=np.float64).reshape(468, 3)
    return float(np.linalg.norm(p[129] - p[358]) / np.linalg.norm(p[133] - p[362]))


def measurements(points: np.ndarray) -> dict[str, float]:
    p = np.asarray(points, dtype=np.float64).reshape(468, 3)
    distance = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    anchors = p[ANCHORS]
    _, _, vt = np.linalg.svd(anchors - anchors.mean(axis=0), full_matrices=False)
    normal = vt[-1]
    if np.dot(normal, p[4] - anchors.mean(axis=0)) < 0:
        normal = -normal
    tip_projection = float(np.dot(p[4] - p[168], normal))
    return {"alarWidthMm": distance(129, 358), "innerCanthalDistanceMm": distance(133, 362),
            "noseLengthMm": distance(168, 4), "nasalHeightMm": distance(168, 2),
            "tipProjectionMm": tip_projection,
            "noseWidthOverInnerCanthal": distance(129, 358) / distance(133, 362)}


def local_shift(base: np.ndarray, desired_ratio: float, sigma_iod: float) -> np.ndarray:
    p = np.asarray(base, dtype=np.float64).reshape(468, 3).copy()
    width = np.linalg.norm(p[129] - p[358])
    eye = np.linalg.norm(p[133] - p[362])
    axis = (p[129] - p[358]) / max(width, 1e-9)
    delta = desired_ratio * eye - width
    sigma = max(sigma_iod * eye, 1e-8)
    left_distance = np.linalg.norm(p - p[129], axis=1)
    right_distance = np.linalg.norm(p - p[358], axis=1)
    other = float(np.exp(-0.5 * (width / sigma) ** 2))
    denom = max(1.0 - other, 1e-8)
    weight = (np.exp(-0.5 * (left_distance / sigma) ** 2) -
              np.exp(-0.5 * (right_distance / sigma) ** 2)) / denom
    return p + (0.5 * delta * weight[:, None]) * axis


def fit_linear(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack((x, np.ones(len(x))))
    return np.linalg.lstsq(design, y, rcond=None)[0]


def predict_linear(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    return coef[0] * x + coef[1]


def mesh_quality(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> dict:
    b = base[faces]
    c = candidate[faces]
    cross0 = np.cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0])
    cross1 = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    area0 = np.linalg.norm(cross0, axis=1)
    area1 = np.linalg.norm(cross1, axis=1)
    ratio_area = area1 / np.maximum(area0, 1e-12)
    cosine = np.einsum("ij,ij->i", cross0, cross1) / np.maximum(area0 * area1, 1e-12)
    return {"degenerate": int((area1 < 1e-10).sum()),
            "orientationFlips": int((cosine < 0).sum()),
            "areaRatioBelow0_1": int((ratio_area < 0.1).sum()),
            "areaRatioAbove10": int((ratio_area > 10).sum())}


def load_surfaces(rows: list[dict], target_rows: dict[int, dict], faces: np.ndarray,
                  region_faces: np.ndarray, target_faces: np.ndarray | None = None) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    surfaces = {}
    for row in rows:
        subject = int(row["subject"])
        target_row = target_rows[subject]
        source = target_row["sourceSubject"]
        registration = np.load(REGISTRATIONS / f"{source}.npz", allow_pickle=False)
        frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(target_row["sourceFrame"]))
        if len(frame) != 1:
            raise ValueError(f"Expected one registered scan frame for subject {subject}")
        target_vertices = registration["vertices_world"][int(frame[0])].astype(np.float64)
        seed = 20280112 + subject
        scan_faces = faces if target_faces is None else target_faces
        surfaces[subject] = (sample_surface(target_vertices, scan_faces, seed),
                             sample_surface(target_vertices, region_faces, seed + 2))
    return surfaces


def paired_ci(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate) - np.asarray(baseline)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    return {"candidateMinusBaseline": float(delta.mean()),
            "ci95": [float(v) for v in np.quantile(draws, [0.025, 0.975])],
            "candidateBetter": int((delta < 0).sum()), "candidateWorse": int((delta > 0).sum())}


def score_surfaces(rows: list[dict], candidates: dict[int, np.ndarray], faces: np.ndarray,
                   surfaces: dict[int, tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    out = []
    for row in rows:
        subject = int(row["subject"])
        scan_surface, scan_region = surfaces[subject]
        seed = 20280112 + subject
        points = candidates[subject]
        full = surface_metrics(sample_surface(points, faces, seed + 1), scan_surface)
        region = surface_metrics(sample_surface(points, faces, seed + 1), scan_region)
        out.append({"subject": subject, "wholeSurface": full, "faceRegionSurface": region})
    return out


def main() -> None:
    train_report = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))
    validation_report = json.loads(VALIDATION_REPORT.read_text(encoding="utf-8"))
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))["datasets"]
    targets = {split: {int(r["subject"]): r for r in target_data[split]["rows"]}
               for split in ("train", "validation")}
    train_rows = train_report["rows"]
    validation_rows = validation_report["rows"]
    train_ids = np.asarray([int(r["subject"]) for r in train_rows])
    x = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in train_rows])
    y = np.asarray([targets["train"][int(r["subject"])]["referenceRatio"] for r in train_rows])
    uv_ratio = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in train_rows])
    vx = np.asarray([r["normal_guided_measurements"]["noseWidthOverInnerCanthal"] for r in validation_rows])
    vy = np.asarray([targets["validation"][int(r["subject"])]["referenceRatio"] for r in validation_rows])
    vuv_ratio = np.asarray([r["competitors"]["UVFaceFusion"]["noseWidthOverInnerCanthal"] for r in validation_rows])

    # Fold assignment is by identity row, not capture/view, because the selected
    # mesh run contains one row per subject and subject IDs are a fixed subset.
    oof_prediction = np.zeros(len(train_rows), dtype=np.float64)
    folds = np.arange(len(train_rows)) % 5
    for fold in range(5):
        fit = folds != fold
        hold = folds == fold
        oof_prediction[hold] = predict_linear(fit_linear(x[fit], y[fit]), x[hold])
    calibration = fit_linear(x, y)
    validation_prediction = predict_linear(calibration, vx)

    fs = json.loads(FS.read_text(encoding="utf-8"))
    faces = np.asarray(fs["triangles"], dtype=np.int64).reshape(-1, 3)
    assets = np.load(ASSETS, allow_pickle=False)
    region_faces = assets["key_region_faces"].astype(np.int64)
    train_surfaces = load_surfaces(train_rows, targets["train"], faces, region_faces)

    sweep = []
    for sigma in SIGMAS_IOD:
        for beta in BETAS:
            for normal_blend in np.linspace(0., 1., 11):
                blended_ratio = normal_blend * oof_prediction + (1. - normal_blend) * uv_ratio
                adjusted = x + beta * (blended_ratio - x)
                candidates = {int(r["subject"]): local_shift(np.asarray(r["normalGuidedPositionsMm"]),
                                                               float(adjusted[i]), sigma)
                              for i, r in enumerate(train_rows)}
                candidate_ape = np.asarray([abs(ratio(candidates[int(r["subject"])]) / y[i] - 1) * 100
                                            for i, r in enumerate(train_rows)])
                quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
                displacements = []
                for row in train_rows:
                    subject = int(row["subject"])
                    base = np.asarray(row["normalGuidedPositionsMm"], dtype=np.float64)
                    q = mesh_quality(base, candidates[subject], faces)
                    for key in quality:
                        quality[key] += q[key]
                    displacements.append(np.linalg.norm(candidates[subject] - base, axis=1))
                sweep.append({"sigmaIOD": sigma, "targetCorrectionFraction": beta,
                              "normalPredictionBlendWeight": float(normal_blend),
                              "oofRatioMapePercent": float(candidate_ape.mean()),
                              "meanVertexDisplacementMm": float(np.mean(displacements)),
                              "maxVertexDisplacementMm": float(np.max(displacements)),
                              "quality": quality, "qualitySafe": not any(quality.values())})
    safe = [r for r in sweep if r["qualitySafe"]]
    if not safe:
        raise RuntimeError("No train-selected local alar setting passed the mesh-quality gate")
    selected = min(safe, key=lambda r: (r["oofRatioMapePercent"], r["meanVertexDisplacementMm"]))

    train_blended = (selected["normalPredictionBlendWeight"] * oof_prediction +
                     (1. - selected["normalPredictionBlendWeight"]) * uv_ratio)
    validation_blended = (selected["normalPredictionBlendWeight"] * validation_prediction +
                          (1. - selected["normalPredictionBlendWeight"]) * vuv_ratio)
    train_adjusted = x + selected["targetCorrectionFraction"] * (train_blended - x)
    validation_adjusted = vx + selected["targetCorrectionFraction"] * (validation_blended - vx)
    train_candidates = {int(r["subject"]): local_shift(np.asarray(r["normalGuidedPositionsMm"]),
                                                        float(train_adjusted[i]), selected["sigmaIOD"])
                        for i, r in enumerate(train_rows)}
    validation_candidates = {int(r["subject"]): local_shift(np.asarray(r["normalGuidedPositionsMm"]),
                                                             float(validation_adjusted[i]), selected["sigmaIOD"])
                             for i, r in enumerate(validation_rows)}
    validation_surfaces = load_surfaces(validation_rows, targets["validation"], faces, region_faces)
    train_surface_scores = score_surfaces(train_rows, train_candidates, faces, train_surfaces)
    validation_surface_scores = score_surfaces(validation_rows, validation_candidates, faces, validation_surfaces)

    baseline_train_whole = np.asarray([r["normal_guided"]["mean_mm"] for r in train_rows])
    baseline_train_region = np.asarray([r["face_region_normal_guided"]["mean_mm"] for r in train_rows])
    baseline_validation_whole = np.asarray([r["normal_guided"]["mean_mm"] for r in validation_rows])
    baseline_validation_region = np.asarray([r["face_region_normal_guided"]["mean_mm"] for r in validation_rows])
    candidate_train_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in train_surface_scores])
    candidate_train_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in train_surface_scores])
    candidate_validation_whole = np.asarray([r["wholeSurface"]["mean_mm"] for r in validation_surface_scores])
    candidate_validation_region = np.asarray([r["faceRegionSurface"]["mean_mm"] for r in validation_surface_scores])
    base_val_ape = np.abs(vx / vy - 1) * 100
    cand_val_ape = np.abs(validation_adjusted / vy - 1) * 100
    uv_val_ape = np.abs(vuv_ratio / vy - 1) * 100
    cand_val_quality = {key: 0 for key in ("degenerate", "orientationFlips", "areaRatioBelow0_1", "areaRatioAbove10")}
    for row in validation_rows:
        subject = int(row["subject"])
        quality = mesh_quality(np.asarray(row["normalGuidedPositionsMm"]), validation_candidates[subject], faces)
        for key in cand_val_quality:
            cand_val_quality[key] += quality[key]
        MESH_DIR.mkdir(parents=True, exist_ok=True)
        write_ply(MESH_DIR / f"realdenseface-validation-{subject:03d}.ply",
                  SimpleNamespace(vertices=validation_candidates[subject], triangles=faces))

    candidate_measurements = []
    for row in validation_rows:
        subject = int(row["subject"])
        target_row = targets["validation"][subject]
        canonical = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        anchor_target = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
        rotation, scale, translation = similarity_transform(canonical[ANCHORS], anchor_target)
        canonical_candidate = (validation_candidates[subject] - translation) @ rotation.T / scale
        candidate_measurements.append(measurements(canonical_candidate))
    target_measurements = [r["mapped_scan_measurements"] for r in validation_rows]
    base_measurements = [r["normal_guided_measurements"] for r in validation_rows]
    measurement_keys = ("alarWidthMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")
    candidate_mae = {key: np.asarray([abs(candidate_measurements[i][key] - target_measurements[i][key])
                                     for i in range(len(validation_rows))]) for key in measurement_keys}
    base_mae = {key: np.asarray([abs(base_measurements[i][key] - target_measurements[i][key])
                                 for i in range(len(validation_rows))]) for key in measurement_keys}
    result = {
        "method": "five-fold subject-held-out affine ratio calibration plus a smooth local alar endpoint field on the frozen normal-guided mesh",
        "selection": "sigma and correction fraction selected by train OOF ratio MAPE among settings with zero degenerate, flipped, or out-of-range-area triangles; validation excluded from selection",
        "trainingSubjects": len(train_rows), "validationSubjects": len(validation_rows),
        "calibrationLinearSlopeIntercept": calibration.tolist(),
        "trainingRatioMapePercent": {"baseOof": float(np.mean(np.abs(x / y - 1) * 100)),
                                          "uvFaceFusionOof": float(np.mean(np.abs(uv_ratio / y - 1) * 100)),
                                          "calibratedOof": float(np.mean(np.abs(oof_prediction / y - 1) * 100)),
                                          "selectedCandidateOof": float(selected["oofRatioMapePercent"])},
        "allTrainSettings": sweep, "selected": selected,
        "trainSurface": {"wholeBaseMeanMm": float(baseline_train_whole.mean()),
                         "wholeCandidateMeanMm": float(candidate_train_whole.mean()),
                         "wholeCandidateMinusBase": paired_ci(candidate_train_whole, baseline_train_whole, 20280601),
                         "faceRegionBaseMeanMm": float(baseline_train_region.mean()),
                         "faceRegionCandidateMeanMm": float(candidate_train_region.mean()),
                         "faceRegionCandidateMinusBase": paired_ci(candidate_train_region, baseline_train_region, 20280602)},
        "validation": {"baseRatioMapePercent": float(base_val_ape.mean()),
                       "uvFaceFusionRatioMapePercent": float(uv_val_ape.mean()),
                       "candidateRatioMapePercent": float(cand_val_ape.mean()),
                       "ratioCandidateMinusBasePp": paired_ci(cand_val_ape, base_val_ape, 20280603),
                       "ratioCandidateMinusUVFaceFusionPp": paired_ci(cand_val_ape, uv_val_ape, 20280606),
                       "wholeSurfaceBaseMeanMm": float(baseline_validation_whole.mean()),
                       "wholeSurfaceCandidateMeanMm": float(candidate_validation_whole.mean()),
                       "wholeSurfaceCandidateMinusBase": paired_ci(candidate_validation_whole, baseline_validation_whole, 20280604),
                       "faceRegionBaseMeanMm": float(baseline_validation_region.mean()),
                       "faceRegionCandidateMeanMm": float(candidate_validation_region.mean()),
                       "faceRegionCandidateMinusBase": paired_ci(candidate_validation_region, baseline_validation_region, 20280605),
                       "nasalMeasurementMaeMm": {key: float(value.mean()) for key, value in candidate_mae.items()},
                       "nasalMeasurementMaeCandidateMinusBase": {key: paired_ci(candidate_mae[key], base_mae[key], 20280620 + i)
                                                                 for i, key in enumerate(measurement_keys)},
                       "meshQuality": cand_val_quality,
                       "surfaceRows": validation_surface_scores,
                       "rows": [{"subject": int(row["subject"]), "baseRatio": float(vx[i]),
                                 "uvFaceFusionRatio": float(vuv_ratio[i]),
                                 "referenceRatio": float(vy[i]), "calibratedRatio": float(validation_adjusted[i]),
                                 "baseApePercent": float(base_val_ape[i]), "uvFaceFusionApePercent": float(uv_val_ape[i]),
                                 "candidateApePercent": float(cand_val_ape[i]),
                                 "baseMeasurements": base_measurements[i],
                                 "candidateMeasurements": candidate_measurements[i],
                                 "targetMeasurements": target_measurements[i],
                                 "meshPly": str((MESH_DIR / f"realdenseface-validation-{int(row['subject']):03d}.ply").relative_to(DATA))}
                                for i, row in enumerate(validation_rows)]},
        "trainSurfaceRows": train_surface_scores,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "validation": {k: v for k, v in result["validation"].items() if k not in {"surfaceRows", "rows"}}}, indent=2))


if __name__ == "__main__":
    main()
