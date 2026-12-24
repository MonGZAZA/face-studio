"""Test calibrated dense triangulation residuals as a scan-trained correction cue."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from score_realdenseface_calibrated_uv_triangulation import (
    ANCHOR_IDS, DATA, TRAIN_REFERENCES, VALID_REFERENCES, CAMERAS_PATH,
    TRAIN_UV, VALID_UV, TARGETS_PATH, UV_CUTOFFS, REPROJECTION_CUTOFFS,
    template_uvs, inverse_map_subject, triangulate, align_similarity,
)
from score_realdenseface_dense_uv_correction import measurements, write_ply

OUT_PATH = DATA / "realdenseface-triangulation-conditioned-correction-predictions.json"


def shape_basis(y: np.ndarray, rank: int = 50) -> tuple[np.ndarray, np.ndarray]:
    mean = y.mean(axis=0)
    _, _, vh = np.linalg.svd(y - mean, full_matrices=False)
    return mean, vh[:min(rank, len(y) - 1)]


def project(shape: tuple[np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    return (x - shape[0]) @ shape[1].T


def dense_residual_feature(row: dict, points_mm: np.ndarray, support: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    stable = np.isfinite(points_mm).all(axis=1) & (support >= 3)
    if stable.sum() < 100:
        raise RuntimeError(f"Subject {row['subject']} has too few stable triangulated points")
    aligned = align_similarity(points_mm, raw, ids=np.flatnonzero(stable))
    residual_cm = (aligned - raw) / 10.
    residual_cm[~stable] = 0.
    magnitude_cm = np.linalg.norm(residual_cm, axis=1)
    return residual_cm, magnitude_cm


def fit(x: np.ndarray, y: np.ndarray, cue: np.ndarray, penalty: float, mode: str) -> dict:
    shape = shape_basis(y)
    px, py = project(shape, x), project(shape, y)
    if mode == "coordinates":
        raw = px
    elif mode == "delta_magnitude":
        raw = np.column_stack((px, cue[:, :, 0]))
    elif mode == "delta_xyz":
        raw = np.column_stack((px, cue.reshape(len(cue), -1)))
    else:
        raise ValueError(mode)
    mean, sd = raw.mean(0), raw.std(0)
    sd = np.maximum(sd, 1e-8)
    z = (raw - mean) / sd
    target_mean = py.mean(0)
    dual = solve(z @ z.T + penalty * np.eye(len(z)), py - target_mean, assume_a="pos", check_finite=False)
    return {"shape": shape, "mean": mean, "sd": sd, "z": z,
            "targetMean": target_mean, "dual": dual, "mode": mode}


def predict(model: dict, x: np.ndarray, cue: np.ndarray) -> np.ndarray:
    px = project(model["shape"], x)
    if model["mode"] == "coordinates":
        raw = px
    elif model["mode"] == "delta_magnitude":
        raw = np.column_stack((px, cue[:, :, 0]))
    else:
        raw = np.column_stack((px, cue.reshape(len(cue), -1)))
    z = (raw - model["mean"]) / model["sd"]
    coeff = model["targetMean"] + z @ model["z"].T @ model["dual"]
    return model["shape"][0] + coeff @ model["shape"][1]


def main() -> None:
    targets = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows = targets["datasets"]["train"]["rows"]
    val_rows = targets["datasets"]["validation"]["rows"]
    calibration = json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))
    train_refs = json.loads(TRAIN_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    val_refs = json.loads(VALID_REFERENCES.read_text(encoding="utf-8"))["subjects"]
    uv_model = json.loads((DATA / "realdenseface-calibrated-uv-triangulation-predictions.json").read_text(encoding="utf-8"))
    selected = uv_model["selected"]
    uv_targets, faces = template_uvs()

    features = []
    for row in train_rows:
        subject = int(row["subject"])
        obs, proj, dist = inverse_map_subject(subject, train_refs, calibration, TRAIN_UV, uv_targets)
        points, support, _ = triangulate(obs, proj, dist, selected["uvResidualCutoff"], selected["reprojectionCutoffPx"])
        valid = np.isfinite(points).all(axis=1)
        raw = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        stable = valid & (support >= 3)
        full_prior = align_similarity(raw, points[stable], ids=np.flatnonzero(stable))
        points[~valid] = full_prior[~valid]
        xyz, magnitude = dense_residual_feature(row, points, support)
        features.append(np.column_stack((xyz, magnitude)))
    train_cue = np.asarray(features, dtype=np.float64)
    x = np.asarray([r["positionsCm"] for r in train_rows], dtype=np.float64)
    y = np.asarray([r["targetPositionsCm"] for r in train_rows], dtype=np.float64)
    subjects = np.asarray([int(r["subject"]) for r in train_rows])

    candidates = []
    for mode in ("coordinates", "delta_magnitude", "delta_xyz"):
        for penalty in (.1, 1., 10., 100.):
            errors = []
            for fold in range(5):
                fit_ids = np.flatnonzero(subjects % 5 != fold)
                held = np.flatnonzero(subjects % 5 == fold)
                model = fit(x[fit_ids], y[fit_ids], train_cue[fit_ids], penalty, mode)
                prediction = predict(model, x[held], train_cue[held])
                per_subject = np.linalg.norm((prediction - y[held]).reshape(-1, 468, 3), axis=2).mean(axis=1) * 10.
                errors.extend(per_subject.tolist())
            candidates.append({"mode": mode, "ridge": penalty, "meanVertexErrorMm": float(np.mean(errors))})
    candidates.sort(key=lambda c: c["meanVertexErrorMm"])
    best = candidates[0]
    model = fit(x, y, train_cue, best["ridge"], best["mode"])
    baseline = fit(x, y, train_cue, 1., "coordinates")

    previous = json.loads((DATA / "realdenseface-dense-uv-correction-predictions.json").read_text(encoding="utf-8"))
    previous_by_id = {int(r["subject"]): r for r in previous["rows"]}
    output_rows = []
    out_dir = DATA / "realdenseface-triangulation-conditioned-correction-meshes"
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in val_rows:
        subject = int(row["subject"])
        obs, proj, dist = inverse_map_subject(subject, val_refs, calibration, VALID_UV, uv_targets)
        points, support, _ = triangulate(obs, proj, dist, selected["uvResidualCutoff"], selected["reprojectionCutoffPx"])
        valid = np.isfinite(points).all(axis=1)
        raw = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
        stable = valid & (support >= 3)
        prior = align_similarity(raw, points[stable], ids=np.flatnonzero(stable))
        points[~valid] = prior[~valid]
        xyz, magnitude = dense_residual_feature(row, points, support)
        cue = np.column_stack((xyz, magnitude))[None]
        corrected = predict(model, np.asarray(row["positionsCm"], dtype=float)[None], cue)[0]
        coordinate = predict(baseline, np.asarray(row["positionsCm"], dtype=float)[None], cue)[0]
        ply = out_dir / f"subject-{subject:03d}.ply"
        write_ply(ply, corrected, faces)
        old = previous_by_id[subject]
        output_rows.append({**row,
                            "coordinateCorrectedPositionsCm": coordinate.tolist(),
                            "denseUvCoordinateCorrectionPositionsCm": old["blendedPositionsCm"],
                            "blendedPositionsCm": corrected.tolist(), "triangles": faces.tolist(),
                            "meshPly": str(ply.relative_to(DATA)),
                            "meshMeasurements": {
                                "raw": measurements(row["positionsCm"]),
                                "coordinateOnly": measurements(coordinate),
                                "triangulationConditioned": measurements(corrected),
                                "registeredTargetMappedToFaceStudioTopology": measurements(row["targetPositionsCm"])}})

    result = {"dataset": "RealDenseFace-Ava256 held-out validation",
              "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
              "method": "Rank-50 scan-supervised correction conditioned on the dense per-vertex displacement between Face Studio and calibrated UV triangulation, aligned from image-derived common correspondences.",
              "selectionProtocol": "Triangulation UV/reprojection cutoffs were selected on the 232 training scans. Shape-correction mode and ridge penalty were selected by five-fold subject-held-out CV within those same 232 training identities. The 11 validation subjects were excluded from both selections.",
              "triangulationSelection": selected, "selected": best, "candidates": candidates,
              "rows": output_rows}
    output = DATA / "realdenseface-triangulation-conditioned-correction-predictions.json"
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "selected": best, "candidates": candidates,
                      "trainingSubjects": len(train_rows), "validationSubjects": len(output_rows)}, indent=2))


if __name__ == "__main__":
    main()
