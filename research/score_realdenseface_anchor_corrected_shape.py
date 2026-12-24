"""Train the 468-point corrector with direct scan-anchor endpoint labels."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import canonical_fs
from score_realdenseface_dense_uv_correction import fit_model, predict, measurements, write_ply
from score_realdenseface_calibrated_uv_triangulation import DATA, TARGETS_PATH
from score_realdenseface_shape_correction_surface import similarity_transform

ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
RIDGE = 10.
RANKS = (25, 50, 75)
PENALTIES = (.1, 1., 10., 100.)
OUT = DATA / "realdenseface-anchor-corrected-shape-predictions.json"


def corrected_target(row: dict) -> np.ndarray:
    source = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    target = np.asarray(row["targetPositionsCm"], dtype=np.float64).reshape(468, 3) * 10.
    anchors_world = np.asarray(row["referencePointsWorld"], dtype=np.float64)
    rotation, scale, translation = similarity_transform(source[ANCHORS], anchors_world)
    anchor_local = ((anchors_world - translation) @ rotation.T) / scale
    target[ANCHORS] = anchor_local
    return target / 10.


def ratio(points: np.ndarray) -> float:
    p = np.asarray(points).reshape(468, 3)
    return float(np.linalg.norm(p[129] - p[358]) / np.linalg.norm(p[133] - p[362]))


def metric_maes(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    names = ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")
    out = {}
    for name in names:
        vals = []
        for p, t in zip(pred, truth):
            vals.append(abs(measurements(p)[name] - measurements(t)[name]) * 10.)
        out[name] = float(np.mean(vals))
    return out


def main() -> None:
    data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    tr, va = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64)
    y_surface = np.asarray([r["targetPositionsCm"] for r in tr], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr])
    vx = np.asarray([r["positionsCm"] for r in va], dtype=np.float64)
    vy_surface = np.asarray([r["targetPositionsCm"] for r in va], dtype=np.float64)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in va])
    n = len(tr)
    subjects = np.asarray([int(r["subject"]) for r in tr])
    cue = lambda count: np.zeros((count, 468, 4), dtype=np.float64)
    oof_original = np.zeros_like(y)
    for fold in range(5):
        fit, held = np.flatnonzero(subjects % 5 != fold), np.flatnonzero(subjects % 5 == fold)
        original_model = fit_model(x[fit], y_surface[fit], cue(len(fit)), RIDGE, "coordinates")
        oof_original[held] = predict(original_model, x[held], cue(len(held)))
    ref_ratio = np.asarray([r["referenceRatio"] for r in tr])
    candidates = []
    candidate_oof = {}
    for rank in RANKS:
        for penalty in PENALTIES:
            predictions = np.zeros_like(y)
            for fold in range(5):
                fit, held = np.flatnonzero(subjects % 5 != fold), np.flatnonzero(subjects % 5 == fold)
                candidate_model = fit_model(x[fit], y[fit], cue(len(fit)), penalty, "coordinates", rank)
                predictions[held] = predict(candidate_model, x[held], cue(len(held)))
            vertex_error = np.linalg.norm((predictions-y).reshape(n,468,3),axis=2)
            score = {"rank": rank, "ridge": penalty,
                     "wholeVertexErrorMm": float(vertex_error.mean()*10),
                     "officialRatioMapePercent": float(np.mean(np.abs(np.asarray([ratio(p) for p in predictions])/ref_ratio-1)*100)),
                     "measurementMaeMm": metric_maes(predictions, y)}
            candidates.append(score)
            candidate_oof[(rank, penalty)] = predictions
    best_geometry = min(c["wholeVertexErrorMm"] for c in candidates)
    geometry_selected = min(candidates, key=lambda c: c["wholeVertexErrorMm"])
    ratio_pool = [c for c in candidates if c["wholeVertexErrorMm"] <= best_geometry + .1]
    ratio_selected = min(ratio_pool, key=lambda c: c["officialRatioMapePercent"])
    fixed = next(c for c in candidates if c["rank"] == 50 and c["ridge"] == RIDGE)
    oof_fixed = candidate_oof[(50, RIDGE)]
    oof_geometry = candidate_oof[(geometry_selected["rank"], geometry_selected["ridge"])]
    oof_anchor = candidate_oof[(ratio_selected["rank"], ratio_selected["ridge"])]
    train_summary = {
        "originalTargetWholeVertexErrorMm": float(np.linalg.norm((oof_original-y_surface).reshape(n,468,3),axis=2).mean()*10),
        "originalTargetOfficialRatioMapePercent": float(np.mean(np.abs(np.asarray([ratio(p) for p in oof_original])/ref_ratio-1)*100)),
        "originalTargetMappedMeasurementMaeMm": metric_maes(oof_original, y_surface),
        "originalModelDirectAnchorMeasurementMaeMm": metric_maes(oof_original, y),
        "anchorCorrectedMeasurementMaeMm": metric_maes(oof_anchor, y),
        "fixedRank50Ridge10": fixed,
        "geometrySelected": geometry_selected,
        "ratioSelected": ratio_selected,
        "candidateScores": candidates,
    }
    model = fit_model(x, y, cue(n), ratio_selected["ridge"], "coordinates", ratio_selected["rank"])
    pred = predict(model, vx, cue(len(vx)))
    geometry_model = fit_model(x, y, cue(n), geometry_selected["ridge"], "coordinates", geometry_selected["rank"])
    geometry_pred = predict(geometry_model, vx, cue(len(vx)))
    fixed_model = fit_model(x, y, cue(n), RIDGE, "coordinates", 50)
    fixed_pred = predict(fixed_model, vx, cue(len(vx)))
    _, faces = canonical_fs()
    out_dir = DATA / "realdenseface-anchor-corrected-shape-meshes"
    out_dir.mkdir(exist_ok=True)
    old = json.loads((DATA / "realdenseface-dense-uv-correction-predictions.json").read_text(encoding="utf-8"))
    old_by_subject = {int(r["subject"]): r["blendedPositionsCm"] for r in old["rows"]}
    rows = []
    for i, row in enumerate(va):
        p = out_dir / f"subject-{int(row['subject']):03d}.ply"
        fixed_p = out_dir / f"subject-{int(row['subject']):03d}-rank50-ridge10.ply"
        geometry_p = out_dir / f"subject-{int(row['subject']):03d}-geometry-selected.ply"
        write_ply(p, pred[i], faces)
        write_ply(fixed_p, fixed_pred[i], faces)
        write_ply(geometry_p, geometry_pred[i], faces)
        rows.append({**row, "blendedPositionsCm": old_by_subject[int(row["subject"])],
                     "anchorCorrectedPositionsCm": pred[i].tolist(),
                     "anchorFixedPositionsCm": fixed_pred[i].tolist(),
                     "anchorGeometryPositionsCm": geometry_pred[i].tolist(),
                     "targetPositionsCm": vy[i].tolist(),
                     "meshPly": str(p.relative_to(DATA)),
                     "anchorFixedMeshPly": str(fixed_p.relative_to(DATA)),
                     "anchorGeometryMeshPly": str(geometry_p.relative_to(DATA)),
                     "triangles": faces.tolist(),
                     "meshMeasurements": {"raw": measurements(vx[i]),
                         "visibilitySmoothBaseline": measurements(old_by_subject[int(row["subject"])]),
                         "anchorCorrected": measurements(pred[i]),
                         "anchorFixed": measurements(fixed_pred[i]),
                         "anchorGeometry": measurements(geometry_pred[i]),
                         "registeredTargetMappedToFaceStudioTopology": measurements(vy_surface[i]),
                         "registeredTargetWithDirectScanAnchors": measurements(vy[i])}})
    result = {"dataset": "RealDenseFace-Ava256 held-out validation", "trainingSubjects": n,
              "validationSubjects": len(va), "selected": {"mode": "coordinates", "rank": ratio_selected["rank"], "ridge": ratio_selected["ridge"]},
              "geometrySelected": geometry_selected, "ratioSelected": ratio_selected,
              "targetDefinition": "Original target is the closest registered scan surface point for each Face Studio vertex after the fixed four-anchor alignment. Revised target replaces vertices 129, 358, 133 and 362 with the exact UV-atlas scan anchor points inverse-transformed into the observed Face Studio frame; all other vertices remain closest-surface targets.",
              "selectionProtocol": "Ridge rank and penalty are selected on the 232 training subjects using five-fold subject-held-out CV. The ratio candidate is the lowest official scan-anchor ratio MAPE among models whose whole-vertex error is within .1 mm of the best training candidate. The validation identities are never used for target or model selection.",
              "trainingOof": train_summary, "rows": rows}
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "trainingOof": train_summary}, indent=2))


if __name__ == "__main__":
    main()
