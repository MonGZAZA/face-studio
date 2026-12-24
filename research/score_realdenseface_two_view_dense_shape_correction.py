"""Train and select a dense-shape corrector on matched two-view inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import (
    MODES, PENALTIES, canonical_fs, dense_shape, fit_model, predict,
)
from score_realdenseface_dense_uv_correction import measurements, write_ply
from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
TRAIN_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
VAL_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects"
OUT = DATA / "realdenseface-two-view-dense-shape-correction-predictions.json"
BLEND_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def main() -> None:
    source = json.loads(TARGETS.read_text(encoding="utf-8"))
    tr, va = source["datasets"]["train"]["rows"], source["datasets"]["validation"]["rows"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in va], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr], dtype=np.float64)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in va], dtype=np.float64)
    dense_train = np.asarray([dense_shape(int(r["subject"]), TRAIN_UV, face_ids, bary,
        np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in tr])
    dense_val = np.asarray([dense_shape(int(r["subject"]), VAL_UV, face_ids, bary,
        np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in va])
    ids = np.asarray([int(r["subject"]) for r in tr])
    refs = np.asarray([r["referenceRatio"] for r in tr], dtype=np.float64)

    candidates = []
    for mode in MODES:
        for penalty in PENALTIES:
            fold_predictions = []
            for fold in range(5):
                fit = np.flatnonzero(ids % 5 != fold)
                held = np.flatnonzero(ids % 5 == fold)
                model = fit_model(x[fit], y[fit], dense_train[fit], mode, penalty, rank=50)
                pred = predict(model, x[held], dense_train[held])
                fold_predictions.append((held, pred))
            for alpha in BLEND_ALPHAS:
                err, ratio_err = [], []
                for held, pred in fold_predictions:
                    blended = x[held] + alpha * (pred - x[held])
                    err.extend(np.linalg.norm((blended-y[held]).reshape(-1, 468, 3), axis=2).mean(axis=1)*10.)
                    ratio_err.extend(np.abs(np.asarray([ratio(p) for p in blended]) / refs[held] - 1)*100)
                candidates.append({"mode": mode, "ridge": penalty, "blendAlpha": alpha,
                                   "oofWholeVertexErrorMm": float(np.mean(err)),
                                   "oofScanAnchorRatioMapePercent": float(np.mean(ratio_err))})
    selected = min(candidates, key=lambda r: r["oofWholeVertexErrorMm"])
    model = fit_model(x, y, dense_train, selected["mode"], selected["ridge"], rank=50)
    unblended_prediction = predict(model, vx, dense_val)
    prediction = vx + selected["blendAlpha"] * (unblended_prediction - vx)
    control = fit_model(x, y, dense_train, "coordinates", 10., rank=50)
    coordinate_prediction = predict(control, vx, dense_val)
    out_dir = DATA / "realdenseface-two-view-dense-shape-correction-meshes"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for i, row in enumerate(va):
        subject = int(row["subject"])
        path = out_dir / f"subject-{subject:03d}.ply"
        write_ply(path, prediction[i], fs_faces)
        rows.append({**row, "coordinateCorrectedPositionsCm": coordinate_prediction[i].tolist(),
                     "blendedPositionsCm": prediction[i].tolist(), "denseShapeCuePositionsCm": prediction[i].tolist(),
                     "triangles": fs_faces.tolist(), "meshPly": str(path.relative_to(DATA)),
                     "meshMeasurements": {"raw": measurements(vx[i]),
                         "coordinateOnlyDirectAnchorControl": measurements(coordinate_prediction[i]),
                         "denseShapeCueSelected": measurements(prediction[i]),
                         "registeredTargetWithDirectScanAnchors": measurements(vy[i])}})
    result = {"dataset": "RealDenseFace-Ava256 held-out validation, fixed two-view input protocol",
              "viewCount": 2, "fixedOriginalViews": [0, 4],
              "trainingSubjects": len(tr), "validationSubjects": len(va),
              "selectionProtocol": "Five-fold subject-held-out CV on 232 train identities; mode, ridge, and residual blend alpha selected on whole-vertex scan target error. Validation labels excluded.",
              "selected": selected, "candidateScores": candidates,
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_dist.mean()), "p95": float(np.quantile(mapping_dist, .95))},
              "rows": rows}
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected, "candidates": len(candidates),
                      "trainSubjects": len(tr), "validationSubjects": len(va)}, indent=2))


if __name__ == "__main__":
    main()
