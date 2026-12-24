"""Test dense per-view UV cues with direct scan-anchor mesh targets.

Hyperparameter selection is subject-held-out on the 232 RealDenseFace train
subjects. The 11 official validation scans are scored once after selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import canonical_fs
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_uv_correction import (
    TRAIN_UV, VALID_UV, TARGETS_PATH, dense_uv_features, fit_model, predict,
    measurements, write_ply,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASELINE = DATA / "realdenseface-anchor-corrected-shape-predictions.json"
OUT = DATA / "realdenseface-anchor-corrected-uv-cues-predictions.json"
MODES = ("coordinates", "uv_mean", "uv_full")
PENALTIES = (.1, 1., 10., 100.)
FOLDS = 5


def main() -> None:
    data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    train_rows = data["datasets"]["train"]["rows"]
    val_rows = data["datasets"]["validation"]["rows"]
    template, faces = canonical_fs()
    anchor_data = json.loads(BASELINE.read_text(encoding="utf-8"))
    from score_realdenseface_dense_uv_correction import atlas_targets
    targets, _ = atlas_targets()
    x = np.asarray([r["positionsCm"] for r in train_rows], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in train_rows], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in val_rows], dtype=np.float64)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in val_rows], dtype=np.float64)
    tc = np.asarray([dense_uv_features(int(r["subject"]), TRAIN_UV, targets) for r in train_rows])
    vc = np.asarray([dense_uv_features(int(r["subject"]), VALID_UV, targets) for r in val_rows])
    subjects = np.asarray([int(r["subject"]) for r in train_rows])
    references = np.asarray([r["referenceRatio"] for r in train_rows], dtype=np.float64)

    candidates = []
    for mode in MODES:
        for penalty in PENALTIES:
            vertex_errors, ratio_errors = [], []
            for fold in range(FOLDS):
                fit = np.flatnonzero(subjects % FOLDS != fold)
                held = np.flatnonzero(subjects % FOLDS == fold)
                model = fit_model(x[fit], y[fit], tc[fit], penalty, mode, rank=50)
                pred = predict(model, x[held], tc[held])
                vertex_errors.extend(np.linalg.norm((pred-y[held]).reshape(-1, 468, 3), axis=2).mean(axis=1)*10.)
                ratio_errors.extend(np.abs(np.asarray([ratio(p) for p in pred]) / references[held] - 1) * 100)
            candidates.append({"mode": mode, "ridge": penalty,
                               "oofWholeVertexErrorMm": float(np.mean(vertex_errors)),
                               "oofScanAnchorRatioMapePercent": float(np.mean(ratio_errors))})
    selected = min(candidates, key=lambda c: c["oofWholeVertexErrorMm"])
    model = fit_model(x, y, tc, selected["ridge"], selected["mode"], rank=50)
    control = fit_model(x, y, np.zeros_like(tc), 10., "coordinates", rank=50)
    selected_pred = predict(model, vx, vc)
    control_pred = predict(control, vx, np.zeros_like(vc))

    baseline_by_subject = {int(r["subject"]): r for r in anchor_data["rows"]}
    mesh_dir = DATA / "realdenseface-anchor-corrected-uv-cues-meshes"
    mesh_dir.mkdir(exist_ok=True)
    rows = []
    for i, source in enumerate(val_rows):
        subject = int(source["subject"])
        baseline = baseline_by_subject[subject]
        if not np.allclose(vx[i], baseline["positionsCm"], atol=1e-9, rtol=0):
            raise ValueError(f"Frozen validation input mismatch for subject {subject}")
        path = mesh_dir / f"subject-{subject:03d}.ply"
        write_ply(path, selected_pred[i], faces)
        rows.append({**baseline,
                     "coordinateCorrectedPositionsCm": control_pred[i].tolist(),
                     "blendedPositionsCm": selected_pred[i].tolist(),
                     "denseUvSelectedPositionsCm": selected_pred[i].tolist(),
                     "targetPositionsCm": vy[i].tolist(),
                     "triangles": faces.tolist(),
                     "meshPly": str(path.relative_to(DATA)),
                     "meshMeasurements": {**baseline["meshMeasurements"],
                         "coordinateOnlyDirectAnchorControl": measurements(control_pred[i]),
                         "denseUvDirectAnchorSelected": measurements(selected_pred[i])}})
    result = {
        "dataset": "RealDenseFace-Ava256 held-out validation",
        "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
        "targetDefinition": "Closest registered scan surface targets with four scan-atlas anchor endpoints inverse-transformed to the Face Studio frame.",
        "method": "Rank-50 correction with coordinate features or per-vertex five-view UV correspondence confidence features.",
        "selectionProtocol": "Five-fold subject-held-out CV on the 232 official train identities selects the mode and ridge by whole-vertex target error; validation labels are not used for selection.",
        "selected": selected,
        "coordinateOnlyDirectAnchorControl": {"rank": 50, "ridge": 10.0},
        "candidateScores": candidates,
        "uvCueDefinition": "The existing dense UV cues: mean nearest atlas residual, across-view residual standard deviation, mean local inverse-map pixel spread, and supported-view count, computed from five UVFaceFusion maps per subject.",
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "coordinateOnlyCandidate": next(c for c in candidates if c["mode"] == "coordinates" and c["ridge"] == 10.),
                      "candidateCount": len(candidates), "meshCount": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
