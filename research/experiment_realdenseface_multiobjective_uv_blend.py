"""Training-only CV and held-out validation for UV-mesh/correction blending."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import (
    UV_ROOT, canonical_fs, dense_shape, fit_model, predict,
)
from score_realdenseface_dense_uv_correction import TARGETS_PATH

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SWEEP = DATA / "realdenseface-dense-cue-multiobjective-sweep.json"
VAL_UV = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
OUT = DATA / "realdenseface-multiobjective-uv-blend-ablation.json"
NOSE_IDS = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)


def score(pred: np.ndarray, target: np.ndarray, refs: np.ndarray) -> dict[str, float]:
    whole = np.linalg.norm(pred - target, axis=2).mean(axis=1) * 10.0
    nose = np.linalg.norm(pred[:, NOSE_IDS] - target[:, NOSE_IDS], axis=2).mean(axis=1) * 10.0
    ratios = np.asarray([ratio(vertices) for vertices in pred])
    ratio_ape = np.abs(ratios / refs - 1.0) * 100.0
    return {"wholeVertexMeanMm": float(whole.mean()), "nose12VertexMeanMm": float(nose.mean()),
            "widthRatioMapePercent": float(ratio_ape.mean()),
            "subjectRows": [{"wholeVertexMeanMm": float(w), "nose12VertexMeanMm": float(n),
                             "widthRatioApePercent": float(r)}
                            for w, n, r in zip(whole, nose, ratio_ape, strict=True)]}


def main() -> None:
    target_data = json.loads(TARGETS_PATH.read_text(encoding="utf-8"))
    sweep = json.loads(SWEEP.read_text(encoding="utf-8"))
    config = sweep["selected"]["wholeFacePrimary"]
    train_rows = target_data["datasets"]["train"]["rows"]
    val_rows = target_data["datasets"]["validation"]["rows"]
    subject_ids = np.asarray([int(row["subject"]) for row in train_rows])
    x = np.asarray([row["positionsCm"] for row in train_rows], dtype=np.float64).reshape(-1, 468, 3)
    y = np.asarray([corrected_target(row).reshape(468, 3) for row in train_rows])
    refs = np.asarray([row["referenceRatio"] for row in train_rows], dtype=np.float64)

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    fs_template, _ = canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    dense_train = np.asarray([
        dense_shape(int(row["subject"]), UV_ROOT, face_ids, bary, x[index], uv_faces)
        for index, row in enumerate(train_rows)
    ])

    oof_prediction = np.zeros_like(y)
    for fold in range(5):
        fit_indices = np.flatnonzero(subject_ids % 5 != fold)
        held_indices = np.flatnonzero(subject_ids % 5 == fold)
        model = fit_model(x[fit_indices].reshape(len(fit_indices), -1),
                          y[fit_indices].reshape(len(fit_indices), -1), dense_train[fit_indices],
                          config["mode"], config["ridge"], rank=int(config["rank"]))
        oof_prediction[held_indices] = predict(
            model, x[held_indices].reshape(len(held_indices), -1), dense_train[held_indices]
        ).reshape(-1, 468, 3)

    alphas = np.linspace(0.0, 1.0, 21)
    cv_rows = []
    for alpha in alphas:
        blended = dense_train + alpha * (oof_prediction - dense_train)
        result = score(blended, y, refs)
        cv_rows.append({"alpha": float(alpha), **{key: value for key, value in result.items()
                                                   if key != "subjectRows"}})
    selected = min(cv_rows, key=lambda row: row["wholeVertexMeanMm"])

    val_x = np.asarray([row["positionsCm"] for row in val_rows], dtype=np.float64).reshape(-1, 468, 3)
    val_y = np.asarray([corrected_target(row).reshape(468, 3) for row in val_rows])
    val_refs = np.asarray([row["referenceRatio"] for row in val_rows], dtype=np.float64)
    val_dense = np.asarray([
        dense_shape(int(row["subject"]), VAL_UV, face_ids, bary, val_x[index], uv_faces)
        for index, row in enumerate(val_rows)
    ])
    final_model = fit_model(x.reshape(len(x), -1), y.reshape(len(y), -1), dense_train,
                            config["mode"], config["ridge"], rank=int(config["rank"]))
    val_prediction = predict(final_model, val_x.reshape(len(val_x), -1), val_dense).reshape(-1, 468, 3)
    validation = {}
    for alpha in (0.0, float(selected["alpha"]), 0.75, 1.0):
        prediction = val_dense + alpha * (val_prediction - val_dense)
        validation[str(alpha)] = score(prediction, val_y, val_refs)

    result = {
        "dataset": "RealDenseFace-Ava256",
        "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
        "correctionConfiguration": config,
        "blendDefinition": "UVFaceFusion mesh mapped to Face Studio topology + alpha * (scan-trained prediction - mapped UVFaceFusion mesh)",
        "selection": "Five-fold subject-held-out training OOF; alpha minimizes whole-vertex mean error. No validation or external labels select alpha.",
        "alphas": [float(value) for value in alphas],
        "trainingOof": cv_rows,
        "selectedAlpha": selected,
        "validation": validation,
        "templateMappingDistanceCanonicalUnits": {"mean": float(mapping_distance.mean()),
                                                     "p95": float(np.quantile(mapping_distance, .95))},
    }
    OUT.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"selectedAlpha": selected, "validation": {
        key: {metric: value for metric, value in scores.items() if metric != "subjectRows"}
        for key, scores in validation.items()}, "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
