"""Train-only nose-weight sweep with a two-view input protocol.

This transfers the 12-vertex nose-weight idea to the existing two-view
RealDenseFace cohort. Hyperparameters are selected by subject-held-out
training CV; the 11 validation subjects and 3dMDLab scans are not used for
selection. The frozen model outputs both a 468-vertex PLY and measurements
derived from that mesh for RealDenseFace validation and two-view 3dMDLab.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
TRAIN_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
VAL_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects"
EXT_UV = DATA / "dense-benchmark/uvfacefusion/3dmdlab-real-all/subjects"
EXT_FS = DATA / "3dmdlab-face-studio-meshes.json"
OUT = DATA / "realdenseface-two-view-nose-weight-sweep.json"
VAL_DIR = DATA / "realdenseface-two-view-nose-weight-validation-meshes"
EXT_DIR = DATA / "realdenseface-two-view-nose-weight-3dmdlab-meshes"
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)
NOSE = np.asarray((168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327), dtype=np.int64)
MODES = ("coordinates", "coordinates_plus_dense_shape", "coordinates_plus_dense_residual")
RANKS = (50, 100)
RIDGES = (1.0, 10.0, 100.0)
NOSE_WEIGHTS = (1.0, 2.0, 4.0, 8.0, 16.0)
FOLDS = 5
WHOLE_TOLERANCE_MM = 0.10
NOSE_TOLERANCE_MM = 0.10


def boot_ci(delta: np.ndarray, seed: int) -> list[float]:
    values = np.asarray(delta, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(values, (50_000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(draws, (0.025, 0.975))]


def weight_map(weight: float) -> np.ndarray:
    result = np.ones(468, dtype=np.float64)
    result[NOSE] = weight
    return result


def metrics(pred: np.ndarray, target: np.ndarray, target_ratio: float) -> dict:
    p = np.asarray(pred, dtype=np.float64).reshape(468, 3)
    t = np.asarray(target, dtype=np.float64).reshape(468, 3)
    m_pred, m_truth = measurements(p), measurements(t)
    per_vertex_mm = np.linalg.norm((p - t) * 10.0, axis=1)
    return {
        "wholeVertexMeanMm": float(per_vertex_mm.mean()),
        "nose12VertexMeanMm": float(per_vertex_mm[NOSE].mean()),
        "widthRatioApePercent": float(abs(ratio(p) / max(target_ratio, 1e-9) - 1) * 100),
        "noseLengthApePercent": float(abs(m_pred["noseLengthCm"] / max(m_truth["noseLengthCm"], 1e-9) - 1) * 100),
        "nasalHeightApePercent": float(abs(m_pred["nasalHeightCm"] / max(m_truth["nasalHeightCm"], 1e-9) - 1) * 100),
        "tipDepthApePercent": float(abs(m_pred["noseDepthCm"] / max(m_truth["noseDepthCm"], 1e-9) - 1) * 100),
        "measurementMaeMm": {
            key: float(abs(m_pred[key] - m_truth[key]) * 10)
            for key in ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")
        },
    }


def paired(candidate: list[dict], baseline: list[dict], metric: str, seed: int) -> dict:
    a = np.asarray([row[metric] for row in candidate], dtype=np.float64)
    b = np.asarray([row[metric] for row in baseline], dtype=np.float64)
    delta = a - b
    return {"candidateMean": float(a.mean()), "baselineMean": float(b.mean()),
            "candidateMinusBaseline": float(delta.mean()), "ci95": boot_ci(delta, seed),
            "candidateBetter": int(np.sum(delta < 0)), "candidateWorse": int(np.sum(delta > 0))}


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train, validation = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    subject_ids = np.asarray([int(row["subject"]) for row in train], dtype=np.int64)
    x = np.asarray([row["positionsCm"] for row in train], dtype=np.float64)
    y = np.asarray([corrected_target(row).reshape(-1) for row in train], dtype=np.float64)
    vx = np.asarray([row["positionsCm"] for row in validation], dtype=np.float64)
    vy = np.asarray([corrected_target(row).reshape(-1) for row in validation], dtype=np.float64)
    refs = np.asarray([row["referenceRatio"] for row in train], dtype=np.float64)
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    dense_train = np.asarray([
        dense_shape(int(row["subject"]), TRAIN_UV, face_ids, bary,
                    np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
        for row in train
    ])
    dense_val = np.asarray([
        dense_shape(int(row["subject"]), VAL_UV, face_ids, bary,
                    np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
        for row in validation
    ])

    folds = [(np.flatnonzero(subject_ids % FOLDS != fold), np.flatnonzero(subject_ids % FOLDS == fold))
             for fold in range(FOLDS)]
    cv_candidates = []
    for mode in MODES:
        for rank in RANKS:
            for ridge in RIDGES:
                for nose_weight in NOSE_WEIGHTS:
                    fold_scores = []
                    for fit, held in folds:
                        model = fit_model(x[fit], y[fit], dense_train[fit], mode, ridge,
                                          rank=rank, vertex_weights=weight_map(nose_weight))
                        prediction = predict(model, x[held], dense_train[held])
                        fold_scores.extend(metrics(prediction[i], y[row_i], refs[row_i])
                                           for i, row_i in enumerate(held))
                    score = {key: float(np.mean([row[key] for row in fold_scores]))
                             for key in ("wholeVertexMeanMm", "nose12VertexMeanMm", "widthRatioApePercent",
                                         "noseLengthApePercent", "nasalHeightApePercent", "tipDepthApePercent")}
                    score["meanNasalMeasurementApePercent"] = float(np.mean([
                        score["widthRatioApePercent"], score["noseLengthApePercent"],
                        score["nasalHeightApePercent"], score["tipDepthApePercent"]]))
                    cv_candidates.append({"mode": mode, "rank": rank, "ridge": ridge,
                                          "noseVertexWeight": nose_weight, **score})

    best_whole = min(row["wholeVertexMeanMm"] for row in cv_candidates)
    whole_eligible = [row for row in cv_candidates
                      if row["wholeVertexMeanMm"] <= best_whole + WHOLE_TOLERANCE_MM]
    best_nose = min(row["nose12VertexMeanMm"] for row in whole_eligible)
    joint_eligible = [row for row in whole_eligible
                      if row["nose12VertexMeanMm"] <= best_nose + NOSE_TOLERANCE_MM]
    selected = min(joint_eligible, key=lambda row: row["meanNasalMeasurementApePercent"])

    nose_weights = weight_map(float(selected["noseVertexWeight"]))
    final_model = fit_model(x, y, dense_train, str(selected["mode"]), float(selected["ridge"]),
                            rank=int(selected["rank"]), vertex_weights=nose_weights)
    val_prediction = predict(final_model, vx, dense_val).reshape(-1, 468, 3)
    raw_validation = [metrics(vx[i], vy[i], float(validation[i]["referenceRatio"]))
                      for i in range(len(validation))]
    uv_validation = [metrics(dense_val[i], vy[i], float(validation[i]["referenceRatio"]))
                     for i in range(len(validation))]
    corrected_validation = [metrics(val_prediction[i], vy[i], float(validation[i]["referenceRatio"]))
                            for i in range(len(validation))]

    VAL_DIR.mkdir(parents=True, exist_ok=True)
    val_rows = []
    for i, source in enumerate(validation):
        sid = int(source["subject"])
        path = VAL_DIR / f"subject-{sid:03d}.ply"
        write_ply(path, val_prediction[i], fs_faces)
        val_rows.append({"subject": sid, "meshPly": str(path.relative_to(DATA)),
                         "positionsCm": val_prediction[i].reshape(-1).tolist(),
                         "measurements": measurements(val_prediction[i]),
                         "predictedWidthRatio": ratio(val_prediction[i]),
                         "referenceWidthRatio": float(source["referenceRatio"]),
                         "candidateMetrics": corrected_validation[i],
                         "faceStudioMetrics": raw_validation[i], "mappedUvMetrics": uv_validation[i]})

    # Apply the frozen two-view model to the identical two photos used by the
    # external UVFaceFusion benchmark. No 3dMDLab scan values enter prediction.
    external_fs = json.loads(EXT_FS.read_text(encoding="utf-8"))
    ext_rows = []
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    for source in external_fs["rows"]:
        sid = int(source["subject"])
        source_mesh = np.asarray(source["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        dense = dense_shape(sid, EXT_UV, face_ids, bary, source_mesh, uv_faces)
        prediction = predict(final_model, source_mesh.reshape(1, -1), dense[None]).reshape(468, 3)
        path = EXT_DIR / f"subject-{sid:02d}.ply"
        write_ply(path, prediction, fs_faces)
        ext_rows.append({"subject": sid, "meshPly": str(path.relative_to(DATA)),
                         "positionsCm": prediction.reshape(-1).tolist(),
                         "ratio": ratio(prediction), "measurements": measurements(prediction),
                         "inputSha256": source["inputSha256"]})

    comparisons = {}
    metric_keys = ("wholeVertexMeanMm", "nose12VertexMeanMm", "widthRatioApePercent",
                   "noseLengthApePercent", "nasalHeightApePercent", "tipDepthApePercent")
    for idx, key in enumerate(metric_keys):
        comparisons[key] = {
            "candidateMinusFaceStudio": paired(corrected_validation, raw_validation, key, 20271200 + idx),
            "candidateMinusMappedUVFaceFusion": paired(corrected_validation, uv_validation, key, 20271300 + idx),
        }

    output = {
        "dataset": "RealDenseFace-Ava256, matched two-view protocol",
        "trainingSubjects": len(train), "validationSubjects": len(validation),
        "candidateCount": len(cv_candidates), "selectionProtocol":
            "Five-fold subject-held-out CV on the two-view training split. Select among candidates within 0.10 mm of minimum whole-vertex CV error and within 0.10 mm of minimum 12-point nose error; minimize equal-weight mean of width-ratio, nose-length, nasal-height and tip-depth APE. Validation and 3dMDLab scan labels are excluded.",
        "selectionGatesMm": {"wholeFaceTolerance": WHOLE_TOLERANCE_MM, "nose12Tolerance": NOSE_TOLERANCE_MM},
        "selected": selected, "allTrainingCvCandidates": cv_candidates,
        "validation": {"rows": val_rows, "comparisons": comparisons,
                       "meanCandidate": {key: float(np.mean([r[key] for r in corrected_validation])) for key in metric_keys},
                       "meanFaceStudio": {key: float(np.mean([r[key] for r in raw_validation])) for key in metric_keys},
                       "meanMappedUVFaceFusion": {key: float(np.mean([r[key] for r in uv_validation])) for key in metric_keys}},
        "external3dmdlab": {"subjects": len(ext_rows), "adaptedOnExternalScans": False,
                            "viewCondition": "two images, same frozen image manifest as UVFaceFusion",
                            "rows": ext_rows},
        "mappingDistanceCanonicalUnits": {"mean": float(mapping_distance.mean()),
                                           "p95": float(np.quantile(mapping_distance, .95))},
        "limitations": ["RealDenseFace validation identities have been reused in prior research.",
                        "3dMDLab has four independent people and uses self-calibrated camera geometry for scan scoring.",
                        "The 12-point nose score is corresponding-vertex error, not dense nasal surface distance."]
    }
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "validation": {key: output["validation"][key] for key in
                                     ("meanCandidate", "meanFaceStudio", "meanMappedUVFaceFusion", "comparisons")},
                      "externalSubjects": len(ext_rows), "externalMeshes": [row["meshPly"] for row in ext_rows]}, indent=2))


if __name__ == "__main__":
    main()
