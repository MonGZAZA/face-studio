"""Select a two-view mesh correction with equal weight on shape and nose measures.

All candidate selection uses five-fold subject-held-out RealDenseFace training
predictions. The 11 validation identities and external 3dMDLab scans are not
used to choose the model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import MODES, PENALTIES, canonical_fs, dense_shape, fit_model, predict
from score_realdenseface_dense_uv_correction import measurements, write_ply
from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-two-view-shape-targets.json"
TRAIN_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
VAL_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-validation-all/subjects"
OUT = DATA / "realdenseface-two-view-anatomical-balanced-predictions.json"
METRICS = ("wholeVertexMm", "alarRatioApePercent", "noseLengthApePercent",
           "nasalHeightApePercent", "noseDepthApePercent")
BLEND_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
NOSE_WEIGHT_PEAKS = (1.0, 1.5, 2.0, 3.0, 4.0)


def metric_values(points: np.ndarray, target_points: np.ndarray, target_ratio: float) -> dict[str, float]:
    pred = measurements(points)
    truth = measurements(target_points)
    ape = lambda key: abs(pred[key] / max(abs(truth[key]), 1e-8) - 1.0) * 100
    return {
        "wholeVertexMm": float(np.linalg.norm((points - target_points).reshape(468, 3), axis=1).mean() * 10),
        "alarRatioApePercent": abs(ratio(points) / target_ratio - 1.0) * 100,
        "noseLengthApePercent": ape("noseLengthCm"),
        "nasalHeightApePercent": ape("nasalHeightCm"),
        "noseDepthApePercent": ape("noseDepthCm"),
    }


def nasal_output_weights(template: np.ndarray, peak: float) -> np.ndarray:
    """Smoothly emphasize nose and alar vertices in the training target basis."""
    p = np.asarray(template, dtype=np.float64).reshape(468, 3)
    eye_width = float(np.linalg.norm(p[133] - p[362]))
    centers = p[np.asarray((168, 4, 2, 129, 358))]
    d2 = np.min(np.sum((p[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
    influence = np.exp(-d2 / (2 * (0.55 * eye_width) ** 2))
    return (1.0 + (peak - 1.0) * influence)[:, None] * np.ones((1, 3))


def main() -> None:
    source = json.loads(TARGETS.read_text(encoding="utf-8"))
    tr, va = source["datasets"]["train"]["rows"], source["datasets"]["validation"]["rows"]
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    weights = nasal_output_weights(fs_template, 1.0)
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64).reshape(-1, 468, 3)
    vx = np.asarray([r["positionsCm"] for r in va], dtype=np.float64).reshape(-1, 468, 3)
    y = np.asarray([corrected_target(r) for r in tr], dtype=np.float64)
    vy = np.asarray([corrected_target(r) for r in va], dtype=np.float64)
    dense_train = np.asarray([dense_shape(int(r["subject"]), TRAIN_UV, face_ids, bary, x[i], uv_faces)
                              for i, r in enumerate(tr)])
    dense_val = np.asarray([dense_shape(int(r["subject"]), VAL_UV, face_ids, bary, vx[i], uv_faces)
                            for i, r in enumerate(va)])
    ids = np.asarray([int(r["subject"]) for r in tr])
    refs = np.asarray([float(r["referenceRatio"]) for r in tr])
    baseline_values = []
    fold_cache = []
    for fold in range(5):
        fit = np.flatnonzero(ids % 5 != fold)
        held = np.flatnonzero(ids % 5 == fold)
        fold_cache.append((fit, held))
        baseline_values.extend([metric_values(x[i], y[i], refs[i]) for i in held])
    baseline = {metric: float(np.mean([row[metric] for row in baseline_values])) for metric in METRICS}
    candidates = []
    for mode in MODES:
        for penalty in PENALTIES:
            for peak in NOSE_WEIGHT_PEAKS:
                weights = nasal_output_weights(fs_template, peak)
                y_weighted = y * weights[None, :, :]
                fold_predictions = []
                for fit, held in fold_cache:
                    model = fit_model(x[fit].reshape(len(fit), -1), y_weighted[fit].reshape(len(fit), -1),
                                      dense_train[fit], mode, penalty, rank=50)
                    pred_weighted = predict(model, x[held].reshape(len(held), -1), dense_train[held]).reshape(-1, 468, 3)
                    pred = pred_weighted / weights[None, :, :]
                    fold_predictions.append((held, pred))
                for alpha in BLEND_ALPHAS:
                    observations = []
                    for held, pred in fold_predictions:
                        blended = x[held] + alpha * (pred - x[held])
                        observations.extend([metric_values(blended[j], y[i], refs[i])
                                             for j, i in enumerate(held)])
                    scores = {metric: float(np.mean([row[metric] for row in observations])) for metric in METRICS}
                    relative_terms = {metric: scores[metric] / max(baseline[metric], 1e-8) for metric in METRICS}
                    candidates.append({"mode": mode, "ridge": penalty, "blendAlpha": alpha,
                                       "nasalWeightPeak": peak, "oofMetrics": scores,
                                       "relativeToRawBaseline": relative_terms,
                                       "equalWeightJointScore": float(np.mean(list(relative_terms.values())))})
    selected = min(candidates, key=lambda row: row["equalWeightJointScore"])
    weights = nasal_output_weights(fs_template, float(selected["nasalWeightPeak"]))
    model = fit_model(x.reshape(len(x), -1), (y * weights[None, :, :]).reshape(len(y), -1), dense_train,
                      selected["mode"], selected["ridge"], rank=50)
    unblended = predict(model, vx.reshape(len(vx), -1), dense_val).reshape(-1, 468, 3) / weights[None, :, :]
    prediction = vx + float(selected["blendAlpha"]) * (unblended - vx)
    val_rows = []
    out_dir = DATA / "realdenseface-two-view-anatomical-balanced-meshes"
    out_dir.mkdir(exist_ok=True)
    for i, row in enumerate(va):
        mesh = out_dir / f"subject-{int(row['subject']):03d}.ply"
        write_ply(mesh, prediction[i], fs_faces)
        val_rows.append({"subject": int(row["subject"]), "positionsCm": prediction[i].reshape(-1).tolist(),
                         "meshPly": str(mesh.relative_to(DATA)),
                         "referenceRatio": float(row["referenceRatio"]),
                         "predictedRatio": ratio(prediction[i]), "measurements": measurements(prediction[i]),
                         "metrics": metric_values(prediction[i], vy[i], float(row["referenceRatio"]))})
    raw_val = {metric: float(np.mean([metric_values(vx[i], vy[i], float(row["referenceRatio"]))[metric]
                                      for i, row in enumerate(va)])) for metric in METRICS}
    selected_val = {metric: float(np.mean([row["metrics"][metric] for row in val_rows])) for metric in METRICS}
    result = {"dataset": "RealDenseFace-Ava256; fixed two-view input protocol", "trainingSubjects": len(tr),
              "validationSubjects": len(va), "selection": "Five-fold subject-held-out train CV; equal-weight mean of each metric divided by its raw Face Studio OOF baseline.",
              "metrics": list(METRICS), "nasalWeightDefinition": "Gaussian vertex weights centered at Face Studio landmarks 168, 4, 2, 129, 358; sigma=0.55 canonical IWD; peak selected from 1, 1.5, 2, 3, 4 using training OOF only.",
              "rawOofBaseline": baseline, "selected": selected,
              "candidateCount": len(candidates), "candidateScores": candidates,
              "validationRawFaceStudio": raw_val, "validationSelected": selected_val,
              "validationRows": val_rows,
              "mappingDistanceCanonicalUnits": {"mean": float(mapping_dist.mean()), "p95": float(np.quantile(mapping_dist, .95))}}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "rawOofBaseline": baseline, "validationRawFaceStudio": raw_val,
                      "validationSelected": selected_val}, indent=2))


if __name__ == "__main__":
    main()
