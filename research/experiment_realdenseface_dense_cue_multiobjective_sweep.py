"""Train-only rank/ridge sweep for nose-focused dense-cue shape correction."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target, ratio
from score_realdenseface_dense_surface_shape_cues import dense_shape, fit_model, predict, canonical_fs
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
BASELINE = DATA / "realdenseface-anchor-corrected-dense-shape-cues-predictions.json"
TRAIN_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
VAL_UV = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
OUT = DATA / "realdenseface-dense-cue-multiobjective-sweep.json"
OUT_DIR = DATA / "realdenseface-dense-cue-multiobjective-meshes"
ANCHORS = np.asarray([129, 358, 133, 362], dtype=np.int64)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)
MODES = ("coordinates", "coordinates_plus_dense_shape", "coordinates_plus_dense_residual")
PENALTIES = (0.1, 1.0, 10.0, 100.0)
RANKS = (25, 50, 75, 100)
NOSE_VERTEX_WEIGHTS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
WHOLE_TOLERANCE_MM = 0.10


def bootstrap(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    sample = rng.choice(values, (50_000, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(sample, [0.025, 0.975])]


def direct_metrics(pred_cm: np.ndarray, target_row: dict, target_local_cm: np.ndarray) -> dict:
    source_mm = np.asarray(target_row["positionsCm"], dtype=np.float64).reshape(468, 3) * 10
    target_mm = np.asarray(target_local_cm, dtype=np.float64).reshape(468, 3) * 10
    anchors_world = np.asarray(target_row["referencePointsWorld"], dtype=np.float64)
    target_r, target_s, target_t = similarity_transform(source_mm[ANCHORS], anchors_world)
    target_world = target_s * target_mm @ target_r + target_t

    pred_mm = np.asarray(pred_cm, dtype=np.float64).reshape(468, 3) * 10
    pred_r, pred_s, pred_t = similarity_transform(pred_mm[ANCHORS], anchors_world)
    pred_world = pred_s * pred_mm @ pred_r + pred_t
    vertex_error = np.linalg.norm(pred_world - target_world, axis=1)
    mp, mt = measurements(pred_world / 10), measurements(target_world / 10)
    return {"wholeVertexMeanMm": float(vertex_error.mean()),
            "nose12VertexMeanMm": float(vertex_error[NOSE].mean()),
            "ratioApePercent": float(abs(ratio(pred_cm) / float(target_row["referenceRatio"]) - 1) * 100),
            "measurementMaeMm": {k: abs(mp[k] - mt[k]) * 10 for k in
                                 ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")}}


def main() -> None:
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))
    tr = targets["datasets"]["train"]["rows"]
    va = targets["datasets"]["validation"]["rows"]
    train_ids = np.asarray([int(r["subject"]) for r in tr])
    x = np.asarray([r["positionsCm"] for r in tr], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(-1) for r in tr], dtype=np.float64)
    vx = np.asarray([r["positionsCm"] for r in va], dtype=np.float64)
    vy = np.asarray([corrected_target(r).reshape(-1) for r in va], dtype=np.float64)

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    fs_template, fs_faces = canonical_fs()
    face_ids, bary, mapping_dist = project_template(fs_template, uv_template, uv_faces)
    dense_train = np.asarray([dense_shape(int(r["subject"]), TRAIN_UV, face_ids, bary,
                                         np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in tr])
    dense_val = np.asarray([dense_shape(int(r["subject"]), VAL_UV, face_ids, bary,
                                       np.asarray(r["positionsCm"]).reshape(468, 3), uv_faces) for r in va])
    reference_ratios = np.asarray([r["referenceRatio"] for r in tr], dtype=np.float64)
    nose_vertex_weights = np.ones(468, dtype=np.float64)

    candidates = []
    for mode in MODES:
        for rank in RANKS:
            for penalty in PENALTIES:
                for nose_weight in NOSE_VERTEX_WEIGHTS:
                    nose_vertex_weights[:] = 1.
                    nose_vertex_weights[NOSE] = nose_weight
                    all_scores = []
                    for fold in range(5):
                        fit = np.flatnonzero(train_ids % 5 != fold)
                        held = np.flatnonzero(train_ids % 5 == fold)
                        model = fit_model(x[fit], y[fit], dense_train[fit], mode, penalty,
                                          rank=rank, vertex_weights=nose_vertex_weights)
                        pred = predict(model, x[held], dense_train[held])
                        for local_i, row_i in enumerate(held):
                            p = pred[local_i].reshape(468, 3)
                            target = y[row_i].reshape(468, 3)
                            mp, mt = measurements(p), measurements(target)
                            all_scores.append({"subject": int(train_ids[row_i]),
                                "wholeVertexErrorMm": float(np.linalg.norm(p-target, axis=1).mean()*10),
                                "nose12VertexErrorMm": float(np.linalg.norm(p[NOSE]-target[NOSE], axis=1).mean()*10),
                                "ratioApePercent": float(abs(ratio(p)/reference_ratios[row_i]-1)*100),
                                "noseLengthApePercent": float(abs(mp["noseLengthCm"]/mt["noseLengthCm"]-1)*100),
                                "nasalHeightApePercent": float(abs(mp["nasalHeightCm"]/mt["nasalHeightCm"]-1)*100),
                                "noseDepthApePercent": float(abs(mp["noseDepthCm"]/max(mt["noseDepthCm"], 1e-8)-1)*100)})
                    keys = tuple(k for k in all_scores[0] if k != "subject")
                    candidates.append({"mode": mode, "rank": rank, "ridge": penalty,
                        "noseVertexWeight": nose_weight,
                        **{k: float(np.mean([r[k] for r in all_scores])) for k in keys}})

    best_whole = min(candidates, key=lambda r: r["wholeVertexErrorMm"])
    eligible = [r for r in candidates if r["wholeVertexErrorMm"] <=
                best_whole["wholeVertexErrorMm"] + WHOLE_TOLERANCE_MM]
    best_nose = min(eligible, key=lambda r: (r["nose12VertexErrorMm"], r["ratioApePercent"]))
    best_ratio = min(eligible, key=lambda r: (r["ratioApePercent"], r["nose12VertexErrorMm"]))
    selected = {"wholeFacePrimary": best_whole, "noseWithinWholeTolerance": best_nose,
                "ratioWithinWholeTolerance": best_ratio}
    # Select a joint mesh-plus-measurement candidate without allowing a large
    # whole-face or nose-group geometry regression. All four error terms are
    # relative errors (%), so the unweighted mean is dimensionless and stable
    # to the units used by the measurement implementation.
    best_nose_geometry = min(candidates, key=lambda r: r["nose12VertexErrorMm"])
    joint_eligible = [r for r in candidates
                      if r["wholeVertexErrorMm"] <= best_whole["wholeVertexErrorMm"] + WHOLE_TOLERANCE_MM
                      and r["nose12VertexErrorMm"] <= best_nose_geometry["nose12VertexErrorMm"] + 0.10]
    for row in candidates:
        row["meanNasalMeasurementApePercent"] = float(np.mean([
            row["ratioApePercent"], row["noseLengthApePercent"],
            row["nasalHeightApePercent"], row["noseDepthApePercent"]]))
    selected["jointMeasurementsWithinGeometryTolerance"] = min(
        joint_eligible, key=lambda r: r["meanNasalMeasurementApePercent"])

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    baseline_by = {int(r["subject"]): r for r in baseline["rows"]}
    results = {"dataset": "RealDenseFace-Ava256 held-out validation", "trainingSubjects": len(tr),
               "validationSubjects": len(va),
               "selection": "All 432 mode/rank/ridge/nose-weight combinations were scored by five-fold subject-held-out training CV only. The nose vertex weight is applied to the 12 canonical alar/bridge/tip anchors during weighted PCA and ridge fitting. The joint-measurement candidate minimizes mean width-ratio, nose-length, nasal-height, and tip-depth APE while staying within 0.10 mm of the best whole-face and best 12-point nose CV errors. Validation identities did not influence selection.",
               "wholeFaceToleranceMm": WHOLE_TOLERANCE_MM, "selected": selected,
               "allTrainingCvCandidates": candidates, "validation": {}}
    OUT_DIR.mkdir(exist_ok=True)
    for label, config in selected.items():
        mode, rank, penalty = config["mode"], config["rank"], config["ridge"]
        weight_map = np.ones(468, dtype=np.float64)
        weight_map[NOSE] = config["noseVertexWeight"]
        model = fit_model(x, y, dense_train, mode, penalty, rank=rank, vertex_weights=weight_map)
        pred = predict(model, vx, dense_val).reshape(-1, 468, 3)
        rows = []
        for i, target_row in enumerate(va):
            sid = int(target_row["subject"])
            metrics = direct_metrics(pred[i], target_row, vy[i])
            uv_metrics = direct_metrics(dense_val[i], target_row, vy[i])
            baseline_pred = baseline_by[sid]["blendedPositionsCm"]
            base_metrics = direct_metrics(baseline_pred, target_row, vy[i])
            mesh = OUT_DIR / label / f"subject-{sid:03d}.ply"
            mesh.parent.mkdir(parents=True, exist_ok=True)
            write_ply(mesh, pred[i], fs_faces)
            rows.append({"subject": sid, "candidate": metrics, "fiveViewDenseCueBaseline": base_metrics,
                         "uvFaceFusionMappedToFaceStudioTopology": uv_metrics,
                         "measurements": measurements(pred[i]), "meshPly": str(mesh.relative_to(DATA))})
        comparison = {}
        metric_keys = ("wholeVertexMeanMm", "nose12VertexMeanMm", "ratioApePercent")
        for m_index, metric in enumerate(metric_keys):
            delta = np.asarray([r["candidate"][metric] - r["fiveViewDenseCueBaseline"][metric] for r in rows])
            comparison[metric] = {"candidateMean": float(np.mean([r["candidate"][metric] for r in rows])),
                "baselineMean": float(np.mean([r["fiveViewDenseCueBaseline"][metric] for r in rows])),
                "candidateMinusBaseline": float(delta.mean()), "pairedBootstrap95": bootstrap(delta, 20261260+m_index),
                "candidateBetterCount": int(np.sum(delta < 0)), "candidateWorseCount": int(np.sum(delta > 0))}
        comparison["versusUVFaceFusionMapped"] = {}
        for m_index, metric in enumerate(metric_keys):
            new = np.asarray([r["candidate"][metric] for r in rows])
            uv = np.asarray([r["uvFaceFusionMappedToFaceStudioTopology"][metric] for r in rows])
            delta = new - uv
            comparison["versusUVFaceFusionMapped"][metric] = {
                "candidateMean": float(new.mean()), "uvFaceFusionMean": float(uv.mean()),
                "candidateMinusUVFaceFusion": float(delta.mean()),
                "pairedBootstrap95": bootstrap(delta, 20261280 + m_index),
                "candidateBetterCount": int(np.sum(delta < 0)), "candidateWorseCount": int(np.sum(delta > 0))}
        comparison["measurementMaeMm"] = {}
        for m_index, key in enumerate(("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")):
            new = np.asarray([r["candidate"]["measurementMaeMm"][key] for r in rows])
            old = np.asarray([r["fiveViewDenseCueBaseline"]["measurementMaeMm"][key] for r in rows])
            delta = new-old
            comparison["measurementMaeMm"][key] = {"candidateMean": float(new.mean()), "baselineMean": float(old.mean()),
                "candidateMinusBaselineMm": float(delta.mean()), "pairedBootstrap95Mm": bootstrap(delta, 20261270+m_index)}
        results["validation"][label] = {"configuration": config, "comparison": comparison, "rows": rows}
    results["mappingDistanceCanonicalUnits"] = {"mean": float(mapping_dist.mean()), "p95": float(np.quantile(mapping_dist, .95))}
    OUT.write_text(json.dumps(results, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({label: {"configuration": value["configuration"], "comparison": value["comparison"]}
                      for label, value in results["validation"].items()}, indent=2))


if __name__ == "__main__":
    main()
