"""Predict nose-length/IWD from the mesh and locally constrain the tip geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from evaluate_realdenseface_corrector_on_ast import paired_delta, score, summarize
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "dense-benchmark" / "nose-length-mesh-constraint-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark" / "nose-length-mesh-constraint-ast-meshes"
FOLDS = 5
RIDGES = (0.001, 0.01, 0.1, 1., 10., 100.)
SIGMAS_IWD = (0.08, 0.12, 0.16, 0.22, 0.30, 0.42)
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])
BRIDGE, TIP = 168, 4


def nasal_features(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(468, 3)
    m = measurements(p.reshape(-1))
    iwd = max(m["innerCanthalDistanceCm"], 1e-9)
    return np.log(np.maximum(np.asarray([
        m["noseWidthOverInnerCanthal"],
        m["noseLengthCm"] / iwd,
        m["nasalHeightCm"] / iwd,
        abs(p[TIP, 2] - p[BRIDGE, 2]) / iwd,
    ]), 1e-6))


def fit_ratio_model(features: np.ndarray, targets: np.ndarray, ridge: float) -> dict:
    mu, sd = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    z = (features - mu) / sd
    design = np.column_stack((np.ones(len(z)), z))
    gram = design.T @ design
    penalty = np.eye(gram.shape[0]) * ridge
    penalty[0, 0] = 0
    beta = np.linalg.solve(gram + penalty, design.T @ np.log(np.maximum(targets, 1e-6)))
    return {"featureMean": mu, "featureSd": sd, "beta": beta}


def predict_ratio(model: dict, features: np.ndarray) -> np.ndarray:
    z = (features - model["featureMean"]) / model["featureSd"]
    return np.exp(np.column_stack((np.ones(len(z)), z)) @ model["beta"])


def warp_tip(points: np.ndarray, target_ratio: float, sigma_iwd: float) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(468, 3).copy()
    iwd = max(float(np.linalg.norm(p[133] - p[362])), 1e-8)
    current = float(np.linalg.norm(p[BRIDGE] - p[TIP]))
    target = max(float(target_ratio) * iwd, 1e-8)
    delta = target - current
    axis = (p[TIP] - p[BRIDGE]) / max(current, 1e-8)
    sigma = max(sigma_iwd * iwd, 1e-8)
    weight = np.exp(-.5 * np.sum((p - p[TIP]) ** 2, axis=1) / (sigma * sigma))
    return p + (weight * delta)[:, None] * axis[None, :]


def mean_scores(scores: list[dict]) -> dict[str, float]:
    return {k: float(np.mean([row[k] for row in scores])) for k, v in scores[0].items()
            if isinstance(v, (int, float))}


def main() -> None:
    training = json.loads((DATA / "realdenseface-two-view-shape-targets.json").read_text())["datasets"]["train"]["rows"]
    ids = np.asarray([int(r["subject"]) for r in training])
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    uv_train = DATA / "dense-benchmark/uvfacefusion/realdenseface-two-view-train-all/subjects"
    x = np.asarray([
        dense_shape(int(r["subject"]), uv_train, face_ids, bary,
                    np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
        for r in training
    ])
    truth = np.asarray([corrected_target(r).reshape(468, 3) for r in training])
    target_ratios = np.asarray([
        measurements(t.reshape(-1))["noseLengthCm"] /
        measurements(t.reshape(-1))["innerCanthalDistanceCm"] for t in truth
    ])
    features = np.asarray([nasal_features(p) for p in x])

    ratio_errors = {ridge: [] for ridge in RIDGES}
    oof_ratios: dict[float, np.ndarray] = {ridge: np.zeros(len(training)) for ridge in RIDGES}
    for fold in range(FOLDS):
        fit, hold = np.flatnonzero(ids % FOLDS != fold), np.flatnonzero(ids % FOLDS == fold)
        for ridge in RIDGES:
            model = fit_ratio_model(features[fit], target_ratios[fit], ridge)
            pred = predict_ratio(model, features[hold])
            oof_ratios[ridge][hold] = pred
            ratio_errors[ridge].extend((np.abs(pred / target_ratios[hold] - 1) * 100).tolist())
    selected_ridge = min(RIDGES, key=lambda ridge: float(np.mean(ratio_errors[ridge])))
    oof_prediction = oof_ratios[selected_ridge]
    baseline_scores = [score(x[i], truth[i]) for i in range(len(training))]
    sigma_scores: dict[float, list[dict]] = {sigma: [] for sigma in SIGMAS_IWD}
    for i in range(len(training)):
        for sigma in SIGMAS_IWD:
            sigma_scores[sigma].append(score(warp_tip(x[i], oof_prediction[i], sigma), truth[i]))
    gate = {"whole468MeanErrorMm": mean_scores(baseline_scores)["whole468MeanErrorMm"] + .10,
            "nose12MeanErrorMm": mean_scores(baseline_scores)["nose12MeanErrorMm"] + .10}
    eligible = []
    sigma_cv = []
    for sigma, scores in sigma_scores.items():
        summary = mean_scores(scores)
        summary["sigmaIwd"] = sigma
        summary["lengthRatioMapePercent"] = float(np.mean(np.abs(oof_prediction / target_ratios - 1) * 100))
        summary["objective"] = float(np.mean(np.log((np.asarray([s["noseLengthMaeMm"] for s in scores]) + .1) /
                                                    (np.asarray([s["noseLengthMaeMm"] for s in baseline_scores]) + .1))))
        summary["wholeGeometryWithinGate"] = summary["whole468MeanErrorMm"] <= gate["whole468MeanErrorMm"]
        summary["nosePointsWithinGate"] = summary["nose12MeanErrorMm"] <= gate["nose12MeanErrorMm"]
        sigma_cv.append(summary)
        if summary["wholeGeometryWithinGate"] and summary["nosePointsWithinGate"]:
            eligible.append(summary)
    selected_sigma = min(eligible, key=lambda row: (row["objective"], row["nose12MeanErrorMm"]))["sigmaIwd"] if eligible else min(SIGMAS_IWD)

    final_model = fit_ratio_model(features, target_ratios, selected_ridge)
    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text())
    fs_rows = {int(r["subject"]): r for r in json.loads((DATA / "five-view-mesh-predictions.json").read_text())["rows"]}
    previous = {int(r["subject"]): r for r in json.loads((DATA / "dense-benchmark/two-view-nasal-patch-ast-transfer.json").read_text())["rows"]}
    manifest = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text())
    hashes = {(int(s), int(v)): h for s, v, h in manifest["input_images"]}
    uv_all = DATA / "dense-benchmark/uvfacefusion/all/subjects"
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3)
    rows = []
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for item in replay["rows"]:
        sid = int(item["subject"])
        if sid not in fs_rows or sid not in previous:
            continue
        if any(hashes.get((sid, view)) != digest for view, digest in enumerate(item["sha256"])):
            raise ValueError(f"AST/{sid}: image hash mismatch")
        raw = np.asarray(fs_rows[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        _, actual_faces = read_ply(uv_all / str(sid) / "result.ply")
        if not np.array_equal(actual_faces, uv_faces):
            raise ValueError(f"AST/{sid}: UVFaceFusion topology mismatch")
        base = dense_shape(sid, uv_all, face_ids, bary, raw, uv_faces)
        predicted_ratio = float(predict_ratio(final_model, nasal_features(base)[None, :])[0])
        candidate = warp_tip(base, predicted_ratio, selected_sigma)
        ast_truth = np.asarray(truth_all[sid], dtype=np.float64)
        mesh_path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, candidate, fs_faces)
        candidate_score = score(candidate, ast_truth)
        rows.append({"subject": sid, "inputSha256": item["sha256"],
                     "candidateMesh": str(mesh_path.relative_to(DATA)),
                     "meshDerivedMeasurementsCm": measurements(candidate.reshape(-1)),
                     "meshDerivedRatios": {"noseWidthOverInnerCanthal": candidate_score["widthIwdRatio"],
                                           "noseLengthOverInnerCanthal": candidate_score["noseLengthIwdRatio"],
                                           "nasalHeightOverInnerCanthal": candidate_score["noseHeightIwdRatio"]},
                     "predictedNoseLengthOverInnerCanthal": predicted_ratio,
                     "FaceStudio": previous[sid]["FaceStudio"], "UVFaceFusion": previous[sid]["UVFaceFusion"],
                     "NoseLengthMeshConstraint": candidate_score})
    result = {
        "dataset": "AST-Face registered neutral meshes; controlled renders", "subjects": len(rows),
        "trainingDataset": "RealDenseFace-Ava256 two-view train split", "trainSubjects": len(training),
        "features": ["log width/IWD", "log nose length/IWD", "log nasal height/IWD", "log absolute bridge-tip depth/IWD"],
        "selectionProtocol": "Ridge selected by five-fold subject-held-out RealDenseFace length-ratio MAPE. Tip deformation radius selected from OOF scans while requiring whole and 12-point nose error no more than +0.10 mm over the unmodified UVFaceFusion mesh. AST labels are excluded from model and deformation selection.",
        "selectedRidge": float(selected_ridge), "selectedSigmaIwd": float(selected_sigma),
        "trainingOofLengthRatioMapePercent": float(np.mean(ratio_errors[selected_ridge])),
        "trainingOofBaseline": mean_scores(baseline_scores), "trainingOofDeformationCandidates": sigma_cv,
        "trainingGeometryGates": gate, "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping_distance, .95)),
        "limitations": ["AST images are controlled renders from reference geometry, not ordinary photos.",
                        "The length predictor is trained on two-view RealDenseFace and transferred to five-view AST renders.",
                        "Absolute dimensions follow the same seven-landmark rigid alignment protocol as other AST transfer results."],
        "summary": {name: summarize(rows, name) for name in ("FaceStudio", "UVFaceFusion", "NoseLengthMeshConstraint")},
        "paired": {baseline: {metric: paired_delta(rows, "NoseLengthMeshConstraint", baseline, metric, seed)
                              for seed, metric in enumerate(("whole468MeanErrorMm", "nose12MeanErrorMm",
                                                             "widthIwdRatioApePercent", "noseLengthMaeMm",
                                                             "noseHeightMaeMm"), start=1180)}
                    for baseline in ("FaceStudio", "UVFaceFusion")},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "selectedRidge": selected_ridge,
                     "selectedSigmaIwd": selected_sigma,
                     "trainingOofLengthRatioMapePercent": result["trainingOofLengthRatioMapePercent"],
                     "summary": result["summary"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
