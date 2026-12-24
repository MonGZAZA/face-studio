"""Calibrate frozen 3DWF ratio transfer on RealDenseFace train, test on holdout."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CAPTURE = DATA / "realdenseface-av256-validation"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
UV_TRAIN_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-train-all" / "subjects"
OUT = DATA / "3dwf-ratio-realdenseface-train-calibrated-validation.json"
MESH_OUT = DATA / "3dwf-ratio-realdenseface-train-calibrated-validation-meshes"
sys.path.insert(0, str(ROOT / "research"))

from evaluate_3dwf_nested_sensor_shape_correction import (  # noqa: E402
    ARCHIVE, FACE_TOPOLOGY, MESH_FILE, fold_for,
)
from evaluate_3dwf_input_mesh_only_shape_conditioned_correction import (  # noqa: E402
    canonical_frame, fit_tip_predictor, prepare_photo_only, tip_field,
)
from evaluate_3dwf_shape_conditioned_sensor_correction import fit_predictor  # noqa: E402
from evaluate_3dwf_multiobjective_sensor_shape_correction import (  # noqa: E402
    largest_topology_safe_alpha,
)
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp  # noqa: E402
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality  # noqa: E402
from score_3dwf_dense_pilot import parse_cloud, parse_landmarks  # noqa: E402
from dense_ply_io import read_ply, write_ply, TriangleMesh  # noqa: E402
from score_dense_benchmark import measure, reference_anchors  # noqa: E402
from score_realdenseface_shape_correction_surface import (  # noqa: E402
    FLAME_ASSETS, REGISTRATIONS, sample_surface, similarity_transform, surface_metrics,
)


def fit_fold_models(examples: dict, configs: list[dict], all_ids: list[int]) -> list[dict]:
    models = []
    for outer, config in enumerate(configs):
        train_ids = sorted(sid for sid in all_ids if fold_for(sid) != outer)
        surface = fit_predictor(train_ids, examples, float(config["ridge"]))[0]
        tip = fit_tip_predictor(train_ids, examples, float(config["ridge"]))
        models.append({"surface": surface, "tip": tip, "config": config, "trainIds": train_ids})
    return models


def predict_ratio(vertices: np.ndarray, faces: np.ndarray, models: list[dict]) -> tuple[float, dict]:
    predictions, fold_info = [], []
    fold_ratios = []
    for model in models:
        feature, basis, iod = canonical_frame(vertices)
        config = model["config"]
        surface_delta = (model["surface"](feature) * iod) @ basis.T
        safe_surface, surface_quality = largest_topology_safe_alpha(vertices, surface_delta, 1.0, faces)
        base = vertices + safe_surface * float(config["strength"]) * surface_delta
        tip_delta = (model["tip"](feature) * iod) @ basis.T
        field = tip_field(base, float(config["tipSigmaIod"]))[:, None] * tip_delta[None]
        safe_tip, tip_quality = largest_topology_safe_alpha(base, field, float(config["tipAmplitude"]), faces)
        predictions.append(base + safe_tip * field)
        fold_output = predictions[-1]
        fold_ratios.append(float(np.linalg.norm(fold_output[129] - fold_output[358]) /
                                 np.linalg.norm(fold_output[133] - fold_output[362])))
        fold_info.append({"config": config, "surfaceAlpha": safe_surface, "tipAlpha": safe_tip,
                          "surfaceQuality": surface_quality, "tipQuality": tip_quality})
    average = np.mean(np.stack(predictions), axis=0)
    alpha, quality = largest_topology_safe_alpha(vertices, average - vertices, 1.0, faces)
    output = vertices + alpha * (average - vertices)
    ratio = float(np.linalg.norm(output[129] - output[358]) / np.linalg.norm(output[133] - output[362]))
    spread = float(np.std(np.log(np.maximum(fold_ratios, 1e-12)), ddof=1))
    return ratio, {"ensembleSafeAlpha": alpha, "ensembleTopology": quality,
                   "foldRatios": fold_ratios, "logRatioDisagreementStd": spread,
                   "folds": fold_info}


def fit_calibrator(method: str, predicted: np.ndarray, truth: np.ndarray) -> dict:
    if method == "identity":
        return {"method": method}
    if method == "scale":
        return {"method": method, "scale": float(np.median(truth / predicted))}
    if method == "log_affine":
        slope, intercept = np.polyfit(np.log(predicted), np.log(truth), 1)
        return {"method": method, "slope": float(slope), "intercept": float(intercept)}
    raise ValueError(method)


def apply_calibrator(config: dict, predicted: np.ndarray) -> np.ndarray:
    if config["method"] == "identity":
        return predicted.copy()
    if config["method"] == "scale":
        return predicted * config["scale"]
    return np.exp(config["intercept"] + config["slope"] * np.log(predicted))


def mape(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred / truth - 1.0) * 100.0))


def compare(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (100_000, len(delta)), replace=True).mean(axis=1)
    signs = np.asarray([[1 if mask & (1 << i) else -1 for i in range(len(delta))]
                        for mask in range(1 << len(delta))], dtype=np.float64)
    p = float(np.mean(np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12))
    return {"meanCandidateMinusBaselinePercentagePoints": float(delta.mean()),
            "bootstrapCi95": [float(x) for x in np.quantile(draws, [.025, .975])],
            "exactTwoSidedSignFlipP": p, "subjectsCandidateLower": int((delta < 0).sum()),
            "subjects": len(delta), "perSubjectDelta": delta.tolist()}


def main() -> None:
    train_targets = json.loads((DATA / "realdenseface-shape-correction-targets.json").read_text(encoding="utf-8"))
    train_rows = train_targets["datasets"]["train"]["rows"]
    validation_rows = train_targets["datasets"]["validation"]["rows"]
    dense = json.loads(MESH_FILE.read_text(encoding="utf-8"))
    faces = np.asarray(json.loads(FACE_TOPOLOGY.read_text(encoding="utf-8"))["rows"][0]["triangles"], dtype=np.int64).reshape(-1, 3)
    source_records = {int(row["subject"]): {"vertices": np.asarray(row["positionsCm"], dtype=np.float64).reshape(-1, 3)}
                      for row in dense["rows"]}
    clouds, marks = {}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for sid in source_records:
            clouds[sid], marks[sid] = parse_cloud(archive, sid), parse_landmarks(archive, sid)
    examples = prepare_photo_only(source_records, clouds, marks)
    selection = json.loads((DATA / "3dwf-input-mesh-only-shape-conditioned-correction.json").read_text(encoding="utf-8"))
    configs = [row["selected"] for row in selection["outerFolds"]]
    models = fit_fold_models(examples, configs, sorted(source_records))

    def prediction_for(row: dict) -> tuple[int, float, dict]:
        vertices = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        ratio, detail = predict_ratio(vertices, faces, models)
        return int(row["subject"]), ratio, detail

    train_pred_rows = [prediction_for(row) for row in train_rows]
    val_pred_rows = [prediction_for(row) for row in validation_rows]
    train_ids = np.asarray([item[0] for item in train_pred_rows], dtype=np.int64)
    train_pred = np.asarray([item[1] for item in train_pred_rows], dtype=np.float64)
    train_truth = np.asarray([float(row["referenceRatio"]) for row in train_rows], dtype=np.float64)
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    uv_anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    train_uv = np.asarray([measure(read_ply(UV_TRAIN_ROOT / str(row["subject"]) / "result.ply")[0], uv_anchors)[0]
                           for row in train_rows], dtype=np.float64)
    val_pred = np.asarray([item[1] for item in val_pred_rows], dtype=np.float64)
    val_truth = np.asarray([float(row["referenceRatio"]) for row in validation_rows], dtype=np.float64)
    val_subjects = [int(row["subject"]) for row in validation_rows]

    folds = train_ids % 5
    methods = ("identity", "scale", "log_affine")
    oof = {method: np.full(len(train_rows), np.nan) for method in methods}
    for fold in range(5):
        fit = folds != fold
        held = folds == fold
        for method in methods:
            calibrator = fit_calibrator(method, train_pred[fit], train_truth[fit])
            oof[method][held] = apply_calibrator(calibrator, train_pred[held])
    cv_scores = {"uv_native": mape(train_uv, train_truth)}
    cv_scores.update({method: mape(oof[method], train_truth) for method in methods})
    chosen = min(methods, key=lambda method: (cv_scores[method], methods.index(method)))
    final_calibrator = fit_calibrator(chosen, train_pred, train_truth)
    calibrated_val = apply_calibrator(final_calibrator, val_pred)

    oof_uv = train_uv.copy()
    blend_grid = np.linspace(0.0, 1.0, 21)
    blend_scores = {}
    for alpha in blend_grid:
        blended = np.exp((1.0 - alpha) * np.log(oof_uv) + alpha * np.log(oof[chosen]))
        blend_scores[str(float(alpha))] = mape(blended, train_truth)
    selected_alpha = min(blend_grid, key=lambda alpha: (blend_scores[str(float(alpha))], alpha))
    val_uv = np.asarray([measure(read_ply(UV_ROOT / str(row["subject"]) / "result.ply")[0], uv_anchors)[0]
                         for row in validation_rows], dtype=np.float64)
    selected_val = np.exp((1.0 - selected_alpha) * np.log(val_uv) + selected_alpha * np.log(calibrated_val))
    sigma = float(json.loads((DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json").read_text(encoding="utf-8"))["sigmaEyeWidth"])
    replay = {int(row["subject"]): row for row in json.loads((CAPTURE / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    val_by_subject = {int(row["subject"]): row for row in validation_rows}
    MESH_OUT.mkdir(exist_ok=True)
    val_output = []
    scan_assets = np.load(FLAME_ASSETS, allow_pickle=False)
    scan_faces = scan_assets["faces"].astype(np.int64)
    surface_comparisons = {"candidate": [], "uv": [], "candidateMinusUvMm": []}
    for index, sid in enumerate(val_subjects):
        uv, uv_topology = read_ply(UV_ROOT / str(sid) / "result.ply")
        uv_ratio = float(measure(uv, uv_anchors)[0])
        warped, warp_alpha = local_width_warp(uv, uv_topology, uv_anchors, float(selected_val[index]), sigma)
        warped_ratio = float(measure(warped, uv_anchors)[0])
        quality = mesh_quality(uv, warped, uv_topology)
        write_ply(MESH_OUT / f"subject-{sid:03d}.ply", TriangleMesh(warped, uv_topology))
        row = val_by_subject[sid]
        registration = np.load(REGISTRATIONS / f"{row['sourceSubject']}.npz", allow_pickle=False)
        matching_frame = np.flatnonzero(registration["frame_ids"].astype(str) == str(row["sourceFrame"]))
        if len(matching_frame) != 1:
            raise ValueError(f"Missing/non-unique scan frame for subject {sid}")
        scan_vertices = registration["vertices_world"][int(matching_frame[0])].astype(np.float64)
        target_anchors = np.asarray(row["referencePointsWorld"], dtype=np.float64)
        seed = 20261260 + sid
        target_samples = sample_surface(scan_vertices, scan_faces, seed)
        candidate_anchors = measure(warped, uv_anchors)[1]
        uv_candidate_anchors = measure(uv, uv_anchors)[1]
        for label, mesh, anchors in (("candidate", warped, candidate_anchors), ("uv", uv, uv_candidate_anchors)):
            rotation, scale, translation = similarity_transform(anchors, target_anchors)
            aligned = scale * mesh @ rotation + translation
            predicted_samples = sample_surface(aligned, uv_topology.astype(np.int64), seed)
            surface_comparisons[label].append({
                "surface": surface_metrics(predicted_samples, target_samples)})
        surface_comparisons["candidateMinusUvMm"].append(
            surface_comparisons["candidate"][-1]["surface"]["mean_mm"] -
            surface_comparisons["uv"][-1]["surface"]["mean_mm"])
        truth = val_truth[index]
        val_output.append({"subject": sid, "referenceRatio": float(truth),
            "uncalibrated3dwfRatio": float(val_pred[index]), "calibrated3dwfRatio": float(calibrated_val[index]),
            "blendedTargetRatio": float(selected_val[index]),
            "uvRatio": uv_ratio, "faceStudioRatio": float(replay[sid]["ratio"]),
            "candidateRatio": warped_ratio,
            "raw3dwfMapePercent": abs(val_pred[index] / truth - 1) * 100,
            "candidateErrorPercent": abs(warped_ratio / truth - 1) * 100,
            "uvMapePercent": abs(uv_ratio / truth - 1) * 100,
            "faceStudioMapePercent": abs(float(replay[sid]["ratio"]) / truth - 1) * 100,
            "warpAlpha": warp_alpha, "meshQuality": quality,
            "ensembleInfo": val_pred_rows[index][2],
            "candidateMesh": str((MESH_OUT / f"subject-{sid:03d}.ply").relative_to(DATA))})
    raw_val_error = np.abs(val_pred / val_truth - 1) * 100
    calibrated_error = np.asarray([r["candidateErrorPercent"] for r in val_output])
    uv_error = np.asarray([r["uvMapePercent"] for r in val_output])
    fs_error = np.asarray([r["faceStudioMapePercent"] for r in val_output])
    output = {"dataset": "RealDenseFace-Ava256 registered-scan validation split",
        "trainSubjects": len(train_rows), "validationSubjectsMatched": len(validation_rows),
        "method": "A 3DWF-only input-mesh ratio model is calibrated on RealDenseFace training scans, then its ratio is applied to native UVFaceFusion meshes by the fixed local alar warp.",
        "calibrationProtocol": "Five-fold subject-disjoint OOF calibration on the 232-subject RealDenseFace train split compared identity, median multiplicative scale, and log-affine regression. Lowest OOF MAPE selects one method; refit on all train subjects. Validation ratios are never used for calibration or selection.",
        "warpProtocol": "Local alar warp support sigma was selected on RealDenseFace train only in the existing native UVFaceFusion ratio-warp protocol; validation used the frozen sigma.",
        "referenceProtocol": "Ratios are transferred from the registered scan meshes using a UV atlas and projection-order checks; they are scan-derived, not manual clinical annotations.",
        "domainShift": "3DWF correction training used three-view meshes; RealDenseFace uses five-view meshes. The RealDenseFace calibration is a training-only correction for this domain shift.",
        "calibrationOofMapePercent": cv_scores, "selectedCalibrator": final_calibrator,
        "selectedBlendAlpha": float(selected_alpha), "oofBlendMapePercent": blend_scores[str(float(selected_alpha))],
        "oofBlendGrid": blend_scores,
        "validationMapePercent": {"uncalibrated3DWF": float(np.mean(raw_val_error)),
                                  "calibrated3DWFAlone": float(np.mean(np.abs(calibrated_val / val_truth - 1) * 100)),
                                  "selectedUV3DWFBlendNativeWarp": float(np.mean(calibrated_error)),
                                  "rawUVFaceFusion": float(np.mean(uv_error)),
                                  "faceStudio": float(np.mean(fs_error))},
        "pairedComparisons": {"candidateMinusUV": compare(calibrated_error, uv_error, 20261291),
                              "candidateMinusFaceStudio": compare(calibrated_error, fs_error, 20261292),
                              "calibratedMinusRaw3DWF": compare(calibrated_error, raw_val_error, 20261293)},
        "geometryValidation": {
            "protocol": "For matched scan subjects, each UV or candidate mesh was similarity-aligned using the four scan-derived alar and inner-eye anchors. Symmetric Chamfer uses 20,000 area-weighted surface samples against the registered FLAME scan surface. Alignment uses scan-derived nasal anchors, so this is not an independent test of nasal placement.",
            "candidateMeanSurfaceErrorMm": float(np.mean([x["surface"]["mean_mm"] for x in surface_comparisons["candidate"]])),
            "uvMeanSurfaceErrorMm": float(np.mean([x["surface"]["mean_mm"] for x in surface_comparisons["uv"]])),
            "candidateMinusUvSurfaceMeanMm": float(np.mean(surface_comparisons["candidateMinusUvMm"])),
            "candidateMinusUvBootstrap95Mm": [float(x) for x in np.quantile(np.random.default_rng(20261294).choice(np.asarray(surface_comparisons["candidateMinusUvMm"]), (100_000, len(val_subjects)), replace=True).mean(axis=1), [.025, .975])],
            "subjects": len(val_subjects)},
        "limitations": ["Only 11 of 13 validation subjects have a complete Face Studio mesh replay, so matched results use 11.",
            "The validation reference is atlas-transferred registered-scan geometry, not manual clinical annotation.",
            "This experiment scores nose ratio; it does not claim a full scan-surface improvement.",
            "Calibration depends on labeled RealDenseFace training subjects and should not be called universal."],
        "trainingRows": [{"subject": int(sid), "predictedRatio": float(pred), "uvRatio": float(uv),
                          "referenceRatio": float(gt),
                          "logRatioDisagreementStd": float(detail["logRatioDisagreementStd"]),
                          "foldRatios": detail["foldRatios"]}
                         for (sid, pred, detail), uv, gt in zip(train_pred_rows, train_uv, train_truth)],
        "validationRows": val_output}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "calibrationOofMapePercent": cv_scores,
                      "selectedCalibrator": final_calibrator, "validationMapePercent": output["validationMapePercent"],
                      "pairedComparisons": output["pairedComparisons"]}, indent=2))


if __name__ == "__main__":
    main()
