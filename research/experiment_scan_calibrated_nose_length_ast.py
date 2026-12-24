"""Test a scan-trained nose-length calibration with a smooth tip-local mesh edit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from evaluate_five_view_realdenseface_corrector_on_ast import paired_delta, score, summarize
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import canonical_fs, dense_shape
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
UV_TRAIN = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
UV_VALIDATION = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects"
UV_AST = DATA / "dense-benchmark/uvfacefusion/all/subjects"
OUT = DATA / "dense-benchmark/scan-calibrated-nose-length-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark/scan-calibrated-nose-length-ast-meshes"
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)
FOLDS = 5
ALPHAS = (0.25, 0.5, 0.75, 1.0)
SIGMAS = (0.02, 0.04, 0.08, 0.12)


def lengths(meshes: np.ndarray) -> np.ndarray:
    return np.linalg.norm(meshes[:, 4] - meshes[:, 168], axis=1)


def fit_length_calibrator(base: np.ndarray, target: np.ndarray) -> np.ndarray:
    # Fixed low-dimensional OLS: target nose length = slope * UV length + intercept.
    design = np.column_stack([base, np.ones(len(base))])
    return np.linalg.lstsq(design, target, rcond=None)[0]


def apply_tip_edit(mesh: np.ndarray, target_length: float, alpha: float, sigma_iwd: float) -> np.ndarray:
    out = mesh.copy()
    vector = mesh[4] - mesh[168]
    current_length = max(float(np.linalg.norm(vector)), 1e-10)
    unit = vector / current_length
    delta = float(target_length) - current_length
    iod = max(float(np.linalg.norm(mesh[133] - mesh[362])), 1e-8)
    distances = np.linalg.norm(mesh - mesh[4], axis=1)
    weights = np.exp(-0.5 * (distances / max(sigma_iwd * iod, 1e-8)) ** 2)
    out += (alpha * delta * weights)[:, None] * unit[None, :]
    return out


def score_batch(pred: np.ndarray, truth: np.ndarray, baseline: np.ndarray) -> dict:
    whole = np.linalg.norm(pred - truth, axis=2).mean(axis=1) * 10
    nose = np.linalg.norm(pred[:, NOSE] - truth[:, NOSE], axis=2).mean(axis=1) * 10
    base_whole = np.linalg.norm(baseline - truth, axis=2).mean(axis=1) * 10
    base_nose = np.linalg.norm(baseline[:, NOSE] - truth[:, NOSE], axis=2).mean(axis=1) * 10
    ref_len = lengths(truth)
    len_err = np.abs(lengths(pred) - ref_len) * 10
    base_len_err = np.abs(lengths(baseline) - ref_len) * 10
    ref_ratio = np.linalg.norm(truth[:, 129] - truth[:, 358], axis=1) / np.maximum(
        np.linalg.norm(truth[:, 133] - truth[:, 362], axis=1), 1e-10)
    ratio = np.linalg.norm(pred[:, 129] - pred[:, 358], axis=1) / np.maximum(
        np.linalg.norm(pred[:, 133] - pred[:, 362], axis=1), 1e-10)
    base_ratio = np.linalg.norm(baseline[:, 129] - baseline[:, 358], axis=1) / np.maximum(
        np.linalg.norm(baseline[:, 133] - baseline[:, 362], axis=1), 1e-10)
    ratio_err = np.abs(ratio / ref_ratio - 1) * 100
    base_ratio_err = np.abs(base_ratio / ref_ratio - 1) * 100
    objective = np.mean([nose.mean() / max(base_nose.mean(), 1e-8),
                         len_err.mean() / max(base_len_err.mean(), 1e-8),
                         ratio_err.mean() / max(base_ratio_err.mean(), 1e-8)])
    return {"wholeVertexMaeMm": float(whole.mean()), "nose12MaeMm": float(nose.mean()),
            "noseLengthMaeMm": float(len_err.mean()), "ratioMapePercent": float(ratio_err.mean()),
            "baselineWholeVertexMaeMm": float(base_whole.mean()),
            "baselineNose12MaeMm": float(base_nose.mean()),
            "baselineNoseLengthMaeMm": float(base_len_err.mean()),
            "baselineRatioMapePercent": float(base_ratio_err.mean()),
            "jointTipObjectiveMeanNormalizedError": float(objective)}


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train = data["datasets"]["train"]["rows"]
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping = project_template(fs_template, uv_template, uv_faces)
    train_fs = np.asarray([r["positionsCm"] for r in train], dtype=np.float64).reshape(-1, 468, 3)
    train_truth = np.asarray([corrected_target(r) for r in train], dtype=np.float64).reshape(-1, 468, 3)
    train_uv = np.asarray([dense_shape(int(r["subject"]), UV_TRAIN, face_ids, bary, fs, uv_faces)
                           for r, fs in zip(train, train_fs, strict=True)])
    base_length = lengths(train_uv)
    true_length = lengths(train_truth)
    subjects = np.asarray([int(r["subject"]) for r in train])
    oof_length = np.empty(len(train), dtype=np.float64)
    fold_models = []
    for fold in range(FOLDS):
        fit = subjects % FOLDS != fold
        held = ~fit
        coefficients = fit_length_calibrator(base_length[fit], true_length[fit])
        oof_length[held] = coefficients[0] * base_length[held] + coefficients[1]
        fold_models.append({"outerFold": fold, "trainingSubjects": int(fit.sum()),
                            "slope": float(coefficients[0]), "interceptCm": float(coefficients[1])})

    candidates = []
    for sigma in SIGMAS:
        for alpha in ALPHAS:
            edited = np.asarray([apply_tip_edit(mesh, target, alpha, sigma)
                                 for mesh, target in zip(train_uv, oof_length, strict=True)])
            candidates.append({"alpha": alpha, "sigmaIwd": sigma,
                               **score_batch(edited, train_truth, train_uv)})
    base_whole = float(np.linalg.norm(train_uv - train_truth, axis=2).mean(axis=1).mean() * 10)
    eligible = [row for row in candidates if row["wholeVertexMaeMm"] <= base_whole + .02]
    if not eligible:
        raise RuntimeError("No nose-length candidate passed the training whole-surface guard")
    selected = min(eligible, key=lambda row: (row["jointTipObjectiveMeanNormalizedError"], row["wholeVertexMaeMm"]))
    final_coeff = fit_length_calibrator(base_length, true_length)

    validation_rows = []
    validation_data = data["datasets"]["validation"]["rows"]
    for row in validation_data:
        sid = int(row["subject"])
        ply = UV_VALIDATION / str(sid) / "result.ply"
        if not ply.exists():
            continue
        raw_fs = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        truth = corrected_target(row).reshape(468, 3)
        uv = dense_shape(sid, UV_VALIDATION, face_ids, bary, raw_fs, uv_faces)
        predicted_length = float(final_coeff[0] * lengths(uv[None])[0] + final_coeff[1])
        candidate = apply_tip_edit(uv, predicted_length, float(selected["alpha"]), float(selected["sigmaIwd"]))
        validation_rows.append({"subject": sid, "scores": {"FaceStudio": score(raw_fs, truth),
                                                               "UVFaceFusion": score(uv, truth),
                                                               "ScanCalibratedNoseLength": score(candidate, truth)}})

    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text(encoding="utf-8"))
    fs_by = {int(row["subject"]): row for row in fusion["rows"]}
    manifest = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text(encoding="utf-8"))
    hashes = {(int(s), int(v)): h for s, v, h in manifest["input_images"]}
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3).astype(np.float64)
    previous = json.loads((DATA / "dense-benchmark/local-nasal-dense-corrector-ast-transfer.json").read_text(encoding="utf-8"))
    local_by = {int(row["subject"]): row["scores"]["LocalNasalDenseCorrector"] for row in previous["rows"]}
    global_result = json.loads((DATA / "dense-benchmark/five-view-realdenseface-corrector-ast-transfer.json").read_text(encoding="utf-8"))
    global_by = {int(row["subject"]): row["FiveViewRealDenseFaceCorrector"] for row in global_result["rows"]}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for ast in replay["rows"]:
        sid = int(ast["subject"])
        if sid not in fs_by or sid >= len(truth_all):
            continue
        if any(hashes.get((sid, v)) != digest for v, digest in enumerate(ast["sha256"])):
            raise ValueError(f"AST/{sid}: input hashes differ from the official UV run")
        raw_fs = np.asarray(fs_by[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv_mesh, uv_faces_actual = read_ply(UV_AST / str(sid) / "result.ply")
        if not np.array_equal(uv_faces_actual, uv_faces):
            raise ValueError(f"AST/{sid}: UV topology mismatch")
        uv = dense_shape(sid, UV_AST, face_ids, bary, raw_fs, uv_faces)
        target_length = float(final_coeff[0] * lengths(uv[None])[0] + final_coeff[1])
        candidate = apply_tip_edit(uv, target_length, float(selected["alpha"]), float(selected["sigmaIwd"]))
        truth = truth_all[sid]
        scores = {"FaceStudio": score(raw_fs, truth), "UVFaceFusion": score(uv, truth),
                  "GlobalFiveViewCorrector": global_by[sid], "LocalNasalDenseCorrector": local_by[sid],
                  "ScanCalibratedNoseLength": score(candidate, truth)}
        mesh_path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, candidate, fs_faces)
        rows.append({"subject": sid, "inputSha256": ast["sha256"], "predictedTargetNoseLengthCm": target_length,
                     "scores": scores, "meshDerivedMeasurementsCm": measurements(candidate.reshape(-1)),
                     "candidateMesh": str(mesh_path.relative_to(DATA))})
    names = ("FaceStudio", "UVFaceFusion", "GlobalFiveViewCorrector", "LocalNasalDenseCorrector", "ScanCalibratedNoseLength")
    metrics = ("whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent", "noseLengthMaeMm", "noseHeightMaeMm")
    result = {"dataset": "AST-Face registered neutral meshes; controlled five-view renders",
              "subjects": len(rows), "trainDataset": "RealDenseFace-Ava256 registered scan targets",
              "trainSubjects": len(train), "method": "Five-fold OOF affine calibration of UVFaceFusion mesh nose length, followed by a smooth tip-local displacement along the subnasale-to-tip axis.",
              "calibration": {"predictor": "target length = slope * UVFaceFusion length + intercept", "finalSlope": float(final_coeff[0]),
                              "finalInterceptCm": float(final_coeff[1]), "foldModels": fold_models},
              "selection": {"rule": "Nested-free fixed OLS calibration; gate alpha/sigma selected on five-fold OOF training predictions. Reject candidates whose whole-vertex error exceeds UVFaceFusion by >0.02 mm; minimize normalized nose-12, nose-length, and width/IOD errors.",
                            "selected": selected, "candidates": candidates},
              "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping, .95)),
              "summary": {name: summarize([{name: row["scores"][name]} for row in rows], name) for name in names},
              "realdensefaceValidationExploratory": {
                  "subjects": len(validation_rows),
                  "note": "Real registered scan validation identities were excluded from training/calibration and gate selection but have extensive prior project use; this is a transfer sanity check, not a pristine final test.",
                  "summary": {name: summarize([{name: row["scores"][name]} for row in validation_rows], name)
                              for name in ("FaceStudio", "UVFaceFusion", "ScanCalibratedNoseLength")},
                  "paired": {baseline: {metric: paired_delta(
                      [{"ScanCalibratedNoseLength": row["scores"]["ScanCalibratedNoseLength"], baseline: row["scores"][baseline]} for row in validation_rows],
                      "ScanCalibratedNoseLength", baseline, metric, 19400 + i)
                      for i, metric in enumerate(metrics)} for baseline in ("FaceStudio", "UVFaceFusion")},
                  "rows": validation_rows},
              "paired": {baseline: {metric: paired_delta(
                  [{"ScanCalibratedNoseLength": row["scores"]["ScanCalibratedNoseLength"], baseline: row["scores"][baseline]} for row in rows],
                  "ScanCalibratedNoseLength", baseline, metric, 19300 + i)
                  for i, metric in enumerate(metrics)} for baseline in names[:-1]},
              "limitations": ["AST uses controlled renders from registered scans, not ordinary photos.",
                              "AST labels have been reused in prior project experiments.",
                              "Nose length uses the existing fixed 168-to-4 endpoint definition; alternate endpoint mapping remains exploratory.",
                              "This low-dimensional scan-trained correction does not test generalization to new phone-photo cohorts.",
                              "Research-only; no production model change."],
              "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "selected": selected,
                      "summary": {name: result["summary"][name] for name in names},
                      "keyComparisonsVsUV": result["paired"]["UVFaceFusion"],
                      "realdensefaceValidationExploratory": result["realdensefaceValidationExploratory"]}, indent=2))


if __name__ == "__main__":
    main()
