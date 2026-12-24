"""Train-select a nose-local dense-shape correction blend, then transfer to AST."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmark_uv_surface_projection import project_template
from dense_ply_io import read_ply
from evaluate_five_view_realdenseface_corrector_on_ast import paired_delta, score, summarize
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_surface_shape_cues import (
    MODES, PENALTIES, canonical_fs, dense_shape, fit_model, predict,
)
from score_realdenseface_dense_uv_correction import measurements, write_ply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
FROZEN = DATA / "realdenseface-anchor-corrected-dense-shape-cues-predictions.json"
UV_TRAIN = DATA / "dense-benchmark/uvfacefusion/realdenseface-av256-train-all/subjects"
UV_AST = DATA / "dense-benchmark/uvfacefusion/all/subjects"
OUT = DATA / "dense-benchmark/local-nasal-dense-corrector-ast-transfer.json"
MESH_DIR = DATA / "dense-benchmark/local-nasal-dense-corrector-ast-meshes"
FOLDS = 5
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327], dtype=np.int64)
STABLE = np.asarray([10, 338, 297, 332, 284, 251, 389], dtype=np.int64)
ALPHAS = (0.25, 0.5, 0.75, 1.0)
SIGMAS = (0.02, 0.04, 0.08, 0.12)


def local_weights(mesh: np.ndarray, sigma_iwd: float) -> np.ndarray:
    iod = max(float(np.linalg.norm(mesh[133] - mesh[362])), 1e-8)
    distance = np.linalg.norm(mesh[:, None, :] - mesh[NOSE][None, :, :], axis=2).min(axis=1)
    return np.exp(-0.5 * (distance / (sigma_iwd * iod)) ** 2)


def blend(base: np.ndarray, proposal: np.ndarray, alpha: float, sigma: float) -> np.ndarray:
    weight = (alpha * local_weights(base, sigma))[:, None]
    return base + weight * (proposal - base)


def mesh_quality(base: np.ndarray, candidate: np.ndarray, faces: np.ndarray) -> dict:
    base_tri = base[faces]
    candidate_tri = candidate[faces]
    base_normal = np.cross(base_tri[:, 1] - base_tri[:, 0], base_tri[:, 2] - base_tri[:, 0])
    candidate_normal = np.cross(candidate_tri[:, 1] - candidate_tri[:, 0], candidate_tri[:, 2] - candidate_tri[:, 0])
    base_area2 = np.linalg.norm(base_normal, axis=1)
    candidate_area2 = np.linalg.norm(candidate_normal, axis=1)
    area_ratio = candidate_area2 / np.maximum(base_area2, 1e-12)
    return {"degenerateTriangles": int(np.sum(candidate_area2 < 1e-10)),
            "orientationReversalsVsReference": int(np.sum(np.einsum("ij,ij->i", base_normal, candidate_normal) < 0)),
            "areaRatioP01": float(np.quantile(area_ratio, .01)),
            "areaRatioP50": float(np.quantile(area_ratio, .50)),
            "areaRatioP99": float(np.quantile(area_ratio, .99)),
            "extremeAreaRatioTrianglesOutside005To20": int(np.sum((area_ratio < .05) | (area_ratio > 20.0)))}


def sample_metrics(predictions: np.ndarray, truth: np.ndarray, baselines: np.ndarray) -> dict:
    whole = np.linalg.norm(predictions - truth, axis=2).mean(axis=1) * 10
    nose = np.linalg.norm(predictions[:, NOSE] - truth[:, NOSE], axis=2).mean(axis=1) * 10
    baseline_whole = np.linalg.norm(baselines - truth, axis=2).mean(axis=1) * 10
    baseline_nose = np.linalg.norm(baselines[:, NOSE] - truth[:, NOSE], axis=2).mean(axis=1) * 10
    ratios = np.linalg.norm(predictions[:, 129] - predictions[:, 358], axis=1) / np.maximum(
        np.linalg.norm(predictions[:, 133] - predictions[:, 362], axis=1), 1e-10)
    truth_ratios = np.linalg.norm(truth[:, 129] - truth[:, 358], axis=1) / np.maximum(
        np.linalg.norm(truth[:, 133] - truth[:, 362], axis=1), 1e-10)
    base_ratios = np.linalg.norm(baselines[:, 129] - baselines[:, 358], axis=1) / np.maximum(
        np.linalg.norm(baselines[:, 133] - baselines[:, 362], axis=1), 1e-10)
    dimensions = ("alarWidthCm", "noseLengthCm", "nasalHeightCm", "noseDepthCm")
    dimension_mae = {name: float(np.mean([abs(measurements(p.reshape(-1))[name] - measurements(t.reshape(-1))[name]) * 10
                                           for p, t in zip(predictions, truth, strict=True)])) for name in dimensions}
    baseline_dimension_mae = {name: float(np.mean([abs(measurements(p.reshape(-1))[name] - measurements(t.reshape(-1))[name]) * 10
                                                    for p, t in zip(baselines, truth, strict=True)])) for name in dimensions}
    ratio_mape = float(np.mean(np.abs(ratios / truth_ratios - 1)) * 100)
    baseline_ratio_mape = float(np.mean(np.abs(base_ratios / truth_ratios - 1)) * 100)
    joint_components = [float(nose.mean() / max(baseline_nose.mean(), 1e-8)),
                        ratio_mape / max(baseline_ratio_mape, 1e-8)]
    joint_components.extend(dimension_mae[name] / max(baseline_dimension_mae[name], 1e-8)
                            for name in dimensions)
    return {"wholeVertexMaeMm": float(whole.mean()), "nose12MaeMm": float(nose.mean()),
            "ratioMapePercent": ratio_mape,
            "baselineWholeVertexMaeMm": float(baseline_whole.mean()),
            "baselineNose12MaeMm": float(baseline_nose.mean()),
            "baselineRatioMapePercent": baseline_ratio_mape,
            "nasalDimensionMaeMm": dimension_mae,
            "baselineNasalDimensionMaeMm": baseline_dimension_mae,
            "jointNasalObjectiveMeanNormalizedError": float(np.mean(joint_components))}


def main() -> None:
    target_data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train = target_data["datasets"]["train"]["rows"]
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    selected = frozen["selected"]
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion/assets/canonical_mesh_flame.ply")
    face_ids, bary, mapping_distance = project_template(fs_template, uv_template, uv_faces)
    x = np.asarray([r["positionsCm"] for r in train], dtype=np.float64)
    y = np.asarray([corrected_target(r).reshape(468, 3) for r in train], dtype=np.float64)
    uv = np.asarray([dense_shape(int(r["subject"]), UV_TRAIN, face_ids, bary,
                                 np.asarray(r["positionsCm"], dtype=np.float64).reshape(468, 3), uv_faces)
                     for r in train])
    subjects = np.asarray([int(r["subject"]) for r in train])
    oof = np.empty_like(y)
    outer_model_choices = []
    for fold in range(FOLDS):
        fit_idx = np.flatnonzero(subjects % FOLDS != fold)
        hold_idx = np.flatnonzero(subjects % FOLDS == fold)
        inner_subjects = subjects[fit_idx]
        inner_results = []
        for mode in MODES:
            for penalty in PENALTIES:
                inner_error = []
                for inner_fold in range(4):
                    inner_fit = fit_idx[inner_subjects % 4 != inner_fold]
                    inner_hold = fit_idx[inner_subjects % 4 == inner_fold]
                    model_inner = fit_model(x[inner_fit], y[inner_fit].reshape(len(inner_fit), -1), uv[inner_fit],
                                            mode, penalty, rank=50)
                    prediction_inner = predict(model_inner, x[inner_hold], uv[inner_hold]).reshape(-1, 468, 3)
                    inner_error.extend(np.linalg.norm(prediction_inner - y[inner_hold], axis=2).mean(axis=1) * 10)
                inner_results.append({"mode": mode, "ridge": penalty,
                                      "meanWholeVertexErrorMm": float(np.mean(inner_error))})
        fold_selected = min(inner_results, key=lambda row: row["meanWholeVertexErrorMm"])
        model = fit_model(x[fit_idx], y[fit_idx].reshape(len(fit_idx), -1), uv[fit_idx],
                          fold_selected["mode"], fold_selected["ridge"], rank=50)
        oof[hold_idx] = predict(model, x[hold_idx], uv[hold_idx]).reshape(-1, 468, 3)
        outer_model_choices.append({"outerFold": fold, "selected": fold_selected, "innerScores": inner_results})

    selection_rows = []
    for sigma in SIGMAS:
        for alpha in ALPHAS:
            pred = np.asarray([blend(uv[i], oof[i], alpha, sigma) for i in range(len(train))])
            m = sample_metrics(pred, y, uv)
            selection_rows.append({"alpha": alpha, "sigmaIwd": sigma, **m})
    # A predeclared geometry guard: reject any candidate that raises OOF whole
    # vertex error by more than 0.02 mm versus UV. Among survivors, minimize an
    # equal-weight mean of baseline-normalized nose-12, ratio and four nasal
    # dimension MAEs so no one measurement dominates by its physical units.
    baseline_whole = float(np.linalg.norm(uv - y, axis=2).mean(axis=1).mean() * 10)
    eligible = [r for r in selection_rows if r["wholeVertexMaeMm"] <= baseline_whole + 0.02]
    if not eligible:
        raise RuntimeError("No local blend passed the training-only whole-surface guard")
    best = min(eligible, key=lambda r: (r["jointNasalObjectiveMeanNormalizedError"], r["wholeVertexMaeMm"]))

    model = fit_model(x, y.reshape(len(y), -1), uv, selected["mode"], selected["ridge"], rank=50)
    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    fusion = json.loads((DATA / "five-view-mesh-predictions.json").read_text(encoding="utf-8"))
    fs_by_subject = {int(r["subject"]): r for r in fusion["rows"]}
    manifest = json.loads((DATA / "dense-benchmark/uvfacefusion/all/inputs.json").read_text(encoding="utf-8"))
    hashes = {(int(s), int(v)): h for s, v, h in manifest["input_images"]}
    truth_all = np.fromfile(DATA / "ast-face/registered.f32", "<f4").reshape(-1, 468, 3).astype(np.float64)
    prior_global = json.loads((DATA / "dense-benchmark/five-view-realdenseface-corrector-ast-transfer.json").read_text(encoding="utf-8"))
    global_by_subject = {int(r["subject"]): r["FiveViewRealDenseFaceCorrector"] for r in prior_global["rows"]}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for ast in replay["rows"]:
        sid = int(ast["subject"])
        if sid not in fs_by_subject or sid >= len(truth_all):
            continue
        if any(hashes.get((sid, v)) != digest for v, digest in enumerate(ast["sha256"])):
            raise ValueError(f"AST/{sid}: input image hashes do not match the official UVFaceFusion run")
        raw_fs = np.asarray(fs_by_subject[sid]["currentFiveViewFusion"], dtype=np.float64).reshape(468, 3)
        uv_mesh, uv_faces_actual = read_ply(UV_AST / str(sid) / "result.ply")
        if not np.array_equal(uv_faces_actual, uv_faces):
            raise ValueError(f"AST/{sid}: unexpected UVFaceFusion topology")
        dense = dense_shape(sid, UV_AST, face_ids, bary, raw_fs, uv_faces)
        proposal = predict(model, raw_fs.reshape(1, -1), dense.reshape(1, 468, 3))[0].reshape(468, 3)
        candidate = blend(dense, proposal, float(best["alpha"]), float(best["sigmaIwd"]))
        truth = truth_all[sid]
        # All methods use the same seven non-nasal rigid alignment; no scale fit.
        scores = {"FaceStudio": score(raw_fs, truth), "UVFaceFusion": score(dense, truth),
                  "GlobalFiveViewCorrector": global_by_subject[sid],
                  "LocalNasalDenseCorrector": score(candidate, truth)}
        mesh_path = MESH_DIR / f"subject-{sid:03d}.ply"
        write_ply(mesh_path, candidate, fs_faces)
        measures = measurements(candidate.reshape(-1))
        rows.append({"subject": sid, "inputSha256": ast["sha256"], "scores": scores,
                     "meshDerivedMeasurementsCm": measures,
                     "meshQualityVsMappedUV": mesh_quality(dense, candidate, fs_faces),
                     "meshDerivedRatios": {"noseWidthOverInnerCanthal": scores["LocalNasalDenseCorrector"]["widthIwdRatio"],
                                           "noseLengthOverInnerCanthal": scores["LocalNasalDenseCorrector"]["noseLengthIwdRatio"],
                                           "nasalHeightOverInnerCanthal": scores["LocalNasalDenseCorrector"]["noseHeightIwdRatio"]},
                     "candidateMesh": str(mesh_path.relative_to(DATA))})
    names = ("FaceStudio", "UVFaceFusion", "GlobalFiveViewCorrector", "LocalNasalDenseCorrector")
    metrics = ("whole468MeanErrorMm", "nose12MeanErrorMm", "widthIwdRatioApePercent", "noseLengthMaeMm", "noseHeightMaeMm")
    result = {"dataset": "AST-Face registered neutral meshes; controlled five-view renders",
              "subjects": len(rows), "trainingDataset": "RealDenseFace-Ava256; nested five-fold outer and four-fold inner subject-held-out model selection",
              "trainSubjects": len(train), "baseCorrector": selected,
              "selectionGuard": "Nested outer folds select correction mode/ridge by inner-CV whole-vertex error. Exclude any blend whose nested OOF whole-vertex error is more than 0.02 mm above raw mapped UVFaceFusion; among remaining blends, minimize the equal-weight mean of baseline-normalized nose-12 error, width/IOD ratio MAPE, and alar-width, nose-length, nasal-height and nose-depth MAEs.",
              "nestedOuterModelChoices": outer_model_choices,
              "selectedBlend": best, "allTrainingCandidates": selection_rows,
              "mappingProjectionP95CanonicalUnits": float(np.quantile(mapping_distance, .95)),
              "summary": {name: summarize([{name: row["scores"][name]} for row in rows], name) for name in names},
              "paired": {baseline: {metric: paired_delta(
                  [{"LocalNasalDenseCorrector": row["scores"]["LocalNasalDenseCorrector"], baseline: row["scores"][baseline]} for row in rows],
                  "LocalNasalDenseCorrector", baseline, metric, 18200 + i)
                  for i, metric in enumerate(metrics)} for baseline in ("FaceStudio", "UVFaceFusion", "GlobalFiveViewCorrector")},
              "limitations": ["AST views are controlled renders from registered meshes, not ordinary photographs.",
                              "AST labels and renders have been reused in prior research; this is not a pristine final test.",
                              "The local gate is selected only on RealDenseFace train OOF, but all reported AST metrics remain a single external rendered domain.",
                              "Fixed seven-point rigid alignment does not remove scale errors; mapped topology and scan annotation uncertainty remain.",
                              "This candidate is research-only and not a production model change."],
              "rows": rows}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "subjects": len(rows), "selectedBlend": best,
                      "summary": result["summary"], "paired": result["paired"]}, indent=2))


if __name__ == "__main__":
    main()
