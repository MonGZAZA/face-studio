"""Nested training-only selection of localized nose and mouth residuals.

The global three-view UVFaceFusion corrector is frozen. This experiment
selects only spatial support and strength on RealDenseFace training folds,
then evaluates the localized residual on the reused scan-derived validation
split. External Pixel-Face and 3DWF scores are produced by separate runners.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import experiment_uvfacefusion_three_view_vertex_corrector as exp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
MODEL_PATH = DATA / "uvfacefusion-3-view-vertex-corrector-0-1-2.json"
TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "uvfacefusion-three-view-local-region-residual.json"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SIGMAS = (0.04, 0.08, 0.12, 0.20, 0.30, 0.45, 0.60, 0.90, 1.20)


def weights(mesh: np.ndarray, vertices: np.ndarray, sigma_iod: float) -> np.ndarray:
    iod = max(float(np.linalg.norm(mesh[133] - mesh[362])), 1e-8)
    distances = np.linalg.norm(mesh[:, None, :] - mesh[vertices][None, :, :], axis=2)
    return np.exp(-0.5 * (distances.min(axis=1) / (sigma_iod * iod)) ** 2)


def localize(source: np.ndarray, proposal: np.ndarray, alpha_nose: float,
             alpha_mouth: float, sigma_iod: float) -> np.ndarray:
    nose = alpha_nose * weights(source, exp.NOSE, sigma_iod)
    mouth = alpha_mouth * weights(source, exp.MOUTH, sigma_iod)
    field = np.maximum(nose, mouth)[:, None]
    return source + field * (proposal - source)


def fit_gain(source: np.ndarray, proposal: np.ndarray, target: np.ndarray) -> np.ndarray:
    predicted = proposal - source
    truth = target - source
    numerator = np.sum(predicted * truth, axis=(0, 2))
    denominator = np.sum(predicted * predicted, axis=(0, 2))
    return np.clip(numerator / np.maximum(denominator, 1e-12), 0.0, 1.0)


def metric_panel(source: np.ndarray, candidate: np.ndarray, target: np.ndarray,
                 rows: list[dict]) -> dict:
    source_eval, target_eval = exp.aligned_for_score(source, source, target, rows)
    candidate_eval, _ = exp.aligned_for_score(candidate, source, target, rows)
    values = {}
    for name, verts in (("whole468", None), ("nose12", exp.NOSE), ("mouth2", exp.MOUTH)):
        if verts is None:
            base, pred = source_eval, candidate_eval
        else:
            base, pred = source_eval[:, verts], candidate_eval[:, verts]
        base_err = np.linalg.norm(base - target_eval[:, :len(base[0])], axis=2).mean(axis=1) * 10.0
        # For indexed regions use matching target vertices; whole-face uses all points.
        if verts is None:
            pred_err = np.linalg.norm(pred - target_eval, axis=2).mean(axis=1) * 10.0
        else:
            base_err = np.linalg.norm(source_eval[:, verts] - target_eval[:, verts], axis=2).mean(axis=1) * 10.0
            pred_err = np.linalg.norm(candidate_eval[:, verts] - target_eval[:, verts], axis=2).mean(axis=1) * 10.0
        values[name] = {"baselineMaeMm": float(base_err.mean()),
                        "candidateMaeMm": float(pred_err.mean()),
                        "deltaMaeMm": float((pred_err - base_err).mean())}
    return values


def choose_region(source: np.ndarray, proposal: np.ndarray, target: np.ndarray,
                  rows: list[dict]) -> tuple[dict, list[dict]]:
    baseline = exp.score(source, source, target, rows)["whole468MaeMm"]["baseline"]
    candidates = []
    for alpha_nose in ALPHAS:
        for alpha_mouth in ALPHAS:
            for sigma in SIGMAS:
                localized = np.asarray([localize(source[i], proposal[i], alpha_nose,
                                                  alpha_mouth, sigma)
                                        for i in range(len(source))])
                panel = metric_panel(source, localized, target, rows)
                objective = exp.shape_region_objective(source, localized, target, rows)
                candidates.append({"alphaNose": alpha_nose, "alphaMouth": alpha_mouth,
                                   "sigmaIod": sigma, "shapeRegionObjective": objective,
                                   "metrics": panel,
                                   "wholeSurfaceGuardPass": panel["whole468"]["candidateMaeMm"] <= baseline + 0.02})
    eligible = [row for row in candidates if row["wholeSurfaceGuardPass"]]
    if not eligible:
        raise RuntimeError("No localized candidate passed the training-only whole-surface guard")
    selected = min(eligible, key=lambda row: (row["shapeRegionObjective"],
                                               row["metrics"]["whole468"]["candidateMaeMm"]))
    return selected, candidates


def main() -> None:
    exp.VIEWS = (0, 1, 2)
    model_report = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    alpha_by_fold = {int(row["outerFold"]): float(row["alpha"])
                     for row in model_report["selection"]["outerFoldChoices"]}
    final_model = {key: np.asarray(value, dtype=np.float64) if isinstance(value, list) else value
                   for key, value in model_report["model"].items()}
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_rows = data["datasets"]["train"]["rows"]
    val_rows = data["datasets"]["validation"]["rows"]
    uv_template, uv_faces = exp.read_ply(exp.UV_ASSETS / "canonical_mesh_flame.ply")
    uv_coords = np.load(exp.UV_ASSETS / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    fs_template, fs_faces = exp.canonical_fs()
    face_ids, bary, _ = exp.project_template(fs_template, uv_template, uv_faces)

    sources, targets, features, iods = [], [], [], []
    for n, row in enumerate(train_rows):
        source = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        target = exp.corrected_target(row).reshape(468, 3)
        proposal, support = exp.load_cues(row, face_ids, bary, uv_faces, uv_coords, split="train")
        feat, _, iod = exp.make_features(source, proposal, support)
        sources.append(source); targets.append(target); features.append(feat); iods.append(iod)
        if (n + 1) % 75 == 0:
            print(f"Prepared {n + 1}/{len(train_rows)} RealDenseFace training identities", flush=True)
    source = np.asarray(sources); target = np.asarray(targets)
    x = np.asarray(features); iod = np.asarray(iods)
    subjects = np.asarray([int(row["subject"]) for row in train_rows])
    outer_local = np.zeros_like(source)
    fold_configs, fold_selection_details = [], []
    fold_ids = np.asarray([exp.fold(int(s), 5, "uv3-outer-v1") for s in subjects])

    for outer in range(5):
        tr = np.flatnonzero(fold_ids != outer)
        te = np.flatnonzero(fold_ids == outer)
        inner_ids = np.asarray([exp.fold(int(subjects[i]), 4, f"uv3-inner-{outer}") for i in tr])
        inner_proposal = np.zeros_like(source[tr])
        for inner in range(4):
            fit_local = np.flatnonzero(inner_ids != inner)
            hold_local = np.flatnonzero(inner_ids == inner)
            fit_idx, hold_idx = tr[fit_local], tr[hold_local]
            fitted = exp.fit(x[fit_idx], (target[fit_idx] - source[fit_idx]) / iod[fit_idx, None, None],
                             alpha_by_fold[outer])
            inner_proposal[hold_local] = (source[hold_idx] + exp.predict(fitted, x[hold_idx]) *
                                           iod[hold_idx, None, None])
        gain = fit_gain(source[tr], inner_proposal, target[tr])
        inner_proposal = source[tr] + (inner_proposal - source[tr]) * gain[None, :, None]
        selected, grid = choose_region(source[tr], inner_proposal, target[tr],
                                       [train_rows[i] for i in tr])
        outer_model = exp.fit(x[tr], (target[tr] - source[tr]) / iod[tr, None, None],
                              alpha_by_fold[outer])
        outer_proposal = source[te] + exp.predict(outer_model, x[te]) * iod[te, None, None]
        outer_proposal = source[te] + (outer_proposal - source[te]) * gain[None, :, None]
        localized = np.asarray([localize(source[i], outer_proposal[j], selected["alphaNose"],
                                          selected["alphaMouth"], selected["sigmaIod"])
                                for j, i in enumerate(te)])
        safe = []
        for j, i in enumerate(te):
            scale, _ = exp.topology_safe_scale(source[i], localized[j], fs_faces)
            safe.append(source[i] + scale * (localized[j] - source[i]))
        outer_local[te] = np.asarray(safe)
        fold_configs.append({"outerFold": outer, "alphaNose": selected["alphaNose"],
                             "alphaMouth": selected["alphaMouth"], "sigmaIod": selected["sigmaIod"],
                             "trainingObjective": selected["shapeRegionObjective"],
                             "heldOutSubjects": len(te)})
        fold_selection_details.append({"outerFold": outer, "selected": selected,
                                       "candidateCount": len(grid),
                                       "eligibleCandidateCount": sum(int(r["wholeSurfaceGuardPass"]) for r in grid)})
        print(f"Nested local-region fold {outer + 1}/5 selected {selected['alphaNose']}/"
              f"{selected['alphaMouth']} at sigma {selected['sigmaIod']}", flush=True)

    # Select the observed training-fold configuration medoid, so the final
    # validation setting is a candidate actually chosen without validation labels.
    config_rows = [(row["alphaNose"], row["alphaMouth"], row["sigmaIod"]) for row in fold_configs]
    def distance_to_others(i: int) -> float:
        candidate = np.asarray(config_rows[i], dtype=np.float64)
        return float(sum(np.abs(candidate - np.asarray(other, dtype=np.float64)).sum()
                         for other in config_rows))
    chosen = fold_configs[min(range(len(fold_configs)), key=distance_to_others)]
    final_config = {"alphaNose": chosen["alphaNose"], "alphaMouth": chosen["alphaMouth"],
                    "sigmaIod": chosen["sigmaIod"]}

    # Validation is scored only after all region settings are frozen.
    val_source, val_target, val_features = [], [], []
    for row in val_rows:
        source_row = np.asarray(row["positionsCm"], dtype=np.float64).reshape(468, 3)
        target_row = exp.corrected_target(row).reshape(468, 3)
        proposal, support = exp.load_cues(row, face_ids, bary, uv_faces, uv_coords, split="validation")
        feat, _, _ = exp.make_features(source_row, proposal, support)
        val_source.append(source_row); val_target.append(target_row); val_features.append(feat)
    val_source, val_target, val_features = np.asarray(val_source), np.asarray(val_target), np.asarray(val_features)
    val_proposal = val_source + exp.predict(final_model, val_features) * np.asarray(
        [np.linalg.norm(row[133] - row[362]) for row in val_source])[:, None, None]
    gain = np.asarray(model_report["model"]["vertexGain"], dtype=np.float64)
    val_proposal = val_source + (val_proposal - val_source) * gain[None, :, None]
    val_local, scales, qualities = [], [], []
    for i in range(len(val_source)):
        candidate = localize(val_source[i], val_proposal[i], final_config["alphaNose"],
                             final_config["alphaMouth"], final_config["sigmaIod"])
        scale, quality = exp.topology_safe_scale(val_source[i], candidate, fs_faces)
        val_local.append(val_source[i] + scale * (candidate - val_source[i]))
        scales.append(scale); qualities.append(quality)
    val_local = np.asarray(val_local)
    val_baseline_panel = metric_panel(val_source, val_source, val_target, val_rows)
    val_local_panel = metric_panel(val_source, val_local, val_target, val_rows)
    result = {
        "method": "Frozen RealDenseFace three-view UV corrector with training-selected Gaussian support around nose and mouth; shape-only region objective",
        "baseModel": str(MODEL_PATH.relative_to(ROOT)),
        "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
        "outerFoldSelectedConfigs": fold_configs,
        "foldSelectionDiagnostics": fold_selection_details,
        "finalRegionConfig": final_config,
        "selectionProtocol": "Five outer subject folds. In each outer training split, four inner folds generate cross-fitted residuals, fit a per-vertex gain, and select nose/mouth blend strengths and Gaussian support. Outer held-out identities score the frozen fold setting. The final setting is the fold-config medoid; validation labels do not select settings.",
        "objective": "Equal mean of baseline-normalized whole-468, nose-12 and mouth-corner-2 coordinate MAEs; ratio excluded. Candidates must keep whole-468 MAE within 0.02 mm of raw FaceStudio before the label-free topology guard.",
        "candidateGrid": {"alphaNose": list(ALPHAS), "alphaMouth": list(ALPHAS), "sigmaIod": list(SIGMAS)},
        "nestedTrainingOof": metric_panel(source, outer_local, target, train_rows),
        "nestedTrainingOofObjective": exp.shape_region_objective(source, outer_local, target, train_rows),
        "validationBaseline": val_baseline_panel,
        "validationLocalized": val_local_panel,
        "validationTopology": {"scales": scales, "quality": qualities,
                               "zeroFlipSubjects": sum(q["orientationReversals"] == 0 for q in qualities),
                               "zeroDegenerateSubjects": sum(q["degenerateTriangles"] == 0 for q in qualities)},
        "validationPredictions": [{"subject": int(row["subject"]),
                                   "baselinePositionsCm": val_source[i].reshape(-1).tolist(),
                                   "localizedPositionsCm": val_local[i].reshape(-1).tolist(),
                                   "topologyScale": scales[i], "topologyQuality": qualities[i]}
                                  for i, row in enumerate(val_rows)],
        "limitations": ["RealDenseFace validation identities have prior project reuse.",
                        "Training targets are registered scan-derived 468-point correspondences, not raw surface distances.",
                        "The external Pixel-Face example has one subject and 3DWF has low-resolution Kinect point clouds.",
                        "No production integration is made by this research experiment."]}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "finalRegionConfig": final_config,
                      "nestedTrainingOof": result["nestedTrainingOof"],
                      "validationLocalized": val_local_panel,
                      "zeroFlipSubjects": result["validationTopology"]["zeroFlipSubjects"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
