"""Train a two-view-only mesh-derived alar ratio correction.

Ratio inputs come only from the two-view corrected Face Studio mesh. All
calibration and local-warp settings are selected with subject-held-out
RealDenseFace training folds; the reused 11-subject validation split is scored
once at the end. The local warp makes the reported ratio a measurement of the
exported mesh rather than a separate scalar prediction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
import experiment_uvfacefusion_three_view_vertex_corrector as exp
from benchmark_uv_surface_projection import canonical_fs, project_template
from dense_ply_io import read_ply
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_three_view_corrector_matched_uvfacefusion import evaluate, paired

TARGETS = DATA / "realdenseface-shape-correction-targets.json"
CORRECTOR_REPORT = DATA / "uvfacefusion-2-view-vertex-corrector-0-4.json"
UV_ADAPTED_REPORT = DATA / "uvfacefusion-two-view-scan-corrector-comparison.json"
OUT = DATA / "two-view-mesh-ratio-calibration.json"
MESH_DIR = DATA / "two-view-mesh-ratio-calibration-meshes"
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SIGMAS = (0.04, 0.08, 0.12, 0.18, 0.25)
WHOLE_TOL_MM = 0.10
NOSE_TOL_MM = 0.10


def fold(subject: int, count: int, namespace: str) -> int:
    return int(hashlib.sha256(f"{namespace}:{subject}".encode()).hexdigest()[:12], 16) % count


def ratio_features(mesh: np.ndarray) -> np.ndarray:
    """Dimensionless nasal construction cues measured from one mesh."""
    m = exp.measurements(np.asarray(mesh, dtype=np.float64).reshape(468, 3))
    iod = max(float(m["innerCanthalDistanceCm"]), 1e-9)
    width = max(float(m["alarWidthCm"]), 1e-9)
    length = max(float(m["noseLengthCm"]), 1e-9)
    height = max(float(m["nasalHeightCm"]), 1e-9)
    depth = max(float(m["noseDepthCm"]), 1e-9)
    return np.log(np.asarray([width / iod, length / iod, height / iod,
                              depth / iod, width / length, height / length]))


def fit(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    target_mean = float(y.mean())
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]),
                           z.T @ (y - target_mean))
    return {"mean": mean, "scale": scale, "targetMean": target_mean, "coef": coef}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    return model["targetMean"] + ((x - model["mean"]) / model["scale"]) @ model["coef"]


def select_alpha(x: np.ndarray, y: np.ndarray, subject_ids: np.ndarray,
                 count: int, namespace: str) -> tuple[float, list[dict]]:
    ids = np.asarray([fold(int(s), count, namespace) for s in subject_ids])
    results = []
    for alpha in ALPHAS:
        errors = []
        for held in range(count):
            tr, te = np.flatnonzero(ids != held), np.flatnonzero(ids == held)
            model = fit(x[tr], y[tr], alpha)
            errors.extend(np.abs(np.expm1(predict(model, x[te]) - y[te])) * 100.0)
        results.append({"alpha": alpha, "ratioCorrectionMapePercent": float(np.mean(errors))})
    selected = min(results, key=lambda row: row["ratioCorrectionMapePercent"])["alpha"]
    return float(selected), results


def build_oof_corrected_meshes(train_rows: list[dict], face_ids: np.ndarray,
                               bary: np.ndarray, uv_faces: np.ndarray,
                               uv_coords: np.ndarray, report: dict,
                               fs_faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    exp.VIEWS = (0, 4)
    source = np.asarray([row["positionsCm"] for row in train_rows], dtype=np.float64).reshape(-1, 468, 3)
    targets = np.asarray([corrected_target(row) for row in train_rows], dtype=np.float64).reshape(-1, 468, 3)
    features, iods = [], []
    for idx, row in enumerate(train_rows):
        proposals, support = exp.load_cues(row, face_ids, bary, uv_faces, uv_coords, split="train")
        x, _, iod = exp.make_features(source[idx], proposals, support)
        features.append(x)
        iods.append(iod)
    x, iods = np.asarray(features), np.asarray(iods)
    subjects = np.asarray([int(row["subject"]) for row in train_rows])
    fold_choices = {int(row["outerFold"]): float(row["alpha"])
                    for row in report["selection"]["outerFoldChoices"]}
    oof = np.zeros_like(source)
    fold_ids = np.asarray([fold(int(s), 5, "uv3-outer-v1") for s in subjects])
    for outer in range(5):
        tr, te = np.flatnonzero(fold_ids != outer), np.flatnonzero(fold_ids == outer)
        model = exp.fit(x[tr], (targets[tr] - source[tr]) / iods[tr, None, None], fold_choices[outer])
        proposal = source[te] + exp.predict(model, x[te]) * iods[te, None, None]
        for local, global_idx in enumerate(te):
            scale, _ = exp.topology_safe_scale(source[global_idx], proposal[local], fs_faces)
            oof[global_idx] = source[global_idx] + scale * (proposal[local] - source[global_idx])
        print(f"Prepared two-view corrected-mesh OOF fold {outer + 1}/5", flush=True)
    return oof, targets


def score_set(meshes: np.ndarray, targets: np.ndarray, rows: list[dict]) -> dict:
    records = [evaluate(meshes[i], targets[i], float(rows[i]["referenceRatio"]))
               for i in range(len(rows))]
    return {key: float(np.mean([r[key] for r in records])) for key in
            ("whole468MaeMm", "nose12MaeMm", "ratioApePercent", "noseLengthMaeMm",
             "nasalHeightMaeMm", "alarWidthMaeMm")}


def safe_warp(mesh: np.ndarray, target_ratio: float, beta: float, sigma: float,
              faces: np.ndarray) -> tuple[np.ndarray, float, dict]:
    proposal = exp.local_alar_ratio_warp(mesh, target_ratio, beta, sigma)
    scale, quality = exp.topology_safe_scale(mesh, proposal, faces)
    return np.asarray(mesh) + scale * (proposal - np.asarray(mesh)), float(scale), quality


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_rows = data["datasets"]["train"]["rows"]
    val_rows = data["datasets"]["validation"]["rows"]
    report = json.loads(CORRECTOR_REPORT.read_text(encoding="utf-8"))
    fs_template, fs_faces = canonical_fs()
    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_coords = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    face_ids, bary, _ = project_template(fs_template, uv_template, uv_faces)
    train_mesh, train_targets = build_oof_corrected_meshes(
        train_rows, face_ids, bary, uv_faces, uv_coords, report, fs_faces)

    x_train = np.asarray([ratio_features(mesh) for mesh in train_mesh])
    base_train_ratio = np.asarray([exp.alar_ratio(mesh) for mesh in train_mesh])
    true_train_ratio = np.asarray([float(row["referenceRatio"]) for row in train_rows])
    y_train = np.log(np.maximum(true_train_ratio, 1e-8) / np.maximum(base_train_ratio, 1e-8))
    subject_ids = np.asarray([int(row["subject"]) for row in train_rows])
    ratio_oof = np.zeros(len(train_rows))
    alpha_folds = []
    for outer in range(5):
        outer_ids = np.asarray([fold(int(s), 5, "ratio-cal-outer-v1") for s in subject_ids])
        tr, te = np.flatnonzero(outer_ids != outer), np.flatnonzero(outer_ids == outer)
        alpha, inner_scores = select_alpha(x_train[tr], y_train[tr], subject_ids[tr], 4,
                                           f"ratio-cal-inner-{outer}")
        model = fit(x_train[tr], y_train[tr], alpha)
        ratio_oof[te] = base_train_ratio[te] * np.exp(predict(model, x_train[te]))
        alpha_folds.append({"outerFold": outer, "selectedAlpha": alpha,
                            "innerScores": inner_scores, "heldOutSubjects": int(len(te))})
        print(f"Ratio calibration fold {outer + 1}/5: alpha={alpha:g}", flush=True)

    baseline_oof = score_set(train_mesh, train_targets, train_rows)
    candidate_grid = []
    for beta in BETAS:
        for sigma in SIGMAS:
            warped = np.asarray([safe_warp(train_mesh[i], ratio_oof[i], beta, sigma, fs_faces)[0]
                                 for i in range(len(train_rows))])
            scores = score_set(warped, train_targets, train_rows)
            eligible = (scores["whole468MaeMm"] <= baseline_oof["whole468MaeMm"] + WHOLE_TOL_MM and
                        scores["nose12MaeMm"] <= baseline_oof["nose12MaeMm"] + NOSE_TOL_MM)
            candidate_grid.append({"beta": beta, "sigmaIod": sigma, "scores": scores,
                                   "eligible": bool(eligible)})
    eligible = [row for row in candidate_grid if row["eligible"]]
    if not eligible:
        raise RuntimeError("No ratio warp met the training-only whole/nose geometry gates")
    selected = min(eligible, key=lambda row: (row["scores"]["ratioApePercent"],
                                               row["scores"]["whole468MaeMm"],
                                               row["scores"]["nose12MaeMm"]))
    final_alpha, final_inner = select_alpha(x_train, y_train, subject_ids, 5, "ratio-cal-final-v1")
    final = fit(x_train, y_train, final_alpha)

    candidate_rows = {int(row["subject"]): row for row in report["predictions"]}
    val_mesh = np.asarray([candidate_rows[int(row["subject"])]["topologyGuardedPositionsCm"]
                           for row in val_rows], dtype=np.float64).reshape(-1, 468, 3)
    val_targets = np.asarray([corrected_target(row) for row in val_rows], dtype=np.float64).reshape(-1, 468, 3)
    x_val = np.asarray([ratio_features(mesh) for mesh in val_mesh])
    val_base_ratio = np.asarray([exp.alar_ratio(mesh) for mesh in val_mesh])
    val_pred_ratio = val_base_ratio * np.exp(predict(final, x_val))
    safe_results = [safe_warp(val_mesh[i], val_pred_ratio[i], float(selected["beta"]),
                              float(selected["sigmaIod"]), fs_faces)
                    for i in range(len(val_rows))]
    val_warped = np.asarray([item[0] for item in safe_results])
    base_val_scores = score_set(val_mesh, val_targets, val_rows)
    warp_val_scores = score_set(val_warped, val_targets, val_rows)
    metrics = ("whole468MaeMm", "nose12MaeMm", "ratioApePercent", "noseLengthMaeMm",
               "nasalHeightMaeMm", "alarWidthMaeMm")
    paired_results = {metric: paired(
        np.asarray([evaluate(val_warped[i], val_targets[i], float(val_rows[i]["referenceRatio"]))[metric]
                    for i in range(len(val_rows))]),
        np.asarray([evaluate(val_mesh[i], val_targets[i], float(val_rows[i]["referenceRatio"]))[metric]
                    for i in range(len(val_rows))]), 20261280 + index)
        for index, metric in enumerate(metrics)}
    adapted_report = json.loads(UV_ADAPTED_REPORT.read_text(encoding="utf-8"))
    adapted_by_subject = {int(row["subject"]): row["scores"]["scanCorrectedUVFaceFusion"]
                          for row in adapted_report["validationRows"]}
    warped_validation_records = [evaluate(val_warped[i], val_targets[i],
                                          float(val_rows[i]["referenceRatio"]))
                                 for i in range(len(val_rows))]
    paired_against_adapted_uv = {metric: paired(
        np.asarray([warped_validation_records[i][metric] for i in range(len(val_rows))]),
        np.asarray([adapted_by_subject[int(row["subject"])][metric]
                    for row in val_rows]), 20261290 + index)
        for index, metric in enumerate(metrics)}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    validation_artifacts = []
    _, fs_faces = canonical_fs()
    for i, row in enumerate(val_rows):
        path = MESH_DIR / f"subject-{int(row['subject']):03d}.ply"
        write_ply(path, val_warped[i], fs_faces)
        validation_artifacts.append({"subject": int(row["subject"]),
                                     "meshPly": str(path.relative_to(DATA)),
                                     "measurementsCm": measurements(val_warped[i]),
                                     "measuredWidthIodRatio": exp.alar_ratio(val_warped[i]),
                                     "referenceWidthIodRatio": float(row["referenceRatio"])})
    out = {
        "method": "Two-view scan-trained regression from corrected-mesh proportions to alar-width/IOD, followed by a local mesh warp",
        "inputViews": [0, 4], "trainingSubjects": len(train_rows),
        "validationSubjects": len(val_rows),
        "ratioInputFeatures": ["log alar-width/IOD", "log nose-length/IOD",
                               "log nasal-height/IOD", "log nose-depth/IOD",
                               "log alar-width/nose-length", "log nasal-height/nose-length"],
        "ratioHead": {"target": "log(scan width/IOD divided by corrected-mesh width/IOD)",
                      "family": "standardized ridge regression", "alphaGrid": list(ALPHAS),
                      "outerFolds": alpha_folds, "selectedFinalAlpha": final_alpha,
                      "finalInnerScores": final_inner,
                      "featureMean": final["mean"].tolist(),
                      "featureScale": final["scale"].tolist(),
                      "targetMean": final["targetMean"],
                      "coefficients": final["coef"].tolist()},
        "selection": {"protocol": "Outer-fold ratio prediction; local warp selected on cross-fitted training predictions only",
                      "wholeGeometryToleranceMm": WHOLE_TOL_MM,
                      "noseGeometryToleranceMm": NOSE_TOL_MM,
                      "selected": selected, "trainingGrid": candidate_grid},
        "trainingBaselineOof": baseline_oof,
        "validationBaseline": base_val_scores,
        "validationWarped": warp_val_scores,
        "validationTopologyScales": [item[1] for item in safe_results],
        "validationTopologyDiagnostics": [item[2] for item in safe_results],
        "validationPairedAgainstUnwarped": paired_results,
        "validationPairedAgainstScanSupervisedUVFaceFusion": paired_against_adapted_uv,
        "validationArtifacts": validation_artifacts,
        "validationRows": [{"subject": int(row["subject"]),
                             "predictedRatio": float(val_pred_ratio[i]),
                             "baselineRatio": float(val_base_ratio[i]),
                             "referenceRatio": float(row["referenceRatio"]),
                             "meshPositionsCm": val_warped[i].reshape(-1).tolist()}
                            for i, row in enumerate(val_rows)],
        "limitations": ["Validation has 11 subjects and has been reused in project research.",
                        "Targets are registered scan-derived FLAME fits rather than raw dense surface correspondence.",
                        "The 232-subject input mesh OOF predictions are cross-fitted; the ratio regressor is also selected with subject-held-out folds.",
                        "This does not establish independent cross-dataset generalization or state-of-the-art performance."],
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "validationBaseline": base_val_scores,
                      "validationWarped": warp_val_scores,
                      "paired": paired_results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
