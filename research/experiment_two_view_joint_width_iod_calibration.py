"""Jointly calibrate alar width and inner-canthal distance from two-view meshes."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
import experiment_uvfacefusion_three_view_vertex_corrector as exp
from experiment_two_view_mesh_ratio_calibration import fold, ratio_features
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_realdenseface_shape_correction_surface import similarity_transform
from score_three_view_corrector_matched_uvfacefusion import ALIGN, NOSE, paired

TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "two-view-joint-width-iod-calibration.json"
MESH_DIR = DATA / "two-view-joint-width-iod-calibration-meshes"
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
SIGMAS = (0.08, 0.12, 0.18)


def fit(x: np.ndarray, y: np.ndarray, alpha: float) -> dict:
    xm, xs = x.mean(0), x.std(0)
    xs[xs < 1e-8] = 1.0
    ym = y.mean(0)
    z = (x - xm) / xs
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - ym))
    return {"xMean": xm, "xScale": xs, "yMean": ym, "coef": coef}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    return model["yMean"] + ((x - model["xMean"]) / model["xScale"]) @ model["coef"]


def pair_length(mesh: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(mesh[a] - mesh[b]))


def pair_warp(mesh: np.ndarray, a: int, b: int, target_length: float,
              sigma_iod: float, iod: float) -> np.ndarray:
    result = np.asarray(mesh, dtype=np.float64)
    length = pair_length(result, a, b)
    if length < 1e-9:
        return result.copy()
    axis = (result[a] - result[b]) / length
    delta = float(target_length - length)
    sigma = max(float(sigma_iod * iod), 1e-8)
    da = np.linalg.norm(result - result[a], axis=1)
    db = np.linalg.norm(result - result[b], axis=1)
    other = np.exp(-0.5 * (length / sigma) ** 2)
    weights = (np.exp(-0.5 * (da / sigma) ** 2) - np.exp(-0.5 * (db / sigma) ** 2)) / max(1.0 - other, 1e-8)
    return result + (0.5 * delta * weights[:, None]) * axis


def warp(mesh: np.ndarray, factors: np.ndarray, strength_width: float,
         strength_iod: float, sigma_width: float, sigma_iod: float,
         faces: np.ndarray) -> tuple[np.ndarray, float, dict]:
    base_iod = pair_length(mesh, 133, 362)
    target_width = pair_length(mesh, 129, 358) * float(np.exp(strength_width * factors[0]))
    target_iod = base_iod * float(np.exp(strength_iod * factors[1]))
    proposal = pair_warp(mesh, 129, 358, target_width, sigma_width, base_iod)
    proposal = pair_warp(proposal, 133, 362, target_iod, sigma_iod, base_iod)
    scale, quality = exp.topology_safe_scale(mesh, proposal, faces)
    return np.asarray(mesh) + scale * (proposal - np.asarray(mesh)), float(scale), quality


def score(mesh: np.ndarray, target: np.ndarray, reference_ratio: float) -> dict:
    rotation, scale, translation = similarity_transform(mesh[ALIGN], target[ALIGN])
    aligned = scale * mesh @ rotation + translation
    pm, tm = measurements(aligned), measurements(target)
    return {
        "whole468MaeMm": float(np.linalg.norm(aligned - target, axis=1).mean() * 10),
        "nose12MaeMm": float(np.linalg.norm(aligned[NOSE] - target[NOSE], axis=1).mean() * 10),
        "ratioApePercent": float(abs(pm["noseWidthOverInnerCanthal"] / reference_ratio - 1) * 100),
        "alarWidthMaeMm": float(abs(pm["alarWidthCm"] - tm["alarWidthCm"]) * 10),
        "innerCanthalMaeMm": float(abs(pm["innerCanthalDistanceCm"] - tm["innerCanthalDistanceCm"]) * 10),
        "noseLengthMaeMm": float(abs(pm["noseLengthCm"] - tm["noseLengthCm"]) * 10),
        "nasalHeightMaeMm": float(abs(pm["nasalHeightCm"] - tm["nasalHeightCm"]) * 10),
        "measuredRatio": float(pm["noseWidthOverInnerCanthal"]),
    }


def score_set(meshes: np.ndarray, targets: np.ndarray, rows: list[dict]) -> dict:
    records = [score(meshes[i], targets[i], float(rows[i]["referenceRatio"]))
               for i in range(len(rows))]
    return {key: float(np.mean([r[key] for r in records])) for key in records[0]}


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_rows, val_rows = data["datasets"]["train"]["rows"], data["datasets"]["validation"]["rows"]
    train_mesh = np.asarray([r["positionsCm"] for r in train_rows], dtype=np.float64).reshape(-1, 468, 3)
    val_mesh = np.asarray([r["positionsCm"] for r in val_rows], dtype=np.float64).reshape(-1, 468, 3)
    train_target = np.asarray([corrected_target(r) for r in train_rows], dtype=np.float64).reshape(-1, 468, 3)
    val_target = np.asarray([corrected_target(r) for r in val_rows], dtype=np.float64).reshape(-1, 468, 3)
    faces = exp.canonical_fs()[1]
    x_train = np.asarray([ratio_features(mesh) for mesh in train_mesh])
    x_val = np.asarray([ratio_features(mesh) for mesh in val_mesh])
    base_width = np.asarray([pair_length(mesh, 129, 358) for mesh in train_mesh])
    base_iod = np.asarray([pair_length(mesh, 133, 362) for mesh in train_mesh])
    truth_width = np.asarray([measurements(mesh)["alarWidthCm"] for mesh in train_target])
    truth_iod = np.asarray([measurements(mesh)["innerCanthalDistanceCm"] for mesh in train_target])
    y_train = np.column_stack((np.log(truth_width / base_width), np.log(truth_iod / base_iod)))
    subjects = np.asarray([int(r["subject"]) for r in train_rows])
    fold_ids = np.asarray([fold(int(s), 5, "joint-width-iod-ratio-outer-v1") for s in subjects])
    oof = np.zeros_like(y_train)
    fold_results = []
    for outer in range(5):
        tr, te = np.flatnonzero(fold_ids != outer), np.flatnonzero(fold_ids == outer)
        inner_ids = np.asarray([fold(int(subjects[i]), 4, f"joint-width-iod-inner-{outer}") for i in tr])
        options = []
        for alpha in ALPHAS:
            errors = []
            for inner in range(4):
                fit_idx, hold_idx = tr[inner_ids != inner], tr[inner_ids == inner]
                model = fit(x_train[fit_idx], y_train[fit_idx], alpha)
                predicted = predict(model, x_train[hold_idx])
                errors.extend(np.abs(predicted - y_train[hold_idx]).mean(axis=1))
            options.append((float(np.mean(errors)), alpha))
        cv, alpha = min(options)
        model = fit(x_train[tr], y_train[tr], alpha)
        oof[te] = predict(model, x_train[te])
        fold_results.append({"outerFold": outer, "selectedAlpha": float(alpha),
                             "innerMeanLogDimensionError": cv, "heldOutSubjects": int(len(te))})
        print(f"Joint dimension head fold {outer + 1}/5: alpha={alpha:g}", flush=True)

    baseline = score_set(train_mesh, train_target, train_rows)
    grid = []
    for sw in STRENGTHS:
        for si in STRENGTHS:
            for sn in SIGMAS:
                for se in SIGMAS:
                    warped = np.asarray([warp(train_mesh[i], oof[i], sw, si, sn, se, faces)[0]
                                         for i in range(len(train_rows))])
                    metrics = score_set(warped, train_target, train_rows)
                    geometry_eligible = (metrics["whole468MaeMm"] <= baseline["whole468MaeMm"] + 0.10 and
                                         metrics["nose12MaeMm"] <= baseline["nose12MaeMm"] + 0.10)
                    measurement_eligible = (geometry_eligible and
                                            metrics["alarWidthMaeMm"] <= baseline["alarWidthMaeMm"] and
                                            metrics["innerCanthalMaeMm"] <= baseline["innerCanthalMaeMm"])
                    grid.append({"widthStrength": sw, "iodStrength": si,
                                 "noseSigmaIod": sn, "eyeSigmaIod": se,
                                 "scores": metrics,
                                 "geometryEligible": bool(geometry_eligible),
                                 "measurementEligible": bool(measurement_eligible)})
    geometry_eligible = [row for row in grid if row["geometryEligible"]]
    measurement_eligible = [row for row in grid if row["measurementEligible"] and
                            (row["widthStrength"] > 0.0 or row["iodStrength"] > 0.0)]
    selected_geometry = min(geometry_eligible, key=lambda row: (row["scores"]["ratioApePercent"],
                                                                 row["scores"]["whole468MaeMm"],
                                                                 row["scores"]["nose12MaeMm"])) if geometry_eligible else None
    selected_measurement = min(measurement_eligible, key=lambda row: (row["scores"]["ratioApePercent"],
                                                                       row["scores"]["whole468MaeMm"],
                                                                       row["scores"]["nose12MaeMm"])) if measurement_eligible else None
    selected = selected_measurement if selected_measurement is not None else selected_geometry
    alpha_scores = []
    for alpha in ALPHAS:
        vals = []
        for outer in range(5):
            tr, te = np.flatnonzero(fold_ids != outer), np.flatnonzero(fold_ids == outer)
            model = fit(x_train[tr], y_train[tr], alpha)
            vals.extend(np.abs(predict(model, x_train[te]) - y_train[te]).mean(axis=1))
        alpha_scores.append({"alpha": alpha, "meanLogDimensionError": float(np.mean(vals))})
    final_alpha = min(alpha_scores, key=lambda row: row["meanLogDimensionError"])["alpha"]
    final = fit(x_train, y_train, float(final_alpha))
    if selected is None:
        raise RuntimeError("No candidate met the whole-face and nose-region geometry gates")

    base_val_width = np.asarray([pair_length(mesh, 129, 358) for mesh in val_mesh])
    base_val_iod = np.asarray([pair_length(mesh, 133, 362) for mesh in val_mesh])
    val_factor = predict(final, x_val)
    def apply_config(config: dict) -> tuple[np.ndarray, list[float], list[dict]]:
        meshes, guard_scales, diagnostics = [], [], []
        for i in range(len(val_rows)):
            mesh, guard_scale, diagnostic = warp(val_mesh[i], val_factor[i], config["widthStrength"],
                                                  config["iodStrength"], config["noseSigmaIod"],
                                                  config["eyeSigmaIod"], faces)
            meshes.append(mesh); guard_scales.append(guard_scale); diagnostics.append(diagnostic)
        return np.asarray(meshes), guard_scales, diagnostics

    val_warped, scales, quality = apply_config(selected)
    val_warped = np.asarray(val_warped)
    val_base_score, val_candidate_score = score_set(val_mesh, val_target, val_rows), score_set(val_warped, val_target, val_rows)
    metrics = ("whole468MaeMm", "nose12MaeMm", "ratioApePercent", "alarWidthMaeMm",
               "innerCanthalMaeMm", "noseLengthMaeMm", "nasalHeightMaeMm")
    val_base_records = [score(val_mesh[i], val_target[i], float(val_rows[i]["referenceRatio"])) for i in range(len(val_rows))]
    val_candidate_records = [score(val_warped[i], val_target[i], float(val_rows[i]["referenceRatio"])) for i in range(len(val_rows))]
    pairs = {metric: paired(np.asarray([r[metric] for r in val_candidate_records]),
                            np.asarray([r[metric] for r in val_base_records]), 20261310 + i)
             for i, metric in enumerate(metrics)}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for i, row in enumerate(val_rows):
        path = MESH_DIR / f"subject-{int(row['subject']):03d}.ply"
        write_ply(path, val_warped[i], faces)
        artifacts.append({"subject": int(row["subject"]), "meshPly": str(path.relative_to(DATA)),
                          "measurementsCm": measurements(val_warped[i]),
                          "ratioApePercent": val_candidate_records[i]["ratioApePercent"]})
    geometry_alternative = None
    if selected_geometry is not None and selected_geometry != selected:
        alt_meshes, alt_scales, alt_quality = apply_config(selected_geometry)
        alt_score = score_set(alt_meshes, val_target, val_rows)
        geometry_alternative = {"trainingSelected": selected_geometry, "validationScores": alt_score,
                                "validationTopologyScales": alt_scales,
                                "validationTopologyDiagnostics": alt_quality,
                                "rows": [{"subject": int(val_rows[i]["subject"]),
                                          "positionsCm": alt_meshes[i].reshape(-1).tolist()}
                                         for i in range(len(val_rows))]}
    result = {
        "method": "Joint two-view scan-supervised alar-width and inner-canthal-distance calibration with local endpoint fields",
        "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
        "inputViews": [0, 4], "trainingBaselineOof": baseline,
        "folds": fold_results, "finalAlphaScores": alpha_scores,
        "selectedMeasurementPreservingCandidate": selected_measurement,
        "selectedGeometryCandidate": selected_geometry,
        "selected": selected,
        "measurementPreservingCandidateCount": len(measurement_eligible),
        "geometryCandidateCount": len(geometry_eligible), "gridCount": len(grid),
        "validationBaseline": val_base_score, "validationCandidate": val_candidate_score,
        "validationPairedAgainstFaceStudio": pairs,
        "validationGeometryOnlyAlternative": geometry_alternative,
        "validationTopologyScales": scales, "validationTopologyDiagnostics": quality,
        "validationArtifacts": artifacts,
        "grid": grid,
        "dimensionModel": {"target": ["log scan width/native mesh width", "log scan IOD/native mesh IOD"],
                           "featureNames": ["log width/IOD", "log nose-length/IOD", "log nasal-height/IOD",
                                            "log nose-depth/IOD", "log width/length", "log height/length"],
                           "alpha": float(final_alpha), "xMean": final["xMean"].tolist(),
                           "xScale": final["xScale"].tolist(), "yMean": final["yMean"].tolist(),
                           "coefficients": final["coef"].tolist()},
        "validationPredictedDimensionFactors": val_factor.tolist(),
        "limitations": ["Training and validation use registered scan-derived FLAME targets rather than raw dense correspondences.",
                        "Validation is a reused 11-subject cohort.",
                        "External scan transfer is required; no 3dMDLab labels were used in fitting or selection."],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "measurementPreservingCandidateCount": len(measurement_eligible),
                      "trainingBaselineOof": baseline,
                      "validationBaseline": val_base_score,
                      "validationCandidate": val_candidate_score,
                      "paired": pairs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
