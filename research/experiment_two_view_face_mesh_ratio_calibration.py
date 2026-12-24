"""Calibrate the ratio from the two-view Face Studio mesh itself.

This variant is a ratio-only geometry experiment: it learns a scan-calibrated
width/IOD correction from proportions of the native two-view Face Studio mesh
and applies that correction through a local alar warp. Training-fold selection
must preserve both full-face and nasal geometry within 0.10 mm.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
sys.path.insert(0, str(ROOT / "research"))
import experiment_uvfacefusion_three_view_vertex_corrector as exp
from score_realdenseface_anchor_corrected_shape import corrected_target
from score_realdenseface_dense_uv_correction import measurements, write_ply
from score_three_view_corrector_matched_uvfacefusion import evaluate, paired
from experiment_two_view_mesh_ratio_calibration import (
    ALPHAS, BETAS, SIGMAS, WHOLE_TOL_MM, NOSE_TOL_MM, fold, ratio_features,
    fit, predict, select_alpha, score_set, safe_warp,
)

TARGETS = DATA / "realdenseface-shape-correction-targets.json"
OUT = DATA / "two-view-face-mesh-ratio-calibration.json"
MESH_DIR = DATA / "two-view-face-mesh-ratio-calibration-meshes"


def main() -> None:
    data = json.loads(TARGETS.read_text(encoding="utf-8"))
    train_rows = data["datasets"]["train"]["rows"]
    val_rows = data["datasets"]["validation"]["rows"]
    train_mesh = np.asarray([row["positionsCm"] for row in train_rows], dtype=np.float64).reshape(-1, 468, 3)
    val_mesh = np.asarray([row["positionsCm"] for row in val_rows], dtype=np.float64).reshape(-1, 468, 3)
    train_targets = np.asarray([corrected_target(row) for row in train_rows], dtype=np.float64).reshape(-1, 468, 3)
    val_targets = np.asarray([corrected_target(row) for row in val_rows], dtype=np.float64).reshape(-1, 468, 3)
    _, fs_faces = exp.canonical_fs()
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
                                           f"face-ratio-inner-{outer}")
        model = fit(x_train[tr], y_train[tr], alpha)
        ratio_oof[te] = base_train_ratio[te] * np.exp(predict(model, x_train[te]))
        alpha_folds.append({"outerFold": outer, "selectedAlpha": alpha,
                            "innerScores": inner_scores, "heldOutSubjects": int(len(te))})
        print(f"Face Studio ratio head fold {outer + 1}/5: alpha={alpha:g}", flush=True)

    baseline_oof = score_set(train_mesh, train_targets, train_rows)
    grid = []
    for beta in BETAS:
        for sigma in SIGMAS:
            warped = np.asarray([safe_warp(train_mesh[i], ratio_oof[i], beta, sigma,
                                           fs_faces)[0]
                                 for i in range(len(train_rows))])
            score = score_set(warped, train_targets, train_rows)
            grid.append({"beta": beta, "sigmaIod": sigma, "scores": score,
                         "eligible": bool(score["whole468MaeMm"] <= baseline_oof["whole468MaeMm"] + WHOLE_TOL_MM
                                          and score["nose12MaeMm"] <= baseline_oof["nose12MaeMm"] + NOSE_TOL_MM)})
    eligible = [item for item in grid if item["eligible"]]
    selected = min(eligible, key=lambda item: (item["scores"]["ratioApePercent"],
                                                item["scores"]["whole468MaeMm"],
                                                item["scores"]["nose12MaeMm"]))
    final_alpha, final_inner = select_alpha(x_train, y_train, subject_ids, 5, "face-ratio-final-v1")
    final = fit(x_train, y_train, final_alpha)
    x_val = np.asarray([ratio_features(mesh) for mesh in val_mesh])
    val_base_ratio = np.asarray([exp.alar_ratio(mesh) for mesh in val_mesh])
    val_ratio = val_base_ratio * np.exp(predict(final, x_val))
    safe_results = [safe_warp(val_mesh[i], val_ratio[i], selected["beta"],
                              selected["sigmaIod"], fs_faces)
                    for i in range(len(val_rows))]
    val_warped = np.asarray([r[0] for r in safe_results])
    base_val_scores, warp_val_scores = score_set(val_mesh, val_targets, val_rows), score_set(val_warped, val_targets, val_rows)
    metrics = ("whole468MaeMm", "nose12MaeMm", "ratioApePercent", "noseLengthMaeMm",
               "nasalHeightMaeMm", "alarWidthMaeMm")
    pairs = {metric: paired(
        np.asarray([evaluate(val_warped[i], val_targets[i], float(val_rows[i]["referenceRatio"]))[metric]
                    for i in range(len(val_rows))]),
        np.asarray([evaluate(val_mesh[i], val_targets[i], float(val_rows[i]["referenceRatio"]))[metric]
                    for i in range(len(val_rows))]), 20261295 + i)
        for i, metric in enumerate(metrics)}
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    validation_artifacts = []
    _, fs_faces = exp.canonical_fs()
    for i, row in enumerate(val_rows):
        path = MESH_DIR / f"subject-{int(row['subject']):03d}.ply"
        write_ply(path, val_warped[i], fs_faces)
        validation_artifacts.append({"subject": int(row["subject"]),
                                     "meshPly": str(path.relative_to(DATA)),
                                     "measurementsCm": measurements(val_warped[i]),
                                     "measuredWidthIodRatio": exp.alar_ratio(val_warped[i]),
                                     "referenceWidthIodRatio": float(row["referenceRatio"])})
    result = {
        "method": "Mesh-derived two-view Face Studio ratio calibration plus local alar warp",
        "inputViews": [0, 4], "trainingSubjects": len(train_rows), "validationSubjects": len(val_rows),
        "trainingOnlySelection": {"ratioHeadNestedSubjectCV": alpha_folds,
                                  "wholeGeometryToleranceMm": WHOLE_TOL_MM,
                                  "noseGeometryToleranceMm": NOSE_TOL_MM,
                                  "selected": selected, "grid": grid},
        "ratioHead": {"target": "log(scan width/IOD divided by native mesh width/IOD)",
                      "featureNames": ["log alar-width/IOD", "log nose-length/IOD",
                                       "log nasal-height/IOD", "log nose-depth/IOD",
                                       "log alar-width/nose-length", "log nasal-height/nose-length"],
                      "selectedFinalAlpha": final_alpha, "finalInnerScores": final_inner,
                      "featureMean": final["mean"].tolist(), "featureScale": final["scale"].tolist(),
                      "targetMean": final["targetMean"], "coefficients": final["coef"].tolist()},
        "trainingBaselineOof": baseline_oof,
        "validationBaseline": base_val_scores, "validationWarped": warp_val_scores,
        "validationPairedAgainstFaceStudio": pairs,
        "validationArtifacts": validation_artifacts,
        "validationTopologyScales": [r[1] for r in safe_results],
        "validationTopologyDiagnostics": [r[2] for r in safe_results],
        "validationRows": [{"subject": int(row["subject"]), "predictedRatio": float(val_ratio[i]),
                            "meshRatio": float(val_base_ratio[i]),
                            "referenceRatio": float(row["referenceRatio"]),
                            "positionsCm": val_warped[i].reshape(-1).tolist()}
                           for i, row in enumerate(val_rows)],
        "limitations": ["Uses 232 RealDenseFace scan-derived training labels and 11 reused validation subjects.",
                        "The scan target is a registered FLAME fit, not dense raw-scan correspondence.",
                        "This is a ratio-directed mesh warp and does not demonstrate improved scan surface geometry.",
                        "External validation is required before claiming generalized ratio accuracy."],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "selected": selected,
                      "validationBaseline": base_val_scores,
                      "validationWarped": warp_val_scores,
                      "paired": pairs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
