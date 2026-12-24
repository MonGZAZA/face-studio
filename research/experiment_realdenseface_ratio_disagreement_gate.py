"""Nested train-only test of a 3DWF ensemble-disagreement ratio gate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from calibrate_3dwf_ratio_transfer_on_realdenseface_train import (
    apply_calibrator, fit_calibrator, mape,
)
from dense_ply_io import TriangleMesh, read_ply, write_ply
from experiment_native_uvfacefusion_ratio_warp_3dmdlab import local_width_warp
from experiment_surface_mesh_uv_ratio_hybrid import mesh_quality
from score_dense_benchmark import measure, reference_anchors

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
SOURCE = DATA / "3dwf-ratio-realdenseface-train-calibrated-validation.json"
UV_ROOT = DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-av256-validation-all" / "subjects"
OUT = DATA / "3dwf-ratio-disagreement-gate-validation.json"
MESH_OUT = DATA / "3dwf-ratio-disagreement-gate-validation-meshes"


def calibrator_oof(pred: np.ndarray, truth: np.ndarray, subjects: np.ndarray,
                   nfolds: int) -> tuple[str, np.ndarray, dict[str, float]]:
    methods = ("identity", "scale", "log_affine")
    fold_id = subjects % nfolds
    method_oof = {method: np.full(len(subjects), np.nan) for method in methods}
    for fold in range(nfolds):
        fit = fold_id != fold
        held = fold_id == fold
        if not np.any(held) or not np.any(fit):
            continue
        for method in methods:
            config = fit_calibrator(method, pred[fit], truth[fit])
            method_oof[method][held] = apply_calibrator(config, pred[held])
    scores = {method: mape(method_oof[method], truth) for method in methods}
    chosen = min(methods, key=lambda method: (scores[method], methods.index(method)))
    return chosen, method_oof[chosen], scores


def threshold_grid(spread: np.ndarray) -> np.ndarray:
    quantiles = np.quantile(spread, np.linspace(0, 1, 11))
    return np.unique(np.r_[0.0, quantiles, np.inf])


def paired_summary(candidate: np.ndarray, baseline: np.ndarray, seed: int) -> dict:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(baseline, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, (50_000, len(delta)), replace=True).mean(axis=1)
    result = {"meanCandidateMinusBaseline": float(delta.mean()),
              "bootstrap95": [float(x) for x in np.quantile(draws, [.025, .975])],
              "candidateLowerSubjects": int((delta < 0).sum()), "subjects": int(len(delta))}
    if len(delta) <= 20:
        signs = np.asarray([[1 if mask & (1 << i) else -1 for i in range(len(delta))]
                            for mask in range(1 << len(delta))], dtype=np.float64)
        result["exactTwoSidedSignFlipP"] = float(np.mean(
            np.abs((signs * delta).mean(axis=1)) >= abs(delta.mean()) - 1e-12))
    return result


def choose_gate(uv: np.ndarray, calibrated_oof: np.ndarray, truth: np.ndarray,
                spread: np.ndarray) -> tuple[float, float, float]:
    best = (float("inf"), 0.0, -float("inf"))
    for alpha in np.linspace(0, 1, 21):
        blended = np.exp((1 - alpha) * np.log(uv) + alpha * np.log(calibrated_oof))
        for threshold in threshold_grid(spread):
            candidate = np.where(spread <= threshold, blended, uv)
            score = mape(candidate, truth)
            option = (score, float(alpha), float(threshold))
            if score < best[0] - 1e-12 or (abs(score - best[0]) <= 1e-12 and alpha < best[1]):
                best = option
    return best


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    train_rows, val_rows = source["trainingRows"], source["validationRows"]
    subjects = np.asarray([int(row["subject"]) for row in train_rows])
    pred = np.asarray([float(row["predictedRatio"]) for row in train_rows])
    uv = np.asarray([float(row["uvRatio"]) for row in train_rows])
    truth = np.asarray([float(row["referenceRatio"]) for row in train_rows])
    spread = np.asarray([float(row["logRatioDisagreementStd"]) for row in train_rows])

    nested_rows = []
    nested_fixed, nested_gated = np.full(len(train_rows), np.nan), np.full(len(train_rows), np.nan)
    for outer in range(5):
        fit = subjects % 5 != outer
        held = subjects % 5 == outer
        calibration_method, cal_fit_oof, method_scores = calibrator_oof(pred[fit], truth[fit], subjects[fit], 4)
        tune_error, alpha, threshold = choose_gate(uv[fit], cal_fit_oof, truth[fit], spread[fit])
        final_calibrator = fit_calibrator(calibration_method, pred[fit], truth[fit])
        cal_held = apply_calibrator(final_calibrator, pred[held])
        fixed_held = np.exp((1 - alpha) * np.log(uv[held]) + alpha * np.log(cal_held))
        gate_held = np.where(spread[held] <= threshold, fixed_held, uv[held])
        nested_fixed[held], nested_gated[held] = fixed_held, gate_held
        nested_rows.append({"outerFold": outer, "trainSubjects": int(fit.sum()), "heldSubjects": int(held.sum()),
                            "calibrator": calibration_method, "innerCalibrationMapePercent": method_scores,
                            "alpha": alpha, "disagreementThreshold": threshold,
                            "innerSelectedMapePercent": tune_error})

    oof_scores = {"uvNative": mape(uv, truth),
                  "nestedFixedBlend": mape(nested_fixed, truth),
                  "nestedDisagreementGate": mape(nested_gated, truth)}
    chosen_method, final_cal_oof, final_method_scores = calibrator_oof(pred, truth, subjects, 5)
    tuned_oof, alpha, threshold = choose_gate(uv, final_cal_oof, truth, spread)
    final_calibrator = fit_calibrator(chosen_method, pred, truth)

    uv_template, uv_faces = read_ply(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame.ply")
    uv_tex = np.load(DATA / "UVFaceFusion" / "assets" / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(uv_template, uv_faces, uv_tex)
    val_pred = np.asarray([float(row["uncalibrated3dwfRatio"]) for row in val_rows])
    val_uv = np.asarray([float(row["uvRatio"]) for row in val_rows])
    val_truth = np.asarray([float(row["referenceRatio"]) for row in val_rows])
    val_spread = np.asarray([float(row["ensembleInfo"]["logRatioDisagreementStd"]) for row in val_rows])
    calibrated = apply_calibrator(final_calibrator, val_pred)
    fixed_ratio = np.exp((1 - alpha) * np.log(val_uv) + alpha * np.log(calibrated))
    gated_ratio = np.where(val_spread <= threshold, fixed_ratio, val_uv)
    sigma = float(json.loads((DATA / "3dmdlab-native-uvfacefusion-ratio-warp.json").read_text(encoding="utf-8"))["sigmaEyeWidth"])
    MESH_OUT.mkdir(exist_ok=True)
    mesh_rows = []
    for i, row in enumerate(val_rows):
        sid = int(row["subject"])
        base, faces = read_ply(UV_ROOT / str(sid) / "result.ply")
        mesh, warp_alpha = local_width_warp(base, faces, anchors, float(gated_ratio[i]), sigma)
        quality = mesh_quality(base, mesh, faces)
        path = MESH_OUT / f"subject-{sid:03d}.ply"
        write_ply(path, TriangleMesh(mesh, faces))
        actual_ratio = float(measure(mesh, anchors)[0])
        mesh_rows.append({"subject": sid, "scanReferenceRatio": float(val_truth[i]),
                          "uvRatio": float(val_uv[i]), "calibrated3dwfRatio": float(calibrated[i]),
                          "logRatioDisagreementStd": float(val_spread[i]),
                          "gateApplied3dwf": bool(val_spread[i] <= threshold),
                          "gatedTargetRatio": float(gated_ratio[i]), "meshMeasuredRatio": actual_ratio,
                          "ratioApePercent": abs(actual_ratio / val_truth[i] - 1) * 100,
                          "warpAlpha": warp_alpha, "meshQuality": quality,
                          "mesh": str(path.relative_to(DATA))})
    gated_errors = np.asarray([row["ratioApePercent"] for row in mesh_rows])
    uv_errors = np.asarray([row["uvMapePercent"] for row in val_rows])
    fixed_errors = np.asarray([row["candidateErrorPercent"] for row in val_rows])
    output = {
        "hypothesis": "If the five 3DWF fold models disagree on a predicted nose-width/IOD ratio, that transferred ratio is less trustworthy; a train-selected disagreement gate should avoid harmful corrections on those inputs.",
        "trainingProtocol": "The 3DWF model is frozen. For each RealDenseFace outer training fold, choose the ratio calibrator, blend alpha, and disagreement threshold using only inner subject-disjoint OOF predictions; evaluate on the outer fold. Then choose the final calibrator/alpha/threshold from 232 train identities and apply once to the 11 validation identities.",
        "disagreementDefinition": "Sample standard deviation of log nose-width/IOD predictions across the five 3DWF outer-fold model instances.",
        "nestedTrainOofMapePercent": oof_scores,
        "nestedOofPaired": {"gatedMinusFixedBlend": paired_summary(
            np.abs(nested_gated / truth - 1) * 100,
            np.abs(nested_fixed / truth - 1) * 100, 20261297)},
        "selectedOnAll232TrainOnly": {"calibrator": chosen_method, "calibrationOofMapePercent": final_method_scores,
                                      "blendAlpha": alpha, "disagreementThreshold": threshold,
                                      "trainingOofGatedMapePercent": tuned_oof},
        "validationMapePercent": {"gatedNativeMeshWarp": float(gated_errors.mean()),
                                  "fixedNativeMeshWarp": float(fixed_errors.mean()),
                                  "uvFaceFusion": float(uv_errors.mean())},
        "validationPaired": {"gatedMinusUv": paired_summary(gated_errors, uv_errors, 20261298),
                             "gatedMinusFixedBlend": paired_summary(gated_errors, fixed_errors, 20261299)},
        "gateAcceptedValidationSubjects": int(np.sum(val_spread <= threshold)),
        "validationSubjects": len(val_rows), "rows": mesh_rows,
        "limitations": ["Only 11 matched RealDenseFace validation subjects are available for this candidate; this remains a development holdout reused by prior research.",
                        "Disagreement across five trained model instances is only a candidate uncertainty proxy; it is not empirically calibrated aleatoric uncertainty.",
                        "The scan-derived ratio labels are transferred from registered meshes via UV atlas and projection-order checks, not manual clinical marks.",
                        "This experiment evaluates width/IOD and native-mesh topology; it does not establish full geometry improvement or external generalization."]}
    OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT.relative_to(ROOT)), "nestedTrainOofMapePercent": oof_scores,
                      "selectedOnAll232TrainOnly": output["selectedOnAll232TrainOnly"],
                      "validationMapePercent": output["validationMapePercent"],
                      "validationPaired": output["validationPaired"],
                      "gateAcceptedValidationSubjects": output["gateAcceptedValidationSubjects"]}, indent=2))


if __name__ == "__main__":
    main()
