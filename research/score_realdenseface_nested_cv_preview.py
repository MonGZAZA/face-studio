"""Nested training-only CV for endpoint MLP versus ridge on completed AV256 train subjects."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

import score_endpoint_offset_head as endpoint
import score_endpoint_ratio_loss as ratio_loss
import score_endpoint_set_invariant as feature_builder
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import reference_anchors
from score_realdenseface_243_train import case_rows


def mape(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(np.abs(pred / truth - 1) * 100))


def paired(candidate: np.ndarray, baseline: np.ndarray, truth: np.ndarray, seed: int) -> dict:
    delta = np.abs(candidate / truth - 1) * 100 - np.abs(baseline / truth - 1) * 100
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(truth), size=(20_000, len(truth)))
    boot = delta[ix].mean(axis=1)
    return {"mean_delta_pp": float(delta.mean()),
            "subject_bootstrap_ci95_pp": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "candidate_subject_wins": int((delta < 0).sum())}


def main(root: Path = Path("research-data")) -> dict:
    data = root
    dataset = "realdenseface-av256-train"
    output_root = data / "dense-benchmark" / "uvfacefusion" / f"{dataset}-all" / "subjects"
    subjects = sorted((p.name for p in output_root.iterdir()
                       if p.is_dir() and (p / "result.ply").is_file()), key=int)
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    skipped: list[dict] = []
    rows = case_rows(data, dataset, data / dataset / "input-manifest.json",
                     data / dataset / "reference-ratios.json", detector, template, faces, uvs,
                     anchors, subjects=subjects, skipped=skipped, allow_missing_views=True)
    x = np.asarray([r["feature"] for r in rows])
    y = np.asarray([r["target_delta"] for r in rows])
    truth = np.asarray([r["truth_ratio"] for r in rows])
    raw = np.asarray([r["raw"] for r in rows])
    outer = KFold(n_splits=5, shuffle=True, random_state=20261225)
    lambdas = (0.01, 0.1, 1.0, 10.0, 100.0)
    candidates = [(width, decay, ratio_weight) for width in (8, 16)
                  for decay in (0.1, 1.0, 10.0) for ratio_weight in (0.0, 0.1, 1.0, 10.0)]
    ridge_oof = np.zeros(len(rows))
    mlp_oof = np.zeros(len(rows))
    calibrated_oof = np.zeros(len(rows))
    selected = []
    for outer_index, (outer_train, outer_test) in enumerate(outer.split(x)):
        inner = list(KFold(n_splits=4, shuffle=True, random_state=20261226 + outer_index).split(outer_train))
        ridge_cv = {}
        for lam in lambdas:
            pred = np.zeros(len(outer_train))
            for fit_local, test_local in inner:
                fit_ids, test_ids = outer_train[fit_local], outer_train[test_local]
                model = endpoint.ridge_fit(x[fit_ids], y[fit_ids], lam)
                pred[test_local] = endpoint.corrected_ratios(model, [rows[i] for i in test_ids])
            ridge_cv[str(lam)] = pred
        best_lam = min(lambdas, key=lambda lam: mape(ridge_cv[str(lam)], truth[outer_train]))
        ridge_model = endpoint.ridge_fit(x[outer_train], y[outer_train], best_lam)
        ridge_oof[outer_test] = endpoint.corrected_ratios(ridge_model, [rows[i] for i in outer_test])

        mlp_cv = {}
        for width, decay, ratio_weight in candidates:
            pred = np.zeros(len(outer_train))
            for inner_index, (fit_local, test_local) in enumerate(inner):
                fit_ids, test_ids = outer_train[fit_local], outer_train[test_local]
                offsets = ratio_loss.fit_predict(x[fit_ids], y[fit_ids], [rows[i] for i in fit_ids],
                                                 x[test_ids], width, decay, ratio_weight,
                                                 20261300 + outer_index * 10 + inner_index)
                pred[test_local] = ratio_loss.apply([rows[i] for i in test_ids], offsets)
            key = f"width={width},decay={decay},ratio_weight={ratio_weight}"
            mlp_cv[key] = (mape(pred, truth[outer_train]), width, decay, ratio_weight)
        best_key, (_, width, decay, ratio_weight) = min(mlp_cv.items(), key=lambda item: item[1][0])
        predictions = []
        for seed in range(20261400 + 5 * outer_index, 20261405 + 5 * outer_index):
            offsets = ratio_loss.fit_predict(x[outer_train], y[outer_train], [rows[i] for i in outer_train],
                                             x[outer_test], width, decay, ratio_weight, seed)
            predictions.append(ratio_loss.apply([rows[i] for i in outer_test], offsets))
        mlp_oof[outer_test] = np.mean(predictions, axis=0)
        multiplier = float(np.exp(np.median(np.log(truth[outer_train] / raw[outer_train]))))
        calibrated_oof[outer_test] = raw[outer_test] * multiplier
        selected.append({"outer_fold": outer_index, "test_subjects": [rows[i]["subject"] for i in outer_test],
                         "selected_mlp": best_key, "selected_ridge_lambda": best_lam,
                         "inner_mlp_mape": float(mlp_cv[best_key][0]),
                         "training_only_calibration": multiplier})
        print(f"outer fold {outer_index + 1}/5 complete: {best_key}; ridge lambda={best_lam}", flush=True)
    result = {
        "protocol": "Nested subject CV using only completed official-train identities. Outer test subjects are not used for hyperparameter selection; validation and Pan Shot are not read.",
        "training_subjects_used": len(rows),
        "completed_subject_ids": [r["subject"] for r in rows],
        "skipped_subjects": skipped,
        "feature_dimension": int(x.shape[1]),
        "usable_views_per_subject": {r["subject"]: int(r["valid_views"].sum()) for r in rows},
        "outer_folds": "5-fold shuffled subject CV, random_state=20261225",
        "inner_folds": "4-fold shuffled subject CV, random_state=20261226 + outer fold index",
        "raw_uvfacefusion": {"mape_percent": mape(raw, truth)},
        "training_fold_calibration": {"mape_percent": mape(calibrated_oof, truth)},
        "ridge_nested": {"mape_percent": mape(ridge_oof, truth), "predictions": ridge_oof.tolist()},
        "mlp_nested_5_seed_mean": {"mape_percent": mape(mlp_oof, truth), "predictions": mlp_oof.tolist()},
        "mlp_minus_ridge_paired_oof": paired(mlp_oof, ridge_oof, truth, 20261490),
        "mlp_minus_calibration_paired_oof": paired(mlp_oof, calibrated_oof, truth, 20261491),
        "fold_selection": selected,
        "truth_ratio": truth.tolist(),
        "limitation": "This is an incomplete, inference-order subset of the studio training split; report only as an exploratory internal CV preview, not as phone-domain or final full-split performance.",
    }
    out = data / f"realdenseface-nested-train-cv-preview-{len(rows)}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "subjects": len(rows),
                      "raw_mape": result["raw_uvfacefusion"]["mape_percent"],
                      "calibration_mape": result["training_fold_calibration"]["mape_percent"],
                      "ridge_mape": result["ridge_nested"]["mape_percent"],
                      "mlp_mape": result["mlp_nested_5_seed_mean"]["mape_percent"],
                      "mlp_minus_ridge": result["mlp_minus_ridge_paired_oof"]}, indent=2))
    return result


if __name__ == "__main__":
    main()
