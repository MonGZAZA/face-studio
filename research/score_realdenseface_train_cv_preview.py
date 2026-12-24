"""Training-only CV preview on completed RealDenseFace train meshes.

This script reads no official validation or Pan Shot labels. Its subset grows
as dense inference completes, so the output is exploratory and is superseded
by the frozen 243-subject scorer.
"""
from __future__ import annotations

import json
import argparse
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


def main(root: Path = Path("research-data"), prepare_only: bool = False) -> dict:
    data = root
    dataset = "realdenseface-av256-train"
    output_root = data / "dense-benchmark" / "uvfacefusion" / f"{dataset}-all" / "subjects"
    subjects = sorted((path.name for path in output_root.iterdir()
                       if path.is_dir() and (path / "result.ply").is_file()), key=int)
    if len(subjects) < 25:
        raise ValueError(f"Only {len(subjects)} completed meshes; need at least 25 for the preview")
    detector = FaceLandmarks(data / "rtmpose-wflw.onnx")
    assets = data / "UVFaceFusion/assets"
    template, faces = read_ply(assets / "canonical_mesh_flame.ply")
    uvs = np.load(assets / "canonical_mesh_flame_uvs.npy", allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    skipped: list[dict] = []
    rows = case_rows(data, dataset, data / dataset / "input-manifest.json",
                     data / dataset / "reference-ratios.json", detector, template, faces, uvs,
                     anchors, subjects=subjects, skipped=skipped, allow_missing_views=True)
    x = np.asarray([row["feature"] for row in rows])
    y = np.asarray([row["target_delta"] for row in rows])
    truth = np.asarray([row["truth_ratio"] for row in rows])
    if prepare_only:
        result = {
            "protocol": "Training-only feature preflight on currently completed official-train meshes; no validation or Pan Shot data are read.",
            "training_subjects_used": len(rows),
            "completed_subject_ids": [row["subject"] for row in rows],
            "skipped_subjects": skipped,
            "feature_dimension": int(x.shape[1]),
            "target_dimension": int(y.shape[1]),
            "usable_views_per_subject": {row["subject"]: int(row["valid_views"].sum()) for row in rows},
        }
        out = data / f"realdenseface-train-feature-preflight-{len(rows)}.json"
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(out), "training_subjects_used": len(rows),
                          "skipped_subjects": skipped, "feature_dimension": int(x.shape[1]),
                          "view_count_histogram": {str(n): sum(int(row["valid_views"].sum()) == n for row in rows)
                                                   for n in range(3, 6)}}, indent=2))
        return result
    folds = list(KFold(n_splits=5, shuffle=True, random_state=20261222).split(x))
    ridge = {}
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        pred = np.zeros(len(rows))
        for fit_ids, test_ids in folds:
            model = endpoint.ridge_fit(x[fit_ids], y[fit_ids], lam)
            pred[test_ids] = endpoint.corrected_ratios(model, [rows[i] for i in test_ids])
        error = np.abs(pred / truth - 1) * 100
        ridge[str(lam)] = {"mape_percent": float(error.mean()), "median_percent": float(np.median(error)),
                           "p90_percent": float(np.quantile(error, .9)), "oof_predictions": pred.tolist()}
    candidates = [(width, decay, ratio_weight) for width in (8, 16)
                  for decay in (0.1, 1.0, 10.0) for ratio_weight in (0.0, 0.1, 1.0, 10.0)]
    mlp = {}
    for index, (width, decay, ratio_weight) in enumerate(candidates, start=1):
        pred = np.zeros(len(rows))
        for fold_index, (fit_ids, test_ids) in enumerate(folds):
            delta = ratio_loss.fit_predict(x[fit_ids], y[fit_ids], [rows[i] for i in fit_ids],
                                           x[test_ids], width, decay, ratio_weight,
                                           20261230 + fold_index)
            pred[test_ids] = ratio_loss.apply([rows[i] for i in test_ids], delta)
        error = np.abs(pred / truth - 1) * 100
        key = f"width={width},decay={decay},ratio_weight={ratio_weight}"
        mlp[key] = {"mape_percent": float(error.mean()), "median_percent": float(np.median(error)),
                    "p90_percent": float(np.quantile(error, .9)), "oof_predictions": pred.tolist()}
        print(f"preview CV {index}/{len(candidates)} {key}: {error.mean():.4f}%", flush=True)
    best_mlp = min(mlp, key=lambda key: mlp[key]["mape_percent"])
    best_ridge = min(ridge, key=lambda key: ridge[key]["mape_percent"])
    mlp_prediction = np.asarray(mlp[best_mlp]["oof_predictions"])
    ridge_prediction = np.asarray(ridge[best_ridge]["oof_predictions"])
    delta = np.abs(mlp_prediction / truth - 1) * 100 - np.abs(ridge_prediction / truth - 1) * 100
    rng = np.random.default_rng(20261224)
    indices = rng.integers(0, len(truth), size=(20_000, len(truth)))
    boot = delta[indices].mean(axis=1)
    result = {
        "protocol": "Exploratory 5-fold subject-disjoint CV using only completed official-train meshes; no validation or Pan Shot labels or scores are read.",
        "dataset": dataset,
        "training_subjects_used": len(rows),
        "completed_subject_ids": [row["subject"] for row in rows],
        "skipped_subjects": skipped,
        "truth_ratio": truth.tolist(),
        "folds": "KFold(n_splits=5, shuffle=True, random_state=20261222)",
        "ridge": ridge,
        "mlp_candidates": mlp,
        "preview_best_mlp": best_mlp,
        "preview_best_ridge_lambda": best_ridge,
        "paired_best_mlp_minus_ridge_oof": {
            "mean_delta_pp": float(delta.mean()),
            "subject_bootstrap_ci95_pp": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "mlp_subject_wins": int((delta < 0).sum()),
        },
        "limitation": "Inference completion is ordered and the current subset is incomplete; this preview is not the final 243-subject estimate and must not be reported as held-out performance.",
    }
    out = data / f"realdenseface-train-cv-preview-{len(rows)}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "subjects": len(rows),
                      "best_mlp": best_mlp,
                      "best_mlp_mape": mlp[best_mlp]["mape_percent"],
                      "best_ridge_lambda": best_ridge,
                      "best_ridge_mape": ridge[best_ridge]["mape_percent"],
                      "paired_mlp_minus_ridge": result["paired_best_mlp_minus_ridge_oof"]}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Check training feature availability without fitting models")
    args = parser.parse_args()
    main(prepare_only=args.prepare_only)
