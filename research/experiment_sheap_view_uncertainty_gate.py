"""Test whether per-view SHeaP disagreement can gate the scan-trained shape prior.

Training-only target: for each training identity, find the scalar prior weight
with the lowest scan-aligned surface error. A one-feature linear model predicts
that weight from normalized between-view shape-code dispersion. Nested grouped
CV selects slope shrinkage. The official validation scans are evaluated once.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiment_sheap_vertex_blend import error, load_rows


SLOPE_SCALES = (0., .25, .5, .75, 1.)


def view_dispersion(view_codes: np.ndarray, scale: np.ndarray) -> float:
    mean = view_codes.mean(axis=0)
    normalized = (view_codes - mean) / np.maximum(scale, 1e-8)
    return float(np.sqrt(np.mean(normalized ** 2)))


def best_scalar_alpha(row, grid: np.ndarray) -> tuple[float, np.ndarray]:
    scores = np.asarray([error(row["fusion"] + a * (row["prior"] - row["fusion"]), row["target"])
                         for a in grid])
    return float(grid[int(np.argmin(scores))]), scores


def fit_gate(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, slope_scale: float):
    mean = train_x.mean()
    std = max(float(train_x.std()), 1e-8)
    z = (train_x - mean) / std
    z_test = (test_x - mean) / std
    design = np.column_stack((np.ones(len(z)), z))
    coef = np.linalg.lstsq(design, train_y, rcond=None)[0]
    prediction = coef[0] + slope_scale * coef[1] * z_test
    return np.clip(prediction, 0., 1.)


def choose_slope_scale(rows, features, alpha_targets, groups) -> tuple[float, dict]:
    scores = {scale: [] for scale in SLOPE_SCALES}
    for group in groups:
        train_idx = np.asarray([i for i, r in enumerate(rows) if int(r["subject"]) % 5 != group])
        test_idx = np.asarray([i for i, r in enumerate(rows) if int(r["subject"]) % 5 == group])
        for slope_scale in SLOPE_SCALES:
            predicted = fit_gate(features[train_idx], alpha_targets[train_idx], features[test_idx], slope_scale)
            for idx, alpha in zip(test_idx, predicted, strict=True):
                row = rows[int(idx)]
                scores[slope_scale].append(error(row["fusion"] + alpha * (row["prior"] - row["fusion"]),
                                                 row["target"]))
    means = {str(scale): float(np.mean(values)) for scale, values in scores.items()}
    selected = min(SLOPE_SCALES, key=lambda scale: np.mean(scores[scale]))
    return selected, means


def main() -> None:
    rows, _, _, _ = load_rows()
    data = json.loads(Path("research-data/sheap-realdenseface-shape-codes.json").read_text(encoding="utf-8"))
    code_rows = {split: {r["subject"]: r for r in data["splits"][split]} for split in ("train", "validation")}
    train_means = np.asarray([code_rows["train"][r["subject"]]["mean_shape_code"] for r in rows["train"]],
                             dtype=np.float64)
    shape_scale = train_means.std(axis=0)
    features = np.asarray([view_dispersion(np.asarray(code_rows["train"][r["subject"]]["per_view_shape_codes"]),
                                           shape_scale) for r in rows["train"]])
    val_features = np.asarray([view_dispersion(np.asarray(code_rows["validation"][r["subject"]]["per_view_shape_codes"]),
                                               shape_scale) for r in rows["validation"]])
    alpha_grid = np.linspace(0., 1., 41)
    alpha_targets, oracle_scores = [], []
    for row in rows["train"]:
        alpha, scores = best_scalar_alpha(row, alpha_grid)
        alpha_targets.append(alpha)
        oracle_scores.append(scores)
    alpha_targets = np.asarray(alpha_targets)
    groups = sorted({int(r["subject"]) % 5 for r in rows["train"]})
    oof_alpha = np.zeros(len(rows["train"]))
    fold_selection = []
    oof_scale = np.zeros(len(rows["train"]))
    for outer_group in groups:
        outer_train = [i for i, r in enumerate(rows["train"]) if int(r["subject"]) % 5 != outer_group]
        outer_test = [i for i, r in enumerate(rows["train"]) if int(r["subject"]) % 5 == outer_group]
        subrows = [rows["train"][i] for i in outer_train]
        subfeatures = features[outer_train]
        subtargets = alpha_targets[outer_train]
        inner_groups = sorted({int(r["subject"]) % 5 for r in subrows})
        selected, inner_means = choose_slope_scale(subrows, subfeatures, subtargets, inner_groups)
        pred = fit_gate(subfeatures, subtargets, features[outer_test], selected)
        oof_alpha[outer_test] = pred
        oof_scale[outer_test] = selected
        fold_selection.append({"outer_fold": outer_group, "selected_slope_scale": selected,
                               "inner_cv_surface_mm_by_slope_scale": inner_means})

    oof_gate_errors = np.asarray([error(r["fusion"] + a * (r["prior"] - r["fusion"]), r["target"])
                                  for r, a in zip(rows["train"], oof_alpha, strict=True)])
    oof_global_errors = np.asarray([error(r["fusion"] + .25 * (r["prior"] - r["fusion"]), r["target"])
                                    for r in rows["train"]])
    oof_selected_scale, full_cv_means = choose_slope_scale(rows["train"], features, alpha_targets, groups)
    full_alpha = fit_gate(features, alpha_targets, val_features, oof_selected_scale)
    validation = []
    for row, alpha in zip(rows["validation"], full_alpha, strict=True):
        baseline = error(row["fusion"], row["target"])
        global_error = error(row["fusion"] + .25 * (row["prior"] - row["fusion"]), row["target"])
        gated_error = error(row["fusion"] + alpha * (row["prior"] - row["fusion"]), row["target"])
        validation.append({"subject": row["subject"], "view_dispersion": float(val_features[len(validation)]),
                           "predicted_alpha": float(alpha), "raw_surface_mm": baseline,
                           "global_alpha_0_25_surface_mm": global_error,
                           "uncertainty_gated_surface_mm": gated_error})
    gate_delta = np.asarray([r["uncertainty_gated_surface_mm"] - r["global_alpha_0_25_surface_mm"]
                             for r in validation])
    rng = np.random.default_rng(20271230)
    draws = gate_delta[rng.integers(0, len(gate_delta), size=(20000, len(gate_delta)))].mean(axis=1)
    report = {"feature": "RMS per-view deviation from the five-view mean, normalized by training-set per-coefficient standard deviation",
              "per_view_codes_regenerated_from_frozen_local_checkpoint": True,
              "train_subjects": len(rows["train"]), "validation_subjects": len(rows["validation"]),
              "oracle_alpha_grid": alpha_grid.tolist(),
              "training_oracle_alpha_summary": {"mean": float(alpha_targets.mean()),
                                                  "correlation_with_view_dispersion": float(np.corrcoef(alpha_targets, features)[0, 1]),
                                                  "oracle_mean_surface_mm": float(np.mean([np.min(s) for s in oracle_scores]))},
              "outer_fold_selections": fold_selection,
              "outer_cv_uncertainty_gate_mean_mm": float(oof_gate_errors.mean()),
              "outer_cv_global_alpha_0_25_mean_mm": float(oof_global_errors.mean()),
              "outer_cv_gate_minus_global_mean_mm": float((oof_gate_errors - oof_global_errors).mean()),
              "outer_cv_gate_alphas": oof_alpha.tolist(),
              "full_training_cv_slope_scale_scores_mm": full_cv_means,
              "selected_full_training_slope_scale": oof_selected_scale,
              "validation": {"gate_mean_surface_mm": float(np.mean([r["uncertainty_gated_surface_mm"] for r in validation])),
                             "global_mean_surface_mm": float(np.mean([r["global_alpha_0_25_surface_mm"] for r in validation])),
                             "gate_minus_global_mean_mm": float(gate_delta.mean()),
                             "paired_subject_bootstrap_95_ci_mm": [float(np.quantile(draws, .025)),
                                                                    float(np.quantile(draws, .975))],
                             "subjects_gate_improved": int((gate_delta < 0).sum()),
                             "predicted_alpha_summary": {"mean": float(full_alpha.mean()), "std": float(full_alpha.std()),
                                                         "min": float(full_alpha.min()), "max": float(full_alpha.max())},
                             "per_subject": validation}}
    output = Path("research-data/sheap-view-uncertainty-gate.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("outer_cv_gate_alphas", "oracle_alpha_grid")},
                     indent=2))


if __name__ == "__main__":
    main()
