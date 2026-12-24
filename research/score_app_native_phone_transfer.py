"""Evaluate Face Studio-native correction trained on one Pan Shot capture set."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import (
    LAMBDA_GRID,
    load_replay,
    mape,
    pan_truths,
    training_truths,
    BASE_TRAINING_SETS,
)


def fit(x, y, weights, lam):
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    mean = np.sum(x * weights[:, None], axis=0)
    scale = np.sqrt(np.sum((x - mean) ** 2 * weights[:, None], axis=0))
    scale[scale < 1e-8] = 1.0
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    root = np.sqrt(weights)[:, None]
    weighted_design = design * root
    penalty = np.diag(np.r_[0.0, np.full(x.shape[1], lam)])
    beta = np.linalg.solve(weighted_design.T @ weighted_design + penalty,
                           weighted_design.T @ (y * root[:, 0]))
    return mean, scale, beta


def predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def balanced_weights(scan_count, phone_count):
    return np.r_[np.full(scan_count, .5 / scan_count),
                 np.full(phone_count, .5 / phone_count)]


def interval_compare(prediction, app, intervals, truth):
    rng = np.random.default_rng(20261224)
    sampled = rng.uniform(intervals[:, 0], intervals[:, 1], size=(50000, len(truth)))
    delta = (np.abs(prediction[None, :] / sampled - 1) -
             np.abs(app[None, :] / sampled - 1)) * 100
    midpoint_delta = (np.abs(prediction / truth - 1) - np.abs(app / truth - 1)) * 100
    indices = rng.integers(0, len(truth), size=(50000, len(truth)))
    boot = midpoint_delta[indices].mean(axis=1)
    return {"reference_interval_delta_mean_pp": float(delta.mean()),
            "reference_interval_delta_ci95_pp": [float(np.quantile(delta.mean(axis=1), .025)),
                                                  float(np.quantile(delta.mean(axis=1), .975))],
            "midpoint_subject_bootstrap_ci95_pp": [float(np.quantile(boot, .025)),
                                                    float(np.quantile(boot, .975))],
            "midpoint_subject_wins": int(np.sum(midpoint_delta < 0)),
            "subjects": int(len(truth))}


def interval_robust_compare(prediction, app, intervals):
    """Classify paired improvement over every truth value in each interval."""
    robust_wins = robust_losses = ambiguous = 0
    for pred, baseline, (lower, upper) in zip(prediction, app, intervals, strict=True):
        candidates = [lower, upper]
        candidates.extend(value for value in (pred, baseline) if lower <= value <= upper)
        delta = [abs(pred / truth - 1) - abs(baseline / truth - 1)
                 for truth in candidates]
        if max(delta) < -1e-12:
            robust_wins += 1
        elif min(delta) > 1e-12:
            robust_losses += 1
        else:
            ambiguous += 1
    return {"wins_for_every_reference_value": robust_wins,
            "losses_for_every_reference_value": robust_losses,
            "interval_dependent_or_tied": ambiguous,
            "subjects": int(len(prediction))}


def main(root=Path("research-data")):
    data = Path(root)
    train_truth = training_truths(data)
    scan_rows = []
    for dataset in BASE_TRAINING_SETS:
        for subject, row in load_replay(data, dataset).items():
            truth = train_truth.get((dataset, subject))
            if truth is not None:
                scan_rows.append({"x": row["fusionFeatures"], "raw": row["ratio"], "truth": truth})
    scan_x = np.asarray([row["x"] for row in scan_rows])
    scan_raw = np.asarray([row["raw"] for row in scan_rows])
    scan_truth = np.asarray([row["truth"] for row in scan_rows])
    scan_y = np.log(scan_truth / scan_raw)

    phone_refs = pan_truths(data)
    phone_groups = {}
    for dataset in ("pan-shot-final", "pan-shot-fresh"):
        phone_groups[dataset] = []
        for subject, row in load_replay(data, dataset).items():
            ref = phone_refs.get((dataset, subject))
            if ref is not None:
                phone_groups[dataset].append({"subject": subject, "x": row["fusionFeatures"],
                                              "raw": row["ratio"], **ref})

    all_phone_y = np.asarray([
        np.log(row["truth"] / row["raw"])
        for rows in phone_groups.values() for row in rows
    ])
    full_phone_offset = .5 * float(scan_y.mean()) + .5 * float(all_phone_y.mean())
    output = {"scan_training_subjects": len(scan_rows), "cross_capture_adaptation": {}}
    output["full_fit_intercept_offset_model"] = {
        "scan_training_subjects": len(scan_rows),
        "phone_training_subjects": int(len(all_phone_y)),
        "log_offset": full_phone_offset,
        "multiplier": float(np.exp(full_phone_offset)),
        "scan_weight": .5,
        "phone_weight": .5,
    }
    all_held_out_rows = []
    held_out_predictions_by_lambda = {str(lam): [] for lam in LAMBDA_GRID}
    for source, target in (("pan-shot-final", "pan-shot-fresh"),
                           ("pan-shot-fresh", "pan-shot-final")):
        source_rows = phone_groups[source]
        target_rows = phone_groups[target]
        phone_x = np.asarray([row["x"] for row in source_rows])
        phone_raw = np.asarray([row["raw"] for row in source_rows])
        phone_truth = np.asarray([row["truth"] for row in source_rows])
        phone_intervals = np.asarray([row["interval"] for row in source_rows])
        phone_y = np.log(phone_truth / phone_raw)
        target_x = np.asarray([row["x"] for row in target_rows])
        target_raw = np.asarray([row["raw"] for row in target_rows])
        target_truth = np.asarray([row["truth"] for row in target_rows])
        target_app = target_raw.copy()
        target_intervals = np.asarray([row["interval"] for row in target_rows])

        cv = {}
        source_oof = {}
        for lam in LAMBDA_GRID:
            prediction = np.empty(len(source_rows))
            for held in range(len(source_rows)):
                keep = np.arange(len(source_rows)) != held
                fit_x = np.vstack((scan_x, phone_x[keep]))
                fit_y = np.r_[scan_y, phone_y[keep]]
                model = fit(fit_x, fit_y, balanced_weights(len(scan_x), int(keep.sum())), lam)
                prediction[held] = phone_raw[held] * np.exp(
                    predict(model, phone_x[held:held + 1])[0])
            cv[str(lam)] = mape(prediction, phone_truth)
            source_oof[str(lam)] = prediction
        chosen = min(LAMBDA_GRID, key=lambda lam: (cv[str(lam)], lam))
        adapted_oof = source_oof[str(chosen)]
        weights = np.linspace(0.0, 1.0, 21)
        blend_scores = {}
        for weight in weights:
            blended = np.exp((1 - weight) * np.log(np.maximum(phone_raw, 1e-8)) +
                             weight * np.log(np.maximum(adapted_oof, 1e-8)))
            blend_scores[f"{weight:.2f}"] = mape(blended, phone_truth)
        blend_weight = min(weights, key=lambda weight: (blend_scores[f"{weight:.2f}"], weight))
        stable_lambda = 1.0
        stable_oof = source_oof[str(stable_lambda)]
        stable_blend_scores = {}
        for weight in weights:
            candidate = np.exp((1 - weight) * np.log(np.maximum(phone_raw, 1e-8)) +
                               weight * np.log(np.maximum(stable_oof, 1e-8)))
            stable_blend_scores[f"{weight:.2f}"] = mape(candidate, phone_truth)
        stable_blend_weight = min(
            weights, key=lambda weight: (stable_blend_scores[f"{weight:.2f}"], weight))

        # Low-capacity intercept-only correction: equal weight for scan and
        # source-phone residual means, with held-out source subjects excluded.
        pooled_offset_oof = np.empty(len(source_rows))
        for held in range(len(source_rows)):
            keep = np.arange(len(source_rows)) != held
            pooled_offset_oof[held] = .5 * scan_y.mean() + .5 * phone_y[keep].mean()
        offset_blend_scores = {}
        for weight in weights:
            candidate = phone_raw * np.exp(weight * pooled_offset_oof)
            offset_blend_scores[f"{weight:.2f}"] = mape(candidate, phone_truth)
        offset_blend_weight = min(
            weights, key=lambda weight: (offset_blend_scores[f"{weight:.2f}"], weight))
        interval_rng = np.random.default_rng(20261224 + len(source_rows))
        source_reference_samples = interval_rng.uniform(
            phone_intervals[:, 0], phone_intervals[:, 1], size=(20000, len(phone_truth)))
        offset_interval_scores = {}
        for weight in weights:
            candidate = phone_raw * np.exp(weight * pooled_offset_oof)
            offset_interval_scores[f"{weight:.2f}"] = float(np.mean(
                np.abs(candidate[None, :] / source_reference_samples - 1) * 100))
        offset_interval_weight = min(
            weights, key=lambda weight: (offset_interval_scores[f"{weight:.2f}"], weight))

        combined_x = np.vstack((scan_x, phone_x))
        combined_y = np.r_[scan_y, phone_y]
        held_out_by_lambda = {}
        for lam in LAMBDA_GRID:
            fixed_model = fit(combined_x, combined_y,
                              balanced_weights(len(scan_x), len(phone_x)), lam)
            fixed_prediction = target_raw * np.exp(predict(fixed_model, target_x))
            held_out_predictions_by_lambda[str(lam)].append(fixed_prediction)
            held_out_by_lambda[str(lam)] = {
                "mape_percent": mape(fixed_prediction, target_truth),
            }
        adapted_model = fit(combined_x, combined_y,
                            balanced_weights(len(scan_x), len(phone_x)), chosen)
        adapted = target_raw * np.exp(predict(adapted_model, target_x))
        blended = np.exp((1 - blend_weight) * np.log(np.maximum(target_app, 1e-8)) +
                         blend_weight * np.log(np.maximum(adapted, 1e-8)))
        stable_model = fit(combined_x, combined_y,
                           balanced_weights(len(scan_x), len(phone_x)), stable_lambda)
        stable_adapted = target_raw * np.exp(predict(stable_model, target_x))
        stable_blended = np.exp(
            (1 - stable_blend_weight) * np.log(np.maximum(target_app, 1e-8)) +
            stable_blend_weight * np.log(np.maximum(stable_adapted, 1e-8)))
        pooled_offset = .5 * scan_y.mean() + .5 * phone_y.mean()
        offset_blended = target_raw * np.exp(offset_blend_weight * pooled_offset)
        offset_interval_blended = target_raw * np.exp(offset_interval_weight * pooled_offset)
        held_out_rows = [{"dataset": target, "subject": row["subject"],
                          "app": float(target_app[index]),
                          "adapted": float(adapted[index]), "blended": float(blended[index]),
                          "stable_lambda_1_blended": float(stable_blended[index]),
                          "intercept_offset_blended": float(offset_blended[index]),
                          "intercept_offset_interval_tuned": float(offset_interval_blended[index]),
                          "truth": float(target_truth[index]), "interval": row["interval"]}
                         for index, row in enumerate(target_rows)]
        all_held_out_rows.extend(held_out_rows)

        scan_cv = {}
        for lam in LAMBDA_GRID:
            prediction = np.empty(len(scan_rows))
            for held in range(len(scan_rows)):
                keep = np.arange(len(scan_rows)) != held
                model = fit(scan_x[keep], scan_y[keep], np.ones(int(keep.sum())), lam)
                prediction[held] = scan_raw[held] * np.exp(predict(model, scan_x[held:held + 1])[0])
            scan_cv[str(lam)] = mape(prediction, scan_truth)
        scan_lambda = min(LAMBDA_GRID, key=lambda lam: (scan_cv[str(lam)], lam))
        scan_model = fit(scan_x, scan_y, np.ones(len(scan_x)), scan_lambda)
        scan_only = target_raw * np.exp(predict(scan_model, target_x))

        output["cross_capture_adaptation"][f"{source}_to_{target}"] = {
            "phone_adaptation_subjects": len(source_rows),
            "held_out_phone_subjects": len(target_rows),
            "selected_lambda_from_source_phone_loso": float(chosen),
            "source_phone_loso_mape_percent": cv[str(chosen)],
            "source_phone_loso_lambda_scores_percent": cv,
            "held_out_phone_mape_by_fixed_lambda": held_out_by_lambda,
            "selected_face_studio_blend_weight_from_source_oof": float(blend_weight),
            "fixed_lambda_1_blend_weight_from_source_oof": float(stable_blend_weight),
            "fixed_lambda_1_source_oof_blended_mape_percent":
                stable_blend_scores[f"{stable_blend_weight:.2f}"],
            "intercept_offset_blend_weight_from_source_oof": float(offset_blend_weight),
            "intercept_offset_source_oof_blended_mape_percent":
                offset_blend_scores[f"{offset_blend_weight:.2f}"],
            "intercept_offset_interval_tuned_weight_from_source_oof": float(offset_interval_weight),
            "intercept_offset_source_interval_expected_mape_percent":
                offset_interval_scores[f"{offset_interval_weight:.2f}"],
            "source_phone_oof_blend_mape_percent": blend_scores[f"{blend_weight:.2f}"],
            "held_out_face_studio_mape_percent": mape(target_app, target_truth),
            "held_out_scan_only_mape_percent": mape(scan_only, target_truth),
            "held_out_scan_plus_phone_mape_percent": mape(adapted, target_truth),
            "held_out_blended_mape_percent": mape(blended, target_truth),
            "held_out_fixed_lambda_1_blended_mape_percent": mape(stable_blended, target_truth),
            "held_out_intercept_offset_blended_mape_percent": mape(offset_blended, target_truth),
            "held_out_intercept_offset_interval_tuned_mape_percent":
                mape(offset_interval_blended, target_truth),
            "scan_plus_phone_interval_comparison": interval_compare(
                adapted, target_app, target_intervals, target_truth),
            "blended_interval_comparison": interval_compare(
                blended, target_app, target_intervals, target_truth),
            "intercept_offset_interval_comparison": interval_compare(
                offset_blended, target_app, target_intervals, target_truth),
            "intercept_offset_interval_tuned_interval_comparison": interval_compare(
                offset_interval_blended, target_app, target_intervals, target_truth),
            "intercept_offset_interval_tuned_robust_interval_comparison":
                interval_robust_compare(offset_interval_blended, target_app, target_intervals),
            "held_out_rows": held_out_rows,
        }
    all_app = np.asarray([row["app"] for row in all_held_out_rows])
    all_adapted = np.asarray([row["adapted"] for row in all_held_out_rows])
    all_blended = np.asarray([row["blended"] for row in all_held_out_rows])
    all_stable_blended = np.asarray([row["stable_lambda_1_blended"] for row in all_held_out_rows])
    all_offset_blended = np.asarray([row["intercept_offset_blended"] for row in all_held_out_rows])
    all_offset_interval_tuned = np.asarray([
        row["intercept_offset_interval_tuned"] for row in all_held_out_rows])
    all_truth = np.asarray([row["truth"] for row in all_held_out_rows])
    all_intervals = np.asarray([row["interval"] for row in all_held_out_rows])
    fixed_lambda_pool = {}
    for lam in LAMBDA_GRID:
        pooled_prediction = np.concatenate(held_out_predictions_by_lambda[str(lam)])
        fixed_lambda_pool[str(lam)] = mape(pooled_prediction, all_truth)
    output["two_capture_cross_validation_pool"] = {
        "subjects": len(all_held_out_rows), "face_studio_mape_percent": mape(all_app, all_truth),
        "adapted_mape_percent": mape(all_adapted, all_truth),
        "blended_mape_percent": mape(all_blended, all_truth),
        "fixed_lambda_1_blended_mape_percent": mape(all_stable_blended, all_truth),
        "intercept_offset_blended_mape_percent": mape(all_offset_blended, all_truth),
        "intercept_offset_interval_tuned_mape_percent": mape(all_offset_interval_tuned, all_truth),
        "held_out_phone_mape_by_fixed_lambda": fixed_lambda_pool,
        "best_shared_lambda_on_two_capture_holdout_diagnostic": min(
            LAMBDA_GRID, key=lambda lam: (fixed_lambda_pool[str(lam)], lam)),
        "adapted_vs_face_studio_reference_interval": interval_compare(
            all_adapted, all_app, all_intervals, all_truth),
        "blended_vs_face_studio_reference_interval": interval_compare(
            all_blended, all_app, all_intervals, all_truth),
        "fixed_lambda_1_blended_vs_face_studio_reference_interval": interval_compare(
            all_stable_blended, all_app, all_intervals, all_truth),
        "intercept_offset_blended_vs_face_studio_reference_interval": interval_compare(
            all_offset_blended, all_app, all_intervals, all_truth),
        "intercept_offset_interval_tuned_vs_face_studio_reference_interval": interval_compare(
            all_offset_interval_tuned, all_app, all_intervals, all_truth),
        "intercept_offset_interval_tuned_robust_interval_comparison":
            interval_robust_compare(all_offset_interval_tuned, all_app, all_intervals),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
