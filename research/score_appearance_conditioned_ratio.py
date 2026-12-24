"""Test appearance-conditioned ratio calibration with leave-one-capture-cohort-out evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import load_replay, mape, pan_truths, training_truths
from score_capture_appearance_router import subject_appearance


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
LAMBDA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def weighted_ridge(features: np.ndarray, target: np.ndarray,
                   groups: list[str], lam: float):
    counts = {group: groups.count(group) for group in set(groups)}
    weights = np.asarray([1 / counts[group] for group in groups], dtype=float)
    weights /= weights.sum()
    mean = np.sum(features * weights[:, None], axis=0)
    scale = np.sqrt(np.sum((features - mean) ** 2 * weights[:, None], axis=0))
    scale[scale < 1e-8] = 1
    design = np.c_[np.ones(len(features)), (features - mean) / scale]
    root = np.sqrt(weights)
    lhs = (design * root[:, None]).T @ (design * root[:, None])
    lhs[1:, 1:] += np.eye(features.shape[1]) * lam
    rhs = (design * root[:, None]).T @ (target * root)
    beta = np.linalg.solve(lhs, rhs)
    return mean, scale, beta


def predict(model, features: np.ndarray) -> np.ndarray:
    mean, scale, beta = model
    return np.c_[np.ones(len(features)), (features - mean) / scale] @ beta


def paired_ci(candidate: np.ndarray, baseline: np.ndarray) -> list[float]:
    delta = candidate - baseline
    rng = np.random.default_rng(20261224)
    samples = delta[rng.integers(0, len(delta), (50000, len(delta)))].mean(axis=1)
    return [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))]


def collect_rows() -> list[dict]:
    rows = []
    ast = json.loads((DATA / "ast-face-five-photo-ratio-baseline.json").read_text())["rows"]
    for row in ast:
        subject = str(row["subject"])
        features = subject_appearance(DATA, "mica-ast", subject)
        rows.append({"cohort": "ast-face", "dataset": "mica-ast", "subject": subject,
                     "features": features, "raw": float(row["predicted"]["ratio"]),
                     "truth": float(row["reference"]["ratio"])})

    scan_truth = training_truths(DATA)
    phone_truth = pan_truths(DATA)
    datasets = ["multiface-holdout", "multiface-expansion", "multiface-fresh-v1",
                "multiface-fresh-v2", "realdenseface-av256-validation",
                "pan-shot-final", "pan-shot-fresh"]
    rd_truth = json.loads((DATA / "realdenseface-av256-validation" /
                           "reference-ratios.json").read_text())["subjects"]
    for dataset in datasets:
        replay = load_replay(DATA, dataset)
        for subject, estimate in replay.items():
            if dataset.startswith("multiface"):
                truth = scan_truth.get((dataset, str(subject)))
            elif dataset.startswith("pan-shot"):
                reference = phone_truth.get((dataset, str(subject)))
                truth = reference["truth"] if reference else None
            else:
                reference = rd_truth.get(str(subject))
                truth = float(reference["ratio"]) if reference else None
            if truth is None:
                continue
            cohort = dataset
            features = subject_appearance(DATA, dataset, str(subject))
            rows.append({"cohort": cohort, "dataset": dataset, "subject": str(subject),
                         "features": features, "raw": estimate["ratio"], "truth": truth})
    return rows


def select_lambda(train_indices: np.ndarray, features: np.ndarray, target: np.ndarray,
                  groups: list[str], raw_values: np.ndarray,
                  truth_values: np.ndarray) -> float:
    unique_groups = sorted(set(groups[index] for index in train_indices))
    scores = {}
    for lam in LAMBDA_GRID:
        group_scores = []
        for held_group in unique_groups:
            test = np.asarray([index for index in train_indices if groups[index] == held_group])
            train = np.asarray([index for index in train_indices if groups[index] != held_group])
            if not len(test) or not len(train):
                continue
            model = weighted_ridge(features[train], target[train],
                                   [groups[index] for index in train], lam)
            prediction = np.exp(predict(model, features[test]))
            group_scores.append(mape(raw_values[test] * prediction, truth_values[test]))
        scores[lam] = float(np.mean(group_scores)) if group_scores else float("inf")
    return min(LAMBDA_GRID, key=lambda lam: (scores[lam], lam))


def main() -> None:
    rows = collect_rows()
    features = np.asarray([row["features"] for row in rows], dtype=float)
    raw_values = np.asarray([row["raw"] for row in rows], dtype=float)
    truth_values = np.asarray([row["truth"] for row in rows], dtype=float)
    residuals = np.log(truth_values / raw_values)
    groups = [row["cohort"] for row in rows]
    prediction = raw_values.copy()
    selected_lambdas = {}
    for held_group in sorted(set(groups)):
        test = np.asarray([index for index, group in enumerate(groups) if group == held_group])
        train = np.asarray([index for index, group in enumerate(groups) if group != held_group])
        lam = select_lambda(train, features, residuals, groups, raw_values, truth_values)
        model = weighted_ridge(features[train], residuals[train],
                               [groups[index] for index in train], lam)
        prediction[test] *= np.exp(predict(model, features[test]))
        selected_lambdas[held_group] = lam

    cohort_results = {}
    for cohort in sorted(set(groups)):
        indices = np.asarray([index for index, group in enumerate(groups) if group == cohort])
        cohort_results[cohort] = {
            "subjects": int(len(indices)),
            "face_studio_mape_percent": mape(raw_values[indices], truth_values[indices]),
            "appearance_calibrated_mape_percent": mape(prediction[indices], truth_values[indices]),
            "selected_lambda": selected_lambdas[cohort],
        }
    result = {
        "method": "cohort-balanced ridge predicts log ratio correction from five-view image appearance; whole capture cohort held out",
        "cohorts": cohort_results,
        "subjects": len(rows),
        "face_studio_mape_percent": mape(raw_values, truth_values),
        "appearance_calibrated_mape_percent": mape(prediction, truth_values),
        "paired_subject_bootstrap_delta_ci95_pp": paired_ci(
            np.abs(prediction / truth_values - 1) * 100,
            np.abs(raw_values / truth_values - 1) * 100),
        "rows": [{"cohort": row["cohort"], "subject": row["subject"],
                  "raw": row["raw"], "truth": row["truth"],
                  "prediction": float(prediction[index])}
                 for index, row in enumerate(rows)],
    }
    output = DATA / "appearance-conditioned-ratio-calibration.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
