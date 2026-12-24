"""Subject-held-out ratio-aware endpoint head on AST-Face.

This is an ablation, not a replacement for the existing PCA shape model. It
asks whether a small endpoint-specific ridge head can improve the seven ratios
by predicting the four anatomical endpoints directly from the aligned detector
shape. PCA and standardization are fitted inside each outer subject fold.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
N = 468
N3 = N * 3
ENDPOINTS = np.array([358, 129, 362, 133])  # left/right alar, left/right inner canthus
RIGID = np.array([1, 4, 5, 6, 168, 197, 195, 9, 151, 10, 33, 133, 263, 362, 234, 454, 127, 356, 123, 352, 98, 327])


def canonical_positions(path=ROOT / "src/data/canonicalFace.ts"):
    text = path.read_text(encoding="utf-8")
    match = re.search(r"CANONICAL_POSITIONS = new Float32Array\(\[([^\]]+)\]\)", text)
    if not match:
        raise ValueError("canonical positions not found")
    values = np.fromstring(match.group(1), sep=",")
    if values.size != N3:
        raise ValueError(f"expected {N3} canonical values, found {values.size}")
    return values.reshape(N, 3).astype(np.float64)


def similarity(source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    sm, tm = source.mean(0), target.mean(0)
    a, b = source - sm, target - tm
    u, _, vh = np.linalg.svd(a.T @ b)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vh))])
    rotation = (u @ d @ vh).T
    scale = float(np.sum((a @ rotation.T) * b) / max(np.sum(a * a), 1e-12))
    translation = tm - scale * sm @ rotation.T
    return scale, rotation, translation


def align(points, target, ids=RIGID):
    scale, rotation, translation = similarity(points[ids], target[ids])
    return scale * points @ rotation.T + translation


def ratio(points):
    p = np.asarray(points)
    return float(np.linalg.norm(p[0] - p[1]) / max(np.linalg.norm(p[2] - p[3]), 1e-12))


def ridge_fit(x, y, lam):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    a = np.c_[np.ones(len(z)), z]
    penalty = np.diag([0.0] + [lam] * z.shape[1])
    beta = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    return mean, scale, beta


def ridge_predict(model, x):
    mean, scale, beta = model
    return np.c_[np.ones(len(x)), (x - mean) / scale] @ beta


def main():
    data = ROOT / "research-data"
    truth = np.fromfile(data / "ast-face/registered.f32", "<f4").reshape(-1, N, 3).astype(np.float64)
    detector = np.fromfile(data / "detector_samples_0_98.f32", "<f4").reshape(-1, N, 3).astype(np.float64)
    meta = json.loads((data / "detector_meta_0_98.json").read_text())
    canonical = canonical_positions()
    aligned_detector = np.asarray([align(sample, canonical) for sample in detector])
    aligned_truth = np.asarray([align(subject, canonical) for subject in truth])
    subjects = np.asarray([int(row["face"]) for row in meta])
    folds = [set(range(f, len(truth), 7)) for f in range(7)]
    features = aligned_detector[:, ENDPOINTS].reshape(len(detector), -1)
    target_by_subject = aligned_truth[:, ENDPOINTS].reshape(len(truth), -1)
    truth_ratios = np.asarray([ratio(row[ENDPOINTS]) for row in aligned_truth])
    rows = []
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        errors = []
        baseline_errors = []
        for fold in folds:
            train_samples = np.flatnonzero(~np.isin(subjects, list(fold)))
            test_samples = np.flatnonzero(np.isin(subjects, list(fold)))
            train_x = features[train_samples]
            train_y = np.asarray([target_by_subject[s] for s in subjects[train_samples]])
            model = ridge_fit(train_x, train_y, lam)
            predicted = ridge_predict(model, features[test_samples]).reshape(-1, 4, 3)
            baseline = aligned_detector[test_samples][:, ENDPOINTS]
            for index, subject in enumerate(subjects[test_samples]):
                truth_value = truth_ratios[subject]
                errors.append(abs(ratio(predicted[index]) / truth_value - 1.0) * 100.0)
                baseline_errors.append(abs(ratio(baseline[index]) / truth_value - 1.0) * 100.0)
        rows.append({"lambda": lam, "baseline_mape_percent": float(np.mean(baseline_errors)),
                     "endpoint_head_mape_percent": float(np.mean(errors)),
                     "absolute_change_pp": float(np.mean(errors) - np.mean(baseline_errors))})
    nested_lambdas = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    nested_errors, nested_baseline, chosen = [], [], []
    subject_head_errors, subject_baseline_errors = {}, {}
    for outer_fold in folds:
        train_subjects = sorted(set(range(len(truth))) - outer_fold)
        test_samples = np.flatnonzero(np.isin(subjects, list(outer_fold)))
        inner_sets = [set(subject for subject in train_subjects if subject % 3 == part) for part in range(3)]
        cv_scores = {}
        for lam in nested_lambdas:
            score = []
            for inner_test in inner_sets:
                inner_train = set(train_subjects) - inner_test
                inner_train_samples = np.flatnonzero(np.isin(subjects, list(inner_train)))
                inner_test_samples = np.flatnonzero(np.isin(subjects, list(inner_test)))
                model = ridge_fit(features[inner_train_samples], np.asarray([target_by_subject[s] for s in subjects[inner_train_samples]]), lam)
                pred = ridge_predict(model, features[inner_test_samples]).reshape(-1, 4, 3)
                score.extend(abs(np.asarray([ratio(p) for p in pred]) / truth_ratios[subjects[inner_test_samples]] - 1.0) * 100.0)
            cv_scores[lam] = float(np.mean(score))
        selected = min(nested_lambdas, key=cv_scores.get)
        chosen.append({"outer_fold": sorted(outer_fold), "lambda": selected, "inner_cv_mape_percent": cv_scores[selected]})
        train_samples = np.flatnonzero(np.isin(subjects, train_subjects))
        model = ridge_fit(features[train_samples], np.asarray([target_by_subject[s] for s in subjects[train_samples]]), selected)
        predicted = ridge_predict(model, features[test_samples]).reshape(-1, 4, 3)
        baseline = aligned_detector[test_samples][:, ENDPOINTS]
        head_values = abs(np.asarray([ratio(p) for p in predicted]) / truth_ratios[subjects[test_samples]] - 1.0) * 100.0
        baseline_values = abs(np.asarray([ratio(p) for p in baseline]) / truth_ratios[subjects[test_samples]] - 1.0) * 100.0
        nested_errors.extend(head_values)
        nested_baseline.extend(baseline_values)
        for sample_index, subject in enumerate(subjects[test_samples]):
            subject_head_errors.setdefault(int(subject), []).append(float(head_values[sample_index]))
            subject_baseline_errors.setdefault(int(subject), []).append(float(baseline_values[sample_index]))
    subject_ids = sorted(subject_head_errors)
    subject_delta = np.asarray([np.mean(subject_head_errors[s]) - np.mean(subject_baseline_errors[s]) for s in subject_ids])
    rng = np.random.default_rng(2719)
    bootstrap = subject_delta[rng.integers(len(subject_delta), size=(10000, len(subject_delta)))].mean(axis=1)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(10000, len(subject_delta)))
    sign_flip_p = float((np.abs((signs * subject_delta).mean(axis=1)) >= abs(subject_delta.mean())).mean())
    output = {"dataset": "AST-Face registered meshes", "protocol": "7 subject folds; endpoint-only ridge; all detector samples; PCA-free direct endpoint ablation", "rows": rows,
              "nested_subject_held_out": {"baseline_mape_percent": float(np.mean(nested_baseline)),
                                           "endpoint_head_mape_percent": float(np.mean(nested_errors)),
                                           "absolute_change_pp": float(np.mean(nested_errors) - np.mean(nested_baseline)),
                                           "subject_bootstrap_ci95_pp": [float(np.quantile(bootstrap, .025)), float(np.quantile(bootstrap, .975))],
                                           "paired_sign_flip_p": sign_flip_p,
                                           "subject_count": len(subject_ids),
                                           "fold_selection": chosen}}
    destination = data / "single-image/ratio-aware-endpoint-ablation.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
