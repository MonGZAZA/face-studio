"""Evaluate a deployable crop descriptor sampled from the original captured photos."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import mape, pan_truths, training_truths

DATA = Path('research-data')
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def read_rows(dataset: str):
    path = DATA / dataset / 'face-studio-production-crop-model.json'
    rows = json.loads(path.read_text())['rows']
    output = {}
    for row in rows:
        estimate = row.get('estimates', {}).get('Five views, scan settings')
        features = row.get('imageCropFeatures')
        if estimate and estimate.get('ratio') and features and len(features) == 640:
            candidate = row.get('imageCropRatioCandidate', {})
            output[str(row['subject'])] = (
                float(estimate['ratio']), np.asarray(features, dtype=float),
                float(candidate.get('ratio', estimate['ratio'])), candidate.get('expert', 'missing'),
                float(candidate.get('supportDistance', float('nan'))),
            )
    return output


def fit(x, y, penalty):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.015)
    z = (x - mean) / scale
    y_mean = float(y.mean())
    alpha = np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y - y_mean)
    weights = z.T @ alpha
    return mean, scale, weights, y_mean


def predict(model, x):
    mean, scale, weights, y_mean = model
    return y_mean + ((x - mean) / scale) @ weights


def choose_lambda(x, y, folds):
    scores = {}
    for penalty in LAMBDAS:
        predictions, truths = [], []
        for validation in folds:
            validation = np.asarray(validation, dtype=int)
            keep = np.setdiff1d(np.arange(len(y)), validation)
            model = fit(x[keep], y[keep], penalty)
            predictions.extend(y_mean_pred for y_mean_pred in predict(model, x[validation]))
            truths.extend(y[validation])
        # The target is log ratio correction; MAPE is computed in ratio space.
        scores[penalty] = mape(np.exp(predictions), np.exp(truths))
    return min(LAMBDAS, key=lambda value: (scores[value], value)), scores


def main():
    scan_truths = training_truths(DATA)
    ast_predictions = {}
    with (DATA / 'ratio-comparison-exact/predictions.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            ast_predictions[str(row['subject'])] = float(row['reference_ratio'])

    ast = read_rows('mica-ast')
    subjects = sorted(set(ast) & set(ast_predictions), key=int)
    raw = np.asarray([ast[s][0] for s in subjects])
    truth = np.asarray([ast_predictions[s] for s in subjects])
    features = np.stack([ast[s][1] for s in subjects])
    target = np.log(truth / raw)
    fold_ids = json.loads((DATA / 'ratio-comparison-exact/results.json').read_text())['folds']
    index = {subject: i for i, subject in enumerate(subjects)}
    folds = [[index[str(subject)] for subject in fold if str(subject) in index] for fold in fold_ids]
    folds = [np.asarray(fold, dtype=int) for fold in folds]

    def nested_oof(split_folds, seed):
        predictions = np.empty(len(subjects)); selected_penalties = []
        for outer, test in enumerate(split_folds):
            train = np.setdiff1d(np.arange(len(subjects)), test)
            inner_ids = np.array_split(np.random.default_rng(seed + outer).permutation(len(train)), 4)
            penalty, _ = choose_lambda(features[train], target[train], inner_ids)
            selected_penalties.append(penalty)
            model = fit(features[train], target[train], penalty)
            predictions[test] = raw[test] * np.exp(predict(model, features[test]))
        return predictions, selected_penalties

    oof, selected = nested_oof(folds, 2718)
    alternate_folds = [np.asarray(fold, dtype=int) for fold in np.array_split(
        np.random.default_rng(31415).permutation(len(subjects)), 5)]
    alternate_oof, alternate_selected = nested_oof(alternate_folds, 31415)

    penalty, cv_scores = choose_lambda(features, target, folds)
    full_model = fit(features, target, penalty)
    model_mean, model_scale, model_weights, model_bias = full_model
    model_source = (
        '/** AST-Face trained, research-only correction using captured-photo crop pixels. */\n'
        'export const captureImageCropCorrectionModel = {\n'
        f'  trainingSubjects: {len(subjects)},\n'
        f'  ridgeLambda: {float(penalty)},\n'
        '  supportDistanceThreshold: 2.0,\n'
        f'  featureMean: {json.dumps(model_mean.tolist(), separators=(",", ":"))},\n'
        f'  featureScale: {json.dumps(model_scale.tolist(), separators=(",", ":"))},\n'
        f'  weights: {json.dumps(model_weights.tolist(), separators=(",", ":"))},\n'
        f'  logBias: {float(model_bias)!r},\n'
        '} as const;\n'
    )
    (Path('src/research') / 'captureImageCropCorrectionModel.ts').write_text(model_source)
    results = {
        'method': '8x8 grayscale nose and eye patches from five original captured images; 640 features',
        'training_cohort': 'AST-Face', 'ast_subjects': len(subjects),
        'ast_raw_oof_mape_percent': mape(raw, truth),
        'ast_nested_oof_crop_ridge_mape_percent': mape(oof, truth),
        'ast_oof_predictions': [{'subject': subject, 'raw': float(raw[i]),
                                 'corrected': float(oof[i]), 'truth': float(truth[i])}
                                for i, subject in enumerate(subjects)],
        'ast_nested_selected_lambdas': selected,
        'ast_alternate_split_seed': 31415,
        'ast_alternate_nested_oof_crop_ridge_mape_percent': mape(alternate_oof, truth),
        'ast_alternate_nested_selected_lambdas': alternate_selected,
        'ast_fold_cv_lambda_scores_percent': {str(k): float(v) for k, v in cv_scores.items()},
        'ast_full_fit_lambda': penalty,
        'support_distance_threshold': 2.0,
        'external': {},
    }
    dense = json.loads((DATA / 'dense-benchmark/all/results.json').read_text())['uvfacefusion']
    uv = {str(subject): float(value) for subject, value in zip(dense['subjects'], dense['predictions'], strict=True)}
    paired = [(i, s) for i, s in enumerate(subjects) if s in uv]
    crop_error = np.abs(oof[[i for i, _ in paired]] / truth[[i for i, _ in paired]] - 1) * 100
    uv_error = np.asarray([abs(uv[s] / truth[i] - 1) * 100 for i, s in paired])
    difference = crop_error - uv_error
    bootstrap_indices = np.random.default_rng(20261225).integers(len(difference), size=(20000, len(difference)))
    results['ast_same_subject_uvfacefusion_comparison'] = {
        'subjects': len(paired), 'uvfacefusion_mape_percent': float(uv_error.mean()),
        'crop_ridge_mape_percent': float(crop_error.mean()),
        'crop_minus_uvfacefusion_mape_pp': float(difference.mean()),
        'paired_bootstrap_ci95_pp': np.quantile(difference[bootstrap_indices].mean(axis=1), [.025, .975]).tolist(),
    }
    for dataset in ('multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1',
                    'multiface-fresh-v2', 'pan-shot-final', 'pan-shot-fresh'):
        external = read_rows(dataset)
        if dataset.startswith('multiface'):
            truth_table = training_truths(DATA)
            pairs = [(s, row, truth_table.get((dataset, s))) for s, row in external.items()]
        else:
            truth_table = pan_truths(DATA)
            pairs = [(s, row, truth_table.get((dataset, s), {}).get('truth')) for s, row in external.items()]
        pairs = [(s, row, value) for s, row, value in pairs if value is not None]
        if not pairs:
            continue
        ext_raw = np.asarray([row[0] for _, row, _ in pairs])
        ext_x = np.stack([row[1] for _, row, _ in pairs])
        ext_truth = np.asarray([value for _, _, value in pairs])
        corrected = np.asarray([row[2] for _, row, _ in pairs])
        ungated = ext_raw * np.exp(predict(full_model, ext_x))
        results['external'][dataset] = {
            'subjects': len(pairs), 'raw_mape_percent': mape(ext_raw, ext_truth),
            'ast_trained_ungated_mape_percent': mape(ungated, ext_truth),
            'gated_candidate_mape_percent': mape(corrected, ext_truth),
            'expert_counts': {expert: sum(row[3] == expert for _, row, _ in pairs)
                              for expert in sorted({row[3] for _, row, _ in pairs})},
            'support_distance_range': [float(min(row[4] for _, row, _ in pairs)),
                                       float(max(row[4] for _, row, _ in pairs))],
            'predictions': [{'subject': subject, 'raw': float(ext_raw[i]),
                             'candidate': float(corrected[i]), 'expert': row[3],
                             'supportDistance': row[4], 'truth': float(ext_truth[i])}
                            for i, (subject, row, _) in enumerate(pairs)],
        }
    results['additional_support_checks'] = {}
    for dataset in ('realdenseface-av256-validation', 'stirling-public', 'cafca-sample', '4dmaja-real'):
        rows = json.loads((DATA / dataset / 'face-studio-production-crop-model.json').read_text())['rows']
        candidates = [row['imageCropRatioCandidate'] for row in rows if row.get('imageCropRatioCandidate')]
        if candidates:
            results['additional_support_checks'][dataset] = {
                'subjects': len(candidates),
                'expert_counts': {expert: sum(row['expert'] == expert for row in candidates)
                                  for expert in sorted({row['expert'] for row in candidates})},
                'support_distance_range': [float(min(row['supportDistance'] for row in candidates)),
                                           float(max(row['supportDistance'] for row in candidates))],
                'labeled_accuracy_scored': False,
            }
    output = DATA / 'capture-image-crop-correction.json'
    output.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps({k: v for k, v in results.items() if k != 'external'}, indent=2))
    print(json.dumps(results['external'], indent=2))


if __name__ == '__main__':
    main()
