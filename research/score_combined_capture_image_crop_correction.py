"""Test whether combining AST-Face and RealDenseFace makes crop correction transfer."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import mape, pan_truths, training_truths
from score_dense_benchmark import measure
from dense_ply_io import read_ply

DATA = Path('research-data')
LAMBDAS = (100.0, 1000.0, 10000.0, 100000.0, 1000000.0)


def read_replay(dataset):
    path = DATA / dataset / 'face-studio-production-crop-model.json'
    return {str(row['subject']): row for row in json.loads(path.read_text())['rows']
            if row.get('imageCropFeatures') and len(row['imageCropFeatures']) == 640}


def load_training():
    ast_truth = {}
    with (DATA / 'ratio-comparison-exact/predictions.csv').open(newline='') as stream:
        ast_truth = {str(row['subject']): float(row['reference_ratio']) for row in csv.DictReader(stream)}
    ast = read_replay('mica-ast')
    ast_rows = [(subject, row, ast_truth[subject]) for subject, row in ast.items() if subject in ast_truth]
    rdf_truth = json.loads((DATA / 'realdenseface-av256-train/reference-ratios.json').read_text())['subjects']
    rdf = read_replay('realdenseface-av256-train')
    rdf_rows = [(subject, row, float(rdf_truth[subject]['ratio'])) for subject, row in rdf.items() if subject in rdf_truth]
    return ast_rows, rdf_rows


def arrays(rows):
    raw = np.asarray([r[1]['estimates']['Five views, scan settings']['ratio'] for r in rows])
    features = np.stack([r[1]['imageCropFeatures'] for r in rows]).astype(float)
    truth = np.asarray([r[2] for r in rows])
    return raw, features, truth


def fit(x, y, penalty):
    mean = x.mean(axis=0); scale = np.maximum(x.std(axis=0), .015); z = (x - mean) / scale
    bias = float(y.mean()); alpha = np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y - bias)
    return mean, scale, z.T @ alpha, bias


def predict(model, x):
    mean, scale, weights, bias = model
    return bias + ((x - mean) / scale) @ weights


def select_lambda(x, raw, truth, seed):
    folds = np.array_split(np.random.default_rng(seed).permutation(len(raw)), 4)
    scores = {}
    y = np.log(truth / raw)
    for penalty in LAMBDAS:
        predictions = np.empty(len(raw))
        for test in folds:
            train = np.setdiff1d(np.arange(len(raw)), test)
            model = fit(x[train], y[train], penalty)
            predictions[test] = raw[test] * np.exp(predict(model, x[test]))
        scores[penalty] = mape(predictions, truth)
    return min(LAMBDAS, key=lambda value: (scores[value], value)), scores


def main():
    ast_rows, rdf_rows = load_training()
    ast_raw, ast_x, ast_y = arrays(ast_rows)
    rdf_raw, rdf_x, rdf_y = arrays(rdf_rows)

    # Nested AST subject holdout, with the complete disjoint RealDenseFace train split available.
    folds = json.loads((DATA / 'ratio-comparison-exact/results.json').read_text())['folds']
    ast_index = {row[0]: i for i, row in enumerate(ast_rows)}
    oof = np.empty(len(ast_rows)); selected = []
    for fold_index, subjects in enumerate(folds):
        test = np.asarray([ast_index[str(subject)] for subject in subjects if str(subject) in ast_index])
        train_ast = np.setdiff1d(np.arange(len(ast_rows)), test)
        x = np.vstack((ast_x[train_ast], rdf_x)); raw = np.r_[ast_raw[train_ast], rdf_raw]
        truth = np.r_[ast_y[train_ast], rdf_y]
        penalty, _ = select_lambda(x, raw, truth, 40400 + fold_index)
        selected.append(penalty)
        model = fit(x, np.log(truth / raw), penalty)
        oof[test] = ast_raw[test] * np.exp(predict(model, ast_x[test]))

    all_x = np.vstack((ast_x, rdf_x)); all_raw = np.r_[ast_raw, rdf_raw]; all_truth = np.r_[ast_y, rdf_y]
    full_lambda, full_scores = select_lambda(all_x, all_raw, all_truth, 40499)
    full_model = fit(all_x, np.log(all_truth / all_raw), full_lambda)
    model_mean, model_scale, model_weights, model_bias = full_model
    rdf_mean = rdf_x.mean(axis=0); rdf_scale = np.maximum(rdf_x.std(axis=0), .015)
    model_source = (
        '/** Combined AST-Face and RealDenseFace crop correction; research-only. */\n'
        'export const combinedCaptureImageCropCorrectionModel = {\n'
        f'  trainingSubjects: {len(ast_rows) + len(rdf_rows)},\n'
        f'  ridgeLambda: {float(full_lambda)},\n'
        '  supportDistanceThreshold: 2.0,\n'
        f'  supportMean: {json.dumps(rdf_mean.tolist(), separators=(",", ":"))},\n'
        f'  supportScale: {json.dumps(rdf_scale.tolist(), separators=(",", ":"))},\n'
        f'  featureMean: {json.dumps(model_mean.tolist(), separators=(",", ":"))},\n'
        f'  featureScale: {json.dumps(model_scale.tolist(), separators=(",", ":"))},\n'
        f'  weights: {json.dumps(model_weights.tolist(), separators=(",", ":"))},\n'
        f'  logBias: {float(model_bias)!r},\n'
        '} as const;\n'
    )
    (Path('src/research') / 'combinedCaptureImageCropCorrectionModel.ts').write_text(model_source)
    result = {
        'protocol': 'Train on combined AST-Face and disjoint RealDenseFace train data; tune lambda only within those training sets.',
        'training_subjects': {'ast_face': len(ast_rows), 'realdenseface': len(rdf_rows)},
        'ast_nested_subject_holdout': {
            'raw_mape_percent': mape(ast_raw, ast_y), 'combined_crop_mape_percent': mape(oof, ast_y),
            'fold_lambdas': selected,
        },
        'full_fit_lambda': full_lambda,
        'combined_training_cv_scores_percent': {str(k): float(v) for k, v in full_scores.items()},
        'external': {},
    }

    external_sets = ['realdenseface-av256-validation', 'pan-shot-final', 'pan-shot-fresh',
                     'multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2']
    scan_truths = training_truths(DATA); phone_truths = pan_truths(DATA)
    for dataset in external_sets:
        replay = read_replay(dataset)
        rows = []
        for subject, row in replay.items():
            if dataset == 'realdenseface-av256-validation':
                refs = json.loads((DATA / dataset / 'reference-ratios.json').read_text())['subjects']
                truth = refs.get(subject, {}).get('ratio')
            elif dataset.startswith('multiface'):
                truth = scan_truths.get((dataset, subject))
            else:
                truth = phone_truths.get((dataset, subject), {}).get('truth')
            if truth is not None:
                rows.append((subject, row, float(truth)))
        if not rows:
            continue
        raw, x, truth = arrays(rows)
        candidate = raw * np.exp(predict(full_model, x))
        result['external'][dataset] = {
            'subjects': len(rows), 'raw_mape_percent': mape(raw, truth),
            'combined_crop_mape_percent': mape(candidate, truth),
        }
        if dataset == 'realdenseface-av256-validation':
            anchors = json.loads((DATA / 'dense-benchmark/all/landmark-mapping.json').read_text())['uvfacefusion']['anchors']
            root = DATA / 'dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects'
            uv = []
            for subject, _, truth_value in rows:
                vertices, _ = read_ply(root / subject / 'result.ply')
                uv.append(measure(vertices, anchors)[0])
            uv = np.asarray(uv)
            delta = (np.abs(candidate / truth - 1) - np.abs(uv / truth - 1)) * 100
            sample = np.random.default_rng(40501).integers(len(delta), size=(20000, len(delta)))
            result['external'][dataset]['uvfacefusion_mape_percent'] = mape(uv, truth)
            result['external'][dataset]['crop_minus_uvfacefusion_mape_pp'] = float(delta.mean())
            result['external'][dataset]['paired_bootstrap_ci95_pp'] = np.quantile(delta[sample].mean(axis=1), [.025, .975]).tolist()

    outpath = DATA / 'combined-capture-image-crop-correction.json'
    outpath.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
