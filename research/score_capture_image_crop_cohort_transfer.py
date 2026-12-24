"""Leave-one-capture-cohort-out test of captured-photo crop ratio correction."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import mape, pan_truths, training_truths

DATA = Path('research-data')
DATASETS = ('multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1',
            'multiface-fresh-v2', 'pan-shot-final', 'pan-shot-fresh')
LAMBDAS = (100.0, 1000.0, 10000.0, 100000.0, 1000000.0)


def load_rows(dataset):
    path = DATA / dataset / 'face-studio-production-crop-model.json'
    rows = json.loads(path.read_text())['rows']
    output = []
    for row in rows:
        estimate = row.get('estimates', {}).get('Five views, scan settings')
        features = row.get('imageCropFeatures')
        if estimate and estimate.get('ratio') and features and len(features) == 640:
            output.append((str(row['subject']), float(estimate['ratio']), np.asarray(features, dtype=float)))
    return output


def reference_rows():
    scan = training_truths(DATA)
    phone = pan_truths(DATA)
    references = {}
    for dataset in DATASETS:
        if dataset.startswith('multiface'):
            references[dataset] = {str(subject): truth for (name, subject), truth in scan.items()
                                   if name == dataset}
        else:
            references[dataset] = {str(subject): row['truth'] for (name, subject), row in phone.items()
                                   if name == dataset}
    return references


def fit(x, y, penalty):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.015)
    z = (x - mean) / scale
    y_mean = float(y.mean())
    alpha = np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y - y_mean)
    return mean, scale, z.T @ alpha, y_mean


def predict(model, x):
    mean, scale, weights, bias = model
    return bias + ((x - mean) / scale) @ weights


def select_penalty(x, raw, truth, corrections):
    scores = {}
    for penalty in LAMBDAS:
        oof = np.empty(len(raw))
        for held in range(len(raw)):
            keep = np.arange(len(raw)) != held
            model = fit(x[keep], corrections[keep], penalty)
            oof[held] = raw[held] * np.exp(predict(model, x[held:held + 1])[0])
        scores[penalty] = mape(oof, truth)
    return min(LAMBDAS, key=lambda value: (scores[value], value)), scores


def main():
    refs = reference_rows()
    rows = {}
    for dataset in DATASETS:
        rows[dataset] = [(subject, raw, feature, refs[dataset][subject])
                         for subject, raw, feature in load_rows(dataset)
                         if subject in refs[dataset]]

    held_out = {}
    all_pred, all_raw, all_truth = [], [], []
    for target_name in DATASETS:
        source = [row for name in DATASETS if name != target_name for row in rows[name]]
        target = rows[target_name]
        x = np.stack([row[2] for row in source])
        raw = np.asarray([row[1] for row in source])
        truth = np.asarray([row[3] for row in source])
        correction = np.log(truth / raw)
        penalty, source_scores = select_penalty(x, raw, truth, correction)
        model = fit(x, correction, penalty)
        target_x = np.stack([row[2] for row in target])
        target_raw = np.asarray([row[1] for row in target])
        target_truth = np.asarray([row[3] for row in target])
        prediction = target_raw * np.exp(predict(model, target_x))
        held_out[target_name] = {
            'source_subjects': len(source), 'held_out_subjects': len(target),
            'selected_lambda_from_source_subject_loo': penalty,
            'source_subject_loo_scores': {str(k): float(v) for k, v in source_scores.items()},
            'raw_mape_percent': mape(target_raw, target_truth),
            'crop_correction_mape_percent': mape(prediction, target_truth),
            'predictions': [{'subject': row[0], 'raw': float(target_raw[i]),
                             'corrected': float(prediction[i]), 'truth': float(target_truth[i])}
                            for i, row in enumerate(target)],
        }
        all_pred.extend(prediction); all_raw.extend(target_raw); all_truth.extend(target_truth)

    phone_only = {}
    phone_pred, phone_raw, phone_truth = [], [], []
    for target_name in ('pan-shot-final', 'pan-shot-fresh'):
        source_name = 'pan-shot-fresh' if target_name == 'pan-shot-final' else 'pan-shot-final'
        source, target = rows[source_name], rows[target_name]
        x = np.stack([row[2] for row in source]); raw = np.asarray([row[1] for row in source])
        truth = np.asarray([row[3] for row in source]); correction = np.log(truth / raw)
        penalty, source_scores = select_penalty(x, raw, truth, correction)
        model = fit(x, correction, penalty)
        tx = np.stack([row[2] for row in target]); tr = np.asarray([row[1] for row in target])
        tt = np.asarray([row[3] for row in target]); prediction = tr * np.exp(predict(model, tx))
        phone_only[target_name] = {
            'source_cohort': source_name, 'source_subjects': len(source),
            'held_out_subjects': len(target), 'selected_lambda': penalty,
            'raw_mape_percent': mape(tr, tt), 'crop_correction_mape_percent': mape(prediction, tt),
            'source_loo_scores': {str(k): float(v) for k, v in source_scores.items()},
        }
        phone_pred.extend(prediction); phone_raw.extend(tr); phone_truth.extend(tt)

    out = {
        'protocol': 'Each capture cohort is held out in full; ridge lambda selected by subject-LOO using only the other cohorts.',
        'features': '640 grayscale values from 8x8 nose and eye patches sampled from five original captured images',
        'cohorts': held_out,
        'phone_only_source_cohort_cv': phone_only,
        'phone_only_pooled': {'subjects': len(phone_truth), 'raw_mape_percent': mape(phone_raw, phone_truth),
                              'crop_correction_mape_percent': mape(phone_pred, phone_truth)},
        'pooled': {'subjects': len(all_truth), 'raw_mape_percent': mape(all_raw, all_truth),
                   'crop_correction_mape_percent': mape(all_pred, all_truth)},
    }
    path = DATA / 'capture-image-crop-cohort-transfer.json'
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'pooled': out['pooled'], 'phone_only_pooled': out['phone_only_pooled'],
        'phone_only_source_cohort_cv': phone_only, 'cohorts': {
        key: {k: value for k, value in result.items() if k not in ('predictions', 'source_subject_loo_scores')}
        for key, result in held_out.items()}}, indent=2))


if __name__ == '__main__':
    main()
