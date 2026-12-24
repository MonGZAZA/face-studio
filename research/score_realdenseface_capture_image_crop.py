"""Train a crop correction on 243 RealDenseFace train scans and score validation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_app_native_ratio_head import mape
from score_dense_benchmark import measure
from dense_ply_io import read_ply

DATA = Path('research-data')
LAMBDAS = (100.0, 1000.0, 10000.0, 100000.0, 1000000.0)


def load_dataset(name):
    replay = json.loads((DATA / name / 'face-studio-production-crop-model.json').read_text())
    references = json.loads((DATA / name / 'reference-ratios.json').read_text())['subjects']
    output = []
    for row in replay['rows']:
        estimate = row.get('estimates', {}).get('Five views, scan settings')
        features = row.get('imageCropFeatures')
        reference = references.get(str(row['subject']))
        if estimate and estimate.get('ratio') and features and len(features) == 640 and reference:
            output.append((str(row['subject']), float(estimate['ratio']), np.asarray(features, dtype=float),
                           float(reference['ratio'])))
    return output


def fit(x, y, penalty):
    mean = x.mean(axis=0); scale = np.maximum(x.std(axis=0), .015)
    z = (x - mean) / scale; bias = float(y.mean())
    dual = np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y - bias)
    return mean, scale, z.T @ dual, bias


def predict(model, x):
    mean, scale, weights, bias = model
    return bias + ((x - mean) / scale) @ weights


def choose(x, raw, truth):
    scores = {}
    for penalty in LAMBDAS:
        prediction = np.empty(len(raw))
        for held in range(len(raw)):
            keep = np.arange(len(raw)) != held
            model = fit(x[keep], np.log(truth[keep] / raw[keep]), penalty)
            prediction[held] = raw[held] * np.exp(predict(model, x[held:held + 1])[0])
        scores[penalty] = mape(prediction, truth)
    return min(LAMBDAS, key=lambda value: (scores[value], value)), scores


def main():
    train = load_dataset('realdenseface-av256-train')
    validation = load_dataset('realdenseface-av256-validation')
    tx = np.stack([r[2] for r in train]); tr = np.asarray([r[1] for r in train]); ty = np.asarray([r[3] for r in train])
    correction = np.log(ty / tr)
    penalty, scores = choose(tx, tr, ty)
    model = fit(tx, correction, penalty)
    vx = np.stack([r[2] for r in validation]); vr = np.asarray([r[1] for r in validation])
    vy = np.asarray([r[3] for r in validation]); corrected = vr * np.exp(predict(model, vx))

    anchors = json.loads((DATA / 'dense-benchmark/all/landmark-mapping.json').read_text())['uvfacefusion']['anchors']
    root = DATA / 'dense-benchmark/uvfacefusion/realdenseface-av256-validation-all/subjects'
    uv_by_subject = {}
    for subject, _, _, truth in validation:
        vertices, _ = read_ply(root / subject / 'result.ply')
        uv_by_subject[subject] = (measure(vertices, anchors)[0], truth)
    common = [(i, row) for i, row in enumerate(validation) if row[0] in uv_by_subject]
    common_raw = np.asarray([validation[i][1] for i, _ in common])
    common_truth = np.asarray([validation[i][3] for i, _ in common])
    common_corrected = corrected[[i for i, _ in common]]
    uv = np.asarray([uv_by_subject[row[0]][0] for _, row in common])
    delta = (np.abs(common_corrected / common_truth - 1) - np.abs(uv / common_truth - 1)) * 100
    samples = np.random.default_rng(20261226).integers(len(delta), size=(20000, len(delta)))

    out = {
        'protocol': '243 official RealDenseFace train subjects; lambda selected by subject-LOO inside train; official validation split scored once.',
        'train_subjects': len(train), 'validation_subjects_with_app_features': len(validation),
        'selected_lambda': penalty, 'train_loo_lambda_scores_percent': {str(k): float(v) for k, v in scores.items()},
        'train_loo_baseline_mape_percent': mape(tr, ty),
        'train_loo_crop_mape_percent': float(scores[penalty]),
        'validation_raw_mape_percent': mape(vr, vy),
        'validation_crop_mape_percent': mape(corrected, vy),
        'same_subject_uvfacefusion': {
            'subjects': len(common), 'uvfacefusion_mape_percent': mape(uv, common_truth),
            'face_studio_raw_mape_percent': mape(common_raw, common_truth),
            'crop_model_mape_percent': mape(common_corrected, common_truth),
            'crop_minus_uvfacefusion_mape_pp': float(delta.mean()),
            'paired_bootstrap_ci95_pp': np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist(),
        },
        'predictions': [{'subject': row[0], 'raw': row[1], 'corrected': float(corrected[i]), 'truth': row[3]}
                        for i, row in enumerate(validation)],
    }
    (DATA / 'realdenseface-capture-image-crop.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'predictions'}, indent=2))


if __name__ == '__main__':
    main()
