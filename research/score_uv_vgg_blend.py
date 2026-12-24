"""Select a two-model ratio blend on AST training folds and evaluate external captures."""
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import UV_BASE, VGG
from score_dense_benchmark import compare
from score_panshot_benchmark import compare_methods


def fit(uv, vgg, target):
    scales = np.exp(np.median(np.log(target[:, None] / np.column_stack((uv, vgg))), axis=0))
    calibrated = np.column_stack((uv, vgg)) * scales
    weights = np.linspace(0, 1, 11)
    predictions = np.exp(np.log(calibrated) @ np.column_stack((1 - weights, weights)).T)
    losses = np.mean(abs(predictions / target[:, None] - 1), axis=0)
    index = int(np.argmin(losses))
    return float(weights[index]), scales


def main():
    data = Path('research-data')
    source = json.loads((data / 'cross-dataset-ratios.json').read_text())['ast_face']
    ids = np.asarray(source['subjects'])
    uv = np.asarray(source['per_subject'][UV_BASE])
    vgg = np.asarray(source['per_subject'][VGG])
    reference = {r['subject']: r['reference']['ratio'] for r in
                 json.loads((data / 'ast-face-five-photo-ratio-baseline.json').read_text())['rows']}
    truth = np.asarray([reference[i] for i in ids])
    folds = json.loads((data / 'ratio-comparison-exact/results.json').read_text())['folds']
    out, control = np.zeros(len(ids)), np.zeros(len(ids))
    fold_weights = []
    for fold in folds:
        test = np.isin(ids, fold)
        weight, scales = fit(uv[~test], vgg[~test], truth[~test])
        out[test] = (uv[test] * scales[0]) ** (1 - weight) * (vgg[test] * scales[1]) ** weight
        control[test] = uv[test] * scales[0]
        fold_weights.append(weight)
    weight, scales = fit(uv, vgg, truth)
    report = {'fold_weights': fold_weights, 'frozen_weight': weight, 'frozen_scalars': scales.tolist(),
              'ast_vs_uv': compare(out, control, truth)}
    previous = json.loads((data / 'regional-component-ablation.json').read_text())
    for cohort in ('multiface_pooled', 'pan_shot_pooled'):
        rows = {}
        for i, row in previous[cohort]['subjects'].items():
            if UV_BASE not in row['predictions'] or VGG not in row['predictions'] or 'ratio' not in row['reference']:
                continue
            raw = row['predictions']
            blend = (raw[UV_BASE] * scales[0]) ** (1 - weight) * (raw[VGG] * scales[1]) ** weight
            rows[i] = {'reference': row['reference'],
                       'predictions': {'blend': blend, 'UV': raw[UV_BASE] * scales[0],
                                       'VGG': raw[VGG] * scales[1]}}
        report[cohort] = {'subjects': rows, 'vs_uv': compare_methods(rows, ['blend', 'VGG'], 'UV')}
    # Exploratory leave-one-subject-out experiment. Each held-out person's
    # reference is excluded from both the scalars and the blend selection.
    for cohort in ('multiface_pooled', 'pan_shot_pooled'):
        original = previous[cohort]['subjects']
        ids = sorted(i for i, row in original.items() if 'ratio' in row['reference']
                     and {UV_BASE, VGG} <= row['predictions'].keys())
        uv = np.asarray([original[i]['predictions'][UV_BASE] for i in ids])
        vgg = np.asarray([original[i]['predictions'][VGG] for i in ids])
        truth = np.asarray([original[i]['reference']['ratio'] for i in ids])
        loo = {}
        for j, i in enumerate(ids):
            train = np.arange(len(ids)) != j
            selected, fitted = fit(uv[train], vgg[train], truth[train])
            prediction = (uv[j] * fitted[0]) ** (1 - selected) * (vgg[j] * fitted[1]) ** selected
            loo[i] = {'reference': original[i]['reference'], 'selected_weight': selected,
                      'predictions': {'blend': prediction, 'UV': uv[j] * fitted[0], 'VGG': vgg[j] * fitted[1]}}
        report[cohort]['leave_one_subject_out'] = {
            'subjects': loo, 'vs_uv': compare_methods(loo, ['blend', 'VGG'], 'UV')}
    (data / 'uv-vgg-blend-results.json').write_text(json.dumps(report, indent=2) + '\n')
    print('fold weights',fold_weights,'final',weight,'AST',report['ast_vs_uv']['method']['mape'])
    for label in ('multiface_pooled', 'pan_shot_pooled'):
        x=report[label]['vs_uv']['blend']
        print(label,len(x['matched_subjects']),x['baseline']['mape'],x['method']['mape'],
              x['mape_difference_ci95_pp'],x['reference_perturbation_delta_pp'])
        y=report[label]['leave_one_subject_out']
        print('real LOO weights',[row['selected_weight'] for row in y['subjects'].values()],
              'mape',y['vs_uv']['blend']['method']['mape'],'vs UV',y['vs_uv']['blend']['baseline']['mape'])


if __name__ == '__main__':
    main()
