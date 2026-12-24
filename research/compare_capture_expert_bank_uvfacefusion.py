"""Compare held-out capture-expert predictions with official UVFaceFusion outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from score_app_native_ratio_head import mape
from score_dense_benchmark import measure

DATA = Path('research-data')
CAPTURES = ('mica-ast', 'realdenseface-av256-validation', 'multiface-holdout',
            'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2',
            'pan-shot-final', 'pan-shot-fresh')


def uv_predictions(dataset):
    folder = {'mica-ast': 'all', 'realdenseface-av256-validation': 'realdenseface-av256-validation-all'}
    folder.setdefault(dataset, f'{dataset}-all')
    root = DATA / 'dense-benchmark/uvfacefusion' / folder[dataset]
    inputs = json.loads((root / 'inputs.json').read_text())
    input_hashes = {(str(subject), int(view)): digest for subject, view, digest in inputs['input_images']}
    capture_rows = json.loads((DATA / dataset / 'face-studio-production-expert-bank.json').read_text())['rows']
    expected = {(str(row['subject']), i): digest for row in capture_rows for i, digest in enumerate(row['sha256'])}
    if any(input_hashes.get(key) != value for key, value in expected.items() if key[0] in set(map(str, inputs['subjects']))):
        raise ValueError(f'UVFaceFusion images differ from Face Studio captures for {dataset}')
    anchors = json.loads((DATA / 'dense-benchmark/all/landmark-mapping.json').read_text())['uvfacefusion']['anchors']
    output = {}
    for subject in inputs['subjects']:
        mesh, _ = read_ply(root / 'subjects' / str(subject) / 'result.ply')
        output[str(subject)] = measure(mesh, anchors)[0]
    return output


def reference_map(dataset):
    if dataset == 'mica-ast':
        return {row['subject']: row['truth'] for row in json.loads(
            (DATA / 'capture-image-crop-correction.json').read_text())['ast_oof_predictions']}
    if dataset == 'realdenseface-av256-validation':
        return {str(subject): row['ratio'] for subject, row in json.loads(
            (DATA / dataset / 'reference-ratios.json').read_text())['subjects'].items()}
    if dataset.startswith('multiface'):
        from score_app_native_ratio_head import training_truths
        return {subject: truth for (name, subject), truth in training_truths(DATA).items() if name == dataset}
    from score_app_native_ratio_head import pan_truths
    return {subject: row['truth'] for (name, subject), row in pan_truths(DATA).items() if name == dataset}


def candidate_map(dataset):
    if dataset == 'mica-ast':
        return {row['subject']: (row['raw'], row['corrected']) for row in json.loads(
            (DATA / 'capture-image-crop-correction.json').read_text())['ast_oof_predictions']}
    if dataset in ('pan-shot-final', 'pan-shot-fresh'):
        cross = json.loads((DATA / 'phone-transfer-current.json').read_text())['cross_capture_adaptation']
        return {(row['dataset'], row['subject']): (row['app'], row['intercept_offset_interval_tuned'])
                for result in cross.values() for row in result['held_out_rows']}
    rows = json.loads((DATA / dataset / 'face-studio-production-expert-bank.json').read_text())['rows']
    return {str(row['subject']): (row['estimates']['Five views, scan settings']['ratio'],
                                  row['captureExpertCandidate']['ratio'])
            for row in rows if row.get('captureExpertCandidate') and
            row.get('estimates', {}).get('Five views, scan settings', {}).get('ratio') is not None}


def main():
    output = {}
    for dataset in CAPTURES:
        truth = reference_map(dataset)
        candidates = candidate_map(dataset)
        if dataset.startswith('pan-shot'):
            candidates = {subject: values for (name, subject), values in candidates.items() if name == dataset}
        uv = uv_predictions(dataset)
        common = sorted(set(truth) & set(candidates) & set(uv), key=lambda value: int(value))
        if not common:
            continue
        y = np.asarray([truth[subject] for subject in common])
        raw = np.asarray([candidates[subject][0] for subject in common])
        corrected = np.asarray([candidates[subject][1] for subject in common])
        dense = np.asarray([uv[subject] for subject in common])
        delta = (np.abs(corrected / y - 1) - np.abs(dense / y - 1)) * 100
        samples = np.random.default_rng(20261227).integers(len(common), size=(20000, len(common)))
        output[dataset] = {
            'same_subjects': common, 'subjects': len(common),
            'face_studio_raw_mape_percent': mape(raw, y),
            'capture_expert_mape_percent': mape(corrected, y),
            'uvfacefusion_mape_percent': mape(dense, y),
            'capture_expert_minus_uvfacefusion_mape_pp': float(delta.mean()),
            'paired_bootstrap_ci95_pp': np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist(),
        }
    path = DATA / 'capture-expert-bank-vs-uvfacefusion.json'
    path.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({dataset: {k: v for k, v in result.items() if k != 'same_subjects'}
                      for dataset, result in output.items()}, indent=2))


if __name__ == '__main__':
    main()
