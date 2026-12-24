"""Nested subject-held-out score for mesh-displacement smoothing in fusion."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
PREDICTIONS = DATA / 'ast-fusion-smoothing-predictions.json'
TRUTH = DATA / 'ast-face' / 'registered.f32'
N = 468
ALIGNMENT = np.asarray([33, 133, 263, 362, 2, 61, 291])
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])
EYES = np.asarray([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                   263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])
LOWER = np.asarray([175, 199, 200, 18, 172, 397, 58, 288])


def align_rigid(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source, target = prediction[ALIGNMENT], reference[ALIGNMENT]
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    fix = np.eye(3)
    fix[-1, -1] = np.linalg.det(u @ vt)
    return (prediction - a) @ (u @ fix @ vt) + b


def metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    aligned = align_rigid(prediction, reference)
    error = np.linalg.norm(aligned - reference, axis=1) * 10

    def distance(i: int, j: int) -> float:
        return float(np.linalg.norm(aligned[i] - aligned[j]) * 10)

    def reference_distance(i: int, j: int) -> float:
        return float(np.linalg.norm(reference[i] - reference[j]) * 10)

    alar, icd = distance(129, 358), distance(133, 362)
    ref_alar, ref_icd = reference_distance(129, 358), reference_distance(133, 362)
    nose_length, ref_nose_length = distance(168, 4), reference_distance(168, 4)
    nose_height, ref_nose_height = distance(168, 2), reference_distance(168, 2)
    return {
        'wholeVertexMm': float(error.mean()),
        'noseRegionMm': float(error[NOSE].mean()),
        'eyeRegionMm': float(error[EYES].mean()),
        'lowerFaceRegionMm': float(error[LOWER].mean()),
        'alarWidthAbsErrorMm': abs(alar - ref_alar),
        'innerEyeDistanceAbsErrorMm': abs(icd - ref_icd),
        'noseLengthAbsErrorMm': abs(nose_length - ref_nose_length),
        'noseHeightAbsErrorMm': abs(nose_height - ref_nose_height),
        'alarOverInnerEyeMapePercent': abs((alar / icd) / (ref_alar / ref_icd) - 1) * 100,
    }


def bootstrap_ci(values: np.ndarray, seed: int = 20261223) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(20_000, len(values)))].mean(axis=1)
    return [float(v) for v in np.quantile(draws, [0.025, 0.975])]


def smoothing_key(value: float) -> str:
    return format(float(value), 'g')


def main() -> None:
    prediction_data = json.loads(PREDICTIONS.read_text())
    truth = np.fromfile(TRUTH, dtype=np.float32).reshape(-1, N, 3)
    values = [float(v) for v in prediction_data['smoothingValues']]
    candidate_keys = [smoothing_key(v) for v in values]
    candidate_keys.extend('rings%d_alpha%s' % (int(spec['rings']), smoothing_key(spec['alpha']))
                          for spec in prediction_data.get('regionalSpecs', []))
    rows = []
    for row in prediction_data['rows']:
        subject = int(row['subject'])
        by_value = {smoothing_key(value): metrics(np.asarray(row['outputs'][smoothing_key(value)]).reshape(N, 3), truth[subject].astype(np.float64))
                    for value in values}
        for key, positions in row.get('regionalOutputs', {}).items():
            by_value[key] = metrics(np.asarray(positions).reshape(N, 3), truth[subject].astype(np.float64))
        rows.append({'subject': subject, 'fold': subject % 7, 'metrics': by_value})

    selected = []
    for fold in range(7):
        train = [row for row in rows if row['fold'] != fold]
        test = [row for row in rows if row['fold'] == fold]
        chosen = min(candidate_keys, key=lambda candidate: np.mean([
            (row['metrics'][candidate]['wholeVertexMm'] + row['metrics'][candidate]['noseRegionMm']) / 2
            for row in train]))
        for row in test:
            selected.append({'subject': row['subject'], 'fold': fold, 'selectedCandidate': chosen,
                             'metrics': row['metrics'][chosen],
                             'default': row['metrics'][smoothing_key(prediction_data['defaultSmoothing'])]})

    frozen_choice = min(candidate_keys, key=lambda candidate: np.mean([
        (row['metrics'][candidate]['wholeVertexMm'] + row['metrics'][candidate]['noseRegionMm']) / 2
        for row in rows]))
    frozen_spec = {'type': 'scalar', 'smoothing': float(frozen_choice)} if not frozen_choice.startswith('rings') else {
        'type': 'regional',
        'rings': int(frozen_choice.split('_')[0].replace('rings', '')),
        'localSmoothing': float(frozen_choice.split('_')[1].replace('alpha', '')),
        'globalSmoothing': 1.0,
    }

    result = {
        'dataset': prediction_data['dataset'],
        'protocol': 'seven-fold subject-disjoint outer evaluation; choose smoothing per fold using training-only mean of whole-mesh and nose-region corresponding-vertex error; rigid seven-landmark alignment, no scale or ICP',
        'subjects': len(rows), 'smoothingValues': values,
        'defaultSmoothing': prediction_data['defaultSmoothing'],
        'candidateKeys': candidate_keys,
        'foldSelections': {str(fold): next(r['selectedCandidate'] for r in selected if r['fold'] == fold)
                           for fold in range(7)},
        'frozenSelectionForExternalTransfer': {'key': frozen_choice, **frozen_spec},
        'overall': {}, 'selectedOuterFold': {}, 'pairedSelectedMinusDefault': {},
    }
    for candidate in candidate_keys:
        result['overall'][candidate] = {
            key: float(np.mean([row['metrics'][candidate][key] for row in rows]))
            for key in next(iter(rows))['metrics'][candidate]
        }
    for key in selected[0]['metrics']:
        picked = np.asarray([row['metrics'][key] for row in selected])
        default = np.asarray([row['default'][key] for row in selected])
        delta = picked - default
        result['selectedOuterFold'][key] = float(picked.mean())
        result['pairedSelectedMinusDefault'][key] = {
            'meanDelta': float(delta.mean()), 'bootstrapCI95': bootstrap_ci(delta),
            'subjectsImproved': int(np.sum(delta < 0)), 'subjectsWorse': int(np.sum(delta > 0)),
        }
    result['perSubject'] = selected
    out = DATA / 'ast-fusion-smoothing-results.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('subjects', 'foldSelections', 'overall',
                                               'selectedOuterFold', 'pairedSelectedMinusDefault')}, indent=2))


if __name__ == '__main__':
    main()
