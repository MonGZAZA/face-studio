"""Nested subject-held-out score for the multi-view robust fusion cutoff."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
PREDICTIONS = DATA / 'ast-fusion-regional-robustness-predictions.json'
TRUTH = DATA / 'ast-face' / 'registered.f32'
N = 468
N3 = N * 3
ALIGNMENT = np.asarray([33, 133, 263, 362, 2, 61, 291])
NOSE = np.asarray([168, 6, 197, 195, 5, 4, 1, 2, 129, 358, 98, 327])
EYES = np.asarray([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                   263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466])
LOWER = np.asarray([175, 199, 200, 18, 172, 397, 58, 288])


def align_rigid(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source = prediction[ALIGNMENT]
    target = reference[ALIGNMENT]
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    fix = np.eye(3)
    fix[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ fix @ vt
    return (prediction - a) @ rotation + b


def metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    aligned = align_rigid(prediction, reference)
    error = np.linalg.norm(aligned - reference, axis=1) * 10

    def distance(i: int, j: int, points: np.ndarray) -> float:
        return float(np.linalg.norm(points[i] - points[j]) * 10)

    alar = distance(129, 358, aligned)
    icd = distance(133, 362, aligned)
    ref_alar = distance(129, 358, reference)
    ref_icd = distance(133, 362, reference)
    nose_length = distance(168, 4, aligned)
    ref_nose_length = distance(168, 4, reference)
    nose_height = distance(168, 2, aligned)
    ref_nose_height = distance(168, 2, reference)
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


def threshold_key(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def main() -> None:
    prediction_data = json.loads(PREDICTIONS.read_text())
    all_truth = np.fromfile(TRUTH, dtype=np.float32).reshape(-1, N, 3)
    factors = [int(v) for v in prediction_data['noseWeightFactors']]
    candidates = ['default'] + [f'noseWeight{v}' for v in factors]
    rows = []
    for row in prediction_data['rows']:
        subject = int(row['subject'])
        reference = all_truth[subject].astype(np.float64)
        per_threshold = {name: metrics(np.asarray(row['outputs'][name], dtype=np.float64).reshape(N, 3), reference)
                         for name in candidates}
        rows.append({'subject': subject, 'fold': subject % 7, 'metrics': per_threshold})

    selected = []
    for fold in range(7):
        train = [row for row in rows if row['fold'] != fold]
        test = [row for row in rows if row['fold'] == fold]
        chosen = min(candidates[1:], key=lambda name: np.mean([r['metrics'][name]['wholeVertexMm'] for r in train]))
        for row in test:
            selected.append({'subject': row['subject'], 'fold': fold, 'selectedSetting': chosen,
                             'metrics': row['metrics'][chosen],
                             'default': row['metrics']['default']})

    result = {
        'dataset': prediction_data['dataset'],
        'protocol': 'seven-fold subject-disjoint outer evaluation; choose one Huber cutoff per fold by training-only mean whole-mesh corresponding-vertex error; one rigid seven-landmark alignment, no scale, no ICP',
        'subjects': len(rows),
        'noseWeightFactors': factors,
        'globalRobustThresholdScale': prediction_data['globalRobustThresholdScale'],
        'selectionCandidates': candidates[1:],
        'default': 'default',
        'foldSelections': {str(fold): next(row['selectedSetting'] for row in selected if row['fold'] == fold)
                           for fold in range(7)},
        'overall': {},
        'selectedOuterFold': {},
        'pairedSelectedMinusDefault': {},
    }
    for name in candidates:
        result['overall'][name] = {
            key: float(np.mean([row['metrics'][name][key] for row in rows]))
            for key in next(iter(rows))['metrics'][name]
        }
    metric_keys = list(selected[0]['metrics'])
    for key in metric_keys:
        picked = np.asarray([row['metrics'][key] for row in selected])
        default = np.asarray([row['default'][key] for row in selected])
        delta = picked - default
        result['selectedOuterFold'][key] = float(picked.mean())
        result['pairedSelectedMinusDefault'][key] = {
            'meanDelta': float(delta.mean()), 'bootstrapCI95': bootstrap_ci(delta),
            'subjectsImproved': int(np.sum(delta < 0)), 'subjectsWorse': int(np.sum(delta > 0)),
        }
    result['perSubject'] = selected
    output = DATA / 'ast-fusion-regional-robustness-results.json'
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('subjects', 'foldSelections', 'overall', 'selectedOuterFold', 'pairedSelectedMinusDefault')}, indent=2))


if __name__ == '__main__':
    main()
