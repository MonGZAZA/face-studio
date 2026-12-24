"""Subject-held-out score for Pixel3DMM UV-consensus landmark refinement."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'research-data' / '3dwf-pixel3dmm-uv-consensus-predictions.json'
OUTPUT = ROOT / 'research-data' / '3dwf-pixel3dmm-uv-consensus-score.json'


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    a, b = source.mean(0), target.mean(0)
    x, y = source - a, target - b
    u, singular, vh = np.linalg.svd(x.T @ y)
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vh)
    rotation = u @ np.diag(sign) @ vh
    scale = float(np.sum(singular * sign) / max(np.sum(x*x), 1e-12))
    return scale, rotation, b - scale * a @ rotation


def per_subject(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    scale, rotation, translation = similarity(pred[:3], truth[:3])
    aligned = scale * pred @ rotation + translation
    eye = max(float(np.linalg.norm(truth[0] - truth[1])), 1e-12)
    errors = np.linalg.norm(aligned[3:5] - truth[3:5], axis=1) / eye * 100
    mouth_width = np.linalg.norm(aligned[3] - aligned[4])
    truth_width = max(float(np.linalg.norm(truth[3] - truth[4])), 1e-12)
    return float(errors.mean()), float(abs(mouth_width / truth_width - 1) * 100)


def main() -> None:
    report = json.loads(INPUT.read_text())
    rows = report['rows']
    ids = [int(row['subject']) for row in rows]
    order = sorted(ids, key=lambda sid: hashlib.sha256(f'3dwf-landmark-depth-v1:{sid}'.encode()).hexdigest())
    held = set(order[:max(1, round(.25 * len(order)))])
    params = [(int(radius), float(alpha)) for radius in report['radii'] for alpha in report['alphas']]
    scores = {key: {} for key in params}
    for row in rows:
        sid = int(row['subject'])
        gt = np.asarray(row['ground_truth_landmarks_3d'], dtype=float)
        for key, points in row['methods'].items():
            radius, alpha = key.split(':')
            scores[(int(radius), float(alpha))][sid] = per_subject(np.asarray(points, dtype=float), gt)
    train_ids = [sid for sid in ids if sid not in held]
    held_ids = sorted(held)
    train_means = {key: float(np.mean([scores[key][sid][0] for sid in train_ids])) for key in scores}
    selected = min(train_means, key=train_means.get)
    baseline = np.asarray([scores[(4, 0.0)][sid][0] for sid in held_ids])
    candidate = np.asarray([scores[selected][sid][0] for sid in held_ids])
    delta = candidate - baseline
    rng = np.random.default_rng(20261223)
    draws = delta[rng.integers(0, len(delta), size=(50_000, len(delta)))].mean(axis=1)
    held_summary = {}
    for (radius, alpha), by_id in scores.items():
        vals = np.asarray([by_id[sid] for sid in held_ids])
        held_summary[f'{radius}:{alpha}'] = {'meanMouthCornerErrorPercentIod': float(vals[:,0].mean()),
                                    'medianMouthCornerErrorPercentIod': float(np.median(vals[:,0])),
                                    'meanMouthWidthRelativeErrorPercent': float(vals[:,1].mean())}
    output = {'dataset': report['dataset'], 'method': report['method'],
              'split': {'rule': 'existing 25% deterministic hash-held-out subjects; UV radius and mixture alpha selected only on remaining identities',
                        'trainingSubjects': len(train_ids), 'heldOutSubjects': len(held_ids)},
              'selection': {'trainingMeanMouthCornerErrorByRadiusAndAlpha': {f'{k[0]}:{k[1]}': v for k,v in train_means.items()},
                            'selectedRadiusPx': selected[0], 'selectedAlpha': selected[1]},
              'heldOut': held_summary,
              'pairedSelectedMinusRaw': {'meanMouthCornerErrorPercentIod': float(delta.mean()),
                                         'bootstrap95PercentCi': [float(x) for x in np.quantile(draws,[.025,.975])],
                                         'subjectsImproved': int(np.sum(delta < 0)),
                                         'subjectsWorse': int(np.sum(delta > 0)),
                                         'mouthWidthDeltaPercent': float(np.mean([scores[selected][sid][1] - scores[(4, 0.0)][sid][1] for sid in held_ids]))},
              'interpretationLimits': ['3DWF references are Kinect-derived sparse landmarks, not expert dense scans',
                                       'surface geometry is not measured by this endpoint',
                                       'Pixel3DMM FaceBoxes/FACER crop preprocessing is approximated by Face Studio landmark bounds',
                                       'correction is research-only; no production code was changed']}
    OUTPUT.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
