"""Score the released MICA five-photo replay against the frozen AST-Face ratio reference."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'


def summary(errors: np.ndarray, truth: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        'subjects': int(len(errors)),
        'mape_percent': float(np.mean(errors)),
        'median_percent': float(np.median(errors)),
        'p90_percent': float(np.quantile(errors, .9)),
        'bias_percent': float(np.mean(100 * (pred / truth - 1))),
        'within_5_percent': float(np.mean(errors <= 5) * 100),
        'pearson_r': float(np.corrcoef(pred, truth)[0, 1]),
    }


def main() -> None:
    baseline = json.loads((DATA / 'ast-face-five-photo-ratio-baseline.json').read_text())
    rows = []
    for row in baseline['rows']:
        subject = int(row['subject'])
        source = DATA / 'mica-ast' / f'mica-predictions-{subject}.json'
        if not source.exists():
            raise FileNotFoundError(source)
        pred_points = np.asarray(json.loads(source.read_text())['landmarks_mm'], dtype=float)
        if pred_points.shape != (4, 3):
            raise ValueError(f'{source}: expected four 3D anchors, got {pred_points.shape}')
        pred_ratio = float(np.linalg.norm(pred_points[0] - pred_points[1]) /
                           np.linalg.norm(pred_points[2] - pred_points[3]))
        truth_ratio = float(row['reference']['ratio'])
        rows.append({'subject': subject, 'predicted': pred_ratio, 'reference': truth_ratio,
                     'absoluteRelativeErrorPercent': 100 * abs(pred_ratio / truth_ratio - 1)})
    rows.sort(key=lambda x: x['subject'])
    pred = np.asarray([r['predicted'] for r in rows])
    truth = np.asarray([r['reference'] for r in rows])
    errors = np.asarray([r['absoluteRelativeErrorPercent'] for r in rows])
    result = {
        'method': 'Official released MICA, antelopev2 SCRFD, five neutral meshes averaged',
        'dataset': 'AST-Face frozen five-photo manifest',
        'subjects': len(rows),
        'summary': summary(errors, truth, pred),
        'rows': rows,
    }
    out = DATA / 'dense-benchmark' / 'mica-ast-ratio.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
