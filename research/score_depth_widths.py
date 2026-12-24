"""Audit physical eye-width changes in the matched Multiface depth experiment."""
import json
from pathlib import Path

import numpy as np


def main():
    data = Path('research-data')
    old = json.loads((data / 'realdenseface-landmark-results.json').read_text())['multiface_pooled']['subjects']
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text())
    results = {}
    for name in ('multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2'):
        rows = json.loads((data / name / 'depth-eye-results.json').read_text())
        for i, row in rows.items():
            base = old[i]
            if 'signed_eye_width_mm' not in base:
                continue
            reference = base['reference'].get('widths_mm')
            if reference is None:
                key = 'multiface_heldout_cameras' if name == 'multiface-holdout' else 'multiface_expansion_cameras'
                reference = cross[key][i]['reference']['measurements']
            truth = reference[1]
            error = base['signed_eye_width_mm']['RealDenseFace eye observations']
            before = truth + error
            after = before * row['baseline_ratio'] / row['depth_ratio']
            results[i] = {'reference_eye_width_mm': truth, 'baseline_eye_width_mm': before,
                          'depth_eye_width_mm': after, 'baseline_signed_error_mm': error,
                          'depth_signed_error_mm': after - truth,
                          'nose_signed_error_mm': base['signed_nose_width_mm']['RealDenseFace eye observations'],
                          'baseline_ratio_error_percent': 100 * abs(row['baseline_ratio'] / row['reference_ratio'] - 1),
                          'depth_ratio_error_percent': 100 * abs(row['depth_ratio'] / row['reference_ratio'] - 1)}
    before = np.asarray([abs(x['baseline_signed_error_mm']) for x in results.values()])
    after = np.asarray([abs(x['depth_signed_error_mm']) for x in results.values()])
    difference = after - before
    samples = np.random.default_rng(2719).integers(len(difference), size=(10000, len(difference)))
    report = {'subjects': results, 'baseline_mae_mm': float(before.mean()), 'depth_mae_mm': float(after.mean()),
              'paired_delta_ci95_mm': np.quantile(difference[samples].mean(axis=1), [.025, .975]).tolist(),
              'nose_mae_mm': float(np.mean([abs(row['nose_signed_error_mm']) for row in results.values()])),
              'baseline_ratio_mape_percent': float(np.mean([row['baseline_ratio_error_percent']
                                                            for row in results.values()])),
              'depth_ratio_mape_percent': float(np.mean([row['depth_ratio_error_percent']
                                                         for row in results.values()]))}
    (data / 'depth-eye-width-comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(len(results), report['baseline_mae_mm'], report['depth_mae_mm'], report['paired_delta_ci95_mm'])


if __name__ == '__main__':
    main()
