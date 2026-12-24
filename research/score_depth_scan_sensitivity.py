"""Measure scan-mark sensitivity for the depth versus landmark-only case studies."""
import json
from pathlib import Path

import numpy as np


def main():
    data = Path('research-data')
    maja = json.loads((data / '4dmaja-real/ratio-results.json').read_text())['subjects']['0']['reference']
    stirling = json.loads((data / 'cross-dataset-ratios.json').read_text())['stirling_public']['0']['reference']
    intervals = {'4dmaja-real': maja['ratio_interval'],
                 'stirling-public': stirling['ratio_range_for_5_pixel_perturbations']}
    report = {}
    for capture, (low, high) in intervals.items():
        rows = json.loads((data / capture / 'depth-eye-results.json').read_text())
        for subject, row in rows.items():
            before, after = row['baseline_ratio'], row['depth_ratio']
            candidates = np.clip([low, high, before, after], low, high)
            changes = 100 * (abs(after / candidates - 1) - abs(before / candidates - 1))
            report[f'{capture}/{subject}'] = {'reference_interval': [low, high],
                                              'depth_minus_baseline_bounds_pp':
                                                  [float(changes.min()), float(changes.max())]}
            print(capture, subject, report[f'{capture}/{subject}']['depth_minus_baseline_bounds_pp'])
    (data / 'depth-eye-scan-sensitivity.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
