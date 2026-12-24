"""Stress-test the eye-width comparison against held-out camera marks."""
import json
from pathlib import Path

import numpy as np

from multiface_holdout_reference import heldout_cases


def main():
    data = Path('research-data')
    widths = json.loads((data / 'depth-eye-width-comparison.json').read_text())['subjects']
    results = {}
    for capture in ('multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2'):
        for subject, _, _, reference in heldout_cases(data / capture, minimum_tolerance_px=4):
            key = str(subject)
            if key not in widths:
                continue
            if key in results:
                raise ValueError(f'Duplicate subject {key}')
            entry = widths[key]
            np.testing.assert_allclose(reference['measurements'][1], entry['reference_eye_width_mm'], atol=1e-6)
            low, high = reference['eye_width_perturbation_range_mm']
            baseline, depth = entry['baseline_eye_width_mm'], entry['depth_eye_width_mm']
            candidates = np.clip([low, high, baseline, depth], low, high)
            difference = abs(depth - candidates) - abs(baseline - candidates)
            results[key] = {'range_mm': [low, high],
                            'delta_bounds_mm': [float(difference.min()), float(difference.max())]}
    if results.keys() != widths.keys():
        raise ValueError('Reference sensitivity is missing one or more evaluated subjects')
    (data / 'depth-eye-width-reference-sensitivity.json').write_text(json.dumps(results, indent=2) + '\n')
    bounds = np.mean([row['delta_bounds_mm'] for row in results.values()], axis=0)
    print(f'{len(results)} subjects; conservative mean difference bounds: {bounds[0]:.3f} to {bounds[1]:.3f} mm')


if __name__ == '__main__':
    main()
