"""Compare AST-calibrated VGGTFace and UVFaceFusion on independent scan examples."""
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import UV_BASE, VGG


def evaluate(reference, interval, uv, vgg):
    candidates = np.clip([*interval, uv, vgg], *interval)
    differences = 100 * (abs(vgg / candidates - 1) - abs(uv / candidates - 1))
    return {'reference_ratio': reference, 'reference_interval': interval, 'uv_ratio': uv, 'vgg_ratio': vgg,
            'uv_error_percent': 100 * abs(uv / reference - 1),
            'vgg_error_percent': 100 * abs(vgg / reference - 1),
            'vgg_minus_uv_reference_sensitivity_pp': [float(differences.min()), float(differences.max())]}


def main():
    data = Path('research-data')
    cross = json.loads((data / 'cross-dataset-ratios.json').read_text())
    scalars = cross['ast_face']['frozen_calibration_for_external']
    maja = json.loads((data / '4dmaja-real/ratio-results.json').read_text())['subjects']['0']
    values, reference = maja['predictions'], maja['reference']
    results = {'4dmaja/0': evaluate(reference['ratio'], reference['ratio_interval'],
                                    values[UV_BASE + ' + AST-Face calibration'],
                                    values['VGGTFace with relaxed bundle adjustment'] * scalars[VGG])}
    results['4dmaja/0']['vgg_variant'] = 'Relaxed bundle adjustment after official settings failed'
    for i, row in cross['stirling_public'].items():
        reference = row['reference']
        predictions = row['ratio_results']
        results[f'stirling/{i}'] = evaluate(reference['measurements'][2],
                                             reference['ratio_range_for_5_pixel_perturbations'],
                                             predictions[UV_BASE + ' + AST-Face calibration']['ratio'],
                                             predictions[VGG + ' + AST-Face calibration']['ratio'])
    (data / 'vgg-independent-scan-comparison.json').write_text(json.dumps(results, indent=2) + '\n')
    for case, value in results.items():
        print(case, round(value['uv_error_percent'], 3), round(value['vgg_error_percent'], 3),
              np.round(value['vgg_minus_uv_reference_sensitivity_pp'], 3))


if __name__ == '__main__':
    main()
