"""Score the released and adapted methods on one shared cohort per dataset."""
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import VGG
from score_frozen_shrinkage import UV_CONTROL
from score_panshot_benchmark import compare_methods
from score_regional_ablation import PRODUCTION
from score_regional_shrinkage import GEOMETRY_ONLY
from score_sheap_ratio import FIVE
from score_view_subsets import read


DENSE = 'RealDenseFace eye observations'
DEPTH = 'RealDenseFace eye observations with depth'
SHEAP = FIVE + ' + AST-Face calibration'
VGG_CALIBRATED = VGG + ' + AST-Face calibration'


def main():
    data = Path('research-data')
    regional = read(data / 'regional-component-ablation.json')
    dense = read(data / 'realdenseface-landmark-results.json')
    sheap = read(data / 'sheap-ratio-comparison.json')
    cohorts = {
        'multiface': ('multiface_pooled', 'native_multiface',
                      ('multiface-holdout', 'multiface-expansion', 'multiface-fresh-v1', 'multiface-fresh-v2')),
        'pan_shot': ('pan_shot_pooled', 'pan_shot',
                     ('pan-shot', 'pan-shot-fresh', 'pan-shot-final')),
    }
    methods = (PRODUCTION, UV_CONTROL, GEOMETRY_ONLY, DENSE, DEPTH, SHEAP, VGG_CALIBRATED)
    vgg_scalar = read(data / 'cross-dataset-ratios.json')['ast_face']['frozen_calibration_for_external'][VGG]
    report = {}
    for label, (key, sheap_key, captures) in cohorts.items():
        reference = regional[key]['subjects']
        dense_rows = dense[key]['subjects']
        sheap_rows = sheap[sheap_key]['subjects']
        rows = {}
        for capture in captures:
            manifest = {str(row['subject']): [photo['sha256'] for photo in row['photos']]
                        for row in read(data / capture / 'input-manifest.json')['rows']}
            for i, result in read(data / capture / 'depth-eye-results.json').items():
                if i in rows:
                    raise ValueError(f'Duplicate subject {i}')
                if dense_rows[i]['photo_sha256'] != manifest[i] or sheap_rows[i]['sheap']['photo_sha256'] != manifest[i]:
                    raise ValueError(f'Photographs differ for {capture}/{i}')
                ref = reference[i]['reference']
                if ref['ratio'] != result['reference_ratio']:
                    raise ValueError(f'Reference differs for {capture}/{i}')
                source = reference[i]['predictions']
                predictions = {m: source[m] for m in (PRODUCTION, UV_CONTROL, GEOMETRY_ONLY, VGG) if m in source}
                if VGG in predictions:
                    predictions[VGG_CALIBRATED] = predictions[VGG] * vgg_scalar
                    if VGG_CALIBRATED in source:
                        np.testing.assert_allclose(predictions[VGG_CALIBRATED], source[VGG_CALIBRATED], rtol=1e-9)
                predictions[DENSE] = dense_rows[i]['predictions'][DENSE]
                predictions[DEPTH] = result['depth_ratio']
                if SHEAP in sheap_rows[i]['predictions']:
                    predictions[SHEAP] = sheap_rows[i]['predictions'][SHEAP]
                rows[i] = {'reference': ref, 'predictions': predictions}
        common = {i: row for i, row in rows.items() if set(methods) <= row['predictions'].keys()}
        report[label] = {'total_scored_references': len(rows), 'common_subjects': list(common),
                         'coverage': {method: sum(method in row['predictions'] for row in rows.values())
                                      for method in methods},
                         'comparisons_vs_production': compare_methods(common, methods, PRODUCTION)}
        print(label, 'common', len(common), 'coverage', report[label]['coverage'])
        for method, result in report[label]['comparisons_vs_production'].items():
            print(method, round(result['method']['mape'], 3), np.round(result['mape_difference_ci95_pp'], 3))
    (data / 'common-real-ratio-comparison.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
