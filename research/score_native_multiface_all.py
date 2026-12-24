"""Aggregate the distinct native Multiface v1 and v2 identities."""
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import HELDOUT_CAPTURES, VGG
from score_frozen_shrinkage import UV_CONTROL
from score_multiface_low_resolution import APP
from score_panshot_benchmark import REGIONAL, compare_methods
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST
from score_view_subsets import read


def main():
    data = Path('research-data')
    old = read(data / 'cross-dataset-ratios.json')
    old_blend = read(data / 'regional-shrinkage-results.json')['external']
    native = {}
    for cohort, name in HELDOUT_CAPTURES.items():
        for i, entry in old[cohort].items():
            fit = old_blend[name]['subjects'][i]
            if fit['photo_sha256'] != entry['photo_sha256']:
                raise ValueError(f'Inconsistent source photos for subject {i}')
            native[i] = {'reference': {'ratio': entry['reference']['measurements'][2],
                                       'ratio_interval': entry['reference']['leave_one_camera_out_ratio_range'],
                                       'identity': entry['reference']['identity']},
                         'predictions': {**{k: v['ratio'] for k, v in entry['ratio_results'].items()},
                                         **{k: fit['ratios'][k] for k in (REGIONAL, ROBUST, GEOMETRY_ONLY)}},
                         'absolute_width_errors_mm': {**fit['absolute_width_errors_mm'],
                                                      UV_CONTROL: fit['absolute_width_errors_mm']['Calibrated UVFaceFusion']}}
    for name, filename in (('multiface-fresh-v2', 'visibility-results.json'),
                           ('multiface-fresh-v1', 'shrinkage-results.json')):
        source = read(data / name / filename)['subjects']
        if native.keys() & source.keys():
            raise ValueError('Native identity indices overlap')
        if name == 'multiface-fresh-v2':
            for i, row in source.items():
                fit = old_blend[name]['subjects'][i]
                if fit['photo_sha256'] != row['photo_sha256']:
                    raise ValueError('Different photos for Multiface v2')
                for method in (ROBUST, GEOMETRY_ONLY):
                    row['predictions'][method] = fit['ratios'][method]
                    row['absolute_width_errors_mm'][method] = fit['absolute_width_errors_mm'][method]
        native.update(source)
    ids = {row['reference']['identity'] for row in native.values()}
    if len(ids) != len(native):
        raise ValueError('Native subject identities overlap')
    methods = (APP, UV_CONTROL, REGIONAL, ROBUST, GEOMETRY_ONLY, VGG)
    report = {'subject_identities': sorted(ids), 'subjects': native,
              'comparison_vs_calibrated_uv': compare_methods(native, methods, UV_CONTROL),
              'comparison_vs_fixed_35_cm_replay': compare_methods(native, methods, APP)}
    common = [i for i, row in native.items() if {UV_CONTROL, REGIONAL, ROBUST, GEOMETRY_ONLY} <=
              row.get('absolute_width_errors_mm', {}).keys()]
    report['component_width_common_subjects'] = common
    report['component_width_mae_mm'] = {
        name: np.mean([native[i]['absolute_width_errors_mm'][name] for i in common], axis=0).tolist()
        for name in (UV_CONTROL, REGIONAL, ROBUST, GEOMETRY_ONLY) if common}
    (data / 'native-multiface-all-frozen-results.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, stats in report['comparison_vs_calibrated_uv'].items():
        print(name, len(stats['matched_subjects']), round(stats['method']['mape'], 3))


if __name__ == '__main__':
    main()
