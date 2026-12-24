"""Aggregate held-out identities and check sensitivity to external scan marks."""
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import HELDOUT_CAPTURES, UV_BASE, ratio_reference_sensitivity
from score_panshot_benchmark import REGIONAL
from score_view_reliability import BOTH, CONTROL, EYES_WEIGHTED, NASAL_SUPPORT, NOSE, score
from score_view_subsets import read


METHODS = (REGIONAL, NASAL_SUPPORT, NOSE, EYES_WEIGHTED, BOTH, CONTROL)


def reference_sensitivity(cases, intervals):
    samples = {i: {'reference': {'ratio': row['reference'][2], 'bounds': intervals[i]},
                   'ratio_results': {name: {'ratio': value} for name, value in row['ratios'].items()}}
               for i, row in cases.items() if i in intervals}
    comparisons = [(base, method) for base in (REGIONAL, CONTROL) for method in METHODS if method != base]
    return ratio_reference_sensitivity(samples, comparisons, 'bounds')


def main():
    data = Path('research-data')
    external = read(data / 'regional-view-reliability-external.json')
    reference = read(data / 'cross-dataset-ratios.json')
    native = {}
    intervals = {}
    metric_raw_uv = []
    log_errors = {method: [] for method in METHODS if method != CONTROL}
    for cohort, name in HELDOUT_CAPTURES.items():
        cases = external[name]['subjects']
        if native.keys() & cases.keys():
            raise ValueError('The native Multiface identities are not disjoint')
        native.update(cases)
        intervals.update({i: row['reference']['leave_one_camera_out_ratio_range'] for i, row in reference[cohort].items()})
        for i, case in cases.items():
            original = reference[cohort][i]
            scale = original['metric_registration']['mm_per_mesh_unit']
            metric_raw_uv.append(original['width_errors_mm'][UV_BASE + ' + known rig scale']['absolute_error'])
            for method in log_errors:
                errors = np.log(np.asarray(case['widths_mesh_units'][method]) * scale / np.array(case['reference'][:2]))
                log_errors[method].append(errors.tolist())
    metrics = score(native, {i: row['reference'][2] for i, row in native.items()})
    metric_widths = {method: np.mean([row['absolute_width_errors_mm'][method] for row in native.values()], axis=0).tolist()
                     for method in METHODS if method != CONTROL}
    metric_widths[CONTROL] = np.mean(metric_raw_uv, axis=0).tolist()
    report = {'native_multiface': {'metrics': metrics, 'width_mae_mm': metric_widths,
                                   'per_subject_log_width_errors': log_errors,
                                   'reference_sensitivity': reference_sensitivity(native, intervals)}}
    for name in ('multiface-low-resolution', 'pan-shot', 'pan-shot-face-crops', '4dmaja-real'):
        rows = read(data / name / 'ratio-results.json')['subjects']
        bounds = {i: row['reference']['ratio_interval'] for i, row in rows.items() if 'ratio_interval' in row['reference']}
        report[name] = {'reference_sensitivity': reference_sensitivity(external[name]['subjects'], bounds)}
    (data / 'regional-view-reliability-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, stats in metrics.items():
        print(name, 'MAPE', round(stats['vs_regional']['method']['mape'], 4), 'width MAE', metric_widths.get(name))


if __name__ == '__main__':
    main()
