"""Pool the disjoint Pan Shot cohorts using the frozen predictions and common references."""
import json
from pathlib import Path

from score_frozen_shrinkage import UV_CONTROL
from score_multiface_low_resolution import APP
from score_panshot_benchmark import REGIONAL, compare_methods
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST
from score_view_subsets import read


def main():
    data = Path('research-data')
    development = read(data / 'regional-shrinkage-results.json')['external']
    runs = ('pan-shot', 'pan-shot-fresh', 'pan-shot-final')
    cases, groups = {}, {}
    methods = (APP, UV_CONTROL, REGIONAL, ROBUST, GEOMETRY_ONLY)
    for name in runs:
        rows = read(data / name / 'shrinkage-results.json')['subjects']
        if cases.keys() & rows.keys():
            raise ValueError(f'Overlapping subject ids in {name}')
        for i, row in rows.items():
            if name not in development or i not in development[name]['subjects']:
                continue
            previous = development[name]['subjects'][i]
            if previous['photo_sha256'] != row['photo_sha256'] or previous['reference'][2] != row['reference']['ratio']:
                raise ValueError(f'Prior predictions use different inputs for {name}/{i}')
            if any(abs(row['predictions'][method] - previous['ratios'][method]) > 1e-8
                   for method in (ROBUST, GEOMETRY_ONLY)):
                raise ValueError(f'Frozen predictions changed for {name}/{i}')
        groups[name] = sorted(rows.keys())
        cases.update(rows)
    scoreable = {i for i, row in cases.items() if 'ratio' in row['reference']}
    matched = {i: row for i, row in cases.items() if i in scoreable and set(methods) <= row['predictions'].keys()}
    report = {'groups': groups, 'scoreable_references': sorted(scoreable), 'common_subjects': sorted(matched.keys()),
              'coverage': {method: sum(method in row['predictions'] for row in cases.values()) for method in methods},
              'vs_original': compare_methods(matched, methods, APP),
              'vs_calibrated_uv': compare_methods(matched, methods, UV_CONTROL)}
    (data / 'pan-shot-all-frozen-results.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, result in report['vs_calibrated_uv'].items():
        print(name, len(result['matched_subjects']), round(result['method']['mape'], 3))


if __name__ == '__main__':
    main()
