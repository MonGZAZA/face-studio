"""Score the frozen visibility variants on disjoint original and fresh Pan Shot IDs."""
import json
from pathlib import Path

from score_multiface_low_resolution import APP, CONTROL
from score_nasal_weight_terms import INCIDENCE, SOFT, VISIBILITY
from score_panshot_benchmark import REGIONAL, compare_methods
from score_view_subsets import read


def main():
    data = Path('research-data')
    original = read(data / 'pan-shot/ratio-results.json')['subjects']
    frozen = read(data / 'nasal-weight-terms.json')['pan-shot']['subjects']
    fresh = read(data / 'pan-shot-fresh/visibility-results.json')['subjects']
    if original.keys() & fresh.keys():
        raise ValueError('Pan Shot subject sets overlap')
    for subject, case in frozen.items():
        entry = original[subject]
        if case['photo_sha256'] != entry['photo_sha256'] or case['reference'][2] != entry['reference']['ratio']:
            raise ValueError(f'Frozen benchmark inputs do not match prior predictions for {subject}')
        entry['predictions'].update({method: case['ratios'][method] for method in (INCIDENCE, SOFT, VISIBILITY)})
    cases = {**original, **fresh}
    methods = (APP, CONTROL, REGIONAL, INCIDENCE, SOFT, VISIBILITY)
    report = {'comparisons': {base: compare_methods(cases, methods, base) for base in (APP, CONTROL, REGIONAL)},
              'reference_cohorts': {'original': sorted(original.keys()), 'fresh': sorted(fresh.keys())}}
    (data / 'combined-pan-visibility.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, result in report['comparisons'][CONTROL].items():
        print(name, len(result['matched_subjects']), round(result['method']['mape'], 3))


if __name__ == '__main__':
    main()
