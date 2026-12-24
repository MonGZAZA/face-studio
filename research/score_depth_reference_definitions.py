"""Rescore frozen depth predictions against alternative AST landmark definitions."""
import json
from pathlib import Path

import numpy as np

from ast_label_sensitivity import reference_definitions
from score_dense_benchmark import compare


def main():
    data = Path('research-data')
    rows = json.loads((data / 'depth-eye-ast-all.json').read_text())
    registered, crest, alternate_eye, _ = reference_definitions(data)
    subjects = sorted(map(int, rows))
    baseline = np.asarray([rows[str(i)]['baseline_ratio'] for i in subjects])
    depth = np.asarray([rows[str(i)]['depth_ratio'] for i in subjects])
    references = {'registered_alare': registered, 'published_alar_crest': crest,
                  'registered_alare_published_eye_normalization': alternate_eye}
    result = {'subjects': subjects, 'comparisons': {}}
    for label, values in references.items():
        truth = np.asarray([values[i] for i in subjects])
        result['comparisons'][label] = compare(depth, baseline, truth)
        score = result['comparisons'][label]
        print(label, round(score['baseline']['mape'], 3), round(score['method']['mape'], 3),
              score['mape_difference_ci95_pp'])
    (data / 'depth-eye-reference-definitions.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
