"""Compare full-frame and face-centered variants on the same frozen Pan Shot references."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import ratio_reference_sensitivity
from score_dense_benchmark import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    data = parser.parse_args().data
    original = data / 'pan-shot'
    cropped = data / 'pan-shot-face-crops'
    crop_manifest = json.loads((cropped / 'input-manifest.json').read_text())
    if crop_manifest['parent_manifest_sha256'] != sha256((original / 'input-manifest.json').read_bytes()).hexdigest():
        raise ValueError('The two datasets must use the same parent photos')
    a = json.loads((original / 'ratio-results.json').read_text())['subjects']
    b = json.loads((cropped / 'ratio-results.json').read_text())['subjects']
    if a.keys() != b.keys() or any(a[i]['reference'] != b[i]['reference'] for i in a):
        raise ValueError('The two scores must use the same subjects and reference marks')
    methods = sorted({k for row in a.values() for k in row['predictions']})
    report = {}
    for name in methods:
        matched = [i for i, row in a.items() if 'ratio' in row['reference']
                   and name in row['predictions'] and name in b[i]['predictions']]
        if not matched:
            continue
        truth = np.array([a[i]['reference']['ratio'] for i in matched])
        before, after = (np.array([results[i]['predictions'][name] for i in matched]) for results in (a, b))
        samples = {i: {'reference': a[i]['reference'],
                       'ratio_results': {'full frame': {'ratio': a[i]['predictions'][name]},
                                         'face crop': {'ratio': b[i]['predictions'][name]}}}
                   for i in matched}
        stats = compare(after, before, truth)
        sensitivity = ratio_reference_sensitivity(samples, [('full frame', 'face crop')], 'ratio_interval')
        report[name] = {'matched_subjects': matched, **stats, 'reference_perturbation_delta_pp':
                        sensitivity['face crop vs full frame']}
        print(name, len(matched), round(stats['baseline']['mape'], 3), round(stats['method']['mape'], 3))
    (cropped / 'framing-comparison.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
