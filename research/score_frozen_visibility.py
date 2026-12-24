"""Test the unchanged visibility rules on fresh Pan Shot or Multiface identities."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from multiface_holdout_reference import heldout_cases
from score_cross_dataset_ratios import UV_BASE, heldout_metric_results
from score_dense_benchmark import execution_seconds
from score_multiface_low_resolution import APP, CONTROL, FrozenMethods
from score_nasal_weight_terms import INCIDENCE, SOFT, VISIBILITY, fit
from score_panshot_benchmark import REGIONAL, compare_methods
from score_view_reliability import fit_case
from score_view_subsets import read


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol(root):
    sources = ('ratio_view_reliability.py', 'ratio_eye_width.py', 'ratio_uv_anchors.py', 'score_view_reliability.py',
               'score_nasal_weight_terms.py', 'score_multiface_low_resolution.py', Path(__file__).name)
    this = Path(__file__).resolve().parent
    data = root.parent
    return {'capture_sha256': digest(root / 'input-manifest.json'),
            'candidate': SOFT, 'ratio_control': CONTROL, 'anatomical_control': REGIONAL,
            'variants': [VISIBILITY, INCIDENCE],
            'source_sha256': {name: digest(this / name) for name in sources},
            'existing_ast_calibration_sha256': digest(data / 'cross-dataset-ratios.json'),
            'landmark_weights_sha256': digest(data / 'rtmpose-wflw.onnx')}


def references(root, kind, cases, benchmark):
    if kind == 'pan-shot':
        record = read(root / 'reference-results.json')
        if (record['manifest_sha256'] != digest(root / 'input-manifest.json') or
                record['reference_manifest_sha256'] != digest(root / 'reference-input-manifest.json') or
                record.get('annotation_sha256') != digest(root / 'reference-marks.json')):
            raise ValueError('Pan Shot annotations or paths changed after reference fitting')
        return {int(i): r for i, r in record['subjects'].items()}, {}
    raw_references = {i: r for i, _, _, r in heldout_cases(root)}
    registration = {i: {'reference': ref, 'native_widths_mm': {}, 'camera_diagnostics': {}}
                    for i, ref in raw_references.items()}
    heldout_metric_results(root, benchmark.uv, registration, benchmark.assets)
    result = {i: {'ratio': r['measurements'][2], 'ratio_interval': r['leave_one_camera_out_ratio_range'],
                  'widths_mm': r['measurements'][:2], **r} for i, r in raw_references.items()}
    return result, registration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--kind', required=True, choices=('pan-shot', 'multiface'))
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    capture = args.capture
    lock = capture / 'visibility-protocol.json'
    variant = protocol(capture)
    if args.freeze:
        if lock.exists() and read(lock) != variant:
            raise ValueError('Protocol already frozen with different inputs')
        lock.write_text(json.dumps(variant, indent=2) + '\n')
        return
    if read(lock) != variant:
        raise ValueError('Benchmark source or inputs changed after freezing the protocol')
    data = capture.parent
    factor = read(data / 'cross-dataset-ratios.json')['ast_face']['frozen_calibration_for_external'][UV_BASE]
    benchmark = FrozenMethods(data, capture, factor)
    manifest = read(capture / 'input-manifest.json')
    rows = manifest['rows']
    reference_set, registration = references(capture, args.kind, rows, benchmark)
    outcomes = {}
    for row in rows:
        subject = row['subject']
        hashes = [p['sha256'] for p in row['photos']]
        sizes = []
        for j in range(len(hashes)):
            with Image.open(capture / 'captures' / str(subject) / f'{j}.png') as photo:
                sizes.append(photo.size)
        predictions, failures = benchmark.predict(subject, hashes, sizes)
        outcome = {'reference': reference_set[subject], 'predictions': predictions, 'failures': failures,
                   'photo_sha256': hashes}
        if REGIONAL in predictions:
            try:
                weights = fit_case(capture / 'captures', benchmark.uv, subject, hashes, benchmark.assets,
                                   benchmark.detector, None)
            except ValueError as error:
                failures[SOFT] = str(error)
            else:
                np.testing.assert_allclose(predictions[REGIONAL], weights['ratios'][REGIONAL], rtol=1e-8)
                results = fit(weights, capture / 'captures', benchmark.uv, subject, benchmark.assets)
                predictions.update({name: results['ratios'][name] for name in (VISIBILITY, INCIDENCE, SOFT)})
                geometry = registration.get(subject, {}).get('metric_registration')
                if geometry is not None:
                    scale = geometry['mm_per_mesh_unit']
                    outcome['absolute_width_errors_mm'] = {}
                    ground_truth = np.array(outcome['reference']['widths_mm'])
                    eyes = results['widths_mesh_units'][REGIONAL][1]
                    for name in (REGIONAL, VISIBILITY, INCIDENCE, SOFT):
                        widths = np.array([results['nasal_widths'][name], eyes]) * scale
                        outcome['absolute_width_errors_mm'][name] = np.abs(widths - ground_truth).tolist()
                    raw = registration[subject]['width_errors_mm'][UV_BASE + ' + known rig scale']['absolute_error']
                    outcome['absolute_width_errors_mm'][CONTROL] = raw
        outcomes[subject] = outcome
    methods = sorted({name for row in outcomes.values() for name in row['predictions']})
    coverage = {method: sum(method in row['predictions'] for row in outcomes.values()) for method in methods}
    comparisons = {base: compare_methods(outcomes, methods, base) for base in (APP, CONTROL, REGIONAL)}
    for name, values in comparisons[CONTROL].items():
        print(name, len(values['matched_subjects']), round(values['method']['mape'], 3),
              round(values['absolute_change']['mape'], 3))
    report = {'subjects': outcomes, 'coverage': coverage, 'comparisons': comparisons,
              'annotation_sha256': digest(capture / 'reference-marks.json'),
              'protocol_sha256': digest(lock), 'dense_runtime_seconds': {
                  'uvfacefusion': execution_seconds(benchmark.uv), 'vggtface': execution_seconds(benchmark.vgg)}}
    (capture / 'visibility-results.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
