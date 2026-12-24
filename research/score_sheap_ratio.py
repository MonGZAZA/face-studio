"""Compare SHeaP with archived predictions on identical AST-Face and external photos."""
import json
from pathlib import Path

import numpy as np

from run_mica_multiface import file_hash
from run_sheap_ratio import inputs
from score_cross_dataset_ratios import CALIBRATED, HELDOUT_CAPTURES, UV_BASE, VGG
from score_dense_benchmark import calibrate_in_training_folds, compare
from score_frozen_shrinkage import UV_CONTROL
from score_multiface_low_resolution import APP
from score_panshot_benchmark import compare_methods
from score_regional_shrinkage import GEOMETRY_ONLY
from score_view_subsets import read


FIVE = 'SHeaP five neutral meshes'
FIRST = 'SHeaP first (near-frontal) view'
PRODUCTION = 'Face Studio five-photo upload settings'
PAN = ('pan-shot', 'pan-shot-fresh', 'pan-shot-final')
MULTIFACE = (*HELDOUT_CAPTURES.values(), 'multiface-fresh-v1', 'multiface-fresh-v2')


def load_predictions(data, capture=None):
    _, index, expected = inputs(data, capture)
    run = read((capture or data) / 'sheap-ratio-predictions.json')
    if file_hash(index) != run['input_index_sha256'] or set(run['subjects']) != {str(i) for i in expected}:
        raise ValueError('SHeaP was run on a different set of subjects or photos')
    rows = run['subjects']
    for i, row in rows.items():
        if expected[int(i)] != row['photo_sha256']:
            raise ValueError(f'Different SHeaP photos for subject {i}')
    return rows


def assess_ast(data, rows):
    original = read(data / 'ast-face-five-photo-ratio-baseline.json')['rows']
    truth = {row['subject']: row['reference']['ratio'] for row in original}
    app = {row['subject']: row['predicted']['ratio'] for row in original
           if row['predicted'] and row['predicted'].get('ratio') is not None}
    dense = read(data / 'dense-benchmark/all/results.json')
    uv = dict(zip(dense['uvfacefusion']['subjects'], dense['uvfacefusion']['predictions'], strict=True))
    vgg = dict(zip(dense['vggtface']['subjects'], dense['vggtface']['predictions'], strict=True))
    regional = read(data / 'regional-shrinkage-results.json')['ast_face']
    quarter = dict(zip(regional['subjects'], regional['predictions'][GEOMETRY_ONLY], strict=True))
    raw = {FIVE: {int(i): row['ratio'] for i, row in rows.items() if 'ratio' in row},
           FIRST: {int(i): row['frontal_ratio'] for i, row in rows.items() if 'ratio' in row},
           APP: app, UV_BASE: uv, VGG: vgg}
    common = sorted(set(quarter).intersection(*raw.values()))
    folds = read(data / 'ratio-comparison-exact/results.json')['folds']
    out_of_fold = {method + CALIBRATED: calibrate_in_training_folds(values, truth, common, folds)
                   for method, values in raw.items()}
    results = {**{name: np.array([values[i] for i in common]) for name, values in raw.items()},
               **out_of_fold, GEOMETRY_ONLY: np.array([quarter[i] for i in common])}
    target = np.array([truth[i] for i in common])
    multipliers = {name: float(np.exp(np.median([np.log(truth[i] / raw[name][i]) for i in common])))
                   for name in (FIVE, FIRST)}
    stats = {name: compare(value, results[APP], target) for name, value in results.items()}
    positions = np.asarray([rows[str(i)]['per_photo_ratios'] for i in common])
    return {'common_subjects': common, 'coverage': {name: len(value) for name, value in raw.items()},
            'per_subject_folds': folds, 'comparisons_vs_original': stats,
            'comparisons_vs_calibrated_uv': {name: compare(value, results[UV_CONTROL], target)
                                             for name, value in results.items()},
            'five_vs_first_equal_calibration': compare(results[FIVE + CALIBRATED],
                                                      results[FIRST + CALIBRATED], target),
            'raw_sheap_mape_by_photo': (100 * np.abs(positions / target[:, None] - 1).mean(axis=0)).tolist(),
            'external_scalars': multipliers}


def external(data, captures, multipliers, native=False):
    cases, latencies = {}, []
    methods = (APP, UV_CONTROL, GEOMETRY_ONLY, VGG, PRODUCTION, FIVE, FIVE + CALIBRATED, FIRST, FIRST + CALIBRATED)
    native_anchors = read(data / 'native-multiface-all-frozen-results.json')['subjects'] if native else None
    external_fit = read(data / 'regional-shrinkage-results.json')['external']
    for capture in captures:
        folder = data / capture
        rows = load_predictions(data, folder)
        if cases.keys() & rows.keys():
            raise ValueError(f'Overlapping identities in {capture}')
        production = {str(row['subject']): row for row in read(folder / 'face-studio-production.json')['rows']}
        if native:
            frozen = {i: native_anchors[i] for i in rows}
            if capture == 'multiface-fresh-v1':
                photo_hashes = read(folder / 'shrinkage-results.json')['subjects']
            else:
                photo_hashes = external_fit[capture]['subjects']
        else:
            frozen = photo_hashes = read(folder / 'shrinkage-results.json')['subjects']
        for i, row in rows.items():
            expected = row['photo_sha256']
            if expected != photo_hashes[i]['photo_sha256'] or expected != production[i]['sha256']:
                raise ValueError(f'Mismatched control photos for {capture}/{i}')
            prior = frozen[i]
            value = dict(prior['predictions'])
            upload = production[i]['estimates'].get('Five views, photo settings')
            if upload:
                value[PRODUCTION] = upload['ratio']
            if 'ratio' in row:
                value.update({FIVE: row['ratio'], FIRST: row['frontal_ratio']})
                value.update({name + CALIBRATED: value[name] * multipliers[name] for name in multipliers})
                latencies.append(row['inference_seconds'])
            cases[i] = dict(reference=prior['reference'], predictions=value, sheap=row)
    coverage = {name: sum(name in row['predictions'] for row in cases.values()) for name in methods}
    return {'subjects': cases, 'coverage': coverage, 'median_sheap_seconds_per_set': float(np.median(latencies)),
            'vs_uv': compare_methods(cases, methods, UV_CONTROL),
            'vs_production': compare_methods(cases, methods, PRODUCTION),
            'vs_first_equal_calibration': compare_methods(cases, (FIVE + CALIBRATED,), FIRST + CALIBRATED)}


def main():
    data = Path('research-data')
    ast = assess_ast(data, load_predictions(data))
    report = {'ast': ast}
    for name, captures in [('pan_shot', PAN), ('native_multiface', MULTIFACE)]:
        if all((data / capture / 'sheap-ratio-predictions.json').is_file() for capture in captures):
            report[name] = external(data, captures, ast['external_scalars'], native=name == 'native_multiface')
    destination = data / 'sheap-ratio-comparison.json'
    destination.write_text(json.dumps(report, indent=2) + '\n')
    for name, metrics in report.items():
        print(name)
        for method, row in metrics.get('vs_uv', metrics.get('comparisons_vs_calibrated_uv')).items():
            print(method, len(row.get('matched_subjects', metrics.get('common_subjects', []))),
                  round(row['method']['mape'], 3), row['mape_difference_ci95_pp'])


if __name__ == '__main__':
    main()
