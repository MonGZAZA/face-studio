"""Independently remove each local update while keeping the published UV ratio scalar fixed."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from multiface_holdout_reference import heldout_cases
from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import HELDOUT_CAPTURES, heldout_metric_results, uv_assets
from score_dense_benchmark import compare
from score_eye_width import CropEnsembleEyeDetector, estimate_case, frozen_hashes
from score_frozen_shrinkage import UV_CONTROL
from score_multiface_low_resolution import APP
from score_panshot_benchmark import REGIONAL, compare_methods
from score_regional_ratio import EYES
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST, uv_components
from score_view_reliability import CONTROL
from score_view_subsets import read


NOSE, EYE = 'Nose update only', 'Eye update only'
PRODUCTION = 'Face Studio five-photo upload settings'
EXTRA_MULTIFACE = ('multiface-fresh-v1', 'multiface-fresh-v2')
EXTRA_PAN = ('pan-shot-fresh', 'pan-shot-final')


def decompose(uv, change, control, model):
    blend, cap = np.asarray(model['blend']), np.asarray(model['cap'])
    delta = np.clip(change, -cap, cap) * blend
    return {UV_CONTROL: control, NOSE: control * np.exp(delta[0]),
            EYE: control * np.exp(-delta[1]), GEOMETRY_ONLY: control * np.exp(delta[0] - delta[1])}, {
        UV_CONTROL: uv, NOSE: uv * np.exp(delta * [1, 0]), EYE: uv * np.exp(delta * [0, 1]),
        GEOMETRY_ONLY: uv * np.exp(delta)}


def score_additional(root, assets, detector, model, capture, frozen_rows, native):
    run = root / 'dense-benchmark/uvfacefusion' / f'{capture.name}-all'
    hashes = frozen_hashes(run)
    rows = {int(i): row for i, row in frozen_rows.items()}
    registrations = {}
    if native:
        registrations = {i: {'reference': row['reference'], 'native_widths_mm': {}, 'camera_diagnostics': {}}
                         for i, row in rows.items()}
        heldout_metric_results(capture, run, registrations, assets)

    def evaluate(item):
        i, row = item
        stored = row['predictions']
        result = {'reference': row['reference'], 'predictions': dict(stored)}
        if REGIONAL not in stored:
            result['ablation_failure'] = 'Archived regional fit is missing'
            return str(i), result
        if hashes[i] != row['photo_sha256']:
            raise ValueError(f'Photo hashes changed for {capture.name}/{i}')
        if 'ratio' not in row['reference']:
            return str(i), result
        eyes = estimate_case(capture / 'captures', run, i, hashes[i], assets, detector, texture_cameras='spread')
        eye = eyes['estimates'][EYES][1]
        source = {'photo_sha256': row['photo_sha256'], 'ratios': {REGIONAL: stored[REGIONAL]},
                  'widths_mesh_units': {REGIONAL: [stored[REGIONAL] * eye, eye]}}
        uv, change, _ = uv_components(run, assets[3], i, source, hashes[i])
        variants, widths = decompose(uv, change, stored[UV_CONTROL], model)
        np.testing.assert_allclose(variants[GEOMETRY_ONLY], stored[GEOMETRY_ONLY], rtol=1e-8,
                                   err_msg=f'Could not reproduce archived combined result for {capture.name}/{i}')
        result['predictions'].update(variants)
        if 'metric_registration' in registrations.get(i, {}):
            scale = registrations[i]['metric_registration']['mm_per_mesh_unit']
            target = row['reference']['widths_mm']
            result['signed_component_errors_mm'] = {method: (value * scale - target).tolist()
                                                    for method, value in widths.items()}
        return str(i), result

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(evaluate, rows.items()))


def include_production(capture, cases):
    manifest = read(capture / 'input-manifest.json')['rows']
    hashes = {str(row['subject']): [photo['sha256'] for photo in row['photos']] for row in manifest}
    replay = read(capture / 'face-studio-production.json')['rows']
    for row in replay:
        key = str(row['subject'])
        if key not in cases:
            continue
        if row['sha256'] != hashes[key]:
            raise ValueError(f'Production replay used different photos for {capture.name}/{key}')
        upload = row['estimates'].get('Five views, photo settings')
        if upload:
            cases[key]['predictions'][PRODUCTION] = upload['ratio']


def summary(cases, methods):
    return {'comparisons': compare_methods(cases, methods, UV_CONTROL),
            'nose_vs_both': compare_methods(cases, [NOSE], GEOMETRY_ONLY)[NOSE],
            'vs_production': compare_methods(cases, methods, PRODUCTION),
            'subjects': cases}


def reference_precision(cases, methods):
    """Show sensitivity to label precision without changing primary cohort membership."""
    span = {i: (row['reference']['ratio_interval'][1] - row['reference']['ratio_interval'][0])
            / row['reference']['ratio'] for i, row in cases.items() if 'ratio' in row['reference']}
    return {'fractional_reference_span': span, 'nested_comparisons': {
        str(limit): compare_methods({i: cases[i] for i in span if span[i] <= limit}, methods, UV_CONTROL)
        for limit in (.10, .20, .35, .50, 1.0, 1.5, 2.0)}}


def main():
    cv2.setNumThreads(1)
    root = Path('research-data')
    assets = uv_assets(root)
    dev = read(root / 'cross-dataset-ratios.json')
    previous = read(root / 'regional-shrinkage-results.json')
    ast = previous['ast_face']
    folds = read(root / 'ratio-comparison-exact/results.json')['folds']
    by_subject = {i: model for fold, model in zip(folds, ast['fold_settings'][ROBUST], strict=True) for i in fold}
    artifacts = root / 'dense-benchmark/uvfacefusion'
    ast_rows = read(root / 'regional-view-reliability-ast.json')['AST-Face']['subjects']
    hashes = frozen_hashes(artifacts / 'all')
    calibration = dev['ast_face']['per_subject'][UV_CONTROL]
    predictions, truth = [], []
    for position, i in enumerate(ast['subjects']):
        source = ast_rows[str(i)]
        uv, change, _ = uv_components(artifacts / 'all', assets[3], i, source, hashes[i])
        result, _ = decompose(uv, change, calibration[position], by_subject[i])
        np.testing.assert_allclose(result[GEOMETRY_ONLY], ast['predictions'][GEOMETRY_ONLY][position], rtol=1e-9)
        predictions.append(result)
        truth.append(source['reference'][2])
    report = {'ast': {'subjects': ast['subjects'], 'comparisons': {
        method: compare(np.array([row[method] for row in predictions]), np.asarray(calibration), np.asarray(truth))
        for method in predictions[0]}}}
    data = read(root / 'regional-view-reliability-external.json')
    native, pan, errors = {}, {}, {}
    native_reference = read(root / 'native-multiface-all-frozen-results.json')['subjects']
    pan_reference = read(root / 'pan-shot/shrinkage-results.json')['subjects']
    for name in (*HELDOUT_CAPTURES.values(), 'pan-shot'):
        run = artifacts / f'{name}-all'
        frozen = frozen_hashes(run)
        for i, row in data[name]['subjects'].items():
            uv, change, _ = uv_components(run, assets[3], int(i), row, frozen[int(i)])
            result, widths = decompose(uv, change, row['ratios'][CONTROL], ast['external_model'][ROBUST])
            np.testing.assert_allclose(result[GEOMETRY_ONLY],
                                       previous['external'][name]['subjects'][i]['ratios'][GEOMETRY_ONLY], rtol=1e-8)
            if name == 'pan-shot':
                pan[i] = {'reference': pan_reference[i]['reference'],
                          'predictions': {**pan_reference[i]['predictions'], **result}}
            else:
                cohort, = [key for key, value in HELDOUT_CAPTURES.items() if value == name]
                native[i] = {'reference': native_reference[i]['reference'],
                             'predictions': {**native_reference[i]['predictions'], **result}}
                registration = dev[cohort][i].get('metric_registration')
                if registration:
                    scale = registration['mm_per_mesh_unit']
                    errors[i] = {method: (value * scale - row['reference'][:2]).tolist()
                                 for method, value in widths.items()}
    report.update(native_multiface={'comparisons': compare_methods(native, predictions[0], UV_CONTROL),
                                    'signed_component_errors_mm': errors},
                  pan_shot={'comparisons': compare_methods(pan, predictions[0], UV_CONTROL)})
    detector = CropEnsembleEyeDetector(FaceLandmarks(root / 'rtmpose-wflw.onnx'))
    extra = {}
    for name in (*EXTRA_MULTIFACE, *EXTRA_PAN):
        capture = root / name
        filename = 'visibility-results.json' if name == 'multiface-fresh-v2' else 'shrinkage-results.json'
        rows = read(capture / filename)['subjects']
        if name == 'multiface-fresh-v2':
            for i, row in rows.items():
                baseline = native_reference[i]
                if row['photo_sha256'] != baseline['photo_sha256']:
                    raise ValueError(f'Different frozen v2 inputs for {i}')
                row['predictions'][GEOMETRY_ONLY] = baseline['predictions'][GEOMETRY_ONLY]
        extra[name] = score_additional(root, assets, detector, ast['external_model'][ROBUST], capture,
                                       rows, name in EXTRA_MULTIFACE)
        for i, row in extra[name].items():
            if 'signed_component_errors_mm' in row:
                errors[i] = row['signed_component_errors_mm']
        include_production(capture, extra[name])
        print(f'Reproduced frozen component corrections for {name}', flush=True)
    for name in (*HELDOUT_CAPTURES.values(), 'pan-shot'):
        include_production(root / name, pan if name == 'pan-shot' else native)
    methods = (*predictions[0], APP)
    for name, old, names in (('multiface', native, EXTRA_MULTIFACE), ('pan_shot', pan, EXTRA_PAN)):
        fresh = {}
        for key in names:
            if fresh.keys() & extra[key].keys() or old.keys() & extra[key].keys():
                raise ValueError(f'Duplicate subjects in {key}')
            fresh.update(extra[key])
        report[f'{name}_additional'] = summary(fresh, methods)
        report[f'{name}_pooled'] = summary({**old, **fresh}, methods)
        report[f'{name}_pooled']['reference_precision_sensitivity'] = reference_precision({**old, **fresh}, methods)
    report['multiface_pooled']['signed_component_errors_mm'] = errors
    uniform = {}
    for name in (*HELDOUT_CAPTURES.values(), *EXTRA_MULTIFACE):
        for i, _, _, reference in heldout_cases(root / name, minimum_tolerance_px=4):
            key = str(i)
            row = report['multiface_pooled']['subjects'][key]
            np.testing.assert_allclose(reference['measurements'][2], row['reference']['ratio'], rtol=1e-9)
            if row['reference']['identity'] != reference['identity']:
                raise ValueError(f'Different reference identity for {name}/{i}')
            uniform[key] = {**row, 'reference': {**row['reference'],
                                                'ratio_interval': reference['leave_one_camera_out_ratio_range']}}
    report['multiface_pooled']['uniform_four_pixel_sensitivity'] = {
        'comparisons': compare_methods(uniform, methods, UV_CONTROL),
        'nose_vs_both': compare_methods(uniform, [NOSE], GEOMETRY_ONLY)[NOSE],
        **reference_precision(uniform, methods)}
    (root / 'regional-component-ablation.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, cohort in report.items():
        print(name, {method: round(row['method']['mape'], 3) for method, row in cohort['comparisons'].items()})


if __name__ == '__main__':
    main()
