"""Fit regional mesh corrections on AST folds and replay them unchanged on external cohorts."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np

from ast_label_sensitivity import reference_definitions
from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import (
    CALIBRATED, HELDOUT_CAPTURES, UV_BASE, heldout_metric_results, ratio_reference_sensitivity, uv_assets,
)
from score_dense_benchmark import compare, measure
from score_eye_width import CropEnsembleEyeDetector, frozen_hashes
from score_panshot_benchmark import REGIONAL
from score_view_reliability import CONTROL, fit_case
from score_view_subsets import read


FIXED = 'Fixed regional blend + calibration'
LEARNED = 'Training-fold regional blend'
LIMITED = 'Training-fold regional blend with bounded corrections'
ROBUST = 'Reference-sensitive training-fold blend'
SCALE_ONLY = 'New calibration without regional correction'
GEOMETRY_ONLY = 'Regional correction with original UV calibration'
NAMES = (FIXED, LEARNED, LIMITED, ROBUST)
EVALUATED = (*NAMES, SCALE_ONLY, GEOMETRY_ONLY)
GRID = np.array(list(product((0., .25, .5, .75, 1.), repeat=2)))


def predict(uv_widths, regional_change, parameters):
    changes = np.clip(regional_change, -np.array(parameters['cap']), np.array(parameters['cap']))
    widths = uv_widths * np.exp(changes * parameters['blend'])
    return widths, (widths[:, 0] / widths[:, 1]) * parameters['ratio_scale']


def learn(uv, change, references, method):
    candidates = np.array([[.5, 1.]]) if method == FIXED else GRID
    cap = np.quantile(abs(change), .90, axis=0) if method == LIMITED else [1., 1.]
    changes = np.clip(change, -np.array(cap), np.array(cap))
    ratio = uv[:, 0] / uv[:, 1]
    regional_ratio = ratio[:, None] * np.exp(np.column_stack((changes[:, 0], -changes[:, 1])) @ candidates.T)
    scales = np.exp(np.median(np.log(references[:, :1] / regional_ratio), axis=0))
    primary = np.mean(abs(regional_ratio * scales / references[:, :1] - 1), axis=0)
    if method == ROBUST:
        # Measure regret on each anatomical reading relative to calibrated UV
        # trained on the original reference. Alternative references stay auxiliary.
        ordinary_uv = ratio * np.exp(np.median(np.log(references[:, 0] / ratio)))
        baseline = np.mean(abs(ordinary_uv[:, None] / references - 1), axis=0)
        errors = np.mean(abs((regional_ratio * scales)[:, :, None] / references[:, None, :] - 1), axis=0)
        objective = (errors - baseline).max(axis=1)
    else:
        objective = primary
    winner = np.lexsort((candidates.sum(axis=1), np.round(primary, 10), np.round(objective, 10)))[0]
    return {'blend': candidates[winner].tolist(), 'cap': np.asarray(cap).tolist(), 'ratio_scale': float(scales[winner])}


def uv_components(uv_run, anchors, subject, case, expected):
    if case['photo_sha256'] != expected:
        raise ValueError(f'Fit and original mesh used different photographs in {uv_run}/{subject}')
    mesh, _ = read_ply(uv_run / 'subjects' / str(subject) / 'result.ply')
    ratio, points = measure(mesh, anchors)
    widths = np.linalg.norm(points[[1, 3]] - points[[0, 2]], axis=1)
    adjusted = np.array(case['widths_mesh_units'][REGIONAL])
    np.testing.assert_allclose(adjusted[0] / adjusted[1], case['ratios'][REGIONAL], rtol=1e-9)
    # The regional nose estimate is the equal log blend. Undo that blend to
    # recover the local UV width so a blend of .5 and 1 exactly reproduces it.
    delta = np.log(adjusted / widths) * [2., 1.]
    return widths, delta, ratio


def score_ast(data, assets, cross):
    run = data / 'dense-benchmark/uvfacefusion/all'
    frozen = frozen_hashes(run)
    cases = read(data / 'regional-view-reliability-ast.json')['AST-Face']['subjects']
    development = cross['ast_face']
    ids = development['subjects']
    arrays = [uv_components(run, assets[3], i, cases[str(i)], frozen[i]) for i in ids]
    uv, change = (np.array([row[index] for row in arrays]) for index in (0, 1))
    refs = reference_definitions(data)[:3]
    truth = np.array([[ref[i] for ref in refs] for i in ids])
    folds = read(data / 'ratio-comparison-exact/results.json')['folds']
    control = np.array(development['per_subject'][UV_BASE + CALIBRATED])
    predictions = {name: np.full(len(ids), np.nan) for name in EVALUATED}
    settings = {name: [] for name in NAMES}
    folds_seen = np.zeros(len(ids), dtype=int)
    for fold in folds:
        test = np.isin(ids, fold)
        folds_seen += test
        for name in NAMES:
            model = learn(uv[~test], change[~test], truth[~test], name)
            predictions[name][test] = predict(uv[test], change[test], model)[1]
            settings[name].append(model)
        ratio = uv[test, 0] / uv[test, 1]
        robust = settings[ROBUST][-1]
        predictions[SCALE_ONLY][test] = ratio * robust['ratio_scale']
        correction = predictions[ROBUST][test] / (ratio * robust['ratio_scale'])
        predictions[GEOMETRY_ONLY][test] = control[test] * correction
    if not np.all(folds_seen == 1):
        raise ValueError('Outer folds do not partition the scored subjects')
    final = {name: learn(uv, change, truth, name) for name in NAMES}
    columns = ('registered reference', 'released alar crest', 'alternate eye normalization')
    scores = {name: {label: compare(values, control, truth[:, j]) for j, label in enumerate(columns)}
              for name, values in predictions.items()}
    return {'metrics': scores, 'subjects': ids, 'fold_settings': settings,
            'external_model': final, 'predictions': {name: values.tolist() for name, values in predictions.items()}}


def supplemental(data, assets):
    detector = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))
    captures = {'pan-shot-fresh': 'visibility-results.json', 'multiface-fresh-v2': 'visibility-results.json',
                'multiface-four-views': 'ratio-results.json'}
    for name, filename in captures.items():
        capture = data / name
        run = data / 'dense-benchmark/uvfacefusion' / f'{name}-all'
        old = read(capture / filename)['subjects']
        cases = {int(i): r for i, r in old.items() if 'ratio' in r['reference'] and REGIONAL in r['predictions']}
        hashes = frozen_hashes(run)

        def refit(i):
            row = cases[i]
            expected = row.get('photo_sha256')
            if expected is None:
                manifest_row, = [entry for entry in read(capture / 'input-manifest.json')['rows'] if entry['subject'] == i]
                expected = [photo['sha256'] for photo in manifest_row['photos']]
            if expected != hashes[i]:
                raise ValueError(f'Photo hashes differ for {name}/{i}')
            fit = fit_case(capture / 'captures', run, i, hashes[i], assets, detector, None)
            np.testing.assert_allclose(fit['ratios'][REGIONAL], row['predictions'][REGIONAL], rtol=1e-9)
            fit['ratios'][CONTROL] = row['predictions'][UV_BASE + CALIBRATED]
            fit['reference'] = row['reference'].get('widths_mm', [None, None]) + [row['reference']['ratio']]
            return str(i), fit

        with ThreadPoolExecutor(max_workers=4) as pool:
            reconstructed = dict(pool.map(refit, cases))
        yield name, {'subjects': reconstructed}
    name = 'pixelface-public'
    capture = data / name
    run = data / 'dense-benchmark/uvfacefusion' / f'{name}-all'
    report = read(capture / 'ratio-results.json')
    hashes = frozen_hashes(run)[0]
    if hashes != report['photo_sha256']:
        raise ValueError('Pixel-Face predictions used different photos')
    fit = fit_case(capture / 'captures', run, 0, hashes, assets, detector, None)
    np.testing.assert_allclose(fit['ratios'][REGIONAL], report['ratio_predictions'][REGIONAL], rtol=1e-8)
    fit['ratios'][CONTROL] = report['ratio_predictions']['UVFaceFusion + frozen AST calibration']
    reference = report['references_native_units']
    fit['reference'] = reference['visually marked lateral ala and released eye points']
    fit['alternate_reference'] = reference['released near-alar and inner-eye points (indices 82,83,55,58)']
    yield name, {'subjects': {'0': fit}}


def score_external(data, assets, cross, models):
    sources = read(data / 'regional-view-reliability-external.json')
    sources.update(supplemental(data, assets))
    scales = {
        name: {i: row['metric_registration']['mm_per_mesh_unit'] for i, row in cross[cohort].items()
               if 'metric_registration' in row}
        for cohort, name in HELDOUT_CAPTURES.items()
    }
    v2 = data / 'multiface-fresh-v2'
    v2_rows = read(v2 / 'visibility-results.json')['subjects']
    v2_refs = {int(i): {'reference': {'measurements': row['reference']['measurements']},
                        'native_widths_mm': {}, 'camera_diagnostics': {}} for i, row in v2_rows.items()}
    uv = data / 'dense-benchmark/uvfacefusion'
    heldout_metric_results(v2, uv / f'{v2.name}-all', v2_refs, assets)
    scales[v2.name] = {str(i): row['metric_registration']['mm_per_mesh_unit']
                       for i, row in v2_refs.items() if 'metric_registration' in row}
    reports = {}
    for name, source in sources.items():
        run = uv / f'{name}-all'
        hashes = frozen_hashes(run)
        out = {}
        for i, case in source['subjects'].items():
            subject = int(i)
            width, change, _ = uv_components(run, assets[3], subject, case, hashes[subject])
            prediction = {method: predict(width[None], change[None], model) for method, model in models.items()}
            ratios = {CONTROL: case['ratios'][CONTROL], REGIONAL: case['ratios'][REGIONAL],
                      **{method: float(values[1][0]) for method, values in prediction.items()}}
            ratios[SCALE_ONLY] = float(width[0] / width[1] * models[ROBUST]['ratio_scale'])
            ratios[GEOMETRY_ONLY] = float(ratios[ROBUST] * ratios[CONTROL] / ratios[SCALE_ONLY])
            result = {'photo_sha256': hashes[subject], 'reference': case['reference'], 'ratios': ratios}
            if 'alternate_reference' in case:
                result['alternate_reference'] = case['alternate_reference']
            if i in scales.get(name, {}):
                components = {CONTROL: width, REGIONAL: np.array(case['widths_mesh_units'][REGIONAL]),
                              **{method: values[0][0] for method, values in prediction.items()}}
                components.update({SCALE_ONLY: width, GEOMETRY_ONLY: components[ROBUST]})
                result['absolute_width_errors_mm'] = {
                    method: np.abs(value * scales[name][i] - case['reference'][:2]).tolist()
                    for method, value in components.items()}
            out[i] = result
        reports[name] = out
    return reports


def summarize(rows, independent):
    truth = np.array([row['reference'][2] for row in rows.values()])
    control = np.array([row['ratios'][CONTROL] for row in rows.values()])
    summary = {}
    for method in (CONTROL, REGIONAL, *EVALUATED):
        values = np.array([row['ratios'][method] for row in rows.values()])
        outcome = compare(values, control, truth)
        if not independent or len(rows) == 1:
            outcome.pop('mape_difference_ci95_pp')
        widths = [row['absolute_width_errors_mm'][method] for row in rows.values()
                  if 'absolute_width_errors_mm' in row]
        if widths:
            outcome['width_mae_mm_before_ratio_calibration'] = np.mean(widths, axis=0).tolist()
        summary[method] = outcome
    return summary


def sensitivity(data, external, cross):
    bounds = {name: {i: row['reference']['leave_one_camera_out_ratio_range'] for i, row in cross[cohort].items()}
              for cohort, name in HELDOUT_CAPTURES.items()}
    bounds['native_multiface_v1'] = {i: interval for group in bounds.values() for i, interval in group.items()}
    for capture in ('multiface-low-resolution', 'multiface-four-views', 'pan-shot', 'pan-shot-face-crops', '4dmaja-real',
                    'multiface-fresh-v2', 'pan-shot-fresh'):
        filename = 'visibility-results.json' if capture in ('multiface-fresh-v2', 'pan-shot-fresh') else 'ratio-results.json'
        old = read(data / capture / filename)['subjects']
        bounds[capture] = {i: row['reference']['ratio_interval'] for i, row in old.items()
                           if 'ratio_interval' in row['reference']}
    result = {}
    for name, intervals in bounds.items():
        inputs = {i: {'reference': {'ratio': case['reference'][2], 'interval': intervals[i]},
                      'ratio_results': {method: {'ratio': value} for method, value in case['ratios'].items()}}
                  for i, case in external[name].items()}
        result[name] = ratio_reference_sensitivity(
            inputs, [(base, method) for base in (CONTROL, REGIONAL) for method in EVALUATED], 'interval')
    return result


def main():
    data = Path('research-data')
    cv2.setNumThreads(1)
    assets = uv_assets(data)
    cross = read(data / 'cross-dataset-ratios.json')
    ast = score_ast(data, assets, cross)
    external = score_external(data, assets, cross, ast['external_model'])
    native = {i: row for name in HELDOUT_CAPTURES.values() for i, row in external[name].items()}
    external['native_multiface_v1'] = native
    folds = {name: {'subjects': rows, 'metrics': summarize(rows, name != 'stirling-public')}
             for name, rows in external.items()}
    pixel = external['pixelface-public']['0']
    folds['pixelface-public']['metrics_alternate_reference'] = summarize(
        {'0': dict(pixel, reference=pixel['alternate_reference'])}, independent=False)
    report = {'ast_face': ast, 'external': folds, 'reference_sensitivity': sensitivity(data, external, cross)}
    (data / 'regional-shrinkage-results.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Frozen training choices', ast['external_model'])
    for name, row in folds.items():
        print(name, len(row['subjects']), [round(row['metrics'][m]['method']['mape'], 3)
                                           for m in (CONTROL, REGIONAL, *NAMES)])


if __name__ == '__main__':
    main()
