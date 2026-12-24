"""Compare fixed nose and eye observation geometry weights on frozen photos."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from ast_label_sensitivity import reference_definitions
from dense_ply_io import read_ply
from ratio_eye_width import fit_eye_width
from ratio_rtmpose import FaceLandmarks
from ratio_uv_anchors import estimate_uv_cameras, refine_uv_anchors, uv_observations
from ratio_view_reliability import eye_width_reliability, nose_view_reliability
from score_cross_dataset_ratios import CALIBRATED, HELDOUT_CAPTURES, UV_BASE, uv_assets
from score_dense_benchmark import calibrate_in_training_folds, measure
from score_eye_width import CropEnsembleEyeDetector, estimate_case, face_bounds, frozen_hashes
from score_panshot_benchmark import REGIONAL
from score_regional_ratio import EYES, methods as original_regional_methods
from score_view_subsets import paired, read


CONTROL = 'Calibrated UVFaceFusion'
NASAL_SUPPORT = 'Independent nasal support'
NOSE = 'Nasal visibility and incidence'
EYES_WEIGHTED = 'Eye width observability'
BOTH = 'Both regional weights'


def fit_case(capture, run, i, hashes, assets, detector, cached):
    _, faces, uv, anchors, camera_ids, _ = assets
    folder = run / 'subjects' / str(i)
    mesh, topology = read_ply(folder / 'result.ply')
    if not np.array_equal(faces, topology):
        raise ValueError(f'Unexpected mesh topology at {folder}')
    paths = [capture / str(i) / f'{v}.png' for v in range(len(hashes))]
    if [sha256(p.read_bytes()).hexdigest() for p in paths] != hashes:
        raise ValueError(f'Photo hashes changed: {folder}')
    frames = [cv2.imread(str(path)) for path in paths]
    sizes = [f.shape[1::-1] for f in frames]
    _, initial = measure(mesh, anchors)
    pixels, sigma = uv_observations(folder, np.vstack((uv[camera_ids], [a['uv'] for a in anchors])), sizes)
    cv2.setRNGSeed(2718 + i)
    nasal_cameras, _ = estimate_uv_cameras(mesh[camera_ids], pixels[:, :-4], sizes)
    pixel_targets, target_sigma = pixels[:, -4:], sigma[:, -4:]
    regular, support = refine_uv_anchors(initial, nasal_cameras, pixel_targets, target_sigma, True)
    nose_weights = nose_view_reliability(mesh, faces, nasal_cameras, anchors, initial)
    weighted, visible_support = refine_uv_anchors(initial, nasal_cameras, pixel_targets, target_sigma, True, nose_weights)
    # Match the original nasal fallback when the UV correspondences cannot fit all four anchors.
    frozen = np.linalg.norm(initial[0] - initial[1])
    ordinary_nose = np.linalg.norm(regular[0] - regular[1]) if min(support) >= 2 else frozen
    for v in (0, 1):
        if visible_support[v] < 2:
            weighted[v] = regular[v]
    baseline_nose = np.sqrt(frozen * ordinary_nose)
    independent_nose = np.sqrt(frozen * np.linalg.norm(regular[0] - regular[1]))
    weighted_nose = np.sqrt(frozen * np.linalg.norm(weighted[0] - weighted[1]))
    eye_case = cached or estimate_case(capture, run, i, hashes, assets, detector, texture_cameras='spread')
    if eye_case['photo_sha256'] != hashes:
        raise ValueError('Camera solution came from different photos')
    eye_cameras = np.asarray(eye_case['projections'])
    if 'detector_sigma_px' in eye_case:
        observed = np.asarray(eye_case['detector_pixels']), np.asarray(eye_case['detector_sigma_px'])
    else:
        observed = detector.observations(frames, face_bounds(folder, sizes))
        np.testing.assert_allclose(observed[0], eye_case['detector_pixels'], rtol=0, atol=1e-9)
    error = eye_case['registration']['camera_median_residual_px']
    eye_weights = eye_width_reliability(eye_cameras, initial[2:])
    fits, _ = fit_eye_width(mesh, faces, eye_cameras, initial[2:], *observed,
                            camera_error=error, reliability=eye_weights)
    weighted_eye = np.linalg.norm(np.diff(fits[EYES]['points'], axis=0))
    baseline_eye = eye_case['estimates'][EYES][1]
    widths = {REGIONAL: [baseline_nose, baseline_eye], NASAL_SUPPORT: [independent_nose, baseline_eye],
              NOSE: [weighted_nose, baseline_eye],
              EYES_WEIGHTED: [baseline_nose, weighted_eye], BOTH: [weighted_nose, weighted_eye]}
    return {'widths_mesh_units': widths, 'ratios': {name: float(n / e) for name, (n, e) in widths.items()},
            'nose_weights': nose_weights[:, :2].tolist(), 'uv_support': [support, visible_support],
            'eye_weights': eye_weights.tolist(), 'photo_sha256': hashes}


def external_cases(data, cross, eye_cases, regional):
    cohorts = {**HELDOUT_CAPTURES, 'stirling_public': 'stirling-public',
               'cafca_synthetic': 'cafca-sample', 'multiface_pilot': 'multiface-pilot'}
    for cohort, name in cohorts.items():
        run = data / 'dense-benchmark/uvfacefusion' / f'{name}-all'
        for i, eye in sorted(eye_cases[cohort].items()):
            reference = cross[cohort][i]
            yield name, run, int(i), reference['reference']['measurements'], reference['ratio_results'][UV_BASE + CALIBRATED]['ratio'], (
                regional[cohort][i]['methods'][REGIONAL]['ratio']), reference.get('metric_registration', {}).get(
                'mm_per_mesh_unit'), eye['modes']['estimated camera with spread anchors']
    for name in ('multiface-low-resolution', 'pan-shot', 'pan-shot-face-crops', '4dmaja-real'):
        run = data / 'dense-benchmark/uvfacefusion' / f'{name}-all'
        for key, row in read(data / name / 'ratio-results.json')['subjects'].items():
            if 'ratio' in row['reference'] and REGIONAL in row['predictions']:
                yield name, run, int(key), [None, None, row['reference']['ratio']], row['predictions'][UV_BASE + CALIBRATED], (
                    row['predictions'][REGIONAL]), None, None


def score(cases, truth, folds=None, independent=True):
    predictions = {name: {i: row['ratios'][name] for i, row in cases.items()}
                   for name in (CONTROL, REGIONAL, NASAL_SUPPORT, NOSE, EYES_WEIGHTED, BOTH)}
    result = {name: {'vs_regional': paired(values, predictions[REGIONAL], truth, independent),
                     'vs_calibrated_uv': paired(values, predictions[CONTROL], truth, independent)}
              for name, values in predictions.items()}
    if folds is not None:
        ids = sorted(cases)
        for name in (REGIONAL, NASAL_SUPPORT, NOSE, EYES_WEIGHTED, BOTH):
            calibrated = dict(zip(ids, calibrate_in_training_folds(predictions[name], truth, ids, folds), strict=True))
            result[name]['fold_calibrated_vs_uv'] = paired(calibrated, predictions[CONTROL], truth)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('ast', 'external'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = Path('research-data')
    cross = read(data / 'cross-dataset-ratios.json')
    baseline = read(data / 'regional-ratio-benchmark.json')
    assets = uv_assets(data)
    detector = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))
    mode = args.phase
    eyes = read(data / f'eye-width-spread-anchors-ensemble-crops-{mode}.json')
    if mode == 'ast':
        labels, crest, normalized_eye, _ = reference_definitions(data)
        folds = read(data / 'ratio-comparison-exact/results.json')['folds']
        run = data / 'dense-benchmark/uvfacefusion/all'
        control = dict(zip(cross['ast_face']['subjects'], cross['ast_face']['per_subject'][UV_BASE + CALIBRATED],
                           strict=True))
        tasks = []
        for i in cross['ast_face']['subjects']:
            eye = eyes['cases'][str(i)]
            regional_control = original_regional_methods(eye, cross['ast_face']['diagnostics'][str(i)])[REGIONAL][2]
            tasks.append(('AST-Face', run, i, [None, None, labels[i]], control[i], regional_control, None, eye))
    else:
        tasks = list(external_cases(data, cross, eyes['cohorts'], baseline['external']))
    frozen = {run: frozen_hashes(run) for run in {task[1] for task in tasks}}

    def execute(task):
        name, run, i, reference, control, original, scale, eye = task
        capture = data / ('ratio-original-frames' if name == 'AST-Face' else f'{name}/captures')
        case = fit_case(capture, run, i, frozen[run][i], assets, detector, eye)
        if original is not None and not np.isclose(case['ratios'][REGIONAL], original, atol=1e-10, rtol=1e-8):
            raise ValueError(f'Regional comparator changed for {name}/{i}')
        case['ratios'][CONTROL] = control
        case['reference'] = reference
        if scale is not None:
            case['absolute_width_errors_mm'] = {method: (np.abs(np.asarray(widths) * scale - reference[:2])).tolist()
                                               for method, widths in case['widths_mesh_units'].items()}
        return name, i, case

    cases = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (name, i, case) in enumerate(pool.map(execute, tasks), 1):
            cases.setdefault(name, {})[i] = case
            if index % 8 == 0 or index == len(tasks):
                print(f'{mode}: {index}/{len(tasks)} completed', flush=True)
    results = {name: {'subjects': rows, 'study': score(rows, {i: row['reference'][2] for i, row in rows.items()},
                                                       folds if mode == 'ast' else None, name != 'stirling-public')}
               for name, rows in cases.items()}
    if mode == 'ast':
        results['reference_sensitivity'] = {key: score(cases['AST-Face'], truth)
                                            for key, truth in (('alar_crest', crest), ('normalized_eye', normalized_eye))}
    (data / f'regional-view-reliability-{mode}.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
