"""Evaluate the locked quarter-correction on a newly staged capture cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import CALIBRATED, UV_BASE, heldout_metric_results, uv_assets
from score_eye_width import CropEnsembleEyeDetector, estimate_case, frozen_hashes
from score_multiface_low_resolution import APP
from score_panshot_benchmark import REGIONAL, compare_methods
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST, predict, uv_components
from score_regional_ratio import EYES
from score_view_subsets import paired, read


UV_CONTROL = UV_BASE + CALIBRATED


def frozen_plan(capture):
    source = capture.parent / 'regional-shrinkage-results.json'
    manifest = capture / 'input-manifest.json'
    trained = read(source)['ast_face']['external_model'][ROBUST]
    if trained['blend'] != [.25, .25]:
        raise ValueError('The stored model differs from the selected quarter-correction')
    return {'input_sha256': sha256(manifest.read_bytes()).hexdigest(),
            'development_artifact_sha256': sha256(source.read_bytes()).hexdigest(),
            'quarter_correction': trained}


def verify_narrow(data, capture, rows):
    manifest = read(capture / 'input-manifest.json')
    parent = data / manifest['parent_capture']
    original = parent / 'input-manifest.json'
    if sha256(original.read_bytes()).hexdigest() != manifest['parent_manifest_sha256']:
        raise ValueError('A wide capture manifest changed')
    if (parent / 'reference-marks.json').read_bytes() != (capture / 'reference-marks.json').read_bytes():
        raise ValueError('Reference marks changed between camera configurations')
    for current, wide in zip(manifest['rows'], read(original)['rows'], strict=True):
        if (current['identity'] != wide['identity'] or current['photos'][0] != wide['photos'][0] or
                current['annotation_photos'] != wide['annotation_photos']):
            raise ValueError('Narrow views do not preserve the frontal input and reference cameras')
    previous = read(data / 'regional-shrinkage-results.json')['external'][parent.name]['subjects']
    truth = {i: row['reference']['ratio'] for i, row in rows.items()}
    methods = {UV_CONTROL: 'Calibrated UVFaceFusion', ROBUST: ROBUST, GEOMETRY_ONLY: GEOMETRY_ONLY, REGIONAL: REGIONAL}
    result = {}
    for method, old_key in methods.items():
        old = {int(i): row['ratios'][old_key] for i, row in previous.items()}
        new = {i: row['predictions'][method] for i, row in rows.items() if method in row['predictions']}
        result[method] = paired(new, old, truth)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    capture = args.capture
    data = capture.parent
    lock = capture / 'shrinkage-protocol.json'
    plan = frozen_plan(capture)
    if args.freeze:
        if lock.exists() and read(lock) != plan:
            raise ValueError('The validation protocol is already frozen with different inputs')
        lock.write_text(json.dumps(plan, indent=2) + '\n')
        return
    if read(lock) != plan:
        raise ValueError('Capture or model changed after the validation protocol was frozen')
    report = read(capture / 'visibility-results.json')
    rows = {int(i): row for i, row in report['subjects'].items()}
    run = data / 'dense-benchmark/uvfacefusion' / f'{capture.name}-all'
    hashes = frozen_hashes(run)
    assets = uv_assets(data)
    detector = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))
    model = plan['quarter_correction']
    registrations = {}
    if all('widths_mm' in row['reference'] for row in rows.values()):
        registrations = {i: {'reference': row['reference'], 'native_widths_mm': {}, 'camera_diagnostics': {}}
                         for i, row in rows.items()}
        heldout_metric_results(capture, run, registrations, assets)

    def evaluate(i):
        row = rows[i]
        stored = row['predictions']
        if REGIONAL not in stored:
            return
        if row['photo_sha256'] != hashes[i]:
            raise ValueError(f'Photo provenance differs for {capture.name}/{i}')
        eyes = estimate_case(capture / 'captures', run, i, hashes[i], assets, detector, texture_cameras='spread')
        eye_width = eyes['estimates'][EYES][1]
        # The frozen comparator already applies its defined nose fallback when
        # the local nasal solver has insufficient observations. Use that width.
        case = {'photo_sha256': hashes[i], 'ratios': {REGIONAL: stored[REGIONAL]},
                'widths_mesh_units': {REGIONAL: [stored[REGIONAL] * eye_width, eye_width]}}
        uv, change, raw_uv = uv_components(run, assets[3], i, case, hashes[i])
        geometry, calibrated = predict(uv[None], change[None], model)
        stored[ROBUST] = float(calibrated[0])
        stored[GEOMETRY_ONLY] = float(geometry[0, 0] / geometry[0, 1] * stored[UV_CONTROL] / raw_uv)
        registration = registrations.get(i, {}).get('metric_registration')
        if registration is not None:
            error = np.abs(geometry[0] * registration['mm_per_mesh_unit'] - row['reference']['widths_mm']).tolist()
            row['absolute_width_errors_mm'][ROBUST] = error
            row['absolute_width_errors_mm'][GEOMETRY_ONLY] = error

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(evaluate, rows))
    methods = sorted({method for row in rows.values() for method in row['predictions']})
    results = {base: compare_methods(rows, methods, base) for base in (UV_CONTROL, APP, REGIONAL)}
    outcome = {'capture': capture.name, 'model': plan, 'comparisons': results, 'subjects': rows}
    if capture.name == 'multiface-v2-narrow':
        outcome['narrow_vs_wide'] = verify_narrow(data, capture, rows)
    (capture / 'shrinkage-results.json').write_text(json.dumps(outcome, indent=2) + '\n')
    for method, entry in results[UV_CONTROL].items():
        print(method, len(entry['matched_subjects']), round(entry['method']['mape'], 3))


if __name__ == '__main__':
    main()
