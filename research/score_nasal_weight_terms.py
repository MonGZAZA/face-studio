"""Isolate visibility and incidence in the weighted nasal fit without re-running the eye detector."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from dense_ply_io import read_ply
from ratio_uv_anchors import estimate_uv_cameras, refine_uv_anchors, uv_observations
from ratio_view_reliability import nose_view_terms
from score_cross_dataset_ratios import HELDOUT_CAPTURES, uv_assets
from score_dense_benchmark import calibrate_in_training_folds, measure
from score_panshot_benchmark import REGIONAL
from score_view_reliability import CONTROL, NOSE
from score_view_subsets import paired, read


VISIBILITY = 'Hard visibility only'
INCIDENCE = 'Incidence only'
SOFT = 'Incidence with soft visibility'


def fit(case, capture, run, i, assets):
    _, faces, uv, anchors, camera_ids, _ = assets
    root = run / 'subjects' / str(i)
    mesh, topology = read_ply(root / 'result.ply')
    if not np.array_equal(faces, topology):
        raise ValueError(f'Mesh topology changed at {root}')
    sizes = []
    for j, digest in enumerate(case['photo_sha256']):
        path = capture / str(i) / f'{j}.png'
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Photo changed: {path}')
        with Image.open(path) as photo:
            sizes.append(photo.size)
    _, initial = measure(mesh, anchors)
    pixels, sigma = uv_observations(root, np.vstack((uv[camera_ids], [a['uv'] for a in anchors])), sizes)
    cv2.setRNGSeed(2718 + i)
    cameras, _ = estimate_uv_cameras(mesh[camera_ids], pixels[:, :-4], sizes)
    targets, target_sigma = pixels[:, -4:], sigma[:, -4:]
    refit, _ = refine_uv_anchors(initial, cameras, targets, target_sigma, True)
    visible, incidence = nose_view_terms(mesh, faces, cameras, anchors, initial)
    expected = np.array(case['nose_weights'])
    np.testing.assert_allclose(visible * incidence, expected, rtol=0, atol=1e-8)
    prior = np.linalg.norm(initial[0] - initial[1])
    eye_width = case['widths_mesh_units'][REGIONAL][1]
    tests = {VISIBILITY: visible, INCIDENCE: incidence, SOFT: incidence * np.where(visible, 1., .25)}
    values = dict(case['ratios'])
    nasal_widths = {name: widths[0] for name, widths in case['widths_mesh_units'].items()}
    for name, region_weight in tests.items():
        reliability = np.ones((len(cameras), 4))
        reliability[:, :2] = region_weight
        fitted, support = refine_uv_anchors(initial, cameras, targets, target_sigma, True, reliability)
        for j in (0, 1):
            if support[j] < 2:
                fitted[j] = refit[j]
        width = np.sqrt(prior * np.linalg.norm(fitted[0] - fitted[1]))
        values[name] = float(width / eye_width)
        nasal_widths[name] = float(width)
    return dict(case, ratios=values, nasal_widths=nasal_widths)


def summarize(rows, folds=None, independent=True):
    truth = {i: case['reference'][2] for i, case in rows.items()}
    raw = {name: {i: case['ratios'][name] for i, case in rows.items()}
           for name in (CONTROL, REGIONAL, NOSE, VISIBILITY, INCIDENCE, SOFT)}
    results = {name: {base: paired(values, raw[base], truth, independent) for base in (CONTROL, REGIONAL, NOSE)}
               for name, values in raw.items()}
    if folds:
        subjects = sorted(rows)
        for name in raw.keys() - {CONTROL}:
            calibrated = calibrate_in_training_folds(raw[name], truth, subjects, folds)
            results[name]['AST fold calibration vs UV'] = paired(dict(zip(subjects, calibrated, strict=True)), raw[CONTROL], truth)
    return results


def main():
    cv2.setNumThreads(1)
    data = Path('research-data')
    models = data / 'dense-benchmark/uvfacefusion'
    assets = uv_assets(data)
    ast = read(data / 'regional-view-reliability-ast.json')['AST-Face']
    source = dict(read(data / 'regional-view-reliability-external.json'), **{'AST-Face': ast})
    folds = read(data / 'ratio-comparison-exact/results.json')['folds']
    queue = [(name, int(i), case) for name, group in source.items() for i, case in group['subjects'].items()]

    def execute(job):
        name, subject, case = job
        if name == 'AST-Face':
            capture, run = data / 'ratio-original-frames', models / 'all'
        else:
            capture, run = data / name / 'captures', models / f'{name}-all'
        return name, subject, fit(case, capture, run, subject, assets)

    results = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, (name, i, case) in enumerate(pool.map(execute, queue), 1):
            results.setdefault(name, {})[i] = case
            if index % 16 == 0 or index == len(queue):
                print(f'Nasal ablation: {index}/{len(queue)}', flush=True)
    original = read(data / 'cross-dataset-ratios.json')
    native = {}
    for cohort, name in HELDOUT_CAPTURES.items():
        for i, row in results[name].items():
            if i in native:
                raise ValueError('Overlapping native Multiface subjects')
            scale = original[cohort][str(i)]['metric_registration']['mm_per_mesh_unit']
            row['nasal_absolute_mm'] = {key: abs(value * scale - row['reference'][0])
                                        for key, value in row['nasal_widths'].items()}
            native[i] = row
    results['Native Multiface'] = native
    report = {name: {'subjects': cases, 'metrics': summarize(cases, folds if name == 'AST-Face' else None,
                                                            name != 'stirling-public')}
              for name, cases in results.items()}
    (data / 'nasal-weight-terms.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
