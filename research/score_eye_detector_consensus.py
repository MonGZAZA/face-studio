"""Compare two eye detectors and their agreement on the frozen five-photo benchmark."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from dense_ply_io import read_ply
from ratio_eye_width import fit_eye_width
from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import HELDOUT_CAPTURES, UV_BASE, uv_assets
from score_dense_benchmark import calibrate_in_training_folds, compare, measure
from score_eye_width import CropEnsembleEyeDetector, SpigaEyeDetector, estimate_case, face_bounds, frozen_hashes
from score_frozen_shrinkage import UV_CONTROL
from score_panshot_benchmark import compare_methods
from score_regional_ablation import EXTRA_MULTIFACE, EXTRA_PAN, NOSE, PRODUCTION
from score_regional_ratio import EYES
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST
from score_view_subsets import read


SPIGA = 'SPIGA eye width'
MEAN = 'RTMPose–SPIGA mean eye observations'
AGREEMENT = 'RTMPose–SPIGA with disagreement weighting'
DENSE_EYE = 'RealDenseFace eye observations'
DENSE_NOSE = 'RealDenseFace nasal observations'
DENSE_BOTH = 'RealDenseFace nose and eye observations'


def fit_dense(prior, frames, bounds, mesh, faces, cameras, anchors, camera_error):
    pixels, sigma = prior.observe(frames, bounds)
    widths = []
    for section in (slice(0, 2), slice(2, 4)):
        fitted, _ = fit_eye_width(mesh, faces, cameras, anchors[section],
                                  pixels[:, section], sigma[:, section], camera_error=camera_error)
        widths.append(float(np.linalg.norm(np.diff(fitted[EYES]['points'], axis=0))))
    return np.asarray(widths), pixels


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def fit_pair(mesh, faces, cameras, points, camera_error, rtm, spiga):
    rtm_center, rtm_sigma = rtm
    spiga_center, spiga_sigma = spiga
    center = (rtm_center + spiga_center) / 2
    base_scale = np.hypot(rtm_sigma, spiga_sigma) / np.sqrt(2)
    displacement = (rtm_center - spiga_center) / 2
    # The detectors share a training convention. Do not assume independent errors.
    conservative_scale = np.hypot(base_scale, displacement)
    variants = {SPIGA: spiga, MEAN: (center, base_scale), AGREEMENT: (center, conservative_scale)}
    widths = {}
    for name, (pixels, sigma) in variants.items():
        fits, _ = fit_eye_width(mesh, faces, cameras, points, pixels, sigma, camera_error=camera_error)
        widths[name] = float(np.linalg.norm(np.diff(fits[EYES]['points'], axis=0)))
    return widths, float(np.median(np.linalg.norm(displacement * 2, axis=-1)))


def dense_calibration_controls(data, report):
    """Compare the same fraction fits with one independently trained ratio scalar each."""
    source = read(data / 'cross-dataset-ratios.json')['ast_face']
    ids = source['subjects']
    source_uv = dict(zip(ids, source['per_subject'][UV_BASE], strict=True))
    folds = read(data / 'ratio-comparison-exact/results.json')['folds']
    ast = report['ast']['subjects']
    labels = {int(i): row['reference'] for i, row in ast.items()}
    ids = sorted(labels)
    truth = np.array([labels[i] for i in ids])
    baseline = np.array([ast[str(i)]['predictions'][UV_CONTROL] for i in ids])
    scalars, controls = {}, {}
    for method in (DENSE_EYE, DENSE_NOSE, DENSE_BOTH):
        values = {i: ast[str(i)]['predictions'][method] * source_uv[i] / baseline[k]
                  for k, i in enumerate(ids)}
        predictions = calibrate_in_training_folds(values, labels, ids, folds)
        controls[method] = compare(predictions, baseline, truth)
        scalars[method] = float(np.exp(np.median(np.log(truth / np.array([values[i] for i in ids])))))
    report['ast']['separate_training_fold_calibration_vs_uv'] = controls
    original = source['frozen_calibration_for_external'][UV_BASE]
    report['external_calibration_control_scalars'] = scalars
    for cohort in ('multiface_pooled', 'pan_shot_pooled'):
        cases = {i: {**row, 'predictions': {**row['predictions'],
                                          **{k: row['predictions'][k] * scale / original
                                             for k, scale in scalars.items()}}}
                 for i, row in report[cohort]['subjects'].items()}
        report[cohort]['separate_ast_calibration_vs_uv'] = compare_methods(cases, scalars, UV_CONTROL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true', help='Smoke-test inference on one frozen portrait')
    parser.add_argument('--realdenseface', action='store_true', help='Use the dense-prior landmark ablation')
    parser.add_argument('--dense-calibration-only', action='store_true', help='Score a separate scalar for saved dense fits')
    args = parser.parse_args()
    data = Path('research-data')
    if args.dense_calibration_only:
        path = data / 'realdenseface-landmark-results.json'
        report = read(path)
        dense_calibration_controls(data, report)
        path.write_text(json.dumps(report, indent=2) + '\n')
        return
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assets = uv_assets(data)
    rtm_weight, spiga_weight = (data / file for file in ('rtmpose-wflw.onnx', 'spiga_wflw.pt'))
    rtm_hash = digest(rtm_weight)
    rtm_record = read(data / 'eye-width-spread-anchors-ensemble-crops-ast.json')
    if rtm_hash != rtm_record['detector_sha256']:
        raise ValueError('Unexpected RTMPose checkpoint')
    rtm = CropEnsembleEyeDetector(FaceLandmarks(rtm_weight))
    if args.realdenseface:
        from ratio_realdenseface import ASSETS_SHA256, REVISION, WEIGHTS_SHA256, DenseLandmarkPrior
        dense = DenseLandmarkPrior(data)
        identity = {'RTMPose': rtm_hash, 'RealDenseFace': WEIGHTS_SHA256, 'dense_prior_assets': ASSETS_SHA256,
                    'dense_prior_revision': REVISION}
        methods = (UV_CONTROL, GEOMETRY_ONLY, DENSE_EYE, DENSE_NOSE, DENSE_BOTH)
        output_name = 'realdenseface-landmark-results.json'
    else:
        spiga_hash = digest(spiga_weight)
        if spiga_hash != 'e9eee56e132c269c350225059a3ccc31b278b0bf7e3d475bbd38aebba2cac5b1':
            raise ValueError('Unexpected published SPIGA checkpoint')
        spiga = CropEnsembleEyeDetector(SpigaEyeDetector(spiga_weight))
        identity = {'RTMPose': rtm_hash, 'SPIGA': spiga_hash}
        methods = (UV_CONTROL, GEOMETRY_ONLY, SPIGA, MEAN, AGREEMENT)
        output_name = 'eye-detector-consensus-results.json'
    frozen = read(data / 'eye-view-validation-results.json')
    ablation = read(data / 'regional-component-ablation.json')
    trained = read(data / 'regional-shrinkage-results.json')['ast_face']
    folds = read(data / 'ratio-comparison-exact/results.json')['folds']
    dev_models = {str(i): model for fold, model in zip(folds, trained['fold_settings'][ROBUST], strict=True)
                  for i in fold}
    runs = data / 'dense-benchmark/uvfacefusion'
    paths = {'ast': ('all', data / 'ratio-original-frames')}
    for capture in (*HELDOUT_CAPTURES.values(), *EXTRA_MULTIFACE, 'pan-shot', *EXTRA_PAN,
                    '4dmaja-real', 'stirling-public'):
        paths[capture] = (f'{capture}-all', data / capture / 'captures')

    def score_capture(name, prior, model_for):
        run_name, photos = paths[name]
        run = runs / run_name
        hashes = frozen_hashes(run)
        output = {}
        for i, row in prior.items():
            start = perf_counter()
            subject = int(i)
            model = model_for(i)
            case = estimate_case(photos, run, subject, hashes[subject], assets, rtm, texture_cameras='spread')
            initial = np.asarray(case['initial_eye_points'])
            uv_width = np.linalg.norm(initial[1] - initial[0])
            np.testing.assert_allclose(case['estimates'][EYES][1], row['validation']['fitted_width'], rtol=1e-8)
            folder = run / 'subjects' / i
            mesh, faces = read_ply(folder / 'result.ply')
            frames = [cv2.imread(str(photos / i / f'{v}.png')) for v in range(len(hashes[subject]))]
            bounds = face_bounds(folder, [frame.shape[1::-1] for frame in frames])
            projections = np.asarray(case['projections'])
            camera_error = case['registration']['camera_median_residual_px']
            observations = tuple(np.asarray(case[k]) for k in ('detector_pixels', 'detector_sigma_px'))
            estimates = dict(row['predictions'])
            region_widths = {}
            if args.realdenseface:
                _, anchors = measure(mesh, assets[3])
                fitted, pixels = fit_dense(dense, frames, bounds, mesh, faces, projections, anchors, camera_error)
                raw = np.asarray(case['estimates'][UV_BASE][:2])
                ordinary_nose = row['predictions'][NOSE] * raw[0] / row['predictions'][UV_CONTROL]
                ordinary_eye = row['predictions'][NOSE] * raw[1] / row['predictions'][GEOMETRY_ONLY]
                local = np.clip(np.log(fitted / raw), -np.asarray(model['cap']), np.asarray(model['cap']))
                d_nose, d_eye = raw * np.exp(local * np.asarray(model['blend']))
                region_widths = {UV_CONTROL: raw.tolist(), GEOMETRY_ONLY: [ordinary_nose, ordinary_eye],
                                 DENSE_EYE: [ordinary_nose, d_eye], DENSE_NOSE: [d_nose, ordinary_eye],
                                 DENSE_BOTH: [d_nose, d_eye]}
                scale = row['predictions'][UV_CONTROL] * raw[1] / raw[0]
                estimates.update({k: scale * nose / eye for k, (nose, eye) in region_widths.items()})
                adjusted = {k: widths[1] for k, widths in region_widths.items() if k not in (UV_CONTROL, GEOMETRY_ONLY)}
                separation = float(np.median(np.linalg.norm(pixels[:, 2:] - observations[0], axis=-1)))
            else:
                widths, separation = fit_pair(mesh, faces, projections, initial, camera_error,
                                              observations, spiga.observations(frames, bounds))
                adjusted = {k: float(uv_width * np.exp(model['blend'][1]
                                                       * np.clip(np.log(width / uv_width), -model['cap'][1], model['cap'][1])))
                            for k, width in widths.items()}
                estimates.update({k: row['predictions'][NOSE] * uv_width / w for k, w in adjusted.items()})
            output[i] = {'reference': row['reference'], 'predictions': {m: estimates[m] for m in methods},
                         'cross_detector_distance_px': separation, 'photo_sha256': hashes[subject],
                         'raw_eye_width_mesh_units': uv_width, 'eye_widths_mesh_units': adjusted,
                         'runtime_seconds': perf_counter() - start}
            if region_widths:
                output[i]['region_widths_mesh_units'] = region_widths
            if len(output) % 12 == 0:
                print(f'{name}: {len(output)}/{len(prior)}', flush=True)
        print(f'Completed {name}: {len(output)} sets', flush=True)
        return output

    ast_prior = frozen['ast']['subjects']
    if args.pilot:
        i = next(iter(ast_prior))
        print(score_capture('ast', {i: ast_prior[i]}, dev_models.__getitem__)[i])
        return
    ast = score_capture('ast', ast_prior, dev_models.__getitem__)
    scores = {name: np.array([row['predictions'][name] for row in ast.values()]) for name in methods}
    truth = np.array([row['reference'] for row in ast.values()])
    report = {'detectors': identity,
              'ast': {'subjects': ast, 'vs_uv': {name: compare(value, scores[UV_CONTROL], truth)
                                               for name, value in scores.items()},
                      'vs_fixed': {name: compare(value, scores[GEOMETRY_ONLY], truth)
                                   for name, value in scores.items()}}}
    partial = (data / output_name).with_suffix('.partial')
    partial.write_text(json.dumps(report, indent=2) + '\n')
    external_model = trained['external_model'][ROBUST]
    cross_dataset = read(data / 'cross-dataset-ratios.json')
    reference_widths = {i: row['reference']['measurements']
                        for cohort in HELDOUT_CAPTURES for i, row in cross_dataset[cohort].items()}
    for cohort, names in (('multiface_pooled', (*HELDOUT_CAPTURES.values(), *EXTRA_MULTIFACE)),
                          ('pan_shot_pooled', ('pan-shot', *EXTRA_PAN))):
        previous = frozen[cohort]['subjects']
        output = {}
        for name in names:
            manifest = read(data / name / 'input-manifest.json')['rows']
            cases = {str(row['subject']): previous[str(row['subject'])]
                     for row in manifest if str(row['subject']) in previous}
            group = score_capture(name, cases, lambda _: external_model)
            for row in manifest:
                i = str(row['subject'])
                if i in group and [photo['sha256'] for photo in row['photos']] != group[i]['photo_sha256']:
                    raise ValueError(f'Different original photos in {name}/{i}')
            output.update(group)
        if output.keys() != previous.keys():
            raise ValueError(f'The benchmark omitted subjects in {cohort}')
        for i, row in output.items():
            baseline = previous[i]
            if PRODUCTION in baseline['predictions']:
                row['predictions'][PRODUCTION] = baseline['predictions'][PRODUCTION]
            if 'signed_eye_width_mm' in baseline:
                ref = ablation[cohort]['subjects'][i]['reference']
                widths = ref.get('widths_mm')
                if widths is None:
                    widths = reference_widths[i]
                target = widths[1]
                errors = baseline['signed_eye_width_mm']
                scale = (target + errors[UV_CONTROL]) / row['raw_eye_width_mesh_units']
                row['signed_eye_width_mm'] = {UV_CONTROL: errors[UV_CONTROL], GEOMETRY_ONLY: errors[GEOMETRY_ONLY],
                                              **{k: value * scale - target
                                                 for k, value in row['eye_widths_mesh_units'].items()}}
                if 'region_widths_mesh_units' in row:
                    row['signed_nose_width_mm'] = {k: pair[0] * scale - widths[0]
                                                   for k, pair in row['region_widths_mesh_units'].items()}
        report[cohort] = {'subjects': output, 'vs_uv': compare_methods(output, methods, UV_CONTROL),
                          'vs_fixed': compare_methods(output, methods, GEOMETRY_ONLY),
                          'vs_production': compare_methods(output, methods, PRODUCTION)}
        partial.write_text(json.dumps(report, indent=2) + '\n')
    report['physical_scan_cases'] = {}
    for name in ('4dmaja-real', 'stirling-public'):
        source = {}
        for i, row in frozen['supplemental'][name].items():
            fit = row['validation']
            delta = np.clip(np.log(fit['fitted_width'] / fit['raw_width']),
                            -external_model['cap'][1], external_model['cap'][1])
            estimates = {**row['ratios'], NOSE: row['ratios'][GEOMETRY_ONLY] * np.exp(delta * external_model['blend'][1])}
            source[i] = {'reference': row['reference_ratio'], 'validation': fit, 'predictions': estimates}
        results = score_capture(name, source, lambda _: external_model)
        for row in results.values():
            row['absolute_relative_error_percent'] = {method: 100 * abs(value / row['reference'] - 1)
                                                      for method, value in row['predictions'].items()}
        report['physical_scan_cases'][name] = results
    if args.realdenseface:
        dense_calibration_controls(data, report)
    partial.write_text(json.dumps(report, indent=2) + '\n')
    partial.replace(data / output_name)
    for cohort in ('ast', 'multiface_pooled', 'pan_shot_pooled'):
        print(cohort, {name: round(row['method']['mape'], 3)
                       for name, row in report[cohort]['vs_uv'].items()})


if __name__ == '__main__':
    main()
