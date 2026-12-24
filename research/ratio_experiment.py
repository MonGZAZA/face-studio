"""Run a paired, subject-held-out comparison on the frozen AST-Face manifest."""
import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.linalg import solve

from ratio_geometry import bundle_adjust, estimate_cameras, project, ratio, refine_points, renderer_cameras, triangulate
from ratio_contour import canonical_triangles, contour_refine, local_edges

SEED = 2718
PENALTIES = (0.1, 1.0, 10.0, 100.0)


def inputs(data):
    baseline_path = data / 'ast-face-five-photo-ratio-baseline.json'
    manifest = json.loads(baseline_path.read_text())
    for name, expected in manifest['inputHashes'].items():
        if hashlib.sha256((data / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen input changed: {name}')
    renders = json.loads((data / 'ratio-training-renders.json').read_text())
    if renders['manifestSha256'] != hashlib.sha256(baseline_path.read_bytes()).hexdigest():
        raise ValueError('Rendered inputs do not correspond to the frozen baseline')
    return manifest, renders


def geometry_experiment(manifest, renders, data, rtmpose_path, seed):
    settings = manifest['settings']
    width = settings['imageSize']
    focal = width / (2 * np.tan(np.deg2rad(settings['verticalFovDeg'] / 2)))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, width / 2], [0, 0, 1]])
    pixels_per_cm = focal / settings['distanceCm']
    cached = {tag: np.fromfile(data / f'detector_samples_{tag}.f32', '<f4').reshape(-1, 468, 3)
              for tag in settings['viewTags']}
    target = renders['ratioPoints']
    anchors = [index for index in renders['rigid'] if index not in target and index not in (98, 327)]
    canonical = np.asarray(renders['canonical']).reshape(-1, 3)
    reference_meshes = np.fromfile(data / 'ast-face/registered.f32', '<f4').reshape(-1, 468, 3)
    detector = None
    if rtmpose_path:
        from ratio_rtmpose import FaceLandmarks
        detector = FaceLandmarks(rtmpose_path)
    triangles = canonical_triangles()
    edge_groups = local_edges(canonical, triangles, target[:2])
    methods = ['DLT with estimated poses', 'Huber point refinement', 'Huber bundle adjustment', 'DLT with render poses', 'Huber + local contours']
    if detector:
        methods.extend(['RTMPose proxy DLT', 'RTMPose proxy Huber'])
    predictions = {method: [] for method in methods}
    timings = {method: [] for method in methods}
    replay_drift = []
    convergence = []
    contour_support = []
    bias_samples = []
    for row, rendered in zip(manifest['rows'], renders['output'], strict=True):
        if row['subject'] != rendered['subject']:
            raise ValueError('Render order does not match manifest')
        pixels = np.stack([cached[view['tag']][view['index'], :, :2] for view in row['views']]).astype(float)
        pixels *= [pixels_per_cm, -pixels_per_cm]
        original = next((item for item in rendered['variants'] if item['name'] == 'base'), None)
        if original is not None:
            for view, replay in enumerate(original['replayedLandmarks']):
                if replay is not None:
                    replayed = np.asarray(replay).reshape(468, 3)[:, :2] * width
                    replay_drift.append(np.sqrt(np.mean(np.square(pixels[view] - replayed))))
        cv2.setRNGSeed(SEED + row['subject'])
        start = perf_counter()
        cameras = estimate_cameras(intrinsics, canonical[anchors], pixels[:, anchors])
        observed = pixels[:, target + anchors]
        points = triangulate(intrinsics, cameras, observed)
        predictions[methods[0]].append(ratio(points[:4]))
        base_seconds = perf_counter() - start
        timings[methods[0]].append(base_seconds)
        start = perf_counter()
        refined = refine_points(intrinsics, cameras, observed[:, :4], points[:4])
        predictions[methods[1]].append(ratio(refined))
        timings[methods[1]].append(base_seconds + perf_counter() - start)
        start = perf_counter()
        adjusted, success = bundle_adjust(intrinsics, cameras, observed, points)
        convergence.append(bool(success))
        predictions[methods[2]].append(ratio(adjusted[:4]))
        timings[methods[2]].append(base_seconds + perf_counter() - start)
        start = perf_counter()
        known = renderer_cameras(row['views'], settings['distanceCm'])
        predictions[methods[3]].append(ratio(triangulate(intrinsics, known, observed[:, :4])))
        timings[methods[3]].append(perf_counter() - start)
        mesh = reference_meshes[row['subject']].astype(float)
        mesh[:, :2] -= mesh[:, :2].mean(axis=0)
        offset = observed[:, :4] - project(intrinsics @ known, mesh[target])
        yaw = np.deg2rad([view['yawDeg'] for view in row['views']])
        design = np.column_stack((np.ones(5), yaw, yaw ** 2))
        bias_samples.append((design, offset, cameras, observed[:, :4]))
        start = perf_counter()
        frames = [cv2.imread(str(data / 'ratio-original-frames' / str(row['subject']) / f'{view}.png')) for view in range(5)]
        if any(frame is None for frame in frames):
            raise ValueError(f"Missing replay frame for subject {row['subject']}")
        contoured, wings = contour_refine(canonical, triangles, edge_groups, target, refined, cameras, intrinsics, frames)
        contour_support.append(wings)
        predictions[methods[4]].append(ratio(contoured))
        timings[methods[4]].append(timings[methods[1]][-1] + perf_counter() - start)
        if detector:
            start = perf_counter()
            detected = np.array([detector.detect(frame, bounds) for frame, bounds in zip(frames, pixels, strict=True)])
            sparse = triangulate(intrinsics, cameras, detected)
            predictions[methods[5]].append(ratio(sparse))
            end = perf_counter()
            timings[methods[5]].append(base_seconds + end - start)
            predictions[methods[6]].append(ratio(refine_points(intrinsics, cameras, detected, sparse)))
            timings[methods[6]].append(base_seconds + perf_counter() - start)
    name = 'Held-out yaw correction + Huber'
    yaw_prediction = np.empty(len(bias_samples))
    timings[name] = []
    subjects = np.array([row['subject'] for row in manifest['rows']])
    for test in np.array_split(np.random.default_rng(seed).permutation(len(subjects)), 5):
        source = [item for i, item in enumerate(bias_samples) if i not in test]
        regressors = np.concatenate([item[0] for item in source])
        errors = np.concatenate([item[1] for item in source]).reshape(-1, 8)
        coefficients = np.linalg.lstsq(regressors, errors, rcond=None)[0]
        for i in test:
            start = perf_counter()
            design, _, cameras, observed = bias_samples[i]
            corrected = observed - (design @ coefficients).reshape(5, 4, 2)
            initial = triangulate(intrinsics, cameras, corrected)
            yaw_prediction[i] = ratio(refine_points(intrinsics, cameras, corrected, initial))
            timings[name].append(timings[methods[0]][i] + perf_counter() - start)
    predictions[name] = yaw_prediction
    return predictions, timings, replay_drift, convergence, contour_support


def features(item, base_override=None, use_pixels=True):
    value = item['prediction'] if base_override is None else base_override
    pixels = np.asarray(item['features']).ravel() if use_pixels else np.empty(0)
    return np.r_[np.log(value), pixels]


def fit_corrector(training, penalty, pair_groups, use_pixels, augmentation):
    absolute_x, absolute_y, paired_x, paired_y = [], [], [], []
    for row in training:
        original = row['base']
        anchor = features(original, row['frozen'], use_pixels)
        anchor_y = np.log(original['reference']) - anchor[0]
        variants = [item for name, item in row['variants'].items() if name != 'base'] if augmentation else []
        # Equal total absolute weight per subject, even when a synthetic view fails detection.
        absolute_weight = 1 / np.sqrt(len(variants) + 1)
        absolute_x.append((anchor, absolute_weight))
        absolute_y.append(anchor_y * absolute_weight)
        for item in variants:
            vector = features(item, use_pixels=use_pixels)
            response = np.log(item['reference']) - vector[0]
            absolute_x.append((vector, absolute_weight))
            absolute_y.append(response * absolute_weight)
            group = 'lighting' if item['name'] == 'light' else 'geometry'
            if group in pair_groups:
                # Compare rendered-to-rendered features to keep replay drift out of the pair objective.
                rendered_anchor = features(original, use_pixels=use_pixels)
                rendered_response = np.log(original['reference']) - rendered_anchor[0]
                paired_x.append((vector - rendered_anchor) / np.sqrt(len(variants)))
                paired_y.append((response - rendered_response) / np.sqrt(len(variants)))

    raw = np.array([v for v, _ in absolute_x])
    weight = np.array([w for _, w in absolute_x])
    mean = np.average(raw, axis=0, weights=weight ** 2)
    scale = np.maximum(np.sqrt(np.average((raw - mean) ** 2, axis=0, weights=weight ** 2)), 0.015)
    design = np.column_stack(((raw - mean) / scale, np.ones(len(raw)))) * weight[:, None]
    response = np.asarray(absolute_y)
    if paired_x:
        design = np.vstack((design, np.column_stack((np.array(paired_x) / scale, np.zeros(len(paired_x))))))
        response = np.r_[response, paired_y]
    regularizer = np.full(design.shape[1], penalty)
    regularizer[-1] = 0
    coefficients = solve(design.T @ design + np.diag(regularizer), design.T @ response, assume_a='pos')
    return mean, scale, coefficients


def predict(row, model, use_pixels):
    mean, scale, coefficients = model
    vector = features(row['base'], row['frozen'], use_pixels)
    return float(np.exp(vector[0] + ((vector - mean) / scale) @ coefficients[:-1] + coefficients[-1]))


def trained_experiment(manifest, renders, seed, subject_folds=None):
    records = []
    for original, rendered in zip(manifest['rows'], renders['output'], strict=True):
        variants = {item['name']: item for item in rendered['variants']}
        if 'base' not in variants:
            raise ValueError(f"Missing original pixel replay for {rendered['subject']}")
        if abs(original['reference']['ratio'] - variants['base']['reference']) > 1e-7:
            raise ValueError('Reference ratio changed during rendering')
        records.append(dict(subject=original['subject'], frozen=original['predicted']['ratio'],
                            base=variants['base'], variants=variants))
    truth = np.array([r['base']['reference'] for r in records])
    if subject_folds is None:
        folds = np.array_split(np.random.default_rng(seed).permutation(len(records)), 5)
    else:
        index_by_subject = {record['subject']: index for index, record in enumerate(records)}
        folds = [np.array([index_by_subject[subject] for subject in fold if subject in index_by_subject]) for fold in subject_folds]
        if sorted(np.concatenate(folds).tolist()) != list(range(len(records))):
            raise ValueError('Subject folds do not cover every exact-frame subject once')
    predictions = {'Original Face Studio': np.array([r['frozen'] for r in records]), 'Fold median prior': np.empty(len(records)),
                   'Multiplicative calibration': np.empty(len(records))}
    variants = {'Ratio-only ridge': (False, [], True), 'Crops without edits': (True, [], False),
                'Crops + absolute loss': (True, [], True), 'Crops + geometry pairs': (True, ['geometry'], True),
                'Crops + lighting pairs': (True, ['lighting'], True), 'Crops + all pairs': (True, ['geometry', 'lighting'], True)}
    predictions.update({name: np.empty(len(records)) for name in variants})
    tuning = {name: [] for name in variants}
    training_times = {name: [] for name in variants}
    prediction_times = {name: [] for name in variants}
    models = {name: [] for name in variants}
    for fold, test in enumerate(folds):
        train = np.concatenate([chunk for i, chunk in enumerate(folds) if i != fold])
        split = np.array_split(train, 3)
        predictions['Fold median prior'][test] = np.median(truth[train])
        multiplier = np.exp(np.median(np.log(truth[train] / predictions['Original Face Studio'][train])))
        predictions['Multiplicative calibration'][test] = predictions['Original Face Studio'][test] * multiplier
        for name, (use_pixels, pair_groups, augmentation) in variants.items():
            start = perf_counter()
            scores = []
            for penalty in PENALTIES:
                errors = []
                for inner, validation in enumerate(split):
                    fitting = np.concatenate([part for i, part in enumerate(split) if i != inner])
                    fitted = fit_corrector([records[i] for i in fitting], penalty, pair_groups, use_pixels, augmentation)
                    pred = np.array([predict(records[i], fitted, use_pixels) for i in validation])
                    errors.extend(np.abs(pred / truth[validation] - 1))
                scores.append(np.mean(errors))
            best = PENALTIES[int(np.argmin(scores))]
            tuning[name].append(best)
            fitted = fit_corrector([records[i] for i in train], best, pair_groups, use_pixels, augmentation)
            training_times[name].append(perf_counter() - start)
            models[name].append(dict(testSubjects=[records[i]['subject'] for i in test],
                                     mean=fitted[0].tolist(), scale=fitted[1].tolist(), coefficients=fitted[2].tolist()))
            for i in test:
                started = perf_counter()
                predictions[name][i] = predict(records[i], fitted, use_pixels)
                prediction_times[name].append(perf_counter() - started)
    return predictions, tuning, training_times, prediction_times, models, [[records[i]['subject'] for i in fold] for fold in folds]


def metrics(prediction, truth):
    signed = 100 * (prediction / truth - 1)
    absolute = np.abs(signed)
    return dict(mape=float(absolute.mean()), median=float(np.median(absolute)), p90=float(np.quantile(absolute, .9)),
                bias=float(signed.mean()), within5=float(100 * np.mean(absolute <= 5)),
                ratio_mae=float(np.mean(np.abs(prediction - truth))), ratio_rmse=float(np.sqrt(np.mean((prediction - truth) ** 2))))


def report(folder, manifest, renders, geometry, fitted, seed, model_path):
    geometry_predictions, geometry_times, drift, convergence, contour_support = geometry
    predictions, tuning, training_times, prediction_times, models, folds = fitted
    predictions.update(geometry_predictions)
    truth = np.array([r['reference']['ratio'] for r in manifest['rows']])
    baseline = predictions['Original Face Studio']
    subjects = [r['subject'] for r in manifest['rows']]
    bootstrap = np.random.default_rng(seed + 1).integers(len(truth), size=(10000, len(truth)))
    base_metrics = metrics(baseline, truth)
    summaries = {}
    for name, values in predictions.items():
        predicted = np.asarray(values)
        if not np.isfinite(predicted).all() or np.any(predicted <= 0):
            raise ValueError(f'{name} produced invalid predictions')
        result = metrics(predicted, truth)
        changes = {key: result[key] - base_metrics[key] for key in result}
        paired_difference = 100 * (np.abs(predicted / truth - 1) - np.abs(baseline / truth - 1))
        summaries[name] = dict(metrics=result, change_vs_original=changes,
                               relative_change_percent={key: 100 * changes[key] / abs(base_metrics[key]) if base_metrics[key] else None for key in result},
                               mape_delta_bootstrap_ci95=np.quantile(paired_difference[bootstrap].mean(axis=1), [.025, .975]).tolist())
        if name in geometry_times:
            summaries[name]['geometry_median_ms'] = 1000 * np.median(geometry_times[name])
        if name in training_times:
            summaries[name]['training_seconds_by_fold'] = training_times[name]
            summaries[name]['correction_median_ms'] = 1000 * np.median(prediction_times[name])
    ablations = {}
    for name in ('Crops without edits', 'Multiplicative calibration', 'Crops + geometry pairs', 'Crops + lighting pairs', 'Crops + all pairs'):
        differences = 100 * (np.abs(predictions[name] / truth - 1) - np.abs(predictions['Crops + absolute loss'] / truth - 1))
        ablations[name] = dict(mape_delta_pp=float(differences.mean()), ci95=np.quantile(differences[bootstrap].mean(axis=1), [.025, .975]).tolist())
    folder.mkdir(parents=True, exist_ok=True)
    complete_variants = {item['name']: sum(any(v['name'] == item['name'] for v in row['variants']) for row in renders['output']) for item in renders['configuration']}
    (folder / 'results.json').write_text(json.dumps(dict(
        seed=seed, folds=folds, penalties=PENALTIES, tuned=tuning, ablations_vs_absolute_loss=ablations, methods=summaries,
        rtmpose_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path else None,
        baseline_input_hashes=manifest['inputHashes'], manifest_sha256=renders['manifestSha256'],
        render_complete_counts=complete_variants, replay_xy_rmse_px_median=float(np.median(drift)) if len(drift) else None,
        replay_xy_rmse_px_max=float(np.max(drift)) if len(drift) else None, bundle_converged=sum(convergence),
        contour_support={str(wings): contour_support.count(wings) for wings in range(3)},
        dependencies=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                          opencv=cv2.__version__, matplotlib=matplotlib.__version__)), indent=2) + '\n')
    (folder / 'fold-models.json').write_text(json.dumps(models) + '\n')
    with (folder / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['subject', 'reference_ratio', *predictions])
        writer.writerows(zip(subjects, truth, *predictions.values()))
    with (folder / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'metric', 'value', 'absolute_change_vs_original', 'relative_change_percent_vs_original'])
        for name, summary in summaries.items():
            for key, value in summary['metrics'].items():
                writer.writerow([name, key, value, summary['change_vs_original'][key], summary['relative_change_percent'][key]])
    names = list(summaries)
    means = [summaries[name]['metrics']['mape'] for name in names]
    medians = [summaries[name]['metrics']['median'] for name in names]
    tail = [summaries[name]['metrics']['p90'] for name in names]
    fig, (bars, difference_plot) = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
    y = np.arange(len(names))
    bars.barh(y, means, color='#397684')
    bars.scatter(medians, y, color='#162024', marker='|', s=100, label='Median')
    bars.scatter(tail, y, color='#ba632f', marker='D', s=18, label='90th percentile')
    bars.set(yticks=y, yticklabels=names, xlabel='Absolute relative ratio error (%)', title='Mean error and distribution')
    bars.invert_yaxis()
    bars.legend(loc='lower right')
    delta = np.array(means) - means[0]
    intervals = np.array([summaries[name]['mape_delta_bootstrap_ci95'] for name in names])
    difference_plot.errorbar(delta, y, xerr=np.maximum(0, np.vstack((delta - intervals[:, 0], intervals[:, 1] - delta))), fmt='o', color='#397684')
    difference_plot.axvline(0, color='#777777', linewidth=1)
    difference_plot.set(ylim=bars.get_ylim(), yticks=[], xlabel='Change from original (percentage points)', title='Paired differences and 95% intervals')
    fig.suptitle(f'Five-view AST-Face nasal-width ratio · {len(truth)} subjects')
    fig.savefig(folder / 'comparison.png', dpi=180)
    plt.close(fig)
    for name in names:
        print(f"{name:28s} MAPE {summaries[name]['metrics']['mape']:6.2f}%  delta {summaries[name]['change_vs_original']['mape']:+6.2f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--rtmpose', type=Path)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--exact-replay', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest, renders = inputs(args.data)
    if args.exact_replay:
        replay = json.loads((args.data / 'ast-face-five-photo-ratio-replay.json').read_text())
        if replay['manifestSha256'] != renders['manifestSha256']:
            raise ValueError('Exact replay detections refer to a different AST-Face manifest')
        exact = {row['subject']: row for row in replay['rows']}
        count = len(manifest['rows'])
        folds = [[manifest['rows'][index]['subject'] for index in fold]
                 for fold in np.array_split(np.random.default_rng(args.seed).permutation(count), 5)]
        rng_rows, updated = [], []
        for source, rendered in zip(manifest['rows'], renders['output'], strict=True):
            row = exact[source['subject']]
            for view, expected in enumerate(row['sha256']):
                image = args.data / 'ratio-original-frames' / str(row['subject']) / f'{view}.png'
                if hashlib.sha256(image.read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Exact replay frame changed: {image}')
            if 'missing' in row:
                continue
            rng_rows.append({**source, 'predicted': {'ratio': row['ratio']}})
            variants = [{**item, 'prediction': row['ratio'], 'features': row['features']}
                        if item['name'] == 'base' else item for item in rendered['variants']]
            updated.append({**rendered, 'variants': variants})
        manifest = {**manifest, 'rows': rng_rows}
        renders = {**renders, 'output': updated}
        fitted = trained_experiment(manifest, renders, args.seed, folds)
        report(args.out or args.data / 'ratio-comparison-exact', manifest, renders, ({}, {}, [], [], []), fitted, args.seed, None)
    else:
        report(args.out or args.data / 'ratio-comparison', manifest, renders,
               geometry_experiment(manifest, renders, args.data, args.rtmpose, args.seed),
               trained_experiment(manifest, renders, args.seed), args.seed, args.rtmpose)


if __name__ == '__main__':
    main()
