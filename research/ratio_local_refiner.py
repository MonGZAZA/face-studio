"""Train a subject-held-out local 2D endpoint correction on AST-Face replays."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve

from ratio_experiment import PENALTIES, SEED, inputs, metrics
from ratio_geometry import estimate_cameras, project, ratio, refine_points, renderer_cameras, triangulate
from score_dense_benchmark import compare


def extract(frame, points, span):
    side = 12
    step = span * 0.22 / side
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cropped = []
    for x, y in points:
        matrix = np.float32([[step, 0, x - step * (side - 1) / 2], [0, step, y - step * (side - 1) / 2]])
        patch = cv2.warpAffine(gray, matrix, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT101).astype(float)
        cropped.append(((patch - patch.mean()) / max(patch.std(), 12)).ravel())
    return np.asarray(cropped)


def fit(features, targets, subjects, penalty):
    data = features[subjects].reshape(-1, *features.shape[2:]).transpose(1, 0, 2)
    offsets = targets[subjects].reshape(-1, *targets.shape[2:]).transpose(1, 0, 2)
    center = data.mean(axis=1, keepdims=True)
    scale = np.maximum(data.std(axis=1, keepdims=True), .02)
    models = []
    for points, location, factor, values in zip(data, center, scale, offsets, strict=True):
        design = (points - location) / factor
        coef = solve(design.T @ design + penalty * np.eye(design.shape[1]),
                     design.T @ (values - values.mean(0)), assume_a='pos')
        models.append((location, factor, coef, values.mean(0)))
    return models


def predict(features, models):
    return np.stack([((features[:, i] - location) / factor) @ coefficient + intercept
                     for i, (location, factor, coefficient, intercept) in enumerate(models)], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    manifest, renders = inputs(args.data)
    replay = json.loads((args.data / 'ast-face-five-photo-ratio-replay.json').read_text())
    if replay['manifestSha256'] != renders['manifestSha256']:
        raise ValueError('Replay landmarks use a different AST-Face manifest')
    exact = {row['subject']: row for row in replay['rows']}
    spec = manifest['settings']
    width = spec['imageSize']
    focal = width / (2 * np.tan(np.deg2rad(spec['verticalFovDeg'] / 2)))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, width / 2], [0, 0, 1]])
    target = renders['ratioPoints']
    anchors = [index for index in renders['rigid'] if index not in target and index not in (98, 327)]
    canonical = np.asarray(renders['canonical']).reshape(-1, 3)
    meshes = np.fromfile(args.data / 'ast-face/registered.f32', '<f4').reshape(-1, 468, 3)
    array = {key: [] for key in ('observed', 'cameras', 'pose', 'crop', 'offset', 'span', 'truth', 'baseline')}
    active = {}
    cv2.setNumThreads(1)
    for index, (row, item) in enumerate(zip(manifest['rows'], renders['output'], strict=True)):
        subject = row['subject']
        if item['subject'] != subject:
            raise ValueError('Subject order failed to match the frozen data')
        fresh = exact[subject]
        if 'missing' in fresh:
            continue
        detected = np.asarray(fresh['landmarks']).reshape(5, 468, 3)[..., :2] * width
        cv2.setRNGSeed(SEED + subject)
        cameras = estimate_cameras(intrinsics, canonical[anchors], detected[:, anchors])
        local = detected[:, target]
        span = np.maximum(np.linalg.norm(detected[:, 33] - detected[:, 263], axis=-1), width * .08)
        true_cameras = renderer_cameras(row['views'], spec['distanceCm'])
        centered = meshes[subject].astype(float)
        centered[:, :2] -= centered[:, :2].mean(axis=0)
        reference_pixels = project(intrinsics @ true_cameras, centered[target])
        observations = np.diag([1, -1, -1]) @ cameras[..., :3]
        yaw = np.arctan2(observations[:, 0, 2], observations[:, 0, 0])
        pitch = np.arctan2(observations[:, 2, 1], observations[:, 1, 1])
        pose = np.stack([yaw, pitch, yaw ** 2, pitch * yaw, span / width], axis=1)
        patches = []
        for view, digest in enumerate(fresh['sha256']):
            path = args.data / 'ratio-original-frames' / str(subject) / f'{view}.png'
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f'Replay frame changed: {path}')
            frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            patches.append(extract(frame, local[view], span[view]))
        active[index] = len(array['truth'])
        inputs_for_subject = {'observed': local, 'cameras': cameras, 'pose': np.repeat(pose[:, None, :], 4, axis=1),
                              'crop': patches, 'offset': (reference_pixels - local) / span[:, None, None],
                              'span': span, 'truth': row['reference']['ratio'], 'baseline': fresh['ratio']}
        for key, value in inputs_for_subject.items():
            array[key].append(value)

    data = {key: np.asarray(value) for key, value in array.items()}
    folds = [np.array([active[i] for i in fold if i in active])
             for fold in np.array_split(np.random.default_rng(SEED).permutation(len(manifest['rows'])), 5)]
    features = {'Pose only': data['pose'], 'Pose and local crop': np.concatenate((data['pose'], data['crop']), axis=-1)}
    predictions, penalties, endpoints = {}, {}, {}
    for name, vectors in features.items():
        values = np.empty(len(active))
        weighted_values = np.empty(len(active))
        point_error = np.empty((len(active), 5, 4))
        used = []
        for fold_index, test in enumerate(folds):
            train = np.concatenate([fold for i, fold in enumerate(folds) if i != fold_index])
            inner_folds = np.array_split(train, 3)
            scores = []
            calibration = []
            for penalty in PENALTIES:
                plane_error = []
                per_view_errors = []
                for inner_index, validation in enumerate(inner_folds):
                    training = np.concatenate([fold for i, fold in enumerate(inner_folds) if i != inner_index])
                    models = fit(vectors, data['offset'], training, penalty)
                    for i in validation:
                        residual = predict(vectors[i], models) - data['offset'][i]
                        plane_error.append(np.mean(np.linalg.norm(residual, axis=-1)))
                        per_view_errors.append(np.linalg.norm(residual, axis=-1) * data['span'][i, :, None])
                scores.append(np.mean(plane_error))
                calibration.append(np.median(per_view_errors, axis=0))
            selection = int(np.argmin(scores))
            best = PENALTIES[selection]
            weights = 1 / np.maximum(calibration[selection], 2.0) ** 2
            weights /= weights.mean(axis=0)
            used.append(best)
            models = fit(vectors, data['offset'], train, best)
            for i in test:
                offset = predict(vectors[i], models)
                corrected = data['observed'][i] + offset * data['span'][i, :, None, None]
                point_error[i] = np.linalg.norm(offset - data['offset'][i], axis=-1) * data['span'][i, :, None]
                cameras = data['cameras'][i]
                initial = triangulate(intrinsics, cameras, corrected)
                values[i] = ratio(refine_points(intrinsics, cameras, corrected, initial))
                weighted_values[i] = ratio(refine_points(intrinsics, cameras, corrected, initial, weights=weights))
        predictions[name], penalties[name], endpoints[name] = values, used, point_error.mean(axis=(0, 1)).tolist()
        predictions[name + ' with view weights'] = weighted_values

    subjects = [manifest['rows'][i]['subject'] for i in active]
    result = {'subjects': subjects, 'folds': [[subjects[i] for i in fold] for fold in folds], 'selected_penalties': penalties,
              'original': metrics(data['baseline'], data['truth']),
              'methods': {key: compare(value, data['baseline'], data['truth']) for key, value in predictions.items()},
              'predictions': {key: values.tolist() for key, values in predictions.items()},
              'endpoint_ids': target,
              'mean_2d_endpoint_error_px': {
                  'MediaPipe detections': (np.linalg.norm(data['offset'], axis=-1) * data['span'][:, :, None]).mean(axis=(0, 1)).tolist(),
                  **endpoints,
              },
              'crop_vs_pose_only': compare(predictions['Pose and local crop'], predictions['Pose only'], data['truth'])}
    path = args.data / 'ratio-comparison-exact/local-refiner.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    for name, stats in result['methods'].items():
        print(f'{name}: {stats["method"]["mape"]:.3f}% MAPE')
    print('Crop minus pose only, paired MAPE CI:', result['crop_vs_pose_only']['mape_difference_ci95_pp'])


if __name__ == '__main__':
    main()
