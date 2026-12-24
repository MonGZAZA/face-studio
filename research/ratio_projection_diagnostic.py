"""Separate 2D landmark and camera errors on the exact AST-Face replay."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ratio_experiment import SEED, inputs, metrics
from ratio_geometry import estimate_cameras, project, ratio, refine_points, renderer_cameras, triangulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    manifest, renders = inputs(args.data)
    settings = manifest['settings']
    width = settings['imageSize']
    focal = width / (2 * np.tan(np.deg2rad(settings['verticalFovDeg'] / 2)))
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, width / 2], [0, 0, 1]])
    target = renders['ratioPoints']
    anchors = [i for i in renders['rigid'] if i not in target and i not in (98, 327)]
    canonical = np.asarray(renders['canonical']).reshape(-1, 3)
    meshes = np.fromfile(args.data / 'ast-face/registered.f32', '<f4').reshape(-1, 468, 3)
    predictions, labels, subjects, skipped, offsets = {}, [], [], [], []
    for row, rendered in zip(manifest['rows'], renders['output'], strict=True):
        subject = row['subject']
        if subject != rendered['subject']:
            raise ValueError('Rendered subject order changed')
        base = next(variant for variant in rendered['variants'] if variant['name'] == 'base')
        if any(view is None for view in base['replayedLandmarks']):
            skipped.append(subject)
            continue
        detections = np.asarray(base['replayedLandmarks']).reshape(5, 468, 3)[..., :2] * width
        cv2.setRNGSeed(SEED + subject)
        inferred = estimate_cameras(intrinsics, canonical[anchors], detections[:, anchors])
        exact = renderer_cameras(row['views'], settings['distanceCm'])
        shape = meshes[subject].astype(float)
        shape[:, :2] -= shape[:, :2].mean(axis=0)
        projected = project(intrinsics @ exact, shape[target])
        detected = detections[:, target]
        offsets.append(detected - projected)
        variants = {
            'Detected points and estimated cameras': (detected, inferred),
            'Detected points and render cameras': (detected, exact),
            'Reference nose pixels and estimated cameras': (np.concatenate((projected[:, :2], detected[:, 2:]), axis=1), inferred),
            'Reference eye pixels and estimated cameras': (np.concatenate((detected[:, :2], projected[:, 2:]), axis=1), inferred),
            'All reference pixels and estimated cameras': (projected, inferred),
            'All reference pixels and render cameras': (projected, exact),
        }
        for name, (pixels, cameras) in variants.items():
            initial = triangulate(intrinsics, cameras, pixels)
            points = refine_points(intrinsics, cameras, pixels, initial)
            predictions.setdefault(name, []).append(ratio(points))
        labels.append(row['reference']['ratio'])
        subjects.append(subject)
    drift = np.asarray(offsets)
    result = {
        'subjects': subjects, 'missed_detection': skipped,
        'views': settings['viewTags'], 'points': target,
        'median_xy_offset_px': np.median(drift, axis=0).tolist(),
        'median_endpoint_distance_px': np.median(np.linalg.norm(drift, axis=-1), axis=0).tolist(),
        'methods': {name: metrics(np.array(prediction), np.array(labels)) for name, prediction in predictions.items()},
    }
    destination = args.data / 'ratio-comparison/projection-diagnostic.json'
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(f'{len(subjects)} exact-frame sets. Missing: {skipped}')
    for name, record in result['methods'].items():
        print(f'{name}: {record["mape"]:.4f}% MAPE')


if __name__ == '__main__':
    main()
