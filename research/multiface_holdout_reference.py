"""Triangulate manually marked landmarks using only held-out Multiface cameras."""
from hashlib import sha256
from itertools import combinations, product
import json

import cv2
import numpy as np

from ratio_geometry import dlt, project
from score_multiview_refinement import measurements


def heldout_cases(directory, *, minimum_tolerance_px=0):
    manifest = json.loads((directory / 'input-manifest.json').read_text())
    annotations = json.loads((directory / 'reference-marks.json').read_text())
    if set(annotations) != {row['identity'] for row in manifest['rows']}:
        raise ValueError('Every held-out-camera subject needs its own recorded marks')
    cases = []
    for row in manifest['rows']:
        index = row['subject']
        held_out = row['annotation_photos']
        photos = row['photos']
        if {view['camera'] for view in photos} & {view['camera'] for view in held_out}:
            raise ValueError('Reference and reconstruction cameras overlap')
        if len({view['frame'] for view in photos + held_out}) != 1:
            raise ValueError('Multiface frame mismatch')
        marked = annotations[row['identity']]
        if set(marked) != {view['camera'] for view in held_out}:
            raise ValueError('Missing or misidentified held-out camera marks')
        observations, cameras, visibility, tolerances = [], [], [], []
        for view_index, view in enumerate(held_out):
            path = directory / 'heldout-cameras' / str(index) / f'{view_index}.png'
            if sha256(path.read_bytes()).hexdigest() != view['sha256']:
                raise ValueError('Held-out image changed after annotation')
            measurement = marked[view['camera']]
            if measurement['photo_sha256'] != view['sha256']:
                raise ValueError('Reference marks were made on a different held-out image')
            pixels = np.asarray(measurement['pixels'], dtype=np.float64)
            if pixels.shape != (4, 2) or not np.isfinite(pixels).all():
                raise ValueError('Expected four valid pixel marks')
            visible = measurement.get('visible', [True] * 4)
            if len(visible) != 4 or any(type(value) is not bool for value in visible):
                raise ValueError('Expected four landmark visibility flags')
            visibility.append(visible)
            tolerance = measurement.get('annotation_tolerance_px', 0)
            if not isinstance(tolerance, (float, int)) or not np.isfinite(tolerance) or tolerance < 0:
                raise ValueError('Invalid annotation tolerance')
            tolerances.append(max(float(tolerance), minimum_tolerance_px))
            intrinsics = np.asarray(view['intrinsics'])
            distortion = np.asarray(view['distortion'])
            observations.append(cv2.undistortPoints(pixels, intrinsics, distortion, P=intrinsics).reshape(4, 2))
            cameras.append(intrinsics @ np.asarray(view['extrinsics']))
        cameras, observed = np.asarray(cameras), np.asarray(observations)
        visibility = np.asarray(visibility)
        if np.any(visibility.sum(axis=0) < 2):
            raise ValueError('Each reference landmark requires at least two visible cameras')

        def estimate(view_indices):
            projection = cameras[view_indices]
            pixels = observed[view_indices]
            return np.array([dlt(projection[keep], obs[keep]) for keep, obs in
                             zip(visibility[view_indices].T, pixels.transpose(1, 0, 2), strict=True)])

        points = estimate(np.arange(len(cameras)))
        if np.any(np.c_[points, np.ones(4)] @ cameras[:, 2].T <= 0):
            raise ValueError('A triangulated landmark lies behind its reference camera')
        error = np.linalg.norm(project(cameras, points) - observed, axis=2)
        pairs = [measurements(estimate(np.array(pair))) for pair in combinations(range(len(cameras)), 2)
                 if visibility[list(pair)].all()]
        reference = {'measurements': measurements(points).tolist(),
                     'identity': row['identity'],
                     'reference_type': 'Single-rater landmarks triangulated from three input-exclusive real cameras',
                     'reference_cameras': [view['camera'] for view in held_out],
                     'reference_photo_sha256': [view['sha256'] for view in held_out],
                     'reference_reprojection_error_px': [[float(value) if keep else None
                                                          for value, keep in zip(e, v, strict=True)]
                                                         for e, v in zip(error, visibility, strict=True)],
                     'reference_points_mm': points.tolist()}
        if visibility.all() and max(tolerances) == 0:
            bounds = [float(np.min(pairs, axis=0)[2]), float(np.max(pairs, axis=0)[2])]
        else:
            # Alternative view pairs and a four-pixel perturbation at every
            # visible, undistorted mark give a sensitivity bound with occlusion.
            tolerance = max(4., *tolerances)
            offsets = np.asarray(list(product((-tolerance, 0., tolerance), repeat=2)))
            clouds = []
            for j, mask in enumerate(visibility.T):
                candidates = [points[j]]
                for left, right in combinations(np.flatnonzero(mask), 2):
                    candidates.extend(dlt(cameras[[left, right]], observed[[left, right], j] + shifts)
                                      for shifts in product(offsets, repeat=2))
                clouds.append(np.asarray(candidates))
            nose = np.linalg.norm(clouds[0][:, None] - clouds[1], axis=2)
            eyes = np.linalg.norm(clouds[2][:, None] - clouds[3], axis=2)
            if eyes.min() <= 0:
                raise ValueError('Perturbed marks collapse the reference eye width')
            bounds = [float(nose.min() / eyes.max()), float(nose.max() / eyes.min())]
            reference['reference_visibility'] = visibility.tolist()
            reference['eye_width_perturbation_range_mm'] = [float(eyes.min()), float(eyes.max())]
            reference['reference_range_method'] = f'Visible camera pairs and {tolerance:g}-pixel mark perturbation'
            reference['reference_type'] = 'Single-rater landmarks triangulated from at least two visible held-out cameras'
        reference['leave_one_camera_out_ratio_range'] = bounds
        cases.append((index, [view['sha256'] for view in photos],
                      directory / f'mica-predictions-{index}.json', reference))
    return cases
