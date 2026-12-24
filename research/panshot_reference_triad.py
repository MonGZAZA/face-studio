"""Cross-check frontal Kinect references with two registered oblique depth captures."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from panshot_reference import depth_array, locate_crop, rays
from score_frozen_shrinkage import UV_CONTROL
from score_multiface_low_resolution import APP
from score_panshot_benchmark import REGIONAL, compare_methods
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST
from score_view_subsets import read


SEGMENTED = 'kinect-segmentedfaces-noinitialbackgroundremoved-nosnakes'
ANGLES = {'-22.5': [1, 3], '22.5': [0, 2]}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_view(root, angle, subject, marked):
    name = f'{angle}_{subject:02d}_00'
    source = root / 'source'
    color = source / SEGMENTED / f'{name}_segmented_face_color.png'
    if digest(color) != marked['color_sha256']:
        raise ValueError('Kinect annotation came from a different color crop')
    crop_path = source / SEGMENTED / f'{name}_segmented_face_depth.tif'
    raw_path = source / 'kinect-depth-tif' / f'{name}_depth.tif'
    crop, raw = depth_array(crop_path), depth_array(raw_path)
    offset, match = locate_crop(raw, crop)
    points = np.asarray(marked['landmarks_crop_px'])
    xx, yy = np.meshgrid(np.arange(crop.shape[1]), np.arange(crop.shape[0]))
    pixels = np.stack([xx, yy], axis=-1)
    x, y = xx / crop.shape[1], yy / crop.shape[0]
    forehead = (.16 < y) & (y < .42) & (.25 < x) & (x < .77)
    cheeks = (.58 < y) & (y < .84) & (((.14 < x) & (x < .33)) | ((.67 < x) & (x < .85)))
    away = (np.linalg.norm(pixels[:, :, None] - points, axis=-1) >= 13).all(axis=-1)
    selected = (forehead | cheeks) & away & (crop > 0)
    xyz = 1000 * crop[selected, None] * rays(pixels[selected] + offset, raw.shape)
    test = ((xx[selected] // 5 + yy[selected] // 5) % 2).astype(bool)
    return {'raw': raw, 'depth_crop_agreement': match, 'pixels': points + offset,
            'train': xyz[~test], 'test': xyz[test], 'source_depth_sha256': digest(raw_path),
            'crop_depth_sha256': digest(crop_path)}


def register(source, target, capture_angle):
    if min(len(v[key]) for v, key in product((source, target), ('train', 'test'))) < 70:
        raise ValueError('Not enough non-target forehead and cheek samples')
    train, reference = source['train'], target['train']
    reference_tree = cKDTree(reference)
    alternatives = []
    for angle in (-capture_angle * .75, -capture_angle, -capture_angle * 1.25):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
        rotated = train @ rotation
        source_tree = cKDTree(rotated)
        shift = np.median(reference, axis=0) - np.median(rotated, axis=0)
        for _ in range(32):
            ds, si = reference_tree.query(rotated + shift)
            dt, ti = source_tree.query(reference - shift)
            a, b = ds <= np.quantile(ds, .70), dt <= np.quantile(dt, .70)
            shift = (np.median(reference[si[a]] - rotated[a], axis=0)
                     + np.median(reference[b] - rotated[ti[b]], axis=0)) / 2
        distance = np.r_[reference_tree.query(rotated + shift)[0], source_tree.query(reference - shift)[0]]
        alternatives.append((float(np.median(distance)), rotation, shift, -angle))
    _, rotation, shift, yaw = min(alternatives, key=lambda result: result[0])
    forward = cKDTree(target['test']).query(source['test'] @ rotation + shift)[0]
    backward = cKDTree(source['test'] @ rotation + shift).query(target['test'])[0]
    residual = float(np.median(np.r_[forward, backward]))
    if residual > 7:
        raise ValueError(f'Unstable non-target alignment ({residual:.2f} mm, yaw {yaw:.1f} deg)')
    return rotation, shift, residual, yaw


def landmark(raw, pixel):
    x, y = np.round(pixel).astype(int)
    patch = raw[y - 1:y + 2, x - 1:x + 2]
    depths = np.unique(patch[patch > 0])
    if np.count_nonzero(patch) < 5:
        raise ValueError('Insufficient measured depth around a mark')
    central = 1000 * np.median(patch[patch > 0]) * rays(np.array([pixel]), raw.shape)[0]
    offsets = np.asarray(list(product(range(-2, 3), repeat=2)))
    cloud = np.concatenate([1000 * depths[:, None, None] * rays(pixel + offsets, raw.shape, factor)[None]
                            for factor in (.97, 1, 1.03)])
    return central, cloud.reshape(-1, 3)


def width_bounds(first, second):
    low_a, high_a = first
    low_b, high_b = second
    closest = np.maximum(0, np.maximum(low_a - high_b, low_b - high_a))
    farthest = np.maximum(abs(low_a - high_b), abs(high_a - low_b))
    return float(np.linalg.norm(closest)), float(np.linalg.norm(farthest))


def main():
    data = Path('research-data')
    root = data / 'pan-shot-reference-triad'
    original = data / 'pan-shot'
    marks_path = Path(__file__).with_name('panshot_oblique_reference_marks.json')
    marks = read(marks_path)
    frontal_marks = read(original / 'reference-marks.json')
    stage = read(original / 'shrinkage-results.json')['subjects']
    results = {}
    used = {}
    for key, entry in stage.items():
        pilot = entry['reference']
        if 'ratio' not in pilot:
            results[key] = {'exclusion': pilot['exclusion']}
            continue
        subject = int(key)
        frontal = load_view(original, '0.0', subject, frontal_marks[key])
        points = []
        boxes = []
        diagnostics = {}
        for xy in frontal['pixels']:
            point, cloud = landmark(frontal['raw'], xy)
            points.append(point)
            boxes.append((cloud.min(axis=0), cloud.max(axis=0)))
        np.testing.assert_allclose(points, pilot['landmarks_mm'], atol=1e-10)
        for angle, indices in ANGLES.items():
            try:
                oblique = load_view(root, angle, subject, marks[key][angle])
                rotation, shift, residual, yaw = register(oblique, frontal, float(angle))
                checks = [landmark(oblique['raw'], xy) for xy in oblique['pixels']]
            except ValueError as error:
                diagnostics[angle] = {'exclusion': str(error)}
                continue
            displacements = [float(np.linalg.norm(points[index] - (point @ rotation + shift)))
                             for index, (point, _) in zip(indices, checks, strict=True)]
            diagnostics[angle] = {'depth_crop_agreement': oblique['depth_crop_agreement'], 'registration_yaw_deg': yaw,
                                  'heldout_surface_median_mm': residual, 'frontal_vs_oblique_marks_mm': displacements,
                                  'source_depth_sha256': oblique['source_depth_sha256'],
                                  'crop_depth_sha256': oblique['crop_depth_sha256']}
            # Mesh patches can align well even when a mislabeled or noisy reference moves a target.
            if max(displacements) > 15:
                diagnostics[angle]['exclusion'] = 'Frontal and transformed oblique landmarks disagree by over 15 mm'
                continue
            for index, (point, cloud) in zip(indices, checks, strict=True):
                projected = point @ rotation + shift
                points[index] = (points[index] + projected) / 2
                cloud = cloud @ rotation + shift
                lo, hi = boxes[index]
                boxes[index] = ((lo + cloud.min(axis=0) - residual) / 2,
                                (hi + cloud.max(axis=0) + residual) / 2)
        accepted = sum('exclusion' not in row for row in diagnostics.values())
        if accepted == 0:
            results[key] = {'exclusion': 'No geometrically valid oblique Kinect reference', 'views': diagnostics}
            continue
        nose, eye = np.linalg.norm(np.asarray(points)[[0, 2]] - np.asarray(points)[[1, 3]], axis=1)
        min_nose, max_nose = width_bounds(*boxes[:2])
        min_eye, max_eye = width_bounds(*boxes[2:])
        if min_eye <= 0:
            results[key] = {'exclusion': 'Reference uncertainty collapses the intercanthal distance', 'views': diagnostics}
            continue
        reference = {'ratio': float(nose / eye), 'ratio_interval': [min_nose / max_eye, max_nose / min_eye],
                     'widths_mm': [float(nose), float(eye)], 'views': diagnostics}
        results[key] = reference
        used[key] = dict(entry, reference=reference)
    methods = (APP, UV_CONTROL, REGIONAL, ROBUST, GEOMETRY_ONLY)
    original_rows = {i: stage[i] for i in used}
    report = {'references': results, 'marks_sha256': digest(marks_path), 'matched_subjects': list(used)}
    if used:
        report.update(frontal_only=compare_methods(original_rows, methods, APP),
                      registered_oblique=compare_methods(used, methods, APP),
                      registered_oblique_vs_uv=compare_methods(used, methods, UV_CONTROL))
    (root / 'reference-triad-results.json').write_text(json.dumps(report, indent=2) + '\n')
    for i, result in results.items():
        print(i, result.get('ratio'), result.get('ratio_interval'),
              [(view, r.get('heldout_surface_median_mm', r.get('exclusion'))) for view, r in result.get('views', {}).items()])
    for method, result in report.get('registered_oblique', {}).items():
        print(method, round(result['method']['mape'], 3), result['reference_perturbation_delta_pp'])


if __name__ == '__main__':
    main()
