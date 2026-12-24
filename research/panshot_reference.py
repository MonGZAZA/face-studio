"""Lift independently marked Pan Shot Kinect landmarks into approximate 3D."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_verified(root, info):
    path = root / info['path']
    if sha256(path.read_bytes()).hexdigest() != info['sha256']:
        raise ValueError(f'Reference asset changed: {info["path"]}')
    return path


def depth_array(path):
    with Image.open(path) as image:
        pixels = np.asarray(image)
    if pixels.ndim != 2:
        raise ValueError('Expected one scientific depth channel')
    # Some archival TIFFs identify float32 words as integers. Decode by bits
    # only when those words contain finite positive floating-point ranges.
    if pixels.dtype.kind in 'ui' and np.max(pixels) > 1 << 28 and pixels.dtype.itemsize == 4:
        pixels = pixels.astype('<u4', copy=False).view('<f4')
    valid = pixels[(pixels > 0) & np.isfinite(pixels)]
    if not len(valid) or pixels.dtype.kind != 'f':
        raise ValueError('Archive did not contain interpretable floating-point range values')
    if not .1 <= np.median(valid) <= 10:
        raise ValueError('Unexpected scale in archival Kinect range values')
    return np.where(np.isfinite(pixels) & (pixels > 0), pixels, 0).astype(np.float32)


def locate_crop(native, cropped):
    height, width = cropped.shape
    mask = (cropped > 0).astype(np.uint8)
    if mask.sum() < 300 or height > native.shape[0] or width > native.shape[1]:
        raise ValueError('Kinect crop lacks enough reference depth support')
    residual = cv2.matchTemplate(native, cropped, cv2.TM_SQDIFF, mask=mask)
    _, _, (x, y), _ = cv2.minMaxLoc(residual)
    segment = native[y:y + height, x:x + width]
    valid = mask.astype(bool)
    match = np.isclose(cropped[valid], segment[valid], atol=1e-5, rtol=1e-6).mean()
    if match < .97:
        raise ValueError(f'Released depth crop could not be placed in the original image ({match:.1%} agreement)')
    return np.array([x, y]), float(match)


def rays(pixels, shape, focal_scale=1.):
    height, width = shape
    # Nominal Kinect v1 field of view. Treat both physical widths and the
    # resulting ratio as approximate without device-specific calibration.
    fov = (57, 43) if width >= height else (43, 57)
    focal = np.array([width, height]) / (2 * np.tan(np.deg2rad(fov) / 2)) * focal_scale
    centered = (pixels - (np.array([width, height]) - 1) / 2) / focal
    return np.c_[centered, np.ones(len(pixels))]


def reference_observation(native, pixels):
    points = np.round(pixels).astype(int)

    def gather(x, y):
        if x < 1 or y < 1 or x + 1 >= native.shape[1] or y + 1 >= native.shape[0]:
            raise ValueError('Kinect reference pixel is outside the native frame')
        values = native[y - 1:y + 2, x - 1:x + 2]
        return values[values > 0]

    neighborhoods = [gather(x, y) for x, y in points]
    if any(len(values) < 5 for values in neighborhoods):
        raise ValueError('Too few depth samples around one or more landmarks')
    depths = np.array([np.median(values) for values in neighborhoods])
    xyz = 1000 * depths[:, None] * rays(pixels, native.shape)
    nose, eye = np.linalg.norm(xyz[::2] - xyz[1::2], axis=1)
    offsets = np.array(list(product(range(-2, 3), repeat=2)))
    intervals = []
    for left, right in ((0, 1), (2, 3)):
        ranges = []
        for factor in (.97, 1., 1.03):
            clouds = []
            for i in (left, right):
                candidates = pixels[i] + offsets
                depths = np.unique(neighborhoods[i])
                clouds.append((depths[:, None, None] * rays(candidates, native.shape, factor)[None]).reshape(-1, 3))
            distances = np.linalg.norm(clouds[0][:, None] - clouds[1][None, :], axis=-1)
            ranges.extend([distances.min(), distances.max()])
        intervals.append((min(ranges), max(ranges)))
    (min_nose, max_nose), (min_eye, max_eye) = intervals
    if min_eye <= 0:
        raise ValueError('Depth uncertainty cannot resolve the two eye corners')
    return {'ratio': float(nose / eye), 'approximate_widths_mm': [float(nose), float(eye)],
            'ratio_interval': [float(min_nose / max_eye), float(max_nose / min_eye)],
            'landmarks_mm': xyz.tolist(), 'landmarks_native_px': pixels.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=Path('research-data/pan-shot'))
    root = parser.parse_args().capture
    manifest_path = root / 'input-manifest.json'
    reference_manifest_path = root / 'reference-input-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    reference_assets = json.loads(reference_manifest_path.read_text())
    annotations = json.loads((root / 'reference-marks.json').read_text())
    subjects = {}
    for row in manifest['rows']:
        label = str(row['subject'])
        entry = annotations[label]
        ref = reference_assets[label]
        if entry['color_sha256'] != ref['kinect_color']['sha256']:
            raise ValueError('Landmarks were not marked on the frozen reference image')
        if 'exclusion' in entry:
            subjects[label] = {'exclusion': entry['exclusion']}
            continue
        color = read_verified(root, ref['kinect_color'])
        crop = depth_array(read_verified(root, ref['kinect_cropped_depth']))
        native = depth_array(read_verified(root, ref['kinect_raw_depth']))
        with Image.open(color) as im:
            if im.size != crop.shape[::-1]:
                raise ValueError('Kinect color and range crops have different dimensions')
        try:
            offset, agreement = locate_crop(native, crop)
            pixels = np.asarray(entry['landmarks_crop_px'], dtype=float)
            if pixels.shape != (4, 2) or not np.isfinite(pixels).all():
                raise ValueError('Expected four annotated reference pixels')
            subjects[label] = reference_observation(native, pixels + offset)
            subjects[label].update(crop_offset_xy=offset.tolist(), crop_depth_agreement=agreement)
        except ValueError as error:
            subjects[label] = {'exclusion': str(error)}
    report = {'manifest_sha256': sha256(manifest_path.read_bytes()).hexdigest(),
              'reference_manifest_sha256': sha256(reference_manifest_path.read_bytes()).hexdigest(),
              'annotation_sha256': sha256((root / 'reference-marks.json').read_bytes()).hexdigest(),
              'reference_type': 'Independent Kinect frontal range observation with nominal intrinsics',
              'subjects': subjects}
    (root / 'reference-results.json').write_text(json.dumps(report, indent=2) + '\n')
    for label, row in subjects.items():
        print(label, row.get('ratio'), row.get('ratio_interval'), row.get('exclusion'))


if __name__ == '__main__':
    main()
