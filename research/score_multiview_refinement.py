"""Compare five-photo alar and inner-canthus estimates on the Multiface pilot."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_multiview_refinement import photo_correspondences, refine_eyes, refine_nose, register_to_cameras
from ratio_rtmpose import FaceLandmarks
from score_dense_benchmark import measure, reference_anchors
from score_multiface_pilot import camera_blocks


def measurements(points):
    nose = np.linalg.norm(points[0] - points[1])
    eyes = np.linalg.norm(points[2] - points[3])
    return np.array([nose, eyes, nose / eyes])


def frozen_uv_calibration(data):
    with (data / 'ratio-comparison-exact/predictions.csv').open(newline='') as file:
        ast = {int(row['subject']): float(row['reference_ratio']) for row in csv.DictReader(file)}
    uv = json.loads((data / 'dense-benchmark/all/results.json').read_text())['uvfacefusion']
    predictions = dict(zip(uv['subjects'], uv['predictions'], strict=True))
    return float(np.exp(np.median([np.log(reference / predictions[key]) for key, reference in ast.items()])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    data = args.data
    pilot = data / 'multiface-pilot'
    report = json.loads((pilot / 'pilot-results.json').read_text())
    ref = report['reference']
    photo_info = report['provenance']['photos']
    hashes = [row['sha256'] for row in photo_info]
    paths = [pilot / 'captures/0' / f'{i}.png' for i in range(5)]
    if [sha256(path.read_bytes()).hexdigest() for path in paths] != hashes:
        raise ValueError('The photo files do not match the frozen pilot')
    frames = [cv2.imread(str(path)) for path in paths]
    if any(frame is None for frame in frames):
        raise ValueError('A pilot capture could not be decoded')
    if sha256((pilot / '001614-reference.obj').read_bytes()).hexdigest() != report['mesh_sha256']:
        raise ValueError('The archived pilot reference mesh changed')
    mica = json.loads((pilot / 'mica-predictions.json').read_text())
    if mica['photo_sha256'] != hashes or np.asarray(mica['per_photo_landmarks_mm']).shape != (5, 4, 3):
        raise ValueError('MICA did not produce four points on each of the same five photos')

    uv_run = data / 'dense-benchmark/uvfacefusion/multiface-pilot-all'
    uv_inputs = json.loads((uv_run / 'inputs.json').read_text())
    if [row[2] for row in uv_inputs['input_images']] != hashes:
        raise ValueError('UVFaceFusion did not use the same five photos')
    uv_folder = uv_run / 'subjects/0'
    vertices, faces = read_ply(uv_folder / 'result.ply')
    asset = data / 'UVFaceFusion/assets'
    template, template_faces = read_ply(asset / 'canonical_mesh_flame.ply')
    if not np.array_equal(faces, template_faces):
        raise ValueError('UVFaceFusion topology does not match its canonical template')
    uvs = np.load(asset / 'canonical_mesh_flame_uvs.npy', allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    blocks = camera_blocks(pilot / 'metadata.tar')
    intrinsics, extrinsics = (np.stack(items) for items in zip(*(blocks[row['camera']] for row in photo_info)))
    projections = intrinsics @ extrinsics
    ids, pixels = photo_correspondences(uv_folder, template, uvs, frames)
    mesh, registration = register_to_cameras(vertices, projections, ids, pixels)
    _, initial = measure(mesh, anchors)
    print('UVFaceFusion registration:', registration, flush=True)

    replay = json.loads((pilot / 'face-studio-replay.json').read_text())['rows'][0]
    if replay['sha256'] != hashes:
        raise ValueError('RTMPose crop landmarks refer to different photos')
    normalized = np.asarray(replay['landmarks']).reshape(5, 468, 3)
    detections = FaceLandmarks(data / 'rtmpose-wflw.onnx')
    distributions = [detections.distributions(image, points[:, :2] * np.array(image.shape[1::-1]))
                     for image, points in zip(frames, normalized, strict=True)]
    eyes, eye_peaks = refine_eyes(initial[2:], projections, distributions)
    nose, contour = refine_nose(mesh, faces, initial[:2], extrinsics, intrinsics, frames)
    raw = measurements(initial)
    calibration = frozen_uv_calibration(data)
    # The existing scalar was trained on the ratio alone. Preserve the measured
    # widths and score its independently calibrated ratio as a scalar output.
    calibrated = raw.copy()
    calibrated[2] *= calibration
    refined = measurements(np.vstack((nose, eyes)))
    refined_calibrated = refined.copy()
    refined_calibrated[2] *= calibration
    truth = np.array([ref['nasal_width_mm'], ref['inner_eye_distance_mm'], ref['ratio']])
    estimates = {
        'UVFaceFusion': raw,
        'UVFaceFusion + frozen AST-Face ratio calibration': calibrated,
        'UVFaceFusion + inner-eye peaks': measurements(np.vstack((initial[:2], eye_peaks))),
        'UVFaceFusion + inner-eye distributions': measurements(np.vstack((initial[:2], eyes))),
        'UVFaceFusion + nasal contour': measurements(np.vstack((nose, initial[2:]))),
        'UVFaceFusion + nasal contour and inner-eye distributions': refined,
        'UVFaceFusion + both refinements and frozen ratio calibration': refined_calibrated,
        'MICA + five-mesh mean': measurements(np.asarray(mica['per_photo_landmarks_mm']).mean(axis=0)),
    }

    fields = ('nasal_width_mm', 'inner_eye_distance_mm', 'ratio')
    output = {
        'capture': report['provenance']['capture'],
        'photo_sha256': hashes,
        'reference': ref,
        'uvfacefusion_metric_registration': registration,
        'uvfacefusion_ratio_calibration': calibration,
        'nasal_contour': contour,
        'mica': {key: mica[key] for key in ('method', 'mica_revision', 'mica_checkpoint_sha256', 'antelope_detector_sha256')},
        'results': {},
    }
    for name, predicted in estimates.items():
        output['results'][name] = {
            key: {'prediction': float(value), 'signed_error': float(value - target),
                  'absolute_error': float(abs(value - target)),
                  'absolute_relative_error_percent': float(abs(value / target - 1) * 100)}
            for key, value, target in zip(fields, predicted, truth, strict=True)
        }
        print(f'{name:57} estimate {np.round(predicted, 4)}  error {np.round(predicted - truth, 4)}')
    (pilot / 'refinement-results.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
