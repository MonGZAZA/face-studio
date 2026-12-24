"""Compare eye observations with independently triangulated landmarks projected into the input images."""
import json
from pathlib import Path

import cv2
import numpy as np

from multiface_holdout_reference import heldout_cases
from ratio_realdenseface import DenseLandmarkPrior
from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import HELDOUT_CAPTURES
from score_eye_detector_consensus import digest
from ratio_eye_width import eye_observations
from score_eye_width import CropEnsembleEyeDetector, face_bounds, frozen_hashes
from score_view_subsets import read


def main():
    data = Path('research-data')
    cv2.setNumThreads(1)
    dense = DenseLandmarkPrior(data)
    rtm_single = FaceLandmarks(data / 'rtmpose-wflw.onnx')
    rtm = CropEnsembleEyeDetector(rtm_single)
    report = {}
    for capture in HELDOUT_CAPTURES.values():
        folder = data / capture
        run = data / 'dense-benchmark/uvfacefusion' / f'{capture}-all'
        hashes = frozen_hashes(run)
        reference = {i: r for i, _, _, r in heldout_cases(folder)}
        for row in read(folder / 'input-manifest.json')['rows']:
            i = row['subject']
            points = np.asarray(reference[i]['reference_points_mm'])
            views, frames, targets = [], [], []
            for j, view in enumerate(row['photos']):
                file = folder / 'captures' / str(i) / f'{j}.png'
                if digest(file) != view['sha256'] or view['sha256'] != hashes[i][j]:
                    raise ValueError(f'Unmatched photo for {capture}/{i}/{j}')
                frames.append(cv2.imread(str(file)))
                extrinsics = np.asarray(view['extrinsics'])
                image_points, _ = cv2.projectPoints(points, cv2.Rodrigues(extrinsics[:, :3])[0],
                                                    extrinsics[:, 3], np.asarray(view['intrinsics']),
                                                    np.asarray(view['distortion']))
                targets.append(image_points[:, 0])
                views.append(abs(view['yaw']) <= 35)
            visible = np.asarray(views, dtype=bool)
            targets = np.asarray(targets)[visible]
            bounds = face_bounds(run / 'subjects' / str(i), [frame.shape[1::-1] for frame in frames])
            sizes = np.asarray([max(high - low) for low, high in bounds])[visible]
            used_frames = [frame for frame, keep in zip(frames, visible, strict=True) if keep]
            used_bounds = [box for box, keep in zip(bounds, visible, strict=True) if keep]
            rtm_points, _ = rtm.observations(used_frames, used_bounds)
            rtm_once, _ = eye_observations([rtm_single.distributions(frame, box)
                                            for frame, box in zip(used_frames, used_bounds, strict=True)])
            dense_samples = []
            for zoom, dx, dy in rtm.changes:
                crops = []
                for low, high in used_bounds:
                    size = high - low
                    center = (low + high) / 2 + size * [dx, dy]
                    half = size * zoom / 2
                    crops.append(np.stack((center - half, center + half)))
                dense_samples.append(dense.observe(used_frames, crops)[0][:, 2:])
            eye = targets[:, 2:]
            methods = {}
            for label, estimate in (('RTMPose ensemble', rtm_points), ('RTMPose single crop', rtm_once),
                                    ('RealDenseFace single crop', dense_samples[0]),
                                    ('RealDenseFace ensemble', np.median(dense_samples, axis=0))):
                errors = np.linalg.norm(estimate - eye, axis=-1)
                target_width = np.linalg.norm(eye[:, 1] - eye[:, 0], axis=-1)
                width = np.linalg.norm(estimate[:, 1] - estimate[:, 0], axis=-1)
                signed_width_error = 100 * (width / target_width - 1)
                methods[label] = {'eye_error_px': float(errors.mean()),
                                  'eye_error_face_span_percent': float(100 * np.mean(errors / sizes[:, None])),
                                  'projected_eye_width_relative_error_percent':
                                      float(np.mean(abs(signed_width_error))),
                                  'projected_eye_width_signed_bias_percent': float(signed_width_error.mean()),
                                  'per_photo_eye_width_signed_error_percent': signed_width_error.tolist()}
            report[str(i)] = {'identity': row['identity'], 'photo_indices': np.flatnonzero(visible).tolist(),
                              'photo_yaw_deg': [float(view['yaw'])
                                                for view, keep in zip(row['photos'], visible, strict=True) if keep],
                              'methods': methods}
    root = data / 'realdenseface-landmark-projection.json'
    root.write_text(json.dumps(report, indent=2) + '\n')
    for name in next(iter(report.values()))['methods']:
        records = [r['methods'][name] for r in report.values()]
        print(name, {k: round(float(np.mean([r[k] for r in records])), 3)
                     for k, value in records[0].items() if isinstance(value, float)})


if __name__ == '__main__':
    main()
