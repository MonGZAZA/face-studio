"""Check non-target depth calibration on held-out visible mesh points."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_contour import points_frontmost
from ratio_depth_alignment import align_relative_depth
from ratio_geometry import project
from ratio_eye_width import fit_eye_width
from ratio_realdenseface import DenseLandmarkPrior
from score_cross_dataset_ratios import uv_assets
from score_dense_benchmark import measure
from score_eye_width import CropEnsembleEyeDetector, estimate_case, face_bounds, frozen_hashes
from ratio_rtmpose import FaceLandmarks
from score_regional_ratio import EYES
from scipy.optimize import least_squares


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='Evaluate all frozen AST subjects')
    parser.add_argument('--capture', help='Evaluate one frozen external capture folder')
    args = parser.parse_args()
    data = Path('research-data')
    template, faces, uv, anchors, ids, _ = uv_assets(data)
    cases = json.loads((data / 'eye-width-spread-anchors-ensemble-crops-ast.json').read_text())['cases']
    benchmark = json.loads((data / 'realdenseface-landmark-results.json').read_text())
    baseline = benchmark['ast']['subjects']
    models = json.loads((data / 'regional-shrinkage-results.json').read_text())['ast_face']
    folds = json.loads((data / 'ratio-comparison-exact/results.json').read_text())['folds']
    settings = {i: model for fold, model in zip(folds, models['fold_settings']['Reference-sensitive training-fold blend'])
                for i in fold}
    model = DenseLandmarkPrior(data)
    reference_uv = model.transfer_reference_uv(uv[ids])
    transferable = np.isfinite(reference_uv).all(axis=1)
    ids, reference_uv = ids[transferable], reference_uv[transferable]
    if len(ids) < 40:
        raise ValueError('Too few unambiguous non-target atlas correspondences')
    output = {}
    if args.capture:
        capture = data / args.capture
        run = data / 'dense-benchmark/uvfacefusion' / f'{args.capture}-all'
        cohort = 'multiface_pooled' if args.capture.startswith('multiface') else 'pan_shot_pooled'
        rows = json.loads((capture / 'input-manifest.json').read_text())['rows']
        physical = args.capture in benchmark['physical_scan_cases']
        baseline = benchmark['physical_scan_cases'][args.capture] if physical else benchmark[cohort]['subjects']
        subjects = [row['subject'] for row in rows if str(row['subject']) in baseline]
        hashes = frozen_hashes(run)
        detector = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))
        settings = {i: models['external_model']['Reference-sensitive training-fold blend'] for i in subjects}
        frames_root = capture / 'captures'
        destination = capture / 'depth-eye-results.json'
    else:
        run = data / 'dense-benchmark/uvfacefusion/all'
        frames_root = data / 'ratio-original-frames'
        hashes = frozen_hashes(run)
        subjects = models['subjects'] if args.all else (0, 10, 20, 30, 40)
        destination = data / ('depth-eye-ast-all.json' if args.all else 'depth-eye-pilot.json')
    for subject in subjects:
        folder = run / 'subjects' / str(subject)
        mesh, _ = read_ply(folder / 'result.ply')
        photo_paths = [frames_root / str(subject) / f'{i}.png' for i in range(5)]
        photo_hashes = [sha256(path.read_bytes()).hexdigest() for path in photo_paths]
        if photo_hashes != hashes[subject] or photo_hashes != baseline[str(subject)]['photo_sha256']:
            raise ValueError(f'Frozen photographs differ for subject {subject}')
        if args.capture:
            cases[str(subject)] = estimate_case(frames_root, run, subject, hashes[subject],
                                                 (template, faces, uv, anchors, ids, None), detector,
                                                 texture_cameras='spread')
        frames = [cv2.imread(str(path)) for path in photo_paths]
        sizes = [frame.shape[1::-1] for frame in frames]
        bounds = face_bounds(folder, sizes)
        pixels, pixel_sigma, eye_depth, eye_sigma, predicted, sigma = model.observe(
            frames, bounds, include_depth=True, reference_uv=reference_uv)
        cameras = np.asarray(cases[str(subject)]['projections'])
        projected = project(cameras, mesh)
        depths = np.c_[mesh, np.ones(len(mesh))] @ cameras[:, 2].T
        views, target_depth, target_sigma = [], [], []
        for i, ((width, height), projection) in enumerate(zip(sizes, projected, strict=True)):
            depth = depths[:, i]
            xy = projection[ids]
            valid = ((depth[ids] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < width)
                     & (xy[:, 1] >= 0) & (xy[:, 1] < height))
            front = faces[np.all(depth[faces] > 0, axis=1)]
            indices = np.flatnonzero(valid)
            visible = points_frontmost(np.c_[xy[indices], depth[ids[indices]]],
                                       projection, depth, front, .002 * np.median(depth))
            valid[indices] &= visible
            # Alternate spatial bins, so nearby samples are held out together.
            split = ((np.floor((template[ids, 0] + 1) / .12)
                      + np.floor((template[ids, 1] + 1) / .12)) % 2).astype(bool)
            train, test = valid & ~split, valid & split
            try:
                fit = align_relative_depth(predicted[i, train], depth[ids[train]], sigma[i, train])
            except ValueError as error:
                views.append({'failure': str(error), 'visible': int(valid.sum())})
                target_depth.append([0., 0.])
                target_sigma.append([float('inf'), float('inf')])
                continue
            residual = predicted[i, test] * fit['scale'] + fit['offset'] - depth[ids[test]]
            fit.update(visible=int(valid.sum()), heldout_count=int(test.sum()),
                       heldout_median_absolute_residual=float(np.median(abs(residual))) if len(residual) else None,
                       reference_extent_mesh_units=float(np.linalg.norm(mesh[ids].max(axis=0) - mesh[ids].min(axis=0))))
            views.append(fit)
            target_depth.append((eye_depth[i, 2:] * fit['scale'] + fit['offset']).tolist())
            target_sigma.append(np.hypot(eye_sigma[i, 2:] * fit['scale'],
                                         fit['heldout_median_absolute_residual'] or 0).tolist())
        _, initial = measure(mesh, anchors)
        eyes = initial[2:]
        errors = np.asarray(cases[str(subject)]['registration']['camera_median_residual_px'])
        fitted, visible = fit_eye_width(mesh, faces, cameras, eyes, pixels[:, 2:], pixel_sigma[:, 2:],
                                        camera_error=errors)
        width_2d = np.linalg.norm(np.diff(fitted[EYES]['points'], axis=0))
        base = baseline[str(subject)]
        separation = np.linalg.norm(eyes[1] - eyes[0])
        blend, cap = settings[subject]['blend'][1], settings[subject]['cap'][1]
        fitted_adjusted = separation * np.exp(blend * np.clip(np.log(width_2d / separation), -cap, cap))
        np.testing.assert_allclose(fitted_adjusted,
                                   base['eye_widths_mesh_units']['RealDenseFace eye observations'], rtol=1e-6)
        axis = (eyes[1] - eyes[0]) / separation
        target_depth, target_sigma = np.asarray(target_depth), np.asarray(target_sigma)
        pixels_sigma = np.hypot(pixel_sigma[:, 2:], errors[:, None, None])
        valid_eye = visible & np.isfinite(target_sigma) & (target_sigma > 0)

        def moved(parameters):
            return eyes + separation * (parameters[:3] + np.outer([-1., 1.], axis) * parameters[3] / 2)

        def residual(parameters):
            points = moved(parameters)
            image_error = ((project(cameras, points) - pixels[:, 2:]) / pixels_sigma)[visible]
            z = np.c_[points, np.ones(2)] @ cameras[:, 2].T
            depth_error = ((z.T - target_depth) / target_sigma)[valid_eye]
            return np.r_[image_error.ravel(), depth_error, parameters / .10]

        solution = least_squares(residual, np.zeros(4), bounds=(-.35, .35), loss='soft_l1', f_scale=2, max_nfev=70)
        width_depth = np.linalg.norm(np.diff(moved(solution.x), axis=0)) if solution.success else width_2d
        raw_width = separation
        adjusted = raw_width * np.exp(blend * np.clip(np.log(width_depth / raw_width), -cap, cap))
        prior_adjusted = base['eye_widths_mesh_units']['RealDenseFace eye observations']
        prior_ratio = base['predictions']['RealDenseFace eye observations']
        ratio = prior_ratio * prior_adjusted / adjusted
        reference = base['reference']['ratio'] if args.capture and not physical else base['reference']
        output[str(subject)] = {'views': views, 'reference_ratio': reference,
                                'photo_sha256': photo_hashes,
                                'baseline_ratio': prior_ratio, 'depth_ratio': ratio,
                                'baseline_eye_width': width_2d, 'depth_eye_width': width_depth,
                                'valid_eye_depth_observations': int(valid_eye.sum())}
        destination.with_suffix('.partial').write_text(json.dumps(output, indent=2) + '\n')
        print('Completed subject', subject, flush=True)
    destination.with_suffix('.partial').replace(destination)
    for label in ('baseline_ratio', 'depth_ratio'):
        print(label, np.mean([100 * abs(row[label] / row['reference_ratio'] - 1) for row in output.values()]))


if __name__ == '__main__':
    main()
