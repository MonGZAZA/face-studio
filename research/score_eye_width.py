"""Evaluate RTMPose inner-eye fits on the same five photos as UVFaceFusion."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_eye_width import eye_observations, fit_eye_width
from ratio_geometry import project
from ratio_multiview_refinement import photo_correspondences, refine_eyes, register_to_cameras, spread_camera_anchors
from ratio_rtmpose import FaceLandmarks, PROXY_POINTS
from ratio_texture_cameras import refine_texture_cameras
from ratio_uv_anchors import estimate_uv_cameras, share_camera_focal_length
from score_cross_dataset_ratios import UV_BASE, CALIBRATED, HELDOUT_CAPTURES, uv_assets
from score_dense_benchmark import calibrate_in_training_folds, compare, measure
from score_multiview_refinement import measurements


def face_bounds(folder, sizes):
    """Undo UVFaceFusion's square crop for the full face-mask bounds."""
    bounds = []
    for view, (width, height) in enumerate(sizes):
        mask = np.load(folder / 'mask' / f'{view}.npy', allow_pickle=False)
        y, x = np.where(mask > .8)
        if len(x) < 64:
            raise ValueError('Too few face mask pixels to crop RTMPose')
        side = min(width, height)
        origin = np.array([(width - side) // 2, (height - side) // 2])
        corners = np.percentile(np.c_[x, y], [1, 99], axis=0)
        bounds.append((corners + .5) * side / mask.shape[0] + origin - .5)
    return bounds


class SpigaEyeDetector:
    """Use the published WFLW SPIGA model with its own crop and decoder."""

    def __init__(self, model):
        import torch
        from spiga.inference.config import ModelConfig
        from spiga.inference.framework import SPIGAFramework

        config = ModelConfig('wflw', load_model_url=False)
        config.model_weights_path = str(model.parent)
        self.framework = SPIGAFramework(config)
        self.inference_mode = torch.inference_mode

    def observations(self, frames, bounds):
        points, sigma = [], []
        with self.inference_mode():
            for frame, (low, high) in zip(frames, bounds, strict=True):
                box = np.r_[low, high - low]
                prediction = self.framework.inference(frame, [box.tolist()])
                points.append(np.asarray(prediction['landmarks'])[0, PROXY_POINTS[2:]])
                # SPIGA supplies coordinates. Use the same nominal uncertainty
                # for both eyes, expressed in equivalent 256px crop pixels.
                sigma.append(np.full((2, 2), 3 * max(box[2:]) / 256))
        return np.asarray(points), np.asarray(sigma)


class CropEnsembleEyeDetector:
    """Fuse five crop predictions in native pixels and measure their disagreement."""

    changes = ((1., 0., 0.), (.92, -.025, 0.), (.92, .025, 0.),
               (1.08, 0., -.025), (1.08, 0., .025))

    def __init__(self, detector):
        self.detector = detector

    def observations(self, frames, bounds):
        centers, uncertainties = [], []
        for frame, (low, high) in zip(frames, bounds, strict=True):
            center = (low + high) / 2
            extent = high - low
            perturbed = []
            for scale, dx, dy in self.changes:
                origin = center + extent * [dx, dy]
                half = extent * scale / 2
                perturbed.append(np.stack((origin - half, origin + half)))
            if isinstance(self.detector, FaceLandmarks):
                samples, _ = eye_observations([self.detector.distributions(frame, box) for box in perturbed])
            else:
                boxes = [np.r_[box[0], box[1] - box[0]].tolist() for box in perturbed]
                with self.detector.inference_mode():
                    prediction = self.detector.framework.inference(frame, boxes)
                samples = np.asarray(prediction['landmarks'])[:, PROXY_POINTS[2:]]
            median = np.median(samples, axis=0)
            spread = 1.4826 * np.median(np.abs(samples - median), axis=0)
            centers.append(median)
            uncertainties.append(np.hypot(3 * max(extent) / 256, spread))
        return np.asarray(centers), np.asarray(uncertainties)


def estimate_case(capture, run, subject, hashes, assets, detector, rig_views=None, shared_focal=False,
                  texture_cameras=None):
    template, faces, uv, anchors, _, _ = assets
    folder = run / 'subjects' / str(subject)
    view_count = len(hashes)
    paths = [capture / str(subject) / f'{i}.png' for i in range(view_count)]
    if [sha256(path.read_bytes()).hexdigest() for path in paths] != hashes:
        raise ValueError(f'Frozen five-photo hashes changed for {capture.name}/{subject}')
    mesh, topology = read_ply(folder / 'result.ply')
    if not np.array_equal(faces, topology):
        raise ValueError('Unexpected UVFaceFusion topology')
    frames = [cv2.imread(str(path)) for path in paths]
    sizes = [frame.shape[1::-1] for frame in frames]
    bounds = face_bounds(folder, sizes)
    targets = np.array([anchor['uv'] for anchor in anchors])
    use_spread = texture_cameras in ('spread', 'spread-lightglue')
    selected_anchors = spread_camera_anchors(template, uv, targets) if use_spread else None
    ids, pixels = photo_correspondences(folder, template, uv, frames, selected_anchors)
    registration = {}
    if rig_views is None and texture_cameras == 'vggt':
        record = json.loads((folder / 'vggt-camera-head.json').read_text())
        if record['photo_sha256'] != hashes:
            raise ValueError('VGGT cameras were predicted from different photos')
        processed = [folder / 'mv_image' / f'{i}.png' for i in range(view_count)]
        if [sha256(p.read_bytes()).hexdigest() for p in processed] != record['preprocessed_sha256']:
            raise ValueError('The prepared VGGT camera images changed')
        native = []
        for k, e, (width, height) in zip(record['intrinsics'], record['extrinsics'], sizes, strict=True):
            side = min(width, height)
            x, y = (width - side) // 2, (height - side) // 2
            scale = side / record['image_size']
            affine = np.array([[scale, 0, x + .5 * scale - .5], [0, scale, y + .5 * scale - .5], [0, 0, 1.]])
            native.append(affine @ np.asarray(k) @ np.asarray(e))
        cameras = np.asarray(native)
        try:
            mesh, registration = register_to_cameras(mesh, cameras, ids, pixels)
        except ValueError as error:
            # Keep the same subject in the comparison, and make the fallback visible.
            cv2.setRNGSeed(2718 + subject)
            cameras, residual = estimate_uv_cameras(mesh[ids], pixels, sizes)
            residual = np.asarray(residual) * np.array([min(size) for size in sizes]) / 512
            registration = {'vggt_registration_failure': str(error), 'camera_median_residual_px': residual.tolist()}
        else:
            registration['vggt_units_per_mesh_unit'] = registration.pop('mm_per_mesh_unit')
            residual = np.full(view_count, registration['median_reprojection_px'])
    elif rig_views is None:
        cv2.setRNGSeed(2718 + subject)
        cameras, residual = estimate_uv_cameras(mesh[ids], pixels, sizes)
        if shared_focal:
            cameras, residual, focal = share_camera_focal_length(cameras, mesh[ids], pixels, sizes)
            registration['focal_per_long_edge'] = focal
        if texture_cameras in ('sift', 'lightglue', 'spread-lightglue'):
            matcher = texture_cameras.removeprefix('spread-')
            cameras, residual, texture = refine_texture_cameras(
                cameras, mesh[ids], pixels, frames, folder, targets, method=matcher)
            registration.update(texture)
        registration['camera_anchor_count'] = len(ids)
        registration['camera_anchor_bounds_xy'] = np.array([template[ids, :2].min(axis=0),
                                                            template[ids, :2].max(axis=0)]).tolist()
        residual = np.asarray(residual) * np.array([min(size) for size in sizes]) / 512
        registration['camera_median_residual_px'] = residual.tolist()
    else:
        cameras = []
        for i, view in enumerate(rig_views):
            intrinsics, extrinsics, distortion = (np.asarray(view[key]) for key in
                                                  ('intrinsics', 'extrinsics', 'distortion'))
            cameras.append(intrinsics @ extrinsics)
            valid = np.isfinite(pixels[i]).all(axis=1)
            pixels[i, valid] = cv2.undistortPoints(
                pixels[i, valid], intrinsics, distortion, P=intrinsics).reshape(-1, 2)
            bounds[i] = cv2.undistortPoints(bounds[i], intrinsics, distortion, P=intrinsics).reshape(-1, 2)
            frames[i] = cv2.undistort(frames[i], intrinsics, distortion)
        cameras = np.asarray(cameras)
        mesh, registration = register_to_cameras(mesh, cameras, ids, pixels)
        residual = np.full(view_count, registration['median_reprojection_px'])
    _, initial = measure(mesh, anchors)
    fits = {}
    if isinstance(detector, FaceLandmarks):
        distributions = [detector.distributions(frame, points) for frame, points in zip(frames, bounds, strict=True)]
        # The earlier SimCC optimizer uses millimetre-sized bounds. Normalize
        # solely from the mesh eye width so it can run without rig scale.
        scale = 33 / np.linalg.norm(initial[2] - initial[3]) if rig_views is None else 1.
        scaled_cameras = cameras.copy()
        scaled_cameras[:, :, :3] /= scale
        distribution_fit, peak_fit = refine_eyes(initial[2:] * scale, scaled_cameras, distributions)
        fits = {'Original RTMPose peaks': {'points': peak_fit / scale, 'views_per_eye': [view_count] * 2},
                'Original RTMPose distributions': {'points': distribution_fit / scale, 'views_per_eye': [view_count] * 2}}
        observations = eye_observations(distributions)
    else:
        observations = detector.observations(frames, bounds)
    point_fits, visible = fit_eye_width(mesh, faces, cameras, initial[2:], *observations, camera_error=residual)
    fits.update(point_fits)
    return {
        'photo_sha256': hashes,
        'registration': registration,
        'estimates': {UV_BASE: measurements(initial).tolist(), **{
            name: measurements(np.vstack((initial[:2], entry['points']))).tolist()
            for name, entry in fits.items()}},
        'views_per_eye': {name: entry['views_per_eye'] for name, entry in fits.items()},
        'detector_pixels': observations[0].tolist(),
        'detector_sigma_px': observations[1].tolist(),
        'predicted_visibility': visible.tolist(),
        'projections': cameras.tolist(),
        'initial_eye_points': initial[2:].tolist(),
    }


def frozen_hashes(run):
    groups = {}
    rows = json.loads((run / 'inputs.json').read_text())['input_images']
    for subject, view, digest in rows:
        groups.setdefault(subject, {})[view] = digest
    return {subject: [entries[i] for i in range(len(entries))] for subject, entries in groups.items()}


def score_ast(data, previous, assets, detector, shared_focal, texture_cameras):
    ast = previous['ast_face']
    run = data / 'dense-benchmark/uvfacefusion/all'
    hashes = frozen_hashes(run)
    subjects = ast['subjects']
    folds = json.loads((data / 'ratio-comparison-exact/results.json').read_text())['folds']
    from ast_label_sensitivity import reference_definitions

    labels = reference_definitions(data)[0]
    cases = {}
    for i in subjects:
        cases[i] = estimate_case(data / 'ratio-original-frames', run, i, hashes[i], assets, detector,
                                 shared_focal=shared_focal, texture_cameras=texture_cameras)
        if len(cases) % 12 == 0:
            print(f'AST-Face {len(cases)}/{len(subjects)}', flush=True)
    truth = np.array([labels[i] for i in subjects])
    base = np.asarray(ast['per_subject'][UV_BASE + CALIBRATED])
    metrics, scalars = {}, {}
    for method in cases[subjects[0]]['estimates']:
        values = {i: cases[i]['estimates'][method][2] for i in subjects}
        vector = np.array([values[i] for i in subjects])
        metrics[method] = compare(vector, base, truth)
        metrics[method + CALIBRATED] = compare(
            calibrate_in_training_folds(values, labels, subjects, folds), base, truth)
        scalars[method] = float(np.exp(np.median(np.log(truth / vector))))
    return {'metrics': metrics, 'external_scalars': scalars, 'cases': cases}


def score_external(data, previous, assets, detector, scalars, shared_focal, texture_cameras):
    out = {}
    captures = {'multiface_pilot': 'multiface-pilot', 'stirling_public': 'stirling-public',
                'cafca_synthetic': 'cafca-sample', **HELDOUT_CAPTURES}
    for cohort, name in captures.items():
        if cohort not in previous:
            continue
        capture = data / name
        run = data / 'dense-benchmark/uvfacefusion' / f'{name}-all'
        hashes = frozen_hashes(run)
        rigs = {}
        if cohort in HELDOUT_CAPTURES:
            manifest = json.loads((capture / 'input-manifest.json').read_text())
            rigs = {row['subject']: row['photos'] for row in manifest['rows']}
        cases = {}
        for key, entry in previous[cohort].items():
            i = int(key)
            if i not in hashes or not (run / 'subjects' / str(i) / 'result.ply').exists():
                continue
            if hashes[i] != entry['photo_sha256']:
                raise ValueError('External photo hashes differ from the scored cohort')
            camera_label = ('estimated camera with spread anchors and LightGlue' if texture_cameras == 'spread-lightglue' else
                            'estimated camera with spread anchors' if texture_cameras == 'spread' else
                            'estimated camera from VGGT' if texture_cameras == 'vggt' else
                            'estimated camera with texture matches' if texture_cameras else
                            'estimated camera with shared focal length' if shared_focal else 'estimated camera')
            modes = {camera_label: None}
            if i in rigs and not (shared_focal or texture_cameras):
                modes['known rig'] = rigs[i]
            results = {}
            truth = np.asarray(entry['reference']['measurements'])
            for mode, rig in modes.items():
                case = estimate_case(capture / 'captures', run, i, hashes[i], assets, detector, rig,
                                     shared_focal, texture_cameras)
                case['ratios'] = {}
                for method, values in case['estimates'].items():
                    case['ratios'][method] = values[2]
                    if method in scalars:
                        case['ratios'][method + CALIBRATED] = values[2] * scalars[method]
                case['absolute_relative_error_percent'] = {
                    method: float(100 * abs(value / truth[2] - 1)) for method, value in case['ratios'].items()}
                if rig is None and i in rigs and 'metric_registration' in entry:
                    source_scale = entry['metric_registration']['mm_per_mesh_unit']
                    scale = source_scale / case['registration'].get('vggt_units_per_mesh_unit', 1.)
                    case['posthoc_rig_scale_mm_per_estimate_unit'] = scale
                    case['signed_width_error_after_rig_scale_mm'] = {
                        method: (np.asarray(values[:2]) * scale - truth[:2]).tolist()
                        for method, values in case['estimates'].items()}
                if rig is not None:
                    case['signed_width_error_mm'] = {
                        method: (np.asarray(values[:2]) - truth[:2]).tolist()
                        for method, values in case['estimates'].items()}
                    cameras = np.asarray(case['projections'])
                    expected = project(cameras, np.asarray(entry['reference']['reference_points_mm'])[2:])
                    initial = project(cameras, np.asarray(case['initial_eye_points']))
                    if np.linalg.norm(expected[:, ::-1] - initial) < np.linalg.norm(expected - initial):
                        expected = expected[:, ::-1]
                    case['detector_reprojection_abs_reference_px'] = np.linalg.norm(
                        np.asarray(case['detector_pixels']) - expected, axis=-1).tolist()
                results[mode] = case
                print(name, i, mode, {method: round(value, 2) for method, value in
                                      case['absolute_relative_error_percent'].items()}, flush=True)
            cases[i] = {'reference': entry['reference'], 'modes': results}
        out[cohort] = cases
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--phase', required=True, choices=('ast', 'external'))
    parser.add_argument('--detector', default='rtmpose', choices=('rtmpose', 'spiga'))
    parser.add_argument('--shared-focal', action='store_true')
    parser.add_argument('--ensemble-crops', action='store_true')
    parser.add_argument('--keep-calibration', action='store_true',
                        help='For external camera ablations, use scalars from the unmodified camera fit')
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument('--texture-cameras', nargs='?', const='sift', choices=('sift', 'lightglue', 'spread-lightglue'))
    camera_group.add_argument('--vggt-cameras', action='store_true')
    camera_group.add_argument('--spread-anchors', action='store_true')
    args = parser.parse_args()
    data = args.data
    previous = json.loads((data / 'cross-dataset-ratios.json').read_text())
    assets = uv_assets(data)
    if args.detector == 'rtmpose':
        model = data / 'rtmpose-wflw.onnx'
        detector = FaceLandmarks(model)
        filename = 'eye-width'
    else:
        model = data / 'spiga_wflw.pt'
        detector = SpigaEyeDetector(model)
        filename = 'eye-width-spiga'
    base_filename = filename + ('-ensemble-crops' if args.ensemble_crops else '')
    if args.shared_focal:
        filename += '-shared-focal'
    camera_solver = 'spread' if args.spread_anchors else 'vggt' if args.vggt_cameras else args.texture_cameras
    if args.spread_anchors:
        filename += '-spread-anchors'
    elif args.vggt_cameras:
        filename += '-vggt-cameras'
    elif args.texture_cameras:
        suffixes = {'sift': '-texture-cameras', 'lightglue': '-lightglue-cameras',
                    'spread-lightglue': '-spread-lightglue-cameras'}
        filename += suffixes[args.texture_cameras]
    identifier = {'detector_sha256': sha256(model.read_bytes()).hexdigest(), 'crop': 'full UVFaceFusion face mask'}
    if camera_solver and camera_solver != 'sift':
        identifier['camera_solver'] = camera_solver
    if args.ensemble_crops:
        detector = CropEnsembleEyeDetector(detector)
        filename += '-ensemble-crops'
        identifier['crop'] = 'median of five fixed face-mask crops'
    if args.phase == 'ast':
        if args.keep_calibration:
            parser.error('--keep-calibration is for the external phase')
        output = score_ast(data, previous, assets, detector, args.shared_focal, camera_solver)
    else:
        ast_file = data / f'{base_filename if args.keep_calibration else filename}-ast.json'
        if not ast_file.is_file():
            raise SystemExit(f'Run the AST phase first to create {ast_file.name}')
        trained = json.loads(ast_file.read_text())
        if any(trained.get(key) != value for key, value in identifier.items()
               if key != 'camera_solver' or not args.keep_calibration):
            raise ValueError('The detector or crop differs from the AST calibration run')
        scalars = trained['external_scalars']
        output = {'cohorts': score_external(data, previous, assets, detector, scalars, args.shared_focal,
                                            camera_solver), 'scalars': scalars}
        output['calibration_source'] = ast_file.name
        if args.keep_calibration:
            filename += '-kept-calibration'
    output.update(identifier)
    (data / f'{filename}-{args.phase}.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
