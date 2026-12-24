"""Run the same local UV fit, baseline, and frozen calibration across captures."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ast_label_sensitivity import reference_definitions
from dense_ply_io import read_ply
from ratio_depth_profiles import DepthProfileReadout
from ratio_surface_readout import SurfaceReadout
from ratio_uv_anchors import estimate_uv_cameras, refine_uv_anchors, uv_observations
from score_dense_benchmark import barycentric, calibrate_in_training_folds, compare, measure, reference_anchors, vgg_reference
from score_multiview_refinement import measurements


STIRLING_MARKS = np.array([[639, 818], [1596, 821], [609, 666], [1631, 690]])
UV_BASE = 'UVFaceFusion'
UV_LOCAL = 'Local UV anchors'
UV_PRIOR = 'Local UV anchors with mesh prior'
SURFACE = 'Anatomical surface readout'
DIFFUSION = 'UVFaceFusion + released DiffusionNet head'
DIFFUSION_LOCAL = 'UVFaceFusion + anatomically bounded DiffusionNet head'
DEPTH_PROFILES = ('Nasal depth profiles', 'Inner-eye depth profiles', 'Combined depth profiles',
                  'Matched curvature profiles')
VGG = 'VGGTFace'
CALIBRATED = ' + AST-Face calibration'
HELDOUT_CAPTURES = {
    'multiface_heldout_cameras': 'multiface-holdout',
    'multiface_expansion_cameras': 'multiface-expansion',
}


def stirling_reference(folder):
    """Lift independently marked scan texture pixels through their UV triangles."""
    vertices, texcoords, faces = [], [], []
    with (folder / 'M1000_N.obj').open() as scan:
        for line in scan:
            cells = line.split()
            if not cells:
                continue
            if cells[0] == 'v':
                vertices.append([float(x) for x in cells[1:4]])
            elif cells[0] == 'vt':
                texcoords.append([float(x) for x in cells[1:3]])
            elif cells[0] == 'f':
                polygon = [tuple(int(x) - 1 for x in vertex.split('/')[:2]) for vertex in cells[1:]]
                faces.extend((polygon[0], polygon[i], polygon[i + 1]) for i in range(1, len(polygon) - 1))
    mesh_mm = np.array(vertices) * 1000
    faces = np.asarray(faces)
    triangles = np.asarray(texcoords)[faces[:, :, 1]]
    with Image.open(folder / 'M1000_N.jpg') as texture:
        size = np.array(texture.size)

    def lift(pixel):
        uv = (pixel + .5) / size
        uv[1] = 1 - uv[1]
        hits, weights = barycentric(uv, triangles)
        if len(hits) != 1:
            return None
        return weights[0] @ mesh_mm[faces[hits[0], :, 0]]

    marks = [lift(mark) for mark in STIRLING_MARKS]
    if any(mark is None for mark in marks):
        raise ValueError('A Stirling scan texture mark does not map to a unique triangle')
    options = [[lift(mark + [dx, dy]) for dx in (-5, 0, 5) for dy in (-5, 0, 5)] for mark in STIRLING_MARKS]
    widths = [np.array([np.linalg.norm(a - b) for a in first for b in second if a is not None and b is not None])
              for first, second in (options[:2], options[2:])]
    return {'measurements': measurements(np.asarray(marks)).tolist(), 'texture_pixels': STIRLING_MARKS.tolist(),
            'scan_marks_mm': [mark.tolist() for mark in marks],
            'ratio_range_for_5_pixel_perturbations': [float(widths[0].min() / widths[1].max()),
                                                      float(widths[0].max() / widths[1].min())],
            'reference_type': 'Independent Di3D scan, approximate single-rater texture annotation'}


def uv_predictions(run, subject, image_sizes, faces, uvs, landmark_anchors, sample_ids, depth_readout):
    folder = run / 'subjects' / str(subject)
    mesh, topology = read_ply(folder / 'result.ply')
    if not np.array_equal(faces, topology):
        raise ValueError('UVFaceFusion output topology differs from the template')
    initial_ratio, initial = measure(mesh, landmark_anchors)
    profile_ratios, profile_diagnostics = depth_readout.ratios(mesh)
    raw = {UV_BASE: initial_ratio, **dict(zip(DEPTH_PROFILES, profile_ratios, strict=True))}
    targets = np.array([anchor['uv'] for anchor in landmark_anchors])
    pixels, sigma = uv_observations(folder, np.vstack((uvs[sample_ids], targets)), image_sizes)
    cv2.setRNGSeed(2718 + subject)
    try:
        cameras, residuals = estimate_uv_cameras(mesh[sample_ids], pixels[:, :-4], image_sizes)
    except ValueError as error:
        return raw, {'camera_failure': str(error), 'depth_profiles': profile_diagnostics}
    diagnostics = {'camera_median_residual_512_px': residuals, 'depth_profiles': profile_diagnostics}
    for label, prior in ((UV_LOCAL, False), (UV_PRIOR, True)):
        points, support = refine_uv_anchors(initial, cameras, pixels[:, -4:], sigma[:, -4:], prior)
        diagnostics[label] = {'retained_views_per_landmark': support}
        if min(support) >= 2:
            values = measurements(points)
            raw[label] = float(values[2])
            diagnostics[label]['widths_mesh_units'] = values[:2].tolist()
    return raw, diagnostics


def uv_assets(data):
    assets = data / 'UVFaceFusion/assets'
    template, faces = read_ply(assets / 'canonical_mesh_flame.ply')
    uvs = np.load(assets / 'canonical_mesh_flame_uvs.npy', allow_pickle=False)
    x, y, z = template.T
    sample_ids = np.flatnonzero((abs(x) < .58) & (y > -.44) & (y < .61) & (z > .15)
                               & ((abs(x) > .31) | (y > .36) | (y < -.27)))
    sample_ids = sample_ids[::max(1, len(sample_ids) // 240)]
    anchors = reference_anchors(template, faces, uvs)
    return template, faces, uvs, anchors, sample_ids, DepthProfileReadout(template, faces, anchors)


def diffusion_ratios(folder, expected_photos, anchors):
    path = folder / 'diffusion-landmarks.json'
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    if record['photo_sha256'] != expected_photos:
        raise ValueError('DiffusionNet points refer to different photos')
    if sha256((folder / 'result.ply').read_bytes()).hexdigest() != record['mesh_sha256']:
        raise ValueError('DiffusionNet points refer to an earlier mesh')
    points = np.asarray(record['points'])
    _, initial = measure(read_ply(folder / 'result.ply')[0], anchors)
    radius = .20 * np.linalg.norm(initial[2] - initial[3])
    local = (np.linalg.norm(points - initial, axis=1) <= radius) & (np.asarray(record['positive_vertices']) > 0)
    # Use both endpoints or neither, so one detector cannot change only one end
    # of a measurement for which the other endpoint has no valid support.
    keep = np.repeat(local.reshape(2, 2).all(axis=1), 2)
    bounded = np.where(keep[:, None], points, initial)
    return {DIFFUSION: float(measurements(points)[2]), DIFFUSION_LOCAL: float(measurements(bounded)[2])}


def development(data, assets):
    manifest_path = data / 'ast-face-five-photo-ratio-baseline.json'
    manifest = json.loads(manifest_path.read_text())
    size = manifest['settings']['imageSize']
    folder = data / 'dense-benchmark/uvfacefusion/all'
    frozen = json.loads((folder / 'inputs.json').read_text())
    if sha256(manifest_path.read_bytes()).hexdigest() != frozen['baseline_sha256']:
        raise ValueError('AST-Face input manifest changed')
    predictions = {name: {} for name in (UV_BASE, UV_LOCAL, UV_PRIOR, *DEPTH_PROFILES)}
    diffusion = {name: {} for name in (DIFFUSION, DIFFUSION_LOCAL)}
    hashes = {i: [] for i in frozen['subjects']}
    for subject, view, digest in frozen['input_images']:
        hashes[subject].append((view, digest))
    diagnostics = {}
    for row in manifest['rows']:
        i = row['subject']
        scores, diagnostics[i] = uv_predictions(folder, i, [(size, size)] * 5, *assets[1:])
        for label, ratio in scores.items():
            predictions[label][i] = ratio
        alternatives = diffusion_ratios(folder / 'subjects' / str(i), [digest for _, digest in sorted(hashes[i])], assets[3])
        for name, value in alternatives.items():
            diffusion[name][i] = value

    with (data / 'ratio-comparison-exact/predictions.csv').open(newline='') as file:
        face = {int(row['subject']): row for row in csv.DictReader(file)}
    names = ('Original Face Studio', 'Multiplicative calibration', 'Crops without edits')
    candidates = {name: {i: float(row[name]) for i, row in face.items()} for name in names}
    # Low-support estimates fall back to the same frozen mesh instead of dropping hard cases.
    fallback_counts = {name: len(predictions[UV_BASE]) - len(values) for name, values in predictions.items()}
    candidates.update({name: predictions[UV_BASE] | values for name, values in predictions.items()})
    vgg = json.loads((data / 'dense-benchmark/all/results.json').read_text())['vggtface']
    candidates[VGG] = dict(zip(vgg['subjects'], vgg['predictions'], strict=True))
    matched = sorted(set.intersection(*(set(values) for values in candidates.values())))
    candidates.update({name: values for name, values in diffusion.items() if set(matched) <= values.keys()})
    target, alar_crest, alternate_eye, _ = reference_definitions(data)
    folds = json.loads((data / 'ratio-comparison-exact/results.json').read_text())['folds']
    calibrated = {}
    multipliers = {}
    for name in (*predictions, VGG, *diffusion):
        if name not in candidates:
            continue
        values = candidates[name]
        calibrated[name + CALIBRATED] = calibrate_in_training_folds(values, target, matched, folds)
        multipliers[name] = float(np.exp(np.median([np.log(target[i] / values[i]) for i in matched])))
    stacked = {name: np.array([values[i] for i in matched]) for name, values in candidates.items()} | calibrated
    reference_method = UV_BASE + CALIBRATED
    stacked['Equal geometric blend of calibrated UV and Face Studio'] = np.sqrt(
        stacked[reference_method] * stacked['Multiplicative calibration'])
    surface = SurfaceReadout(*assets[:2])
    mesh_features = np.stack([surface.widths(read_ply(folder / 'subjects' / str(i) / 'result.ply')[0])
                              for i in matched])
    registered_meshes = np.fromfile(data / 'ast-face/registered.f32', '<f4').reshape(-1, 468, 3)
    widths_ref = np.linalg.norm(registered_meshes[:, [129, 133]] - registered_meshes[:, [358, 362]], axis=2)
    outer_ref = np.linalg.norm(registered_meshes[:, 33] - registered_meshes[:, 263], axis=1)
    normalized = (widths_ref / outer_ref[:, None])[matched]
    if not np.allclose(normalized[:, 0] / normalized[:, 1], [target[i] for i in matched], atol=1e-5):
        raise ValueError('Registered normalized widths do not reproduce the benchmark ratio')
    surface_out_of_fold = np.empty(len(matched))
    shift_by_fold = []
    for fold in folds:
        holdout = np.isin(matched, fold)
        positions = surface.train(mesh_features[~holdout], normalized[~holdout])
        shift_by_fold.append(surface.offsets[positions].tolist())
        surface_out_of_fold[holdout] = surface.ratio(mesh_features[holdout], positions)
    surface_positions = surface.train(mesh_features, normalized)
    stacked[SURFACE] = surface_out_of_fold
    results = {'subjects': matched, 'fallback_counts_all_97': fallback_counts, 'diagnostics': diagnostics,
               'frozen_calibration_for_external': multipliers, 'per_subject': {k: v.tolist() for k, v in stacked.items()},
               'diffusion_coverage': len(diffusion[DIFFUSION]), 'depth_profiles_vs_raw_uv': {},
               'surface_readout': {'indices_from_all_ast': surface_positions.tolist(),
                                   'canonical_offsets_from_all_ast': surface.offsets[surface_positions].tolist(),
                                   'fold_offsets': shift_by_fold}}
    for name, reference in (('registered', target), ('published_alar_crest', alar_crest), ('alternate_eye', alternate_eye)):
        truth = np.array([reference[subject] for subject in matched])
        results[name] = {label: compare(value, stacked[reference_method], truth) for label, value in stacked.items()}
        results['depth_profiles_vs_raw_uv'][name] = {
            label: compare(stacked[label], stacked[UV_BASE], truth) for label in DEPTH_PROFILES
        }
        print('AST-Face', name, {label: round(val['method']['mape'], 3) for label, val in results[name].items()}, flush=True)
    return results


def assess_capture(data, capture, run, cases, assets, calibration, surface_positions):
    uv_inputs = json.loads((run / 'inputs.json').read_text())['input_images']
    if (capture / 'face-studio-replay.json').exists():
        face = {row['subject']: row for row in json.loads((capture / 'face-studio-replay.json').read_text())['rows']}
    else:
        face = {}
    with (data / 'ratio-comparison-exact/predictions.csv').open(newline='') as file:
        face_calibration = float(np.exp(np.median([
            np.log(float(row['reference_ratio']) / float(row['Original Face Studio'])) for row in csv.DictReader(file)
        ])))
    results = {}
    surface = SurfaceReadout(*assets[:2])
    _, vgg_faces, vgg_anchors = vgg_reference(data, assets[3])
    vgg_run = data / 'dense-benchmark/vggtface' / run.name
    vgg_manifest = vgg_run / 'inputs.json'
    vgg_inputs = json.loads(vgg_manifest.read_text())['input_images'] if vgg_manifest.exists() else []
    for subject, hashes, mica_filename, reference in cases:
        truth = reference['measurements'][2]
        frames = [capture / 'captures' / str(subject) / f'{view}.png' for view in range(5)]
        if [sha256(path.read_bytes()).hexdigest() for path in frames] != hashes:
            raise ValueError('External photos changed')
        width_height = []
        for path in frames:
            with Image.open(path) as frame:
                width_height.append(frame.size)
        raw, diagnostics = {}, {}
        if (run / 'subjects' / str(subject) / 'result.ply').exists():
            if [row[2] for row in uv_inputs if row[0] == subject] != hashes:
                raise ValueError('The official UVFaceFusion run used different images')
            raw, diagnostics = uv_predictions(run, subject, width_height, *assets[1:])
        predictions = {k: float(v) for k, v in raw.items()}
        estimates_mm = {}
        for name in (UV_BASE, UV_LOCAL, UV_PRIOR, *DEPTH_PROFILES):
            if UV_BASE in raw:
                predictions[name + CALIBRATED] = calibration[name] * raw.get(name, raw[UV_BASE])
        if UV_BASE in raw:
            uv_folder = run / 'subjects' / str(subject)
            uv_mesh = read_ply(uv_folder / 'result.ply')[0]
            predictions[SURFACE] = float(surface.ratio(surface.widths(uv_mesh), surface_positions))
            alternatives = diffusion_ratios(uv_folder, hashes, assets[3])
            predictions.update(alternatives)
            for name, value in alternatives.items():
                if name in calibration:
                    predictions[name + CALIBRATED] = value * calibration[name]
        vgg_mesh = vgg_run / 'subjects' / str(subject) / 'result.ply'
        if vgg_mesh.exists():
            if [row[2] for row in vgg_inputs if row[0] == subject] != hashes:
                raise ValueError('The official VGGTFace run used different images')
            points, faces = read_ply(vgg_mesh)
            if not np.array_equal(faces, vgg_faces):
                raise ValueError('VGGTFace topology differs from its evaluation template')
            predictions[VGG] = float(measure(points, vgg_anchors)[0])
            predictions[VGG + CALIBRATED] = predictions[VGG] * calibration[VGG]
        if subject in face and face[subject]['sha256'] == hashes and 'ratio' in face[subject]:
            predictions['Original Face Studio'] = face[subject]['ratio']
            predictions['Face Studio + frozen AST-Face calibration'] = face_calibration * face[subject]['ratio']
            if UV_BASE in raw:
                predictions['Equal geometric blend of calibrated UV and Face Studio'] = float(np.sqrt(
                    predictions[UV_BASE + CALIBRATED] * predictions['Face Studio + frozen AST-Face calibration']))
        if mica_filename.exists():
            mica = json.loads(mica_filename.read_text())
            if mica['photo_sha256'] != hashes:
                raise ValueError('The official MICA run used different images')
            value = measurements(np.asarray(mica['landmarks_mm']))
            predictions['MICA + five-mesh mean'] = float(value[2])
            estimates_mm['MICA + five-mesh mean'] = value[:2].tolist()
        errors = {name: {'ratio': value, 'absolute_ratio_error': abs(value - truth),
                         'absolute_relative_error_percent': 100 * abs(value / truth - 1)}
                  for name, value in predictions.items()}
        results[subject] = {'photo_sha256': hashes, 'camera_diagnostics': diagnostics, 'reference': reference,
                            'ratio_results': errors, 'native_widths_mm': estimates_mm}
        print(capture.name, subject,
              {name: round(row['absolute_relative_error_percent'], 3) for name, row in errors.items()}, flush=True)
    return results


def cafca_cases(capture, anchors):
    manifest = json.loads((capture / 'input-manifest.json').read_text())
    cases = []
    for row in manifest['rows']:
        subject = row['subject']
        source = (capture / 'captures' / str(subject) / 'vhap-reference.obj').read_bytes()
        if sha256(source).hexdigest() != row['vhap_reference_sha256']:
            raise ValueError('The Cafca VHAP fitted reference mesh changed')
        lines = source.decode().splitlines()
        vertices = np.array([line.split()[1:4] for line in lines if line.startswith('v ')], dtype=float)
        uv = np.array([line.split()[1:3] for line in lines if line.startswith('vt ')], dtype=float)
        uv[:, 1] = 1 - uv[:, 1]
        corners = np.array([[v.split('/')[:2] for v in line.split()[1:]] for line in lines
                            if line.startswith('f ')], dtype=int) - 1
        mapped = []
        for anchor in anchors:
            hit, weights = barycentric(anchor['uv'], uv[corners[:, :, 1]])
            if len(hit) != 1:
                raise ValueError(f'Ambiguous Cafca reference for {anchor["name"]}')
            mapped.append(weights[0] @ vertices[corners[hit[0], :, 0]])
        reference = {'measurements': measurements(np.array(mapped)).tolist(),
                     'reference_type': 'VHAP-fitted FLAME pseudo-reference for a synthetic identity',
                     'length_unit': 'native mesh units'}
        cases.append((subject, [photo['sha256'] for photo in row['photos']],
                      capture / f'mica-predictions-{subject}.json', reference))
    return cases


def matched_sample_results(samples, methods, baseline_name=UV_BASE):
    matched = [i for i, entry in samples.items()
               if all(name in entry['ratio_results'] for name in (baseline_name, *methods))]
    if not matched:
        return {'matched_subjects': [], 'metrics': {}}
    target = np.array([samples[i]['reference']['measurements'][2] for i in matched])
    baseline = np.array([samples[i]['ratio_results'][baseline_name]['ratio'] for i in matched])
    return {'matched_subjects': matched,
            'metrics': {name: compare(np.array([samples[i]['ratio_results'][name]['ratio'] for i in matched]),
                                      baseline, target) for name in methods}}


def ratio_reference_sensitivity(samples, comparisons, interval_key='leave_one_camera_out_ratio_range'):
    """Bound the change in MAPE over each case's reference-ratio range."""
    results = {}
    for baseline, candidate in comparisons:
        differences = []
        for case in samples.values():
            ratio_results = case['ratio_results']
            low, high = case['reference'][interval_key]
            first, second = (ratio_results[name]['ratio'] for name in (baseline, candidate))
            # Between the predictions and interval endpoints the error difference is monotone.
            targets = np.clip([low, first, second, high], low, high)
            delta = 100 * (np.abs(second / targets - 1) - np.abs(first / targets - 1))
            differences.append([delta.min(), delta.max()])
        results[f'{candidate} vs {baseline}'] = np.mean(differences, axis=0).tolist()
    return results


def heldout_metric_results(capture, run, samples, assets):
    """Score millimetres when the reconstruction cameras come from a measured rig."""
    from ratio_multiview_refinement import photo_correspondences, register_to_cameras

    template, _, uvs, anchors, _, depth_readout = assets
    inputs = json.loads((capture / 'input-manifest.json').read_text())['rows']
    for entry in inputs:
        subject = entry['subject']
        result = samples[subject]
        estimates = result['native_widths_mm']
        folder = run / 'subjects' / str(subject)
        if (folder / 'result.ply').exists():
            mesh, _ = read_ply(folder / 'result.ply')
            observations = entry['photos']
            frames = [cv2.imread(str(capture / 'captures' / str(subject) / f'{i}.png')) for i in range(5)]
            ids, pixels = photo_correspondences(folder, template, uvs, frames)
            projections = []
            for i, view in enumerate(observations):
                k = np.array(view['intrinsics'])
                projects = k @ np.array(view['extrinsics'])
                valid = np.isfinite(pixels[i]).all(axis=1)
                distortion = np.array(view['distortion'])
                if valid.any():
                    pixels[i, valid] = cv2.undistortPoints(pixels[i, valid], k, distortion, P=k).reshape(-1, 2)
                projections.append(projects)
            try:
                aligned, diagnostics = register_to_cameras(mesh, np.asarray(projections), ids, pixels)
            except ValueError as error:
                result['metric_registration_failure'] = str(error)
            else:
                _, landmarks = measure(aligned, anchors)
                estimates['UVFaceFusion + known rig scale'] = measurements(landmarks)[:2].tolist()
                _, initial = measure(mesh, anchors)
                shifts, _ = depth_readout.matched_shifts(mesh)
                adjusted = depth_readout.adjusted_points(initial, mesh, shifts)
                estimates['Matched curvature profiles + known rig scale'] = (
                    measurements(adjusted)[:2] * diagnostics['mm_per_mesh_unit']).tolist()
                for label in (UV_LOCAL, UV_PRIOR):
                    widths = result['camera_diagnostics'].get(label, {}).get('widths_mesh_units')
                    if widths is not None:
                        estimates[label + ' + known rig scale'] = (
                            np.asarray(widths) * diagnostics['mm_per_mesh_unit']).tolist()
                result['metric_registration'] = diagnostics
        truth = np.asarray(result['reference']['measurements'][:2])
        result['width_errors_mm'] = {label: {
            'signed_error': (np.asarray(widths) - truth).tolist(),
            'absolute_error': np.abs(np.asarray(widths) - truth).tolist(),
        } for label, widths in estimates.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    data = args.data
    assets = uv_assets(data)
    developed = development(data, assets)
    runs = data / 'dense-benchmark/uvfacefusion'
    pilot = data / 'multiface-pilot'
    reference = json.loads((pilot / 'pilot-results.json').read_text())
    truth = reference['reference']
    multi_reference = {'measurements': [truth['nasal_width_mm'], truth['inner_eye_distance_mm'], truth['ratio']],
                       'reference_type': truth['method']}
    multicases = [(0, [photo['sha256'] for photo in reference['provenance']['photos']],
                   pilot / 'mica-predictions.json', multi_reference)]
    stirling = data / 'stirling-public'
    manifest = json.loads((stirling / 'input-manifest.json').read_text())
    stirling_truth = stirling_reference(stirling)
    stirling_cases = [(row['subject'], [photo['sha256'] for photo in row['photos']],
                       stirling / f'mica-predictions-{row["subject"]}.json', stirling_truth) for row in manifest['rows']]
    calibration = developed['frozen_calibration_for_external']
    surface_positions = developed['surface_readout']['indices_from_all_ast']
    output = {
        'ast_face': developed,
        'multiface_pilot': assess_capture(data, pilot, runs / 'multiface-pilot-all', multicases,
                                          assets, calibration, surface_positions),
        'stirling_public': assess_capture(data, stirling, runs / 'stirling-public-all', stirling_cases,
                                          assets, calibration, surface_positions),
    }
    cafca = data / 'cafca-sample'
    cafca_run = runs / 'cafca-sample-all'
    if (cafca_run / 'inputs.json').exists():
        samples = assess_capture(data, cafca, cafca_run, cafca_cases(cafca, assets[3]), assets, calibration,
                                 surface_positions)
        output['cafca_synthetic'] = samples
        available = {label for entry in samples.values() for label in entry['ratio_results']}
        candidates = (UV_BASE, UV_BASE + CALIBRATED, UV_LOCAL, UV_PRIOR, UV_PRIOR + CALIBRATED, SURFACE,
                      DIFFUSION, DIFFUSION_LOCAL, VGG, 'MICA + five-mesh mean', *DEPTH_PROFILES)
        output['cafca_synthetic_comparison'] = matched_sample_results(samples, [name for name in candidates
                                                                              if name in available])
    from multiface_holdout_reference import heldout_cases
    for cohort, name in HELDOUT_CAPTURES.items():
        holdout = data / name
        holdout_run = runs / f'{name}-all'
        if not (holdout / 'reference-marks.json').exists() or not (holdout_run / 'inputs.json').exists():
            continue
        samples = assess_capture(data, holdout, holdout_run, heldout_cases(holdout),
                                 assets, calibration, surface_positions)
        heldout_metric_results(holdout, holdout_run, samples, assets)
        output[cohort] = samples
        prefix = cohort.removesuffix('_cameras')
        available = {label for entry in samples.values() for label in entry['ratio_results']}
        candidates = (UV_BASE, UV_BASE + CALIBRATED, SURFACE, UV_LOCAL, UV_LOCAL + CALIBRATED, *DEPTH_PROFILES,
                      DEPTH_PROFILES[-1] + CALIBRATED, UV_PRIOR + CALIBRATED, DIFFUSION_LOCAL, VGG,
                      'MICA + five-mesh mean')
        complete = [name for name in candidates if all(name in case['ratio_results'] for case in samples.values())]
        output[f'{prefix}_comparison'] = matched_sample_results(samples, complete)
        if 'Original Face Studio' in available:
            output[f'{prefix}_vs_original'] = matched_sample_results(samples, complete, 'Original Face Studio')
        pairs = [(UV_BASE, DEPTH_PROFILES[-1]), (UV_BASE + CALIBRATED, SURFACE),
                 (UV_BASE + CALIBRATED, DEPTH_PROFILES[-1] + CALIBRATED)]
        output[f'{prefix}_reference_sensitivity_pp'] = ratio_reference_sensitivity(
            samples, [(base, candidate) for base, candidate in pairs if {base, candidate} <= set(complete)])
    (data / 'cross-dataset-ratios.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
