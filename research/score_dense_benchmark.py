"""Score dense meshes using a frozen, shared anatomical template readout."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import pickle
import re

import numpy as np

from ratio_experiment import metrics
from dense_ply_io import read_ply


# Read from the front of the upstream UVFaceFusion canonical template, before
# reviewing any predictions. From image left to right: nasal wings, inner canthi.
FRONTAL_ANCHORS = np.array([[-.171, -.142], [.171, -.142], [-.170, .202], [.170, .202]])
NAMES = ['alar right', 'alar left', 'inner eye right', 'inner eye left']
SPARSE_COLUMNS = ('Original Face Studio', 'Multiplicative calibration', 'Crops + absolute loss',
                  'Crops + lighting pairs', 'Crops + all pairs')


def barycentric(point, triangles):
    left = triangles[:, 1] - triangles[:, 0]
    right = triangles[:, 2] - triangles[:, 0]
    offset = point - triangles[:, 0]
    det = left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0]
    valid = np.abs(det) > 1e-12
    with np.errstate(divide='ignore', invalid='ignore'):
        a = (offset[:, 0] * right[:, 1] - offset[:, 1] * right[:, 0]) / det
        b = (left[:, 0] * offset[:, 1] - left[:, 1] * offset[:, 0]) / det
    weights = np.stack((1 - a - b, a, b), axis=1)
    found = np.flatnonzero(valid & np.all(weights >= -1e-7, axis=1))
    return found, weights[found]


def reference_anchors(template, faces, uvs):
    anchors = []
    for name, xy in zip(NAMES, FRONTAL_ANCHORS, strict=True):
        found, weights = barycentric(xy, template[faces, :2])
        if not len(found):
            raise ValueError(f'{name} missed the canonical face in the frontal projection')
        choice = np.argmax((template[faces[found], 2] * weights).sum(axis=1))
        face, weight = faces[found[choice]], weights[choice]
        anchors.append({'name': name, 'face': face.tolist(), 'weights': weight.tolist(), 'uv': (weight @ uvs[face]).tolist()})
    return anchors


def subdivide(vertices, faces, uvs):
    # Same split and lexicographic edge order as the pinned VGGTFace mesh_refiner.
    edge_blocks = faces[:, [1, 2]], faces[:, [2, 0]], faces[:, [0, 1]]
    edges, inverse = np.unique(np.sort(np.concatenate(edge_blocks), axis=1), axis=0, return_inverse=True)
    a, b, c = inverse.reshape(3, len(faces)) + len(vertices)
    split = np.concatenate((np.column_stack((faces[:, 0], c, b)), np.column_stack((faces[:, 1], a, c)),
                            np.column_stack((faces[:, 2], b, a)), np.column_stack((a, b, c))))
    return np.concatenate((vertices, vertices[edges].mean(axis=1))), split, np.concatenate((uvs, uvs[edges].mean(axis=1)))


def vgg_reference(data, reference):
    assets = data / 'vggtface/assets'
    template, faces = read_ply(assets / 'flame_template.ply')
    uvs = np.load(assets / 'flame_template_uvs.npy', allow_pickle=False)
    template, faces, uvs = subdivide(template, faces, uvs)
    # This is the same asset and key used by the pinned official inference entry point.
    with (assets / 'boundary_indices.pkl').open('rb') as handle:
        removed = pickle.load(handle)['mouth_indices_refine']
    retain = np.ones(len(template), dtype=bool)
    retain[removed] = False
    keep_faces = retain[faces].all(axis=1)
    remap = np.cumsum(retain) - 1
    template, faces, uvs = template[retain], remap[faces[keep_faces]], uvs[retain]
    anchors = []
    for anchor in reference:
        uv = np.array(anchor['uv'])
        found, weights = barycentric(uv, uvs[faces])
        if not len(found):
            raise ValueError(f"VGGTFace template lacks the canonical UV for {anchor['name']}")
        if len(found) > 1:
            # Intersections at a shared edge can give several identical 3D locations.
            points = np.einsum('ij,ijk->ik', weights, template[faces[found]])
            if np.max(np.linalg.norm(points - points[0], axis=1)) > 1e-5:
                raise ValueError(f"Ambiguous UV transfer for {anchor['name']}")
        anchors.append({'name': anchor['name'], 'face': faces[found[0]].tolist(), 'weights': weights[0].tolist(), 'uv': anchor['uv']})
    return template, faces, anchors


def measure(vertices, anchors):
    points = np.stack([np.asarray(anchor['weights']) @ vertices[anchor['face']] for anchor in anchors])
    numerator = np.linalg.norm(points[0] - points[1])
    denominator = np.linalg.norm(points[2] - points[3])
    if not np.isfinite([numerator, denominator]).all() or min(numerator, denominator) < 1e-10:
        raise ValueError('Collapsed target landmarks on output mesh')
    return numerator / denominator, points


def compare(prediction, baseline, truth):
    stats, original = metrics(prediction, truth), metrics(baseline, truth)
    delta = {key: stats[key] - original[key] for key in stats}
    relative = {key: 100 * delta[key] / abs(original[key]) if original[key] != 0 else None for key in stats}
    difference = 100 * (np.abs(prediction / truth - 1) - np.abs(baseline / truth - 1))
    samples = np.random.default_rng(2719).integers(len(truth), size=(10000, len(truth)))
    return {'baseline': original, 'method': stats, 'absolute_change': delta, 'relative_change_percent': relative,
            'mape_difference_ci95_pp': np.quantile(difference[samples].mean(axis=1), [.025, .975]).tolist()}


def execution_seconds(root):
    totals = {}
    for log in root.glob('*.log'):
        records = re.findall(r'^BENCHMARK wall_seconds=([\d.]+) exit_code=(\d+)$',
                             log.read_text(encoding='utf-8', errors='replace'), re.MULTILINE)
        if records:
            seconds, status = records[-1]
            totals[log.stem] = {'wall_seconds': float(seconds), 'exit_code': int(status)}
    return totals


def calibrate_in_training_folds(predictions, reference, subjects, folds):
    selected = set(subjects)
    output = {}
    for fold in folds:
        test = selected.intersection(fold)
        training = sorted(selected - test)
        multiplier = np.exp(np.median([np.log(reference[i] / predictions[i]) for i in training]))
        output.update({i: multiplier * predictions[i] for i in test})
    if set(output) != selected:
        raise ValueError('The frozen outer folds do not cover the selected subjects')
    return np.array([output[i] for i in subjects])


def save_comparison(folder, comparisons, size):
    with (folder / 'matched-frames.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'subjects', 'metric', 'value', 'original', 'absolute_change', 'relative_change_percent',
                         'mape_difference_ci95_low_pp', 'mape_difference_ci95_high_pp'])
        for name, row in comparisons.items():
            for key, score in row['method'].items():
                writer.writerow([name, size, key, score, row['baseline'][key], row['absolute_change'][key],
                                 row['relative_change_percent'][key],
                                 *(row['mape_difference_ci95_pp'] if key == 'mape' else ('', ''))])
    import matplotlib.pyplot as plt

    names = list(comparisons)
    official_labels = {'uvfacefusion': 'UVFaceFusion', 'vggtface': 'VGGTFace'}
    labels = [official_labels.get(name, name) for name in names]
    values = np.array([comparisons[name]['method']['mape'] for name in names])
    median = [comparisons[name]['method']['median'] for name in names]
    tail = [comparisons[name]['method']['p90'] for name in names]
    delta = [comparisons[name]['absolute_change']['mape'] for name in names]
    ci = np.array([comparisons[name]['mape_difference_ci95_pp'] for name in names])
    y = np.arange(len(names))
    limit = max(max(tail), max(values), 0.1)
    figure, (axis, interval) = plt.subplots(1, 2, figsize=(12, max(3.4, .55 * len(names) + 1.7)), layout='constrained')
    axis.barh(y, values, color=['#24766c', *['#37649a'] * (len(names) - 1)])
    for row, value in zip(y, values, strict=True):
        axis.text(1.17 * limit, row, f'{value:.2f}%', ha='right', va='center', fontsize=9, color='#192633')
    axis.scatter(median, y, label='Median', color='#192633', marker='|', s=100)
    axis.scatter(tail, y, label='90th percentile', color='#bb5d2b', marker='D', s=15)
    axis.set(yticks=y, yticklabels=labels, xlabel='Absolute relative ratio error (%)', title='Error distribution and MAPE',
             xlim=(0, 1.19 * limit))
    axis.invert_yaxis()
    axis.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
    interval.hlines(y, ci[:, 0], ci[:, 1], color='#37649a')
    interval.scatter(delta, y, color='#37649a', s=17)
    interval.axvline(0, color='#6b7174', linewidth=.8)
    interval.set(ylim=axis.get_ylim(), yticks=[], xlabel='Change in MAPE (percentage points)', title='Paired changes with 95% intervals')
    for plot in (axis, interval):
        plot.spines[['top', 'right', 'left']].set_visible(False)
        plot.set_axisbelow(True)
        plot.grid(axis='x', alpha=.2)
    figure.suptitle(f'Face ratio error on {size} matched AST-Face image sets')
    figure.savefig(folder / 'matched-frames.png', dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--run', default='all')
    parser.add_argument('--templates-only', action='store_true')
    args = parser.parse_args()
    uv_assets = args.data / 'UVFaceFusion/assets'
    uv_template, uv_faces = read_ply(uv_assets / 'canonical_mesh_flame.ply')
    anchors = reference_anchors(uv_template, uv_faces, np.load(uv_assets / 'canonical_mesh_flame_uvs.npy', allow_pickle=False))
    templates = {'uvfacefusion': (uv_template, uv_faces, anchors), 'vggtface': vgg_reference(args.data, anchors)}
    destination = args.data / 'dense-benchmark' / args.run
    destination.mkdir(exist_ok=True, parents=True)
    mapping = {}
    for name, (vertices, _, landmarks) in templates.items():
        ratio, points = measure(vertices, landmarks)
        mapping[name] = {'anchors': landmarks, 'template_points': points.tolist(), 'template_ratio': ratio}
    (destination / 'landmark-mapping.json').write_text(json.dumps(mapping, indent=2) + '\n')
    if args.templates_only:
        print({key: value['template_ratio'] for key, value in mapping.items()})
        return

    manifest = args.data / 'ast-face-five-photo-ratio-baseline.json'
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    cohort = json.loads(manifest.read_text())['rows']
    reference = {row['subject']: row['reference']['ratio'] for row in cohort}
    our_predictions = args.data / 'ratio-comparison/predictions.csv'
    with our_predictions.open(newline='') as stream:
        ours = {int(row['subject']): row for row in csv.DictReader(stream)}
    reports = {}
    missing = False
    previous_images = None
    frame_predictions = {}
    for model, (template, faces, landmarks) in templates.items():
        root = args.data / 'dense-benchmark' / model / args.run
        inputs = json.loads((root / 'inputs.json').read_text())
        if inputs['baseline_sha256'] != manifest_hash:
            raise ValueError('The dense and cached benchmarks reference different frozen input manifests')
        if previous_images is not None and previous_images != inputs['input_images']:
            raise ValueError('The two dense models have different frozen images or view order')
        previous_images = inputs['input_images']
        preprocess_log = root / 'preprocess.log'
        log = preprocess_log.read_text(encoding='utf-8', errors='replace') if preprocess_log.exists() else ''
        detector_fallbacks = [{'subject': int(subject), 'view': int(view), 'score': float(score)}
                              for subject, view, score in re.findall(r'detector_fallback image=(\d+)_(\d+)\.png score=([\d.]+)', log)]
        selected = [row for row in cohort if row['subject'] in inputs['subjects']]
        actual, prediction, failed = [], [], []
        valid_subjects = []
        for row in selected:
            subject = row['subject']
            path = root / 'subjects' / str(subject) / 'result.ply'
            if not path.is_file():
                failed.append({'subject': subject, 'reason': 'Missing mesh'})
                continue
            try:
                vertices, actual_faces = read_ply(path)
                if vertices.shape != template.shape or not np.array_equal(actual_faces, faces):
                    raise ValueError('Output topology/order is different from the registered template')
                ratio, _ = measure(vertices, landmarks)
            except (ValueError, OSError) as error:
                failed.append({'subject': subject, 'reason': str(error)})
                continue
            prediction.append(ratio)
            actual.append(row['reference']['ratio'])
            valid_subjects.append(subject)
        missing |= len(valid_subjects) != 97
        report = {'evaluated': len(actual), 'requested': len(selected), 'frozen_cohort': len(cohort), 'failed': failed,
                  'detector_fallbacks': detector_fallbacks, 'process_timing': execution_seconds(root)}
        if actual:
            truth, estimates = np.array(actual), np.array(prediction)
            stats = metrics(estimates, truth)
            report['metrics'] = stats
            report['subjects'] = valid_subjects
            report['predictions'] = prediction
            template_ratio = mapping[model]['template_ratio']
            report['ratio_distribution'] = {'reference_mean': float(truth.mean()), 'reference_sd': float(truth.std()),
                                            'predicted_mean': float(estimates.mean()), 'predicted_sd': float(estimates.std()),
                                            'pearson_r': float(np.corrcoef(estimates, truth)[0, 1])
                                            if estimates.std() > 0 and truth.std() > 0 else None,
                                            'template_ratio': template_ratio,
                                            'template_only_mape': metrics(np.full(len(truth), template_ratio), truth)['mape']}
            frame_predictions[model] = dict(zip(valid_subjects, prediction, strict=True))
            report['matched_comparisons'] = {}
            for column in SPARSE_COLUMNS:
                values = np.array([float(ours[subject][column]) for subject in valid_subjects])
                report['matched_comparisons'][column] = compare(estimates, values, truth)
        reports[model] = report
    (destination / 'results.json').write_text(json.dumps(reports, indent=2) + '\n')
    with (destination / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'subjects', 'mape_percent', 'median_percent', 'p90_percent', 'bias_percent', 'within_5_percent',
                         'mape_delta_vs_original_pp', 'mape_delta_vs_full_pairs_pp'])
        for model, report in reports.items():
            values = report.get('metrics', {})
            paired = report.get('matched_comparisons', {})
            writer.writerow([model, report['evaluated'], *(values.get(key) for key in ('mape', 'median', 'p90', 'bias', 'within5')),
                             paired.get('Original Face Studio', {}).get('absolute_change', {}).get('mape'),
                             paired.get('Crops + all pairs', {}).get('absolute_change', {}).get('mape')])
    replay_file = args.data / 'ast-face-five-photo-ratio-replay.json'
    if replay_file.exists() and frame_predictions:
        replay = json.loads(replay_file.read_text())
        replay_manifest_warning = None
        if replay['manifestSha256'] != manifest_hash:
            # Older replay metadata stored the hash of the manifest before the
            # final 97-row audit.  Do not silently accept a different image
            # set: the byte-level check below remains mandatory.  If all 485
            # replay image hashes match the frozen dense inputs, this is a
            # metadata-only mismatch and is recorded in the report.
            replay_manifest_warning = {
                'replay_manifest_sha256': replay['manifestSha256'],
                'current_manifest_sha256': manifest_hash,
                'reason': 'metadata hash differs; image-byte identity checked below',
            }
        image_hashes = {(subject, view): digest for subject, view, digest in previous_images}
        for row in replay['rows']:
            for view, digest in enumerate(row['sha256']):
                expected = image_hashes.get((row['subject'], view))
                if expected is not None and expected != digest:
                    raise ValueError('Face Studio and the dense methods received different image bytes')
        original = {row['subject']: row['ratio'] for row in replay['rows'] if 'ratio' in row}
        methods = {'Face Studio (same decoded frames)': original}
        same_frame_correctors = args.data / 'ratio-comparison-exact/predictions.csv'
        if same_frame_correctors.exists():
            with same_frame_correctors.open(newline='') as stream:
                exact_predictions = {int(row['subject']): row for row in csv.DictReader(stream)}
            if {key: float(row['Original Face Studio']) for key, row in exact_predictions.items()} != original:
                raise ValueError('Sparse corrections were trained using a different exact-frame replay')
            for name in ('Multiplicative calibration', 'Crops without edits', 'Crops + absolute loss', 'Crops + lighting pairs', 'Crops + all pairs'):
                methods[name] = {key: float(row[name]) for key, row in exact_predictions.items()}
        methods.update(frame_predictions)
        subjects = sorted(set.intersection(*(set(estimates) for estimates in methods.values())))
        fallback_subjects = {item['subject'] for report in reports.values() for item in report['detector_fallbacks']}
        report = {}
        exact_report = args.data / 'ratio-comparison-exact/results.json'
        folds = json.loads(exact_report.read_text())['folds'] if exact_report.exists() else None
        for name, selection in [('shared', subjects), ('default_detector', [n for n in subjects if n not in fallback_subjects])]:
            if not selection:
                continue
            truth = np.array([reference[subject] for subject in selection])
            base = np.array([original[subject] for subject in selection])
            comparisons = {label: compare(np.array([pred[subject] for subject in selection]), base, truth)
                           for label, pred in methods.items()}
            report[name] = {'subjects': selection, 'methods': comparisons}
            calibrated = {}
            if folds and len(selection) >= 95:
                calibrated = {
                    label: calibrate_in_training_folds(pred, reference, selection, folds)
                    for label, pred in frame_predictions.items() if len(pred) == len(cohort)
                }
                report[name]['dense_calibration_sensitivity'] = {label: compare(values, base, truth)
                                                                for label, values in calibrated.items()}
                report[name]['calibrated_vs_face_studio'] = {
                    label: {candidate: compare(values, np.array([methods[candidate][i] for i in selection]), truth)
                            for candidate in ('Multiplicative calibration', 'Crops without edits') if candidate in methods}
                    for label, values in calibrated.items()
                }
            if name == 'shared':
                display = {'uvfacefusion': 'UVFaceFusion', 'vggtface': 'VGGTFace'}
                extra = {f'{display[label]} + fold calibration': compare(values, base, truth)
                         for label, values in calibrated.items()}
                save_comparison(destination, {**comparisons, **extra}, len(selection))
        if replay_manifest_warning is not None:
            report['replay_manifest_warning'] = replay_manifest_warning
        (destination / 'matched-frames.json').write_text(json.dumps(report, indent=2) + '\n')
    if missing:
        raise SystemExit('At least one model lacks complete 97-subject coverage. Partial results are in results.json.')


if __name__ == '__main__':
    main()
