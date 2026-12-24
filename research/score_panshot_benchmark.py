"""Score frozen Face Studio methods on real phone photos against Kinect references."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dense_ply_io import read_ply
from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import CALIBRATED, UV_BASE, UV_LOCAL, UV_PRIOR, VGG, ratio_reference_sensitivity, uv_assets, uv_predictions
from score_dense_benchmark import compare, measure, vgg_reference
from score_eye_width import CropEnsembleEyeDetector, estimate_case, frozen_hashes
from score_multiview_refinement import measurements
from score_regional_ratio import methods as regional_methods


REGIONAL = 'Equal geometric blend of frozen and regularized nose widths'


def compare_methods(outcomes, coverage, baseline):
    comparisons = {}
    for name in coverage:
        matched = [i for i, row in outcomes.items()
                   if 'ratio' in row['reference'] and {name, baseline} <= row['predictions'].keys()]
        if not matched:
            continue
        truth = np.array([outcomes[i]['reference']['ratio'] for i in matched])
        value = np.array([outcomes[i]['predictions'][name] for i in matched])
        control = np.array([outcomes[i]['predictions'][baseline] for i in matched])
        comparisons[name] = {'matched_subjects': matched, **compare(value, control, truth)}
        sensitivity_inputs = {i: {'reference': outcomes[i]['reference'],
                                  'ratio_results': {method: {'ratio': outcomes[i]['predictions'][method]}
                                                    for method in (name, baseline)}} for i in matched}
        comparisons[name]['reference_perturbation_delta_pp'] = next(iter(
            ratio_reference_sensitivity(sensitivity_inputs, [(baseline, name)], 'ratio_interval').values()))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    parser.add_argument('--capture', default='pan-shot', choices=('pan-shot', 'pan-shot-face-crops', 'pan-shot-final', 'pan-shot-fresh'))
    args = parser.parse_args()
    data = args.data
    capture = data / args.capture
    manifest_path = capture / 'input-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    parent = data / manifest['parent_capture'] if 'parent_capture' in manifest else capture
    parent_path = parent / 'input-manifest.json'
    reference_report = json.loads((parent / 'reference-results.json').read_text())
    if reference_report['manifest_sha256'] != sha256(parent_path.read_bytes()).hexdigest():
        raise ValueError('Pan Shot references were prepared for a different photo manifest')
    if parent != capture:
        if manifest['parent_manifest_sha256'] != reference_report['manifest_sha256']:
            raise ValueError('Face crops were staged from a different photo manifest')
        original = {row['subject']: [photo['sha256'] for photo in row['photos']]
                    for row in json.loads(parent_path.read_text())['rows']}
        for row in manifest['rows']:
            if [p['source_sha256'] for p in row['photos']] != original[row['subject']]:
                raise ValueError('Face crops and original photos differ')
    reference_manifest = parent / 'reference-input-manifest.json'
    if reference_report['reference_manifest_sha256'] != sha256(reference_manifest.read_bytes()).hexdigest():
        raise ValueError('Pan Shot reference inputs changed after marking')
    references = reference_report['subjects']
    uv = data / 'dense-benchmark/uvfacefusion' / (capture.name + '-all')
    vgg = data / 'dense-benchmark/vggtface' / (capture.name + '-all')
    uv_hashes, vgg_hashes = frozen_hashes(uv), frozen_hashes(vgg)
    assets = uv_assets(data)
    _, vgg_faces, vgg_anchors = vgg_reference(data, assets[3])
    ast = json.loads((data / 'cross-dataset-ratios.json').read_text())['ast_face']
    uv_scale = ast['frozen_calibration_for_external'][UV_BASE]
    region_scale = json.loads((data / 'regional-ratio-benchmark.json').read_text())['external_scalars'][REGIONAL]
    replay = {row['subject']: row for row in json.loads((capture / 'face-studio-replay.json').read_text())['rows']}
    detector = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))
    outcomes = {}
    for row in manifest['rows']:
        i = row['subject']
        expected = [photo['sha256'] for photo in row['photos']]
        if len(expected) != 5 or any(hashes[i] != expected for hashes in (uv_hashes, vgg_hashes)):
            raise ValueError('Dense models used different photos')
        reference = references[str(i)]
        entry = {'photo_sha256': expected, 'reference': reference, 'predictions': {}, 'failures': {}}
        predictions = entry['predictions']
        if 'ratio' in replay[i] and replay[i]['sha256'] == expected:
            predictions['Original Face Studio'] = replay[i]['ratio']
        else:
            entry['failures']['Original Face Studio'] = f'Missing views {replay[i].get("missing", [])}'
        if (uv / 'subjects' / str(i) / 'result.ply').is_file():
            sizes = []
            for j in range(5):
                with Image.open(capture / 'captures' / str(i) / f'{j}.png') as photo:
                    sizes.append(photo.size)
            raw, diagnostics = uv_predictions(uv, i, sizes, *assets[1:])
            predictions[UV_BASE] = raw[UV_BASE]
            predictions[UV_BASE + CALIBRATED] = raw[UV_BASE] * uv_scale
            for label in (UV_LOCAL, UV_PRIOR):
                if label in raw:
                    predictions[label] = raw[label]
                    predictions[label + CALIBRATED] = raw[label] * uv_scale
            try:
                fitted = estimate_case(capture / 'captures', uv, i, expected, assets, detector, texture_cameras='spread')
            except ValueError as error:
                entry['failures'][REGIONAL] = str(error)
            else:
                regional = regional_methods(fitted, diagnostics)
                predictions.update({label: values[2] for label, values in regional.items()})
                predictions[REGIONAL + CALIBRATED] = predictions[REGIONAL] * region_scale
        else:
            entry['failures'][UV_BASE] = 'Released model did not produce a mesh'
        mesh = vgg / 'subjects' / str(i) / 'result.ply'
        if mesh.is_file():
            vertices, faces = read_ply(mesh)
            if not np.array_equal(faces, vgg_faces):
                raise ValueError('VGGTFace output topology differs from its template')
            predictions[VGG] = measure(vertices, vgg_anchors)[0]
        else:
            entry['failures'][VGG] = 'Released model did not produce a mesh'
        mica_path = capture / f'mica-predictions-{i}.json'
        if mica_path.is_file():
            mica = json.loads(mica_path.read_text())
            if mica['photo_sha256'] != expected:
                raise ValueError('MICA used different photos')
            predictions['MICA + five-mesh mean'] = float(measurements(np.asarray(mica['landmarks_mm']))[2])
        entry['predictions'] = {name: float(value) for name, value in predictions.items()}
        if 'ratio' in reference:
            entry['absolute_relative_error_percent'] = {
                name: float(100 * abs(value / reference['ratio'] - 1)) for name, value in predictions.items()}
        outcomes[i] = entry

    coverage = {name: sum(name in row['predictions'] for row in outcomes.values())
                for name in sorted({name for row in outcomes.values() for name in row['predictions']})}
    comparisons = compare_methods(outcomes, coverage, UV_BASE + CALIBRATED)
    report = {'coverage': coverage, 'comparisons_vs_calibrated_uv': comparisons,
              'comparisons_vs_original': compare_methods(outcomes, coverage, 'Original Face Studio'),
              'subjects': outcomes}
    (capture / 'ratio-results.json').write_text(json.dumps(report, indent=2) + '\n')
    for name, result in comparisons.items():
        print(name, len(result['matched_subjects']), round(result['method']['mape'], 3))


if __name__ == '__main__':
    main()
