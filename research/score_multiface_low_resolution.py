"""Measure the change in ratio errors on matched original and downsampled photos."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dense_ply_io import read_ply
from prepare_multiface_low_resolution import CONDITION
from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import CALIBRATED, HELDOUT_CAPTURES, UV_BASE, VGG, uv_assets, uv_predictions
from score_dense_benchmark import compare, measure, vgg_reference
from score_eye_width import CropEnsembleEyeDetector, estimate_case, frozen_hashes
from score_panshot_benchmark import REGIONAL, compare_methods
from score_regional_ratio import methods as regional_methods


APP = 'Original Face Studio'
CONTROL = UV_BASE + CALIBRATED
METHODS = (APP, UV_BASE, CONTROL, REGIONAL, VGG)


def predictions(data, capture, manifest, reference_report, regional_report):
    factor = reference_report['ast_face']['frozen_calibration_for_external'][UV_BASE]
    benchmark = FrozenMethods(data, capture, factor)
    cohort_names = {capture_name: cohort for cohort, capture_name in HELDOUT_CAPTURES.items()}
    results = {}
    for row in manifest['rows']:
        subject = row['subject']
        cohort = cohort_names[row['source_capture']]
        native = reference_report[cohort][str(subject)]
        expected = [photo['sha256'] for photo in row['photos']]
        if [photo['source_sha256'] for photo in row['photos']] != native['photo_sha256']:
            raise ValueError(f'Unmatched native inputs for subject {subject}')
        reference = native['reference']
        if reference['identity'] != row['identity']:
            raise ValueError(f'Wrong external reference for subject {subject}')
        original = {method: native['ratio_results'][method]['ratio']
                    for method in METHODS if method in native['ratio_results']}
        original[REGIONAL] = regional_report['external'][cohort][str(subject)]['methods'][REGIONAL]['ratio']
        scaled, failures = benchmark.predict(subject, expected, [p['size'] for p in row['photos']])
        results[subject] = {'identity': row['identity'], 'photo_sha256': expected,
                            'reference': {'ratio': reference['measurements'][2],
                                          'ratio_interval': reference['leave_one_camera_out_ratio_range']},
                            'original': original, 'predictions': {name: float(value) for name, value in scaled.items()},
                            'failures': failures}
    return results


class FrozenMethods:
    """Read five input hashes and score the pinned models without reference labels."""

    def __init__(self, data, capture, factor):
        self.capture = capture
        self.view_count = json.loads((capture / 'input-manifest.json').read_text()).get('view_count', 5)
        self.uv = data / 'dense-benchmark/uvfacefusion' / f'{capture.name}-all'
        self.vgg = data / 'dense-benchmark/vggtface' / f'{capture.name}-all'
        self.hashes = [frozen_hashes(run) for run in (self.uv, self.vgg)]
        self.assets = uv_assets(data)
        _, self.vgg_faces, self.vgg_anchors = vgg_reference(data, self.assets[3])
        self.factor = factor
        self.replay = {row['subject']: row
                       for row in json.loads((capture / 'face-studio-replay.json').read_text())['rows']}
        self.detector = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))

    def predict(self, subject, expected, sizes):
        row = self.replay[subject]
        if (len(expected) != self.view_count or any(frozen[subject] != expected for frozen in self.hashes)
                or row['sha256'] != expected):
            raise ValueError(f'Unmatched inputs for subject {subject}')
        if any(sha256((self.capture / 'captures' / str(subject) / f'{i}.png').read_bytes()).hexdigest() != digest
               for i, digest in enumerate(expected)):
            raise ValueError(f'Input changed after inference for subject {subject}')
        scaled, failures = {}, {}
        if 'ratio' in row:
            scaled[APP] = row['ratio']
        else:
            failures[APP] = f"Missing views {row.get('missing', [])}"
        if (self.uv / 'subjects' / str(subject) / 'result.ply').is_file():
            raw, diagnostics = uv_predictions(self.uv, subject, sizes, *self.assets[1:])
            scaled.update({UV_BASE: raw[UV_BASE], CONTROL: raw[UV_BASE] * self.factor})
            try:
                fitted = estimate_case(self.capture / 'captures', self.uv, subject, expected, self.assets,
                                       self.detector, texture_cameras='spread')
            except ValueError as error:
                failures[REGIONAL] = str(error)
            else:
                scaled[REGIONAL] = regional_methods(fitted, diagnostics)[REGIONAL][2]
        else:
            failures[UV_BASE] = failures[CONTROL] = failures[REGIONAL] = 'Released UVFaceFusion produced no mesh'
        mesh = self.vgg / 'subjects' / str(subject) / 'result.ply'
        if mesh.is_file():
            vertices, faces = read_ply(mesh)
            if not np.array_equal(faces, self.vgg_faces):
                raise ValueError('VGGTFace output topology differs from its template')
            scaled[VGG] = measure(vertices, self.vgg_anchors)[0]
        else:
            failures[VGG] = 'Released VGGTFace produced no mesh'
        return {name: float(value) for name, value in scaled.items()}, failures


def main():
    data = Path('research-data')
    capture = data / CONDITION
    manifest = json.loads((capture / 'input-manifest.json').read_text())
    for source, expected in manifest['parent_manifests'].items():
        if sha256((data / source / 'input-manifest.json').read_bytes()).hexdigest() != expected:
            raise ValueError(f'Parent manifest changed for {source}')
    runs = predictions(data, capture, manifest, json.loads((data / 'cross-dataset-ratios.json').read_text()),
                       json.loads((data / 'regional-ratio-benchmark.json').read_text()))
    coverage = {method: {key: sum(method in row[key] for row in runs.values())
                         for key in ('original', 'predictions')} for method in METHODS}
    paired = {}
    for method in METHODS:
        ids = [i for i, row in runs.items() if method in row['original'] and method in row['predictions']]
        if ids:
            original = np.asarray([runs[i]['original'][method] for i in ids])
            downsampled = np.asarray([runs[i]['predictions'][method] for i in ids])
            ratios = np.asarray([runs[i]['reference']['ratio'] for i in ids])
            paired[method] = {'matched_subjects': ids, **compare(downsampled, original, ratios)}
    report = {'coverage': coverage, 'resolution_effect': paired,
              'low_resolution_vs_calibrated_uv': compare_methods(runs, METHODS, CONTROL),
              'low_resolution_vs_original': compare_methods(runs, METHODS, APP), 'subjects': runs}
    (capture / 'ratio-results.json').write_text(json.dumps(report, indent=2) + '\n')
    for method, effect in paired.items():
        print(method, effect['matched_subjects'], round(effect['baseline']['mape'], 3),
              round(effect['method']['mape'], 3))


if __name__ == '__main__':
    main()
