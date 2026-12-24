"""Score frozen five-view reconstructions against approximately marked DI4D geometry."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dense_ply_io import read_ply
from prepare_4dmaja_sample import DATASET
from score_cross_dataset_ratios import UV_BASE
from score_dense_benchmark import barycentric, execution_seconds, measure
from score_multiface_low_resolution import APP, CONTROL, METHODS, FrozenMethods
from score_multiview_refinement import measurements
from score_panshot_benchmark import compare_methods


# Independent single-rater marks on the neutral OBJ frontal surface under
# opposing oblique lighting. The untextured inner canthi are less distinct.
MARKS = np.array([[-.206, -.094], [.172, -.084], [-.142, .225], [.138, .217]])
PERTURBATION = .020


def scan_reference(path):
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        cells = line.split()
        if cells and cells[0] == 'v':
            vertices.append([float(value) for value in cells[1:4]])
        if cells and cells[0] == 'f':
            faces.append([int(value.split('/')[0]) - 1 for value in cells[1:]])
    triangles = np.asarray(vertices)[np.asarray(faces)]

    def hit(xy):
        indices, weights = barycentric(xy, triangles[:, :, :2])
        if not len(indices):
            raise ValueError(f'Annotation projects outside the scan at {xy}')
        return np.array([*xy, max(np.sum(weights * triangles[indices, :, 2], axis=1))])

    marks = np.array([hit(xy) for xy in MARKS])
    widths = measurements(marks)
    offsets = list(product((-PERTURBATION, 0, PERTURBATION), repeat=2))
    alternatives = [np.asarray([hit(mark + offset) for offset in offsets]) for mark in MARKS]
    nose = np.linalg.norm(alternatives[0][:, None] - alternatives[1], axis=2)
    eye = np.linalg.norm(alternatives[2][:, None] - alternatives[3], axis=2)
    return {'xy_marks': MARKS.tolist(), 'scan_marks': marks.tolist(), 'scan_widths': widths[:2].tolist(),
            'ratio': float(widths[2]), 'coordinate_perturbation': PERTURBATION,
            'ratio_interval': [float(nose.min() / eye.max()), float(nose.max() / eye.min())]}


def main():
    data = Path('research-data')
    capture = data / DATASET
    manifest = json.loads((capture / 'input-manifest.json').read_text())
    scan = capture / 'source/Ground_Truth/neutral.obj'
    if sha256(scan.read_bytes()).hexdigest() != manifest['scan']['sha256']:
        raise ValueError('Reference scan changed after annotation')
    reference = scan_reference(scan)
    ast = json.loads((data / 'cross-dataset-ratios.json').read_text())['ast_face']
    benchmark = FrozenMethods(data, capture, ast['frozen_calibration_for_external'][UV_BASE])
    row, = manifest['rows']
    subject = row['subject']
    expected = [photo['sha256'] for photo in row['photos']]
    sizes = []
    for index in range(len(expected)):
        with Image.open(capture / 'captures' / str(subject) / f'{index}.png') as photo:
            sizes.append(photo.size)
    values, failures = benchmark.predict(subject, expected, sizes)
    relaxed = benchmark.vgg / 'relaxed-bundle-adjustment' / str(subject)
    if (relaxed / 'result.ply').is_file():
        official = benchmark.vgg / 'subjects' / str(subject)
        for folder, suffix in (('mv_image', '.png'), ('mask', '.npy'), ('uv', '_uv.npy')):
            for i in range(len(expected)):
                filename = f'{i}{suffix}'
                if (relaxed / folder / filename).read_bytes() != (official / folder / filename).read_bytes():
                    raise ValueError('Relaxed VGGTFace preprocessing differs from the default run')
        vertices, faces = read_ply(relaxed / 'result.ply')
        if not np.array_equal(faces, benchmark.vgg_faces):
            raise ValueError('Unexpected topology in relaxed VGGTFace output')
        values['VGGTFace with relaxed bundle adjustment'] = float(measure(vertices, benchmark.vgg_anchors)[0])
    mica_path = capture / f'mica-predictions-{subject}.json'
    if mica_path.is_file():
        mica = json.loads(mica_path.read_text())
        if mica['photo_sha256'] != expected:
            raise ValueError('MICA input is different')
        values['MICA + five-mesh mean'] = float(measurements(np.asarray(mica['landmarks_mm']))[2])
    result = {'photo_sha256': expected, 'reference': reference, 'predictions': values, 'failures': failures}
    methods = set(METHODS) | values.keys()
    comparisons = {}
    for baseline in (APP, CONTROL):
        comparisons[baseline] = compare_methods({subject: result}, sorted(methods), baseline)
        for entries in comparisons[baseline].values():
            # Resampling the same identity cannot estimate cohort uncertainty.
            entries.pop('mape_difference_ci95_pp')
    report = {'subjects': {subject: result}, 'comparisons': comparisons,
              'dense_stage_wall_seconds': {'uvfacefusion': execution_seconds(benchmark.uv),
                                           'vggtface': execution_seconds(benchmark.vgg)}}
    (capture / 'ratio-results.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Scan ratio and annotation interval', reference['ratio'], reference['ratio_interval'])
    for method, ratio in values.items():
        print(method, round(ratio, 4), 'absolute percentage error', round(100 * abs(ratio / reference['ratio'] - 1), 2))
    print('Incomplete methods', failures)


if __name__ == '__main__':
    main()
