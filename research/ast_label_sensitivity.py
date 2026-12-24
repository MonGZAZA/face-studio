"""Audit the AST-Face reference definition using its published landmarks."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

from score_dense_benchmark import calibrate_in_training_folds, compare
from ratio_experiment import metrics


def distance(points, first, second):
    return np.linalg.norm(points[first] - points[second])


def reference_definitions(data):
    ast = data / 'ast-face'
    cohort = json.loads((data / 'ast-face-five-photo-ratio-baseline.json').read_text())['rows']
    ids = [row['id'] for row in json.loads((ast / 'registration.json').read_text())['rows']]
    registration = np.fromfile(ast / 'registered.f32', '<f4').reshape(-1, 468, 3)
    if len(ids) != len(registration) or len(set(ids)) != len(ids):
        raise ValueError('AST-Face registration identities are inconsistent')
    registered, published, published_eye, registered_eye = {}, {}, {}, {}
    with zipfile.ZipFile(ast / 'ASTFace_Public.zip') as archive:
        for row in cohort:
            i = row['subject']
            identity = ids[i]
            with archive.open(f'ASTFace_Public/{identity}/landmarks/{identity}_au0.txt') as file:
                landmarks = np.loadtxt(file)
            if landmarks.shape != (84, 3) or not np.isfinite(landmarks).all():
                raise ValueError(f'Unexpected anatomical landmark file for {identity}')
            # Deep-MVLM's 1-based IDs are En 1/9, Ex 5/13, and Ac 40/45.
            # Ac is the alar crest. It is a different nasal measurement from alare.
            raw_inner = distance(landmarks, 0, 8)
            published[i] = distance(landmarks, 39, 44) / raw_inner
            published_eye[i] = raw_inner / distance(landmarks, 4, 12)
            registered[i] = row['reference']['ratio']
            registered_eye[i] = float(distance(registration[i], 133, 362) / distance(registration[i], 33, 263))

    frozen = list(registered)
    raw = np.array([published[i] for i in frozen])
    original = np.array([registered[i] for i in frozen])
    eyes = np.array([registered_eye[i] / published_eye[i] for i in frozen])
    blends = {subject: registered[subject] * scale for subject, scale in zip(frozen, eyes, strict=True)}
    return registered, published, blends, eyes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    args = parser.parse_args()
    data = args.data
    registered, published, blends, eyes = reference_definitions(data)
    frozen = list(registered)
    raw = np.array([published[i] for i in frozen])
    original = np.array([registered[i] for i in frozen])
    output = {
        'subject_count': len(frozen), 'registered_mean_ratio': float(original.mean()),
        'published_alar_crest_over_inner_eye_mean': float(raw.mean()),
        'registered_vs_published_alar_crest_ratio': metrics(original, raw),
        'registered_vs_published_inner_to_outer_eye_mape': float(100 * np.mean(np.abs(eyes - 1))),
        'registered_inner_to_outer_eye_bias_percent': float(100 * np.mean(eyes - 1)),
        'mean_ratio_with_published_eye_normalization': float(np.mean(list(blends.values()))),
        'matched_methods': {},
    }
    with (data / 'ratio-comparison-exact/predictions.csv').open(newline='') as stream:
        face = {int(row['subject']): row for row in csv.DictReader(stream)}
    base_method = 'Original Face Studio'
    methods = {name: {subject: float(row[name]) for subject, row in face.items()}
               for name in (base_method, 'Multiplicative calibration', 'Crops without edits', 'Crops + lighting pairs')}
    dense = json.loads((data / 'dense-benchmark/all/results.json').read_text())
    for name, row in dense.items():
        if row['evaluated'] == len(registered):
            methods[name] = dict(zip(row['subjects'], row['predictions'], strict=True))
    matched = sorted(set.intersection(*(set(rows) for rows in methods.values())))
    folds = json.loads((data / 'ratio-comparison-exact/results.json').read_text())['folds']
    for name in dense:
        if name in methods:
            estimates = calibrate_in_training_folds(methods[name], registered, matched, folds)
            methods[f'{name} + fold calibration'] = dict(zip(matched, estimates, strict=True))
    baseline = np.array([methods[base_method][i] for i in matched])
    for label, values in [('registered_alare_over_inner_eye', registered), ('published_alar_crest_over_inner_eye', published),
                          ('registered_alare_with_published_eye_normalization', blends)]:
        truth = np.array([values[i] for i in matched])
        output['matched_methods'][label] = {name: compare(np.array([prediction[i] for i in matched]), baseline, truth)
                                            for name, prediction in methods.items()}
    output['matched_subjects'] = matched
    path = data / 'dense-benchmark/all/reference-sensitivity.json'
    path.write_text(json.dumps(output, indent=2) + '\n')
    for reference, rows in output['matched_methods'].items():
        print(reference, {name: round(value['method']['mape'], 3) for name, value in rows.items()})


if __name__ == '__main__':
    main()
