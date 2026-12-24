"""Evaluate whether each facial region benefits from a different landmark fit."""
import argparse
import json
from pathlib import Path

import numpy as np

from ast_label_sensitivity import reference_definitions
from score_cross_dataset_ratios import CALIBRATED, UV_BASE, UV_LOCAL, UV_PRIOR
from score_dense_benchmark import calibrate_in_training_folds, compare


EYES = 'Paired width, visible views'


def methods(eyes, uv_diagnostics):
    nose, eye, ratio = eyes['estimates'][EYES]
    local = uv_diagnostics.get(UV_LOCAL, {}).get('widths_mesh_units', [nose])[0]
    regularized = uv_diagnostics.get(UV_PRIOR, {}).get('widths_mesh_units', [nose])[0]
    return {
        'Frozen nose and spread-camera eyes': [nose, eye, ratio],
        'Local UV nose and spread-camera eyes': [local, eye, local / eye],
        'Regularized UV nose and spread-camera eyes': [regularized, eye, regularized / eye],
        'Equal geometric blend of frozen and regularized nose widths': [
            float(np.sqrt(nose * regularized)), eye, float(np.sqrt(nose * regularized)) / eye],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('research-data'))
    data = parser.parse_args().data
    base = json.loads((data / 'cross-dataset-ratios.json').read_text())
    ast_camera = json.loads((data / 'eye-width-spread-anchors-ensemble-crops-ast.json').read_text())
    external_camera = json.loads((data / 'eye-width-spread-anchors-ensemble-crops-external.json').read_text())
    ast = base['ast_face']
    labels, crest_labels, alternate_eye_labels, _ = reference_definitions(data)
    subjects = ast['subjects']
    folds = json.loads((data / 'ratio-comparison-exact/results.json').read_text())['folds']
    truth = np.array([labels[i] for i in subjects])
    baseline = np.asarray(ast['per_subject'][UV_BASE + CALIBRATED])
    development = {i: methods(ast_camera['cases'][str(i)], ast['diagnostics'][str(i)]) for i in subjects}
    scalars = {}
    ast_scores = {}
    sensitivity = {'alar_crest': {}, 'alternate_eye': {}}
    alternatives = {'alar_crest': crest_labels, 'alternate_eye': alternate_eye_labels}
    for name in development[subjects[0]]:
        records = {i: development[i][name][2] for i in subjects}
        raw = np.array([records[i] for i in subjects])
        calibrated = calibrate_in_training_folds(records, labels, subjects, folds)
        ast_scores[name] = {'raw': compare(raw, baseline, truth), 'training_fold': compare(calibrated, baseline, truth)}
        for definition, alternative in alternatives.items():
            target = np.array([alternative[i] for i in subjects])
            sensitivity[definition][name] = {'raw': compare(raw, baseline, target),
                                             'training_fold': compare(calibrated, baseline, target)}
        scalars[name] = float(np.exp(np.median(np.log(truth / raw))))
    external = {}
    for cohort, cases in external_camera['cohorts'].items():
        rows = {}
        for i, case in cases.items():
            reference = np.array(case['reference']['measurements'])
            eyes = case['modes']['estimated camera with spread anchors']
            uv = base[cohort][i]
            if uv['photo_sha256'] != eyes['photo_sha256']:
                raise ValueError('Nasal and eye predictions must come from the same photos')
            estimates = methods(eyes, uv['camera_diagnostics'])
            scale = uv.get('metric_registration', {}).get('mm_per_mesh_unit')
            result = {}
            for name, values in estimates.items():
                ratio = values[2]
                calibrated = ratio * scalars[name]
                result[name] = {'ratio': ratio, 'absolute_percentage_error': float(100 * abs(ratio / reference[2] - 1)),
                                'calibrated_ratio': calibrated,
                                'absolute_calibrated_percentage_error': float(100 * abs(calibrated / reference[2] - 1))}
                if scale is not None:
                    result[name]['absolute_width_errors_after_rig_scale_mm'] = (
                        np.abs(np.asarray(values[:2]) * scale - reference[:2])).tolist()
            rows[i] = {'measurements': reference.tolist(), 'methods': result}
        external[cohort] = rows
    report = {'ast_face': ast_scores, 'ast_reference_sensitivity': sensitivity,
              'external_scalars': scalars, 'external': external}
    (data / 'regional-ratio-benchmark.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
