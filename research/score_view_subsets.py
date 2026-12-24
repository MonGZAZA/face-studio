"""Score a four-view fallback, subset ensemble, and yaw span at matched view counts."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import HELDOUT_CAPTURES, UV_BASE, CALIBRATED
from score_dense_benchmark import calibrate_in_training_folds, compare
from ratio_experiment import metrics


def read(path):
    return json.loads(path.read_text())


def paired(variant, control, reference, independent=True):
    subjects = sorted(variant.keys() & control.keys() & reference.keys())
    arrays = [np.asarray([values[i] for i in subjects]) for values in (variant, control, reference)]
    result = compare(*arrays)
    if len(subjects) == 1 or not independent:
        result.pop('mape_difference_ci95_pp')
    return {'subjects': subjects, **result}


def evaluate(replay, parent, frozen, reference, independent=True):
    replay_data = read(replay)
    if replay_data['manifestSha256'] != sha256(parent.read_bytes()).hexdigest():
        raise ValueError(f'Subset capture does not match {parent}')
    baseline = {row['subject']: row for row in read(frozen)['rows']}
    ratios = {}
    variants = {}
    predictions = {}
    unavailable = {}
    narrow, wide = {}, {}
    spans = []
    for row in replay_data['rows']:
        subject = row['subject']
        study = row['study']
        prior = baseline[subject]
        if row['sha256'] != prior['sha256'] or row['missing'] != prior.get('missing', []):
            raise ValueError(f'Baseline inputs or detections changed for {subject} in {replay}')
        if study is None:
            unavailable[subject] = row['missing']
            continue
        for label, value in (('Available-view fallback', study['ratio']), ('Four-subset median', study['ensemble']),
                             ('Yaw-weighted fusion', study['poseWeighted'])):
            variants.setdefault(label, {})[subject] = value
        if 'ratio' not in prior:
            continue
        if not np.isclose(study['ratio'], prior['ratio'], rtol=0, atol=1e-8):
            raise ValueError(f'The five-view baseline changed for {subject}')
        ratios[subject] = study['ratio']
        for subset in study['subsets']:
            if len(subset['views']) == 4:
                omitted, = set(range(5)) - set(subset['views'])
                variants.setdefault(f'Omit view {omitted}', {})[subject] = subset['ratio']
        triples = [sub for sub in study['subsets'] if len(sub['views']) == 3]
        most = max(triples, key=lambda sub: sub['yawSpan'])
        least = min(triples, key=lambda sub: sub['yawSpan'])
        wide[subject], narrow[subject] = most['ratio'], least['ratio']
        if subject in reference:
            spans.append([least['yawSpan'], most['yawSpan']])
        predictions[subject] = {'wide': most, 'narrow': least}
    scoreable = {k: v for k, v in reference.items() if k in variants['Available-view fallback']}
    recovered = {i: variants['Available-view fallback'][i] for i in scoreable.keys() - ratios.keys()}
    results = {
        'scoreable_references': len(reference),
        'completed_original': len(reference.keys() & ratios.keys()),
        'completed_with_fallback': len(scoreable),
        'unavailable': unavailable,
        'recovered_cases': {i: {'predicted': v, 'reference': reference[i],
                                'absolute_percentage_error': abs(v / reference[i] - 1) * 100}
                            for i, v in recovered.items()},
        'paired_vs_five_views': {name: paired(values, ratios, reference, independent)
                                 for name, values in variants.items() if ratios},
        'wide_vs_narrow_three_views': paired(wide, narrow, reference, independent) if spans else {},
        'mean_three_view_yaw_span': np.mean(spans, axis=0).tolist() if spans else [],
        'pose_condition_subsets': predictions,
    }
    results['fallback_all_scoreable'] = metrics(np.array([variants['Available-view fallback'][i] for i in scoreable]),
                                                np.array(list(scoreable.values())))
    return results, variants


def main():
    data = Path('research-data')
    cross = read(data / 'cross-dataset-ratios.json')
    ast = data / 'ast-face-five-photo-ratio-baseline.json'
    truth = {row['subject']: row['reference']['ratio'] for row in read(ast)['rows']}
    report, ast_variants = evaluate(data / 'ast-face-five-photo-ratio-subsets.json', ast,
                                    data / 'ast-face-five-photo-ratio-replay.json', truth)
    folds = read(data / 'ratio-comparison-exact/results.json')['folds']
    complete = sorted(report['paired_vs_five_views']['Four-subset median']['subjects'])
    app, ensemble = (ast_variants[key] for key in ('Available-view fallback', 'Four-subset median'))
    calibrated_app = dict(zip(complete, calibrate_in_training_folds(app, truth, complete, folds), strict=True))
    calibrated_ensemble = dict(zip(complete, calibrate_in_training_folds(ensemble, truth, complete, folds), strict=True))
    report['ast_fold_calibration'] = paired(calibrated_ensemble, calibrated_app, truth)
    yaw = ast_variants['Yaw-weighted fusion']
    calibrated_yaw = dict(zip(complete, calibrate_in_training_folds(yaw, truth, complete, folds), strict=True))
    report['yaw_ast_fold_calibration'] = paired(calibrated_yaw, calibrated_app, truth)
    factor = float(np.exp(np.median([np.log(truth[i] / ensemble[i]) for i in complete])))
    all_reports = {'ast_face': report, 'ensemble_ast_frozen_scale': factor, 'captures': {}}
    external = {**HELDOUT_CAPTURES, 'stirling_public': 'stirling-public', 'cafca_synthetic': 'cafca-sample'}
    captures = {capture: {int(i): row['reference']['measurements'][2] for i, row in cross[cohort].items()}
                for cohort, capture in external.items()}
    captures['multiface-low-resolution'] = {i: value for name in HELDOUT_CAPTURES.values()
                                           for i, value in captures[name].items()}
    phone = {int(i): row['ratio'] for i, row in read(data / 'pan-shot/reference-results.json')['subjects'].items()
             if 'ratio' in row}
    captures.update({'pan-shot': phone, 'pan-shot-face-crops': phone,
                     '4dmaja-real': {0: read(data / '4dmaja-real/ratio-results.json')['subjects']['0']['reference']['ratio']}})
    controls = {
        capture: {int(i): row['ratio_results'][UV_BASE + CALIBRATED]['ratio'] for i, row in cross[cohort].items()
                  if UV_BASE + CALIBRATED in row['ratio_results']}
        for cohort, capture in external.items()
    }
    for capture in captures.keys() - controls.keys():
        controls[capture] = {int(i): row['predictions'][UV_BASE + CALIBRATED]
                             for i, row in read(data / capture / 'ratio-results.json')['subjects'].items()
                             if UV_BASE + CALIBRATED in row['predictions']}
    for name, reference in captures.items():
        root = data / name
        independent = name != 'stirling-public'  # Two groups of photos of the same identity.
        result, variants = evaluate(root / 'face-studio-subsets.json', root / 'input-manifest.json',
                                    root / 'face-studio-replay.json', reference, independent)
        values = variants['Four-subset median']
        result['median_vs_calibrated_uv'] = paired(values, controls[name], reference, independent)
        result['calibrated_median_vs_calibrated_uv'] = paired({i: v * factor for i, v in values.items()},
                                                            controls[name], reference, independent)
        all_reports['captures'][name] = result
    (data / 'view-subset-study.json').write_text(json.dumps(all_reports, indent=2) + '\n')
    for name, result in [('ast_face', report), *all_reports['captures'].items()]:
        score = result['paired_vs_five_views'].get('Four-subset median')
        if score:
            print(name, f"coverage {result['completed_original']} to {result['completed_with_fallback']}",
                  round(score['baseline']['mape'], 3), round(score['method']['mape'], 3))


if __name__ == '__main__':
    main()
