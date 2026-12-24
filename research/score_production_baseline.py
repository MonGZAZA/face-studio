"""Compare the normal Face Studio reconstruction paths with the fixed-distance replay."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from score_cross_dataset_ratios import HELDOUT_CAPTURES
from score_dense_benchmark import calibrate_in_training_folds
from score_frozen_shrinkage import UV_CONTROL
from score_multiface_low_resolution import APP
from score_panshot_benchmark import compare_methods
from score_regional_shrinkage import ROBUST
from score_view_subsets import paired, read


PRODUCTION = ('Single upload', 'Five views, photo settings', 'Five views, scan settings')


def cases(manifest, replay_path, baseline_path, references, controls):
    replay = read(replay_path)
    if replay['manifestSha256'] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError(f'Replay manifest changed for {replay_path}')
    baseline = {row['subject']: row for row in read(baseline_path)['rows']}
    results = {}
    for row in replay['rows']:
        i = row['subject']
        if row['sha256'] != baseline[i]['sha256']:
            raise ValueError(f'Face Studio inputs changed for subject {i}')
        predictions = {name: values['ratio'] for name, values in row['estimates'].items()}
        if 'ratio' in baseline[i]:
            predictions[APP] = baseline[i]['ratio']
        if i in controls:
            predictions.update(controls[i])
        results[i] = {'reference': references.get(i, {}), 'predictions': predictions,
                      'detection_failures': row['missing'], 'photo_sha256': row['sha256']}
    return results


def summarize(rows, with_intervals=True):
    methods = (APP, *PRODUCTION, UV_CONTROL, ROBUST)
    coverage = {method: sum(method in row['predictions'] for row in rows.values()) for method in methods}
    comparisons = {}
    baselines = (APP, UV_CONTROL) if with_intervals else (APP,)
    for control in baselines:
        if with_intervals:
            comparisons[control] = compare_methods(rows, methods, control)
        else:
            truth = {i: row['reference']['ratio'] for i, row in rows.items() if 'ratio' in row['reference']}
            base = {i: row['predictions'][control] for i, row in rows.items() if control in row['predictions']}
            comparisons[control] = {}
            for method in PRODUCTION:
                values = {i: row['predictions'][method] for i, row in rows.items() if method in row['predictions']}
                if values.keys() & base.keys() & truth.keys():
                    comparisons[control][method] = paired(values, base, truth)
    return {'coverage': coverage, 'comparisons': comparisons, 'subjects': rows}


def calibrated_comparison(ast, catalog, folds, cross):
    methods = (APP, *PRODUCTION, UV_CONTROL)
    subjects = cross['ast_face']['subjects']
    raw_uv = dict(zip(subjects, cross['ast_face']['per_subject']['UVFaceFusion'], strict=True))
    common = sorted(i for i in subjects if {APP, *PRODUCTION} <= ast[i]['predictions'].keys())
    truth = {i: ast[i]['reference']['ratio'] for i in common}
    scores = {}
    values = {method: {i: ast[i]['predictions'][method] for i in common} for method in methods[:-1]}
    values[UV_CONTROL] = raw_uv
    guesses = {method: dict(zip(common, calibrate_in_training_folds(estimate, truth, common, folds), strict=True))
               for method, estimate in values.items()}
    scale = {method: float(np.exp(np.median([np.log(truth[i] / estimate[i]) for i in common])))
             for method, estimate in values.items()}
    for method, estimate in guesses.items():
        scores[method] = paired(estimate, guesses[UV_CONTROL], truth)
    external = {}
    for name, study in catalog.items():
        rows = study['subjects']
        adjusted = {}
        for i, row in rows.items():
            estimates = dict(row['predictions'])
            for method in methods[:-1]:
                if method in estimates:
                    estimates[method + ' + AST calibration'] = estimates[method] * scale[method]
            if UV_CONTROL in estimates:
                original_scale = cross['ast_face']['frozen_calibration_for_external']['UVFaceFusion']
                estimates[UV_CONTROL] *= scale[UV_CONTROL] / original_scale
            adjusted[i] = dict(row, predictions=estimates)
        labels = [method + ' + AST calibration' for method in methods[:-1]] + [UV_CONTROL]
        external[name] = {base: compare_methods(adjusted, labels, base) for base in (APP, UV_CONTROL)}
    return {'subjects': common, 'ast_fold_metrics': scores, 'frozen_scales': scale, 'external': external}


def main():
    data = Path('research-data')
    manifest = data / 'ast-face-five-photo-ratio-baseline.json'
    ast_truth = {row['subject']: {'ratio': row['reference']['ratio']} for row in read(manifest)['rows']}
    ast = cases(manifest, data / 'ast-face-five-photo-ratio-production.json',
                data / 'ast-face-five-photo-ratio-replay.json', ast_truth, {})
    cross = read(data / 'cross-dataset-ratios.json')
    blends = read(data / 'regional-shrinkage-results.json')['external']
    refs = {
        capture: {int(i): {'ratio': c['reference']['measurements'][2],
                           'ratio_interval': c['reference']['leave_one_camera_out_ratio_range']}
                  for i, c in cross[cohort].items()} for cohort, capture in HELDOUT_CAPTURES.items()
    }
    captures = ['pan-shot-final', 'pan-shot-fresh', 'pan-shot', 'multiface-fresh-v2',
                'multiface-v2-narrow', 'multiface-low-resolution']
    if (data / 'multiface-fresh-v1/shrinkage-results.json').is_file():
        captures.append('multiface-fresh-v1')
    for name in captures:
        if name.startswith('pan-shot'):
            references = read(data / name / 'reference-results.json')['subjects']
        else:
            filename = 'ratio-results.json' if name == 'multiface-low-resolution' else 'visibility-results.json'
            references = {i: row['reference'] for i, row in read(data / name / filename)['subjects'].items()}
        refs[name] = {int(i): ref for i, ref in references.items()}
    report = {'ast-face': summarize(ast, with_intervals=False)}
    for name, references in refs.items():
        root = data / name
        extra = root / 'shrinkage-results.json'
        if extra.is_file():
            controls = {int(i): {k: v for k, v in row['predictions'].items() if k in (UV_CONTROL, ROBUST)}
                        for i, row in read(extra)['subjects'].items()}
        else:
            controls = {int(i): {UV_CONTROL: row['ratios']['Calibrated UVFaceFusion'], ROBUST: row['ratios'][ROBUST]}
                        for i, row in blends.get(name, {'subjects': {}})['subjects'].items()}
        rows = cases(root / 'input-manifest.json', root / 'face-studio-production.json',
                     root / 'face-studio-replay.json', references, controls)
        report[name] = summarize(rows)
    cohorts = ('pan-shot', 'pan-shot-fresh', 'pan-shot-final')
    pan = {i: row for name in cohorts for i, row in report[name]['subjects'].items()}
    if len(pan) != sum(len(report[name]['subjects']) for name in cohorts):
        raise ValueError('Pan Shot subjects overlap')
    report['all-pan-shot'] = summarize(pan)
    primary = tuple([APP, *PRODUCTION, UV_CONTROL, ROBUST])
    for name, study in report.items():
        rows = [row for row in study['subjects'].values()
                if 'ratio' in row['reference'] and set(primary[:4]) <= row['predictions'].keys()]
        used = [method for method in primary if rows and all(method in row['predictions'] for row in rows)]
        errors = {method: float(np.mean([abs(row['predictions'][method] / row['reference']['ratio'] - 1) * 100
                                         for row in rows])) for method in used}
        study['common_with_all_production_paths'] = {'evaluated': len(rows), 'mape': errors}
        print(name, len(rows), {m: round(v, 3) for m, v in errors.items()})
    report['calibrated_on_common_ast_folds'] = calibrated_comparison(
        ast, {name: rows for name, rows in report.items() if name != 'ast-face'},
        read(data / 'ratio-comparison-exact/results.json')['folds'], cross)
    (data / 'production-baseline-validation.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
