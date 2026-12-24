"""Benchmark view-selected eye width on the frozen AST-Face, Multiface and Pan Shot inputs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from ratio_eye_view_validation import FRACTIONS, cross_validate_eye_width
from ratio_rtmpose import FaceLandmarks
from score_cross_dataset_ratios import HELDOUT_CAPTURES, uv_assets
from score_dense_benchmark import compare
from score_eye_width import CropEnsembleEyeDetector, estimate_case, frozen_hashes
from score_frozen_shrinkage import UV_CONTROL
from score_panshot_benchmark import compare_methods
from score_regional_ablation import EXTRA_MULTIFACE, EXTRA_PAN, NOSE, PRODUCTION
from score_regional_ratio import EYES
from score_regional_shrinkage import GEOMETRY_ONLY, ROBUST
from score_view_reliability import CONTROL
from score_view_subsets import read


ADAPTIVE = 'View-selected inner-eye update'
RESULT_PATH = Path('research-data/eye-view-validation-results.json')


def observed_width(photos, run, i, hashes, assets, detector, model):
    case = estimate_case(photos, run, i, hashes, assets, detector, texture_cameras='spread')
    return cross_validate_eye_width(case, case['estimates'][EYES][1],
                                    default=model['blend'][1], cap=model['cap'][1])


def counts(results):
    return dict(Counter(str(row['validation']['fraction']) for row in results.values()))


def fixed_fraction_controls(report):
    """Use the same fitted endpoints with a preassigned fraction on each cohort."""
    for cohort in ('ast', 'multiface_pooled', 'pan_shot_pooled'):
        group = report[cohort]
        rows = group['subjects']
        comparison = {}
        for fraction in FRACTIONS:
            control = f'Fixed eye update {fraction:g}'
            cases = {}
            for i, row in rows.items():
                fit = row['validation']
                value = row['predictions'][NOSE] * (fit['raw_width'] / fit['fitted_width']) ** fraction
                cases[i] = {**row, 'predictions': {**row['predictions'], control: value}}
            if cohort == 'ast':
                truth = np.asarray([x['reference'] for x in cases.values()])
                adaptive = np.asarray([x['predictions'][ADAPTIVE] for x in cases.values()])
                values = np.asarray([x['predictions'][control] for x in cases.values()])
                stats = compare(values, adaptive, truth)
            else:
                stats = compare_methods(cases, [control], ADAPTIVE)[control]
            comparison[control] = stats
        group['fixed_strength_controls_vs_adaptive'] = comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summarize-only', action='store_true', help='Recompute fixed-strength controls from a saved run')
    if parser.parse_args().summarize_only:
        report = read(RESULT_PATH)
        fixed_fraction_controls(report)
        RESULT_PATH.write_text(json.dumps(report, indent=2) + '\n')
        return
    cv2.setNumThreads(1)
    data = Path('research-data')
    assets = uv_assets(data)
    detector = CropEnsembleEyeDetector(FaceLandmarks(data / 'rtmpose-wflw.onnx'))
    runs = data / 'dense-benchmark/uvfacefusion'
    cross = read(data / 'cross-dataset-ratios.json')
    ablation = read(data / 'regional-component-ablation.json')
    archived = read(data / 'regional-shrinkage-results.json')
    ast = archived['ast_face']
    folds = read(data / 'ratio-comparison-exact/results.json')['folds']
    ast_models = {i: model for fold, model in zip(folds, ast['fold_settings'][ROBUST], strict=True) for i in fold}
    references = {r['subject']: r['reference']['ratio'] for r in read(
        data / 'ast-face-five-photo-ratio-baseline.json')['rows']}
    calibrations = cross['ast_face']['per_subject'][UV_CONTROL]
    ast_hashes = frozen_hashes(runs / 'all')

    def compare_ast(item):
        position, i = item
        model = ast_models[i]
        fit = observed_width(data / 'ratio-original-frames', runs / 'all', i, ast_hashes[i], assets, detector, model)
        delta = np.clip(np.log(fit['fitted_width'] / fit['raw_width']), -model['cap'][1], model['cap'][1])
        fixed = ast['predictions'][GEOMETRY_ONLY][position]
        nose = fixed * np.exp(delta * model['blend'][1])
        return i, {'reference': references[i], 'validation': fit,
                   'predictions': {UV_CONTROL: calibrations[position], GEOMETRY_ONLY: fixed, NOSE: nose,
                                   ADAPTIVE: nose * fit['raw_width'] / fit['corrected_width']}}

    with ThreadPoolExecutor(max_workers=4) as pool:
        development = dict(pool.map(compare_ast, enumerate(ast['subjects'])))
    subjects = list(development.values())
    expected = np.array([row['reference'] for row in subjects])
    choices = {method: np.array([row['predictions'][method] for row in subjects])
               for method in subjects[0]['predictions']}
    report = {'ast': {'subjects': development, 'selection_counts': counts(development),
                      'vs_uv': {name: compare(value, choices[UV_CONTROL], expected)
                                for name, value in choices.items()},
                      'vs_fixed': compare(choices[ADAPTIVE], choices[GEOMETRY_ONLY], expected)}}
    print('Completed AST-Face', flush=True)
    model = ast['external_model'][ROBUST]
    for cohort, captures in [('multiface_pooled', (*HELDOUT_CAPTURES.values(), *EXTRA_MULTIFACE)),
                             ('pan_shot_pooled', ('pan-shot', *EXTRA_PAN))]:
        previous = ablation[cohort]['subjects']
        width_errors = ablation[cohort].get('signed_component_errors_mm', {})
        uniform = ablation[cohort].get('uniform_four_pixel_sensitivity', {}).get('fractional_reference_span', {})
        # The primary comparison uses the archived reference intervals for the same subjects.
        output = {}
        for name in captures:
            folder, run = data / name, runs / f'{name}-all'
            hashes = frozen_hashes(run)
            manifest = read(folder / 'input-manifest.json')['rows']

            def compare_subject(entry):
                i = entry['subject']
                row = previous.get(str(i))
                if row is None or 'ratio' not in row['reference'] or NOSE not in row['predictions']:
                    return None
                if hashes[i] != [photo['sha256'] for photo in entry['photos']]:
                    raise ValueError(f'Image hashes differ for {name}/{i}')
                fit = observed_width(folder / 'captures', run, i, hashes[i], assets, detector, model)
                delta = np.clip(np.log(fit['fitted_width'] / fit['raw_width']), -model['cap'][1], model['cap'][1])
                values = dict(row['predictions'])
                np.testing.assert_allclose(values[NOSE] * np.exp(-delta * model['blend'][1]),
                                           values[GEOMETRY_ONLY], rtol=1e-8)
                values[ADAPTIVE] = values[NOSE] * fit['raw_width'] / fit['corrected_width']
                result = {'reference': row['reference'], 'predictions': values, 'validation': fit}
                if str(i) in width_errors:
                    original_error = width_errors[str(i)][UV_CONTROL][1]
                    widths = row['reference'].get('widths_mm')
                    if widths is None:
                        widths = archived['external'][name]['subjects'][str(i)]['reference'][:2]
                    target = widths[1]
                    scale = (target + original_error) / fit['raw_width']
                    result['signed_eye_width_mm'] = {
                        UV_CONTROL: original_error,
                        GEOMETRY_ONLY: width_errors[str(i)][GEOMETRY_ONLY][1],
                        ADAPTIVE: fit['corrected_width'] * scale - target}
                return str(i), result

            with ThreadPoolExecutor(max_workers=4) as pool:
                output.update(item for item in pool.map(compare_subject, manifest) if item is not None)
            print(f'Completed {name}', flush=True)
        expected_ids = {i for i, row in previous.items() if 'ratio' in row['reference'] and NOSE in row['predictions']}
        if output.keys() != expected_ids:
            raise ValueError(f'Incomplete matched subjects for {cohort}')
        report[cohort] = {'subjects': output, 'selection_counts': counts(output),
                          'uniform_fractional_reference_span': uniform,
                          'vs_uv': compare_methods(output, [ADAPTIVE, GEOMETRY_ONLY, NOSE], UV_CONTROL),
                          'vs_fixed': compare_methods(output, [ADAPTIVE], GEOMETRY_ONLY)[ADAPTIVE],
                          'vs_production': compare_methods(output, [ADAPTIVE], PRODUCTION).get(ADAPTIVE)}
    supplemental = {}
    for name in ('4dmaja-real', 'stirling-public', 'cafca-sample'):
        folder, run = data / name, runs / f'{name}-all'
        hashes = frozen_hashes(run)
        cases = {}
        for key, row in archived['external'][name]['subjects'].items():
            i = int(key)
            if hashes[i] != row['photo_sha256']:
                raise ValueError(f'Photo hashes differ for {name}/{i}')
            fit = observed_width(folder / 'captures', run, i, hashes[i], assets, detector, model)
            delta = np.clip(np.log(fit['fitted_width'] / fit['raw_width']), -model['cap'][1], model['cap'][1])
            fixed = row['ratios'][GEOMETRY_ONLY]
            nose = fixed * np.exp(delta * model['blend'][1])
            reference = row['reference'][2]
            values = {UV_CONTROL: row['ratios'][CONTROL], GEOMETRY_ONLY: fixed,
                      ADAPTIVE: nose * fit['raw_width'] / fit['corrected_width']}
            cases[key] = {'reference_ratio': reference, 'validation': fit, 'ratios': values,
                          'absolute_relative_errors_percent': {k: 100 * abs(v / reference - 1)
                                                               for k, v in values.items()}}
        supplemental[name] = cases
    report['supplemental'] = supplemental
    fixed_fraction_controls(report)
    RESULT_PATH.write_text(json.dumps(report, indent=2) + '\n')
    for cohort, values in report.items():
        if cohort == 'supplemental':
            continue
        result = values['vs_fixed']
        print(cohort, values['selection_counts'], result['baseline']['mape'], result['method']['mape'],
              result['mape_difference_ci95_pp'])


if __name__ == '__main__':
    main()
