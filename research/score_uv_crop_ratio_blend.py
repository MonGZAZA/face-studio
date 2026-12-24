"""Nested subject-held-out test of adding UVFaceFusion to the photo crop model.

All second-stage predictions are cross-fitted inside each outer training split;
the held-out subjects never influence ridge fitting or penalty selection.
This is an AST-Face ratio experiment, not a mesh-accuracy experiment.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from score_capture_image_crop_correction import LAMBDAS, fit, mape, predict, read_rows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'research-data'
OUTPUT = DATA / 'uv-crop-ratio-blend.json'


def choose_lambda(x: np.ndarray, y: np.ndarray, folds: list[np.ndarray]) -> tuple[float, dict[str, float]]:
    scores = {}
    for penalty in LAMBDAS:
        preds, truths = [], []
        for validation in folds:
            keep = np.setdiff1d(np.arange(len(y)), validation)
            model = fit(x[keep], y[keep], penalty)
            preds.extend(predict(model, x[validation]))
            truths.extend(y[validation])
        scores[str(penalty)] = mape(np.exp(preds), np.exp(truths))
    best = min(LAMBDAS, key=lambda value: (scores[str(value)], value))
    return float(best), scores


def paired_ci(delta: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(delta), size=(20000, len(delta)))
    return np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist()


def main() -> None:
    fs = read_rows('mica-ast')
    with (DATA / 'ratio-comparison-exact' / 'predictions.csv').open(newline='') as stream:
        truths_by_subject = {str(row['subject']): float(row['reference_ratio']) for row in csv.DictReader(stream)}
    dense = json.loads((DATA / 'dense-benchmark' / 'all' / 'results.json').read_text())['uvfacefusion']
    uv_by_subject = {str(subject): float(value) for subject, value in zip(dense['subjects'], dense['predictions'], strict=True)}
    subjects = sorted(set(fs) & set(truths_by_subject) & set(uv_by_subject), key=int)
    if len(subjects) != 94:
        raise ValueError(f'Expected 94 same-subject rows; found {len(subjects)}')
    raw = np.asarray([fs[s][0] for s in subjects])
    photo = np.stack([fs[s][1] for s in subjects])
    uv = np.asarray([uv_by_subject[s] for s in subjects])
    truth = np.asarray([truths_by_subject[s] for s in subjects])
    subject_index = {s: i for i, s in enumerate(subjects)}
    fold_ids = json.loads((DATA / 'ratio-comparison-exact' / 'results.json').read_text())['folds']
    folds = [np.asarray([subject_index[str(s)] for s in fold if str(s) in subject_index], dtype=int)
             for fold in fold_ids]
    folds = [fold for fold in folds if len(fold)]
    if sum(len(fold) for fold in folds) != len(subjects):
        raise ValueError('Outer folds do not partition the 94 matched subjects')

    # Existing photo crop model's exact nested-OOF predictions on this cohort.
    prior = json.loads((DATA / 'capture-image-crop-correction.json').read_text())['ast_oof_predictions']
    prior_map = {str(row['subject']): float(row['corrected']) for row in prior}
    crop = np.asarray([prior_map[s] for s in subjects])

    # UV ratio is expressed as an offset from the Face Studio baseline; this
    # makes the blend learn whether and how much to trust each evidence source.
    x = np.column_stack([photo, np.log(uv / raw)])
    target = np.log(truth / raw)
    blend = np.empty(len(subjects))
    uv_calibrated = np.empty(len(subjects))
    chosen = []
    inner_scores = []
    for outer_id, test in enumerate(folds):
        train = np.setdiff1d(np.arange(len(subjects)), test)
        inner = [np.asarray(part, dtype=int) for part in np.array_split(
            np.random.default_rng(33000 + outer_id).permutation(len(train)), 4)]
        penalty, scores = choose_lambda(x[train], target[train], inner)
        chosen.append(penalty)
        inner_scores.append(scores)
        model = fit(x[train], target[train], penalty)
        blend[test] = raw[test] * np.exp(predict(model, x[test]))
        # Fold-local multiplicative calibration of the official UV prediction.
        uv_factor = float(np.exp(np.mean(np.log(truth[train] / uv[train]))))
        uv_calibrated[test] = uv[test] * uv_factor

    errors = {name: np.abs(pred / truth - 1) * 100 for name, pred in (
        ('Face Studio baseline', raw), ('photo crop correction', crop),
        ('UVFaceFusion raw', uv), ('UVFaceFusion fold calibration', uv_calibrated),
        ('photo + UV nested blend', blend))}
    result = {
        'dataset': 'AST-Face, same 94 subjects with Face Studio, UVFaceFusion, and five-view crop features',
        'primaryMetric': 'subject-level ratio MAPE (%)',
        'n': len(subjects),
        'protocol': 'fixed five outer subject folds; four-fold inner penalty selection using outer-training subjects only; UV multiplicative calibration is also outer-fold local',
        'methods': {name: {'mapePercent': float(value.mean())} for name, value in errors.items()},
        'pairedBlendMinusBaseline': {
            name: {'meanDifferencePp': float((errors['photo + UV nested blend'] - errors[name]).mean()),
                   'bootstrapCI95Pp': paired_ci(errors['photo + UV nested blend'] - errors[name], 20261222 + i)}
            for i, name in enumerate(('photo crop correction', 'UVFaceFusion raw', 'UVFaceFusion fold calibration'))},
        'selectedRidgeLambdasByOuterFold': chosen,
        'innerFoldScoresByOuterFold': inner_scores,
        'predictions': [{'subject': s, 'truth': float(truth[i]), 'faceStudio': float(raw[i]),
                         'photoCropCorrection': float(crop[i]), 'uvFaceFusion': float(uv[i]),
                         'uvFoldCalibrated': float(uv_calibrated[i]), 'nestedBlend': float(blend[i])}
                        for i, s in enumerate(subjects)],
        'interpretationLimit': 'AST-Face ratio accuracy only; this experiment does not measure mesh surface accuracy or establish external-domain superiority.',
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('predictions', 'innerFoldScoresByOuterFold')}, indent=2))


if __name__ == '__main__':
    main()
