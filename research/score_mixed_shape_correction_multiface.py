"""Score mixed-domain shape correction on independent Multiface landmark references."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from score_spiga_ratio import ratio, reference

DATA = Path('research-data')
PREDICTIONS = DATA / 'realdenseface-shape-correction-multiface-predictions.json'


def ratio_from_points(points):
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return float(np.linalg.norm(p[129] - p[358]) / np.linalg.norm(p[133] - p[362]))


def main():
    predictions = json.loads(PREDICTIONS.read_text(encoding='utf-8'))
    rows = []
    for item in predictions['rows']:
        root = DATA / item['dataset']
        manifest = json.loads((root / 'input-manifest.json').read_text(encoding='utf-8'))
        production = json.loads((root / 'face-studio-production.json').read_text(encoding='utf-8'))
        production_row = next(row for row in production['rows'] if str(row['subject']) == str(item['subject']))
        production_photo_ratio = production_row['estimates']['Five views, photo settings']['ratio']
        capture = next(row for row in manifest['rows'] if str(row['subject']) == str(item['subject']))
        marks_by_identity = json.loads((root / 'reference-marks.json').read_text(encoding='utf-8'))
        marks = [marks_by_identity[item['identity']][photo['camera']] for photo in capture['annotation_photos']]
        target = ratio(reference(capture['annotation_photos'], marks))[0]
        # The reconstructed research replay differs slightly from the ratio
        # stored by the production replay. Apply only each model's log-ratio
        # delta to the stored app output to isolate endpoint-correction transfer
        # from that baseline-replay discrepancy. This is a measurement proxy,
        # not a corrected production mesh.
        stored = item['storedFaceStudioRatio']
        ratios = {'raw': item['rawRatio'], 'storedFaceStudio': stored,
                  'currentProductionPhotoSettings': production_photo_ratio,
                  'ASTOnly': item['astCorrectedRatio'], 'RealDenseFaceOnly': item['realDenseCorrectedRatio'],
                  'mixed': item['mixedCorrectedRatio'],
                  'mixedDeltaOnStoredFaceStudio': stored * item['mixedCorrectedRatio'] / item['rawRatio'],
                  'mixedDeltaOnCurrentProduction': production_photo_ratio * item['mixedCorrectedRatio'] / item['rawRatio']}
        errors = {name: abs(value / target - 1) * 100 for name, value in ratios.items()}
        loo = []
        annotations = capture['annotation_photos']
        for omitted in range(len(annotations)):
            cams = annotations[:omitted] + annotations[omitted + 1:]
            subset_marks = marks[:omitted] + marks[omitted + 1:]
            if any(sum(mark.get('visible', [True] * 4)[j] is not False for mark in subset_marks) < 2
                   for j in range(4)):
                continue
            loo_ratio = ratio(reference(cams, subset_marks))[0]
            if not np.isfinite(loo_ratio) or not 0.5 < loo_ratio < 2:
                continue
            loo.append({'referenceRatio': loo_ratio,
                        'apePercent': {name: abs(value / loo_ratio - 1) * 100 for name, value in ratios.items()}})
        rows.append({**item, 'referenceRatio': target, 'apePercent': errors,
                     'referenceLeaveOneCameraOut': loo})

    rng = np.random.default_rng(20261222)
    methods = ['raw', 'storedFaceStudio', 'currentProductionPhotoSettings', 'ASTOnly', 'RealDenseFaceOnly',
               'mixed', 'mixedDeltaOnStoredFaceStudio', 'mixedDeltaOnCurrentProduction']
    method_mape = {name: float(np.mean([row['apePercent'][name] for row in rows])) for name in methods}
    ast_replay = json.loads((DATA / 'ast-face-five-photo-ratio-replay.json').read_text(encoding='utf-8'))
    ast_meshes = np.fromfile(DATA / 'ast-face' / 'registered.f32', dtype=np.float32).reshape(-1, 468, 3)
    ast_targets = [ratio_from_points(ast_meshes[int(row['subject'])]) for row in ast_replay['rows']
                   if len(row.get('landmarks', [])) == 5 and all(len(view) >= 468 * 3 for view in row['landmarks'])]
    real_targets = [ratio_from_points(row['targetPositionsCm']) for row in
                    json.loads((DATA / 'realdenseface-shape-correction-targets.json').read_text(encoding='utf-8'))['datasets']['train']['rows']]
    train_target_mean_ratio = float(np.mean(ast_targets + real_targets))
    test_truth = np.asarray([row['referenceRatio'] for row in rows])
    train_mean_ratio_mape = float(np.mean(np.abs(train_target_mean_ratio / test_truth - 1) * 100))
    method_comparison = {}
    for name in methods:
        delta = np.asarray([row['apePercent'][name] - row['apePercent']['raw'] for row in rows])
        bootstrap = rng.choice(delta, size=(50_000, len(delta)), replace=True).mean(axis=1)
        stored_delta = np.asarray([row['apePercent'][name] - row['apePercent']['storedFaceStudio'] for row in rows])
        stored_bootstrap = rng.choice(stored_delta, size=(50_000, len(stored_delta)), replace=True).mean(axis=1)
        current_delta = np.asarray([row['apePercent'][name] - row['apePercent']['currentProductionPhotoSettings'] for row in rows])
        current_bootstrap = rng.choice(current_delta, size=(50_000, len(current_delta)), replace=True).mean(axis=1)
        method_comparison[name] = {
            'mapePercent': method_mape[name], 'minusRefusedRawMapePp': float(delta.mean()),
            'pairedSubjectBootstrapCi95Pp': [float(x) for x in np.quantile(bootstrap, [.025, .975])],
            'minusStoredFaceStudioMapePp': float(stored_delta.mean()),
            'pairedStoredFaceStudioBootstrapCi95Pp': [float(x) for x in np.quantile(stored_bootstrap, [.025, .975])],
            'minusCurrentProductionPhotoSettingsMapePp': float(current_delta.mean()),
            'pairedCurrentProductionPhotoSettingsBootstrapCi95Pp': [float(x) for x in np.quantile(current_bootstrap, [.025, .975])],
        }
    summary = {'dataset': 'Three independent Multiface five-view cohorts',
               'subjects': len(rows), 'method': predictions['method'],
               'reference': 'Four manually marked alar/inner-eye points triangulated from separate annotation cameras using official camera matrices; no annotation camera is a reconstruction input.',
               'mixedDeltaOnStoredFaceStudio': 'Diagnostic only: production stored ratio multiplied by the mixed correction/re-fused-raw ratio delta. This isolates ratio correction from replay drift but does not validate a corrected production mesh.',
               'currentProductionPhotoSettings': 'Five-view photo-settings ratio recomputed from the hash-matched inputs with the current productionRatioStudy implementation.',
               'mixedDeltaOnCurrentProduction': 'Diagnostic only: current production five-view photo-settings ratio multiplied by the mixed correction/re-fused-raw ratio delta. This is a ratio proxy, not a corrected production mesh.',
               'methodComparison': method_comparison,
               'mixedTrainingTargetMeanRatio': train_target_mean_ratio,
               'mixedTrainingTargetMeanConstantMapePercent': train_mean_ratio_mape,
               'multifaceReferenceRatioRange': [float(test_truth.min()), float(test_truth.max())],
               'mixedPredictionRatioRange': [float(min(row['mixedCorrectedRatio'] for row in rows)),
                                             float(max(row['mixedCorrectedRatio'] for row in rows))],
               'rawMapePercent': method_mape['raw'],
               'storedFaceStudioMapePercent': method_mape['storedFaceStudio'],
               'meanAbsoluteRecomputedMinusStoredRatio': float(np.mean([
                   abs(row['rawRatio'] - row['storedFaceStudioRatio']) for row in rows])),
               'meanAbsoluteRecomputedMinusCurrentProductionPhotoSettingsRatio': float(np.mean([
                   abs(row['rawRatio'] - row['currentProductionPhotoSettingsRatio']) for row in rows])),
               'cohorts': {}, 'rows': rows}
    loo_rows = [loo for row in rows for loo in row['referenceLeaveOneCameraOut']]
    summary['leaveOneAnnotationCameraOutSensitivity'] = {
        'validReferenceFits': len(loo_rows),
        'methodMapePercent': {name: float(np.mean([row['apePercent'][name] for row in loo_rows])) for name in methods},
        'note': 'Reference fits omitting one annotation camera; repeated views are sensitivity checks, not independent subjects.',
    }
    for dataset in sorted({row['dataset'] for row in rows}):
        group = [row for row in rows if row['dataset'] == dataset]
        summary['cohorts'][dataset] = {
            'subjects': len(group),
            'methodMapePercent': {name: float(np.mean([row['apePercent'][name] for row in group])) for name in methods},
        }
    output = DATA / 'realdenseface-shape-correction-multiface-score.json'
    output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: summary[key] for key in ('subjects', 'methodComparison',
          'mixedTrainingTargetMeanRatio', 'mixedTrainingTargetMeanConstantMapePercent',
          'multifaceReferenceRatioRange', 'mixedPredictionRatioRange',
          'meanAbsoluteRecomputedMinusStoredRatio', 'leaveOneAnnotationCameraOutSensitivity', 'cohorts')}, indent=2))


if __name__ == '__main__':
    main()
