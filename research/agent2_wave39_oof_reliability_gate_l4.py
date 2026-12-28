"""Train-only reliability gate for perspective-on vs off temporal fusion candidates."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24

POLICIES = ('uniform', 'det', 'cond', 'random5', 'random5_r1', 'random5_r2')
METRICS = ('whole', 'nose', 'exactScanMm')
REPORT_METRICS = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe')
ALPHAS = (0.1, 1.0, 10.0, 100.0)


def robust_summary(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [0.0] * 6
    return [float(np.mean(values)), float(np.std(values)), float(np.quantile(values, .1)),
            float(np.quantile(values, .5)), float(np.quantile(values, .9)), float(np.max(values))]


def row_features(row: dict, landmark_payload: np.memmap, pred_pair: np.ndarray) -> list[float]:
    start = row['offsetBytes'] // 4
    count = row['nViews'] * row['landmarkCount'] * 3
    views = np.asarray(landmark_payload[start:start + count], dtype=np.float64).reshape(
        row['nViews'], row['landmarkCount'], 3)
    view_stats = {name: [] for name in ('logFaceScale', 'iodOverWidth', 'faceHeightOverIod',
                                        'noseWidthOverIod', 'mouthWidthOverIod', 'eyeApertureOverIod',
                                        'meanAbsZ', 'stdZ', 'leftRightScaleRatio')}
    for view, (width, height) in zip(views, row['sizes']):
        def dist(i: int, j: int) -> float:
            if max(i, j) >= len(view):
                return float('nan')
            dx = (view[i, 0] - view[j, 0]) * width
            dy = (view[i, 1] - view[j, 1]) * height
            return float(np.hypot(dx, dy))
        iod = dist(33, 263)
        face_width = dist(234, 454)
        face_height = dist(10, 152)
        nose_width = dist(98, 327)
        mouth_width = dist(61, 291)
        left_eye = dist(159, 145)
        right_eye = dist(386, 374)
        eps = 1e-6
        view_stats['logFaceScale'].append(float(np.log(max(iod, eps))))
        view_stats['iodOverWidth'].append(iod / max(face_width, eps))
        view_stats['faceHeightOverIod'].append(face_height / max(iod, eps))
        view_stats['noseWidthOverIod'].append(nose_width / max(iod, eps))
        view_stats['mouthWidthOverIod'].append(mouth_width / max(iod, eps))
        view_stats['eyeApertureOverIod'].append((left_eye + right_eye) / max(2 * iod, eps))
        view_stats['meanAbsZ'].append(float(np.nanmean(np.abs(view[:, 2]))))
        view_stats['stdZ'].append(float(np.nanstd(view[:, 2])))
        view_stats['leftRightScaleRatio'].append(left_eye / max(right_eye, eps))
    features = []
    for values in view_stats.values():
        features.extend(robust_summary(np.asarray(values)))
    off, candidate = pred_pair
    displacement = np.linalg.norm(candidate - off, axis=1)
    features.extend(robust_summary(displacement))
    features.extend(robust_summary(np.abs(candidate - off).reshape(-1)))
    # Candidate/fallback surface magnitudes are inference-time model outputs, not target-derived labels.
    features.extend([float(np.sqrt(np.mean(off ** 2))), float(np.sqrt(np.mean(candidate ** 2)))])
    out = np.asarray(features, dtype=np.float64)
    out[~np.isfinite(out)] = 0.0
    return out.tolist()


def fit_alpha(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> float:
    split_count = min(4, len(np.unique(groups)))
    cv = GroupKFold(n_splits=split_count)
    scores = {}
    for alpha in ALPHAS:
        fold_scores = []
        for train, valid in cv.split(x, y, groups):
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(x[train], y[train])
            estimate = model.predict(x[valid])
            scale = np.maximum(np.std(y[train], axis=0), 1e-6)
            fold_scores.append(float(np.mean(np.sqrt(np.mean((estimate - y[valid]) ** 2, axis=0)) / scale)))
        scores[alpha] = float(np.mean(fold_scores))
    return min(ALPHAS, key=lambda alpha: (scores[alpha], alpha))


def paired_metrics(gated: list[dict], fallback: list[dict], seed: int) -> dict:
    result = {}
    for index, metric in enumerate(REPORT_METRICS):
        result[metric] = wave24.paired([x['candidate'][metric] if x['useCandidate'] else x['off'][metric]
                                        for x in gated], [x['off'][metric] for x in fallback],
                                       seed + index)
        result[metric + 'AlwaysOn'] = wave24.paired([x['candidate'][metric] for x in gated],
                                                   [x['off'][metric] for x in fallback],
                                                   seed + 100 + index)
        gated_values = [x['candidate'][metric] if x['useCandidate'] else x['off'][metric]
                        for x in gated]
        result[metric + 'GateMinusAlwaysOn'] = wave24.paired(
            gated_values, [x['candidate'][metric] for x in gated], seed + 200 + index)
    result['meanOffTgtRatio'] = float(np.mean([x['off']['tgtRatio'] for x in fallback]))
    result['meanCandidateTgtRatio'] = float(np.mean([x['candidate']['tgtRatio'] for x in gated]))
    result['meanGatedTgtRatio'] = float(np.mean([
        x['candidate']['tgtRatio'] if x['useCandidate'] else x['off']['tgtRatio'] for x in gated]))
    return result


def main() -> None:
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave39 requires Colab NVIDIA L4')
    rows = json.loads((OUT / 'agent2_wave29_temporal_fallback_inputs.json').read_text())
    payload = np.memmap(OUT / 'agent2_wave29_temporal_fallback_inputs.f32', mode='r', dtype='<f4')
    prediction = np.memmap(OUT / 'agent2_wave29_fallback_shrinkage_fused.f32', mode='r', dtype='<f4',
                           shape=(len(rows), 6, 468, 3))
    infos = wave17.load_cohorts()
    pair_raw = np.stack((prediction[:, 0], prediction[:, -1]), axis=1).copy()
    pair_safe, topology = wave24.guard(pair_raw, rows, infos)
    kept_flips = sum(sum(v['retainedFlips'].values()) for v in topology.values())
    if kept_flips != 0:
        raise RuntimeError(f'Wave39 topology gate retained {kept_flips} flips')
    all_metrics = {}
    for cohort in ('rdf232', 'rdf11'):
        all_metrics[cohort] = wave24.metrics_for(cohort, rows, pair_safe, infos)

    features = np.asarray([row_features(row, payload, pair_safe[index]) for index, row in enumerate(rows)],
                          dtype=np.float64)
    results = {'rdf232': {'subjects': 232, 'perPolicy': {}},
               'lockedRdf11': {'subjects': 0, 'perPolicy': {}}}
    seeds = {policy: 20263900 + i * 1000 for i, policy in enumerate(POLICIES)}
    for policy in POLICIES:
        indices = {cohort: {r['subject']: i for i, r in enumerate(rows)
                            if r['cohort'] == cohort and r['policy'] == policy}
                   for cohort in ('rdf232', 'rdf11')}
        train_subjects = sorted(indices['rdf232'])
        locked_subjects = sorted(indices['rdf11'])
        results['lockedRdf11']['subjects'] = len(locked_subjects)
        train_rows = np.asarray([indices['rdf232'][s] for s in train_subjects], dtype=np.int64)
        test_rows = np.asarray([indices['rdf11'][s] for s in locked_subjects], dtype=np.int64)
        target = np.asarray([[all_metrics['rdf232'][i]['candidate'][m] - all_metrics['rdf232'][i]['off'][m]
                              for m in METRICS] for i in train_rows], dtype=np.float64)
        outer = GroupKFold(n_splits=5)
        oof_prediction = np.zeros_like(target)
        selected = np.zeros(len(train_rows), dtype=bool)
        fold_data = []
        groups = np.asarray(train_subjects)
        for fold, (fit_idx, hold_idx) in enumerate(outer.split(train_rows, target, groups), 1):
            xfit = features[train_rows[fit_idx]]
            yfit = target[fit_idx]
            alpha = fit_alpha(xfit, yfit, groups[fit_idx])
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(xfit, yfit)
            estimate = model.predict(features[train_rows[hold_idx]])
            oof_prediction[hold_idx] = estimate
            selected[hold_idx] = np.mean(estimate, axis=1) < 0.0
            fold_data.append({'fold': fold, 'trainingSubjects': len(fit_idx),
                              'heldoutSubjects': len(hold_idx), 'ridgeAlpha': alpha,
                              'candidateSelected': int(selected[hold_idx].sum()),
                              'meanPredictedDeltasMm': np.mean(estimate, axis=0).tolist()})
        oof_rows = []
        for position, subject in enumerate(train_subjects):
            i = indices['rdf232'][subject]
            oof_rows.append({'off': all_metrics['rdf232'][i]['off'],
                             'candidate': all_metrics['rdf232'][i]['candidate'],
                             'useCandidate': bool(selected[position])})
        fallback_rows = [{'off': all_metrics['rdf232'][indices['rdf232'][s]]['off'],
                          'candidate': all_metrics['rdf232'][indices['rdf232'][s]]['candidate'],
                          'useCandidate': False} for s in train_subjects]
        oof_summary = paired_metrics(oof_rows, fallback_rows, seeds[policy])

        alpha = fit_alpha(features[train_rows], target, groups)
        frozen_model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        frozen_model.fit(features[train_rows], target)
        locked_target_prediction = frozen_model.predict(features[test_rows])
        locked_selected = np.mean(locked_target_prediction, axis=1) < 0.0
        locked_rows = [{'off': all_metrics['rdf11'][indices['rdf11'][s]]['off'],
                        'candidate': all_metrics['rdf11'][indices['rdf11'][s]]['candidate'],
                        'useCandidate': bool(locked_selected[j])}
                       for j, s in enumerate(locked_subjects)]
        locked_fallback = [{'off': all_metrics['rdf11'][indices['rdf11'][s]]['off'],
                            'candidate': all_metrics['rdf11'][indices['rdf11'][s]]['candidate'],
                            'useCandidate': False} for s in locked_subjects]
        locked_summary = paired_metrics(locked_rows, locked_fallback, seeds[policy] + 500)
        results['rdf232']['perPolicy'][policy] = {
            'candidateSelectedCount': int(selected.sum()), 'candidateSelectedFraction': float(np.mean(selected)),
            'folds': fold_data, 'oofGateVsOff': oof_summary,
            'featureCount': int(features.shape[1]), 'ridgeAlphaFrozen': alpha,
            'featureNames': ['per-view normalized geometric ratios and scale/z summaries',
                             'candidate-vs-off predicted mesh displacement summaries'],
            'trainOnlyFit': True}
        results['lockedRdf11']['perPolicy'][policy] = {
            'candidateSelectedCount': int(locked_selected.sum()),
            'candidateSelectedFraction': float(np.mean(locked_selected)),
            'gateVsOff': locked_summary, 'meanPredictedDeltasMm': np.mean(locked_target_prediction, axis=0).tolist(),
            'frozenFromRdf232': True}
        print(f'Policy {policy}: OOF select={selected.sum()}/{len(selected)}; locked select={locked_selected.sum()}/{len(locked_selected)}',
              flush=True)

    result = {'experiment': 'agent2_wave39_oof_reliability_gate',
              'protocol': 'nested subject GroupKFold on RDF-232; observable five-view landmark and model-disagreement features; Ridge alpha chosen by inner GroupKFold; predict candidate-minus-off whole/nose/exact-scan errors; select candidate iff mean predicted delta < 0; freeze model on all RDF-232 for locked RDF-11',
              'policies': list(POLICIES), 'targetMetrics': list(METRICS),
              'reportedMetrics': list(REPORT_METRICS), 'bootstrapResamples': 10000,
              'featureCount': int(features.shape[1]), 'topologyRetainedFlips': int(kept_flips),
              'rdf232': results['rdf232'], 'lockedRdf11': results['lockedRdf11'],
              'gpuName': torch.cuda.get_device_name(0),
              'runtimeSec': round(time.time() - started, 3),
              'scopeCaveat': 'synthetic resampling of fixed photos; this gates perspective correction against its perspective-off fallback and is not a production CGF-Net comparison or real-phone-video result',
              'researchOnly': True}
    path = OUT / 'agent2_wave39_oof_reliability_gate_result.json'
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
