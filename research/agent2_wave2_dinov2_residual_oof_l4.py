"""Nested subject-fold DINOv2-Small feature residual challenger for CGF-v9."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
from agent2_wave1_tta_surface_l4 import count_flips, guard_proposal
from cgf_net import closest_point_on_scan_gpu
from resolve_ratio_secant_gap import ANCHORS, ape, ratio

FEATURES = ART / 'agent2_wave2_dinov2_small_landmark_features.npz'
DRIVE_FEATURES = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave2_dinov2_small_landmark_features.npz')
BASELINE = ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz'
BASELINE_RESULT = ART / 'agent2_wave1_rdf232_tta_cgf_oof_result.json'
FUSE = ART / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz'
OUT = ART / 'agent2_wave2_dinov2_small_residual_cgf_oof_result.json'
PRED = ART / 'agent2_wave2_dinov2_small_residual_cgf_oof_predictions.npz'
RIDGES = (0.03, 0.1, 0.3, 1.0, 3.0)
GAMMAS = (0.0, 0.25, 0.5, 1.0)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def bootstrap(left, right, seed=261228):
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[indices].mean(axis=1), (0.025, 0.975))
    return {'pairedDeltaCandidateMinusRaw': float(delta.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': len(delta), 'bootstrapResamples': 10_000}


def cap_delta(delta):
    length = np.linalg.norm(delta, axis=-1, keepdims=True)
    return delta * np.minimum(1.0, 0.15 / np.maximum(length, 1e-12))


def fit_predict(train_features, train_residual, val_features, region_masks, ridge):
    mu = train_features.mean(axis=(0, 1), keepdims=True)
    scale = train_features.std(axis=(0, 1), keepdims=True)
    scale = np.maximum(scale, 1e-4)
    xtr = torch.as_tensor((train_features - mu) / scale, dtype=torch.float32, device=DEVICE)
    xva = torch.as_tensor((val_features - mu) / scale, dtype=torch.float32, device=DEVICE)
    ytr = torch.as_tensor(train_residual, dtype=torch.float32, device=DEVICE)
    prediction = torch.zeros((len(val_features), 468, 3), dtype=torch.float32, device=DEVICE)
    eye = torch.eye(train_features.shape[-1], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        for mask_np in region_masks:
            mask = torch.as_tensor(mask_np, dtype=torch.bool, device=DEVICE)
            x = xtr[:, mask].reshape(-1, xtr.shape[-1])
            y = ytr[:, mask].reshape(-1, 3)
            ym = y.mean(dim=0, keepdim=True)
            gram = (x.T @ x) / max(len(x), 1)
            cross = (x.T @ (y - ym)) / max(len(x), 1)
            coef = torch.linalg.solve(gram + ridge * eye, cross)
            xv = xva[:, mask]
            prediction[:, mask] = ((xv @ coef) + ym).reshape(len(val_features), -1, 3)
    return cap_delta(prediction.cpu().numpy())


def scan_rms(meshes, scans, faces):
    output = np.zeros(len(meshes), dtype=np.float64)
    with torch.no_grad():
        for i, (mesh, scan) in enumerate(zip(meshes, scans)):
            p = torch.as_tensor(mesh, dtype=torch.float32, device=DEVICE)
            s = torch.as_tensor(scan, dtype=torch.float32, device=DEVICE)
            _, _, distance = closest_point_on_scan_gpu(p, s, faces, chunk=768)
            output[i] = float(torch.sqrt(torch.mean(distance * distance)).item() * 10)
            if (i + 1) % 8 == 0 or i + 1 == len(meshes):
                print(f'DINO exact scan scoring {i + 1}/{len(meshes)}', flush=True)
    return output


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('DINOv2 residual OOF must run on Colab NVIDIA L4')
    gpu = {'name': torch.cuda.get_device_name(DEVICE),
           'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3}
    if not FEATURES.is_file() and DRIVE_FEATURES.is_file():
        FEATURES.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DRIVE_FEATURES, FEATURES)
    if not FEATURES.is_file():
        raise FileNotFoundError(f'DINOv2 feature cache absent from workspace and Drive stage: {FEATURES}')
    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    with np.load(FEATURES, allow_pickle=False) as z:
        f_all = z['features'].astype(np.float32)
        cohort = z['cohort'].astype(str)
        identities = z['identity'].astype(str)
        view_idx = z['viewIndex'].astype(int)
    with np.load(BASELINE, allow_pickle=False) as z:
        ids = z['subject'].astype(int)
        folds = z['fold'].astype(np.int32)
        baseline = z['raw'].astype(np.float32)
    with np.load(FUSE, allow_pickle=False) as z:
        raw_b0 = z['raw_b0'].astype(np.float32)
        faces_np = z['triangles'].astype(np.int64)
    expected_ids = cache['tr_b_subject'].astype(int)
    if not np.array_equal(ids, expected_ids) or np.any(folds < 0):
        raise ValueError('DINO fold baseline and geometric cache identities differ')
    feat_lookup = {(identity, view): i for i, (identity, c, view) in
                   enumerate(zip(identities, cohort, view_idx)) if c == 'rdf232'}
    if len(feat_lookup) != len(ids) * 5:
        raise ValueError('DINO feature extraction does not cover RDF-232 five-view inputs')
    views = np.stack([[f_all[feat_lookup[(f'rdf232_{int(sid):03d}', view)]] for view in range(5)]
                      for sid in ids])
    visibility = cache['tr_b_vis'].astype(np.float32)
    den = np.maximum(visibility.sum(axis=1), 1e-6)
    features = np.einsum('svk,svkd->skd', visibility, views) / den[:, :, None]
    target = cache['tr_b_target'].astype(np.float32)
    labels = cache['region_labels'].astype(int)
    region_names = [str(v) for v in cache['region_names']]
    region_masks = [labels == i for i in range(len(region_names))]
    if not np.all(np.any(region_masks, axis=0)):
        raise ValueError('Regional regression masks do not cover all mesh vertices')
    target_ratio = ratio(target[:, ANCHORS, :]).astype(np.float64)
    refs = cache['tr_b_ref_ratio'].astype(np.float64)
    scan_ids = scans_cache['tr_sids'].astype(int)
    scan_pos = {int(sid): i for i, sid in enumerate(scan_ids)}
    scans = np.stack([scans_cache['tr_verts'][scan_pos[int(sid)]] for sid in ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scans_cache['faces'].astype(np.int64), device=DEVICE)

    raw_candidate = np.full_like(baseline, np.nan)
    gamma_selected = np.full(len(ids), np.nan, dtype=np.float32)
    ridge_selected = np.full(len(ids), np.nan, dtype=np.float32)
    fold_records = []
    progress_path = ART / 'agent2_wave2_dinov2_small_residual_cgf_oof_progress.json'
    fold_dir = ART / 'agent2_wave2_dinov2_small_residual_cgf_oof_folds'
    fold_dir.mkdir(parents=True, exist_ok=True)
    for fold_id in range(5):
        outer_train = np.flatnonzero(folds != fold_id)
        outer_test = np.flatnonzero(folds == fold_id)
        fold_path = fold_dir / f'fold_{fold_id}.npz'
        expected_subjects = ids[outer_test]
        if fold_path.is_file():
            with np.load(fold_path, allow_pickle=False) as saved:
                if not np.array_equal(saved['subject'], expected_subjects):
                    raise ValueError(f'DINO fold {fold_id} checkpoint subject mismatch')
                raw_candidate[outer_test] = saved['dino_guarded']
                gamma_selected[outer_test] = saved['selected_gamma']
                ridge_selected[outer_test] = saved['selected_ridge']
                audit = {'rawProposalFlips': int(saved['raw_proposal_flips']),
                         'guardedSubjects': int(saved['guarded_subjects']),
                         'meanRetainedAlpha': float(saved['mean_retained_alpha']),
                         'retainedTriangleFlips': 0}
                selected_ridge = float(saved['selected_ridge'])
                selected_gamma = float(saved['selected_gamma'])
            fold_records.append({'fold': fold_id, 'heldoutSubjects': len(outer_test),
                                 'selectedRidge': selected_ridge, 'selectedGamma': selected_gamma,
                                 'status': 'RESUMED', 'heldoutTopologyGuard': audit,
                                 'retainedTriangleFlips': 0})
            print(f'Resumed DINO fold {fold_id + 1}/5', flush=True)
            continue
        rng = np.random.default_rng(261228 + fold_id)
        inner_splits = np.array_split(rng.permutation(outer_train), 4)
        ridge_deltas = {ridge: np.zeros((len(ids), 468, 3), dtype=np.float32) for ridge in RIDGES}
        residual = target - baseline
        for inner_id, inner_val in enumerate(inner_splits):
            inner_train = np.setdiff1d(outer_train, inner_val, assume_unique=False)
            for ridge in RIDGES:
                ridge_deltas[ridge][inner_val] = fit_predict(
                    features[inner_train], residual[inner_train], features[inner_val], region_masks, ridge)
        best = None
        inner_details = []
        for ridge in RIDGES:
            for gamma in GAMMAS:
                proposal = baseline[outer_train] + gamma * ridge_deltas[ridge][outer_train]
                guarded, guard_audit = guard_proposal(proposal, raw_b0[outer_train], faces_np)
                rmse = np.sqrt(np.mean(np.sum(((guarded - target[outer_train]) * 10) ** 2, axis=-1), axis=1))
                score = float(rmse.mean())
                inner_details.append({'ridge': ridge, 'gamma': gamma, 'guardedInnerOofWholeRmseMm': score,
                                      'guardedSubjects': guard_audit['guardedSubjects'],
                                      'rawProposalFlips': guard_audit['rawProposalFlips']})
                if best is None or score < best[0]:
                    best = (score, ridge, gamma)
        _, best_ridge, best_gamma = best
        test_delta = fit_predict(features[outer_train], residual[outer_train],
                                 features[outer_test], region_masks, best_ridge)
        proposal = baseline[outer_test] + best_gamma * test_delta
        guarded, guard_audit = guard_proposal(proposal, raw_b0[outer_test], faces_np)
        raw_candidate[outer_test] = guarded
        gamma_selected[outer_test] = best_gamma
        ridge_selected[outer_test] = best_ridge
        with fold_path.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, subject=expected_subjects, selected_ridge=best_ridge,
                                selected_gamma=best_gamma, dino_guarded=guarded,
                                raw_proposal_flips=guard_audit['rawProposalFlips'],
                                guarded_subjects=guard_audit['guardedSubjects'],
                                mean_retained_alpha=guard_audit['meanRetainedAlpha'])
        fold_path.with_suffix('.partial').replace(fold_path)
        fold_records.append({'fold': fold_id, 'trainSubjects': len(outer_train),
                             'heldoutSubjects': len(outer_test), 'selectedRidge': best_ridge,
                             'selectedGamma': best_gamma, 'innerGroupCv': inner_details,
                             'heldoutTopologyGuard': guard_audit, 'retainedTriangleFlips': 0})
        print(f'DINOv2 residual fold {fold_id + 1}/5 ridge={best_ridge} gamma={best_gamma}; '
              f'heldout={len(outer_test)}', flush=True)
        progress_path.write_text(json.dumps({'status': 'IN_PROGRESS', 'completedFolds': fold_id + 1,
                                             'folds': fold_records}, indent=2) + '\n', encoding='utf-8')

    if not np.isfinite(raw_candidate).all():
        raise RuntimeError('DINOv2 OOF predictions are incomplete')
    with BASELINE_RESULT.open(encoding='utf-8') as stream:
        base_result = json.load(stream)
    base_rows = {int(row['subject']): row['raw'] for row in base_result['rows']}
    raw_metrics = {key: np.asarray([base_rows[int(sid)][key] for sid in ids], dtype=np.float64)
                   for key in ('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm',
                               'refRatioApePercent', 'baryRefApePercent')}
    candidate_metrics = {
        'wholeRmseMm': np.sqrt(np.mean(np.sum(((raw_candidate - target) * 10) ** 2, axis=-1), axis=1)),
        'noseRmseMm': np.sqrt(np.mean(np.sum(((raw_candidate - target) * 10)[:, labels == 3] ** 2, axis=-1), axis=1)),
        'predTo5023TriangleRmseMm': scan_rms(raw_candidate, scans, scan_faces),
    }
    raw_ratio = ratio(baseline[:, ANCHORS, :]).astype(np.float64)
    candidate_ratio = ratio(raw_candidate[:, ANCHORS, :]).astype(np.float64)
    candidate_metrics['refRatioApePercent'] = ape(candidate_ratio, refs)
    candidate_metrics['baryRefApePercent'] = ape(candidate_ratio, target_ratio)
    paired = {key: bootstrap(candidate_metrics[key], raw_metrics[key]) for key in raw_metrics}
    rows = [{'subject': int(ids[i]), 'fold': int(folds[i]), 'selectedRidge': float(ridge_selected[i]),
             'selectedGamma': float(gamma_selected[i]), 'refRatio': float(refs[i]),
             'baryRef': float(target_ratio[i]), 'rawTgtRatio': float(raw_ratio[i]),
             'dinoTgtRatio': float(candidate_ratio[i]),
             'raw': {key: float(value[i]) for key, value in raw_metrics.items()},
             'dinoGuarded': {key: float(value[i]) for key, value in candidate_metrics.items()}}
            for i in range(len(ids))]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave2_dinov2_small_residual_cgf_oof',
              'dataset': 'RDF-232 subject-disjoint outer GroupKFold; RDF-11 locked and excluded from fitting/tuning',
              'subjects': len(ids), 'outerFolds': 5, 'innerGroupFolds': 4,
              'teacher': 'facebook/dinov2-small frozen features; 384-to-64 seeded random projection; feature labels sampled at raw MediaPipe-468 landmarks',
              'model': 'Per-region ridge regression maps visibility-weighted five-view DINO patch features to the fold-local CGF-v9 residual; displacement capped at 1.5 mm; ridge and gamma selected by inner subject-group CV after topology guard',
              'inferenceUsesCameraCalibrationOrCameraIds': False,
              'trainingUsesOnlyOuterFoldTrainRegisteredTargets': True,
              'ratioDefinitions': {'refRatio': 'native scan reference ratio', 'baryRef': 'mapped registered-target ratio',
                                   'tgtRatio': 'predicted mesh ratio; APE against refRatio and baryRef reported separately'},
              'pairedDinoMinusRaw': paired, 'foldsDetail': fold_records,
              'retainedTriangleFlips': sum(row['heldoutTopologyGuard']['retainedTriangleFlips'] for row in fold_records),
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started, 'rows': rows}
    ART.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=ids, fold=folds, selected_ridge=ridge_selected,
                            selected_gamma=gamma_selected, raw=baseline, dino_guarded=raw_candidate,
                            dino_delta=raw_candidate - baseline)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'pairedDinoMinusRaw': paired,
                      'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
