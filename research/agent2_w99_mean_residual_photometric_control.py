"""W99: test whether a train-fold mean residual explains the W3 SH9 gain."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
ART = ROOT / 'artifacts/agent2_colab_explorer'
DRIVE_W3 = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_residual_cgf_oof_predictions.npz')
GEOMETRY = ROOT / 'research-data/cgf-geometric-cache.npz'
SCANS = ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz'
RESULT = ART / 'agent2_w99_mean_residual_photometric_control_result.json'
PROGRESS = ART / 'agent2_w99_mean_residual_photometric_control_progress.json'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 20261299
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)
FOLD_GAMMA = {0: 1., 1: 1., 2: 1., 3: 1., 4: 1.}
FOLD_BETA = {0: .05, 1: .05, 2: .05, 3: .05, 4: .05}


def progress(**kw):
    PROGRESS.write_text(json.dumps({'experiment': 'agent2_w99_mean_residual_photometric_control', **kw}, indent=2) + '\n')


def ratio(points):
    a = np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1)
    b = np.linalg.norm(points[..., 2, :] - points[..., 3, :], axis=-1)
    return a / np.maximum(b, 1e-12)


def ape(prediction, reference):
    return 100.0 * np.abs(prediction / np.maximum(reference, 1e-12) - 1.0)


def metrics(meshes, target, labels, refs, target_ratio):
    whole = np.sqrt(np.mean(np.sum(((meshes - target) * 10.) ** 2, axis=-1), axis=1))
    nose = np.sqrt(np.mean(np.sum(((meshes - target) * 10.)[:, labels == 3] ** 2, axis=-1), axis=1))
    t_ratio = ratio(meshes[:, ANCHORS])
    return {'wholeRmseMm': whole, 'noseRmseMm': nose,
            'refRatioApePercent': ape(t_ratio, refs), 'baryRefApePercent': ape(t_ratio, target_ratio),
            'tgtRatio': t_ratio}


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('W99 requires Colab Pro NVIDIA L4')
    progress(status='IN_PROGRESS', stage='preflight', foldsProcessed=0, foldsExpected=5)
    if not DRIVE_W3.is_file() or not GEOMETRY.is_file() or not SCANS.is_file():
        raise FileNotFoundError('W99 requires the staged W3 OOF cache, geometric cache, and scan cache')
    from agent2_wave3_shading_residual_oof_l4 import ape, bootstrap, ratio, scan_rms, screened_operator
    from agent2_w98_photometric_feature_derangement_null import load_faces, smooth_and_guard, count_flips

    digest = hashlib.sha256(DRIVE_W3.read_bytes()).hexdigest()
    with np.load(DRIVE_W3, allow_pickle=False) as z:
        ids, folds = z['subject'].astype(int), z['fold'].astype(int)
        raw, matched = z['raw'].astype(np.float32), z['candidate'].astype(np.float32)
    geom = np.load(GEOMETRY, allow_pickle=False)
    scan_cache = np.load(SCANS, allow_pickle=False)
    if not np.array_equal(ids, geom['tr_b_subject'].astype(int)) or raw.shape != matched.shape or raw.shape != (232, 468, 3):
        raise ValueError('W99 frozen OOF prediction/cache alignment failed')
    faces, topology_source = load_faces()
    target = geom['tr_b_target'].astype(np.float32)
    refs = geom['tr_b_ref_ratio'].astype(np.float64)
    target_ratio = ratio(target[:, ANCHORS]).astype(np.float64)
    labels = geom['region_labels'].astype(int)
    residual = target - raw
    scans_ids = scan_cache['tr_sids'].astype(int)
    scan_pos = {int(s): i for i, s in enumerate(scans_ids)}
    if set(scan_pos) != set(ids.tolist()):
        raise ValueError('W99 registered scan IDs are incomplete')
    scans = np.stack([scan_cache['tr_verts'][scan_pos[int(s)]] for s in ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scan_cache['faces'].astype(np.int64), device=DEVICE)

    mean_only = np.full_like(raw, np.nan)
    guards = []
    smoothers = {}
    for fold in range(5):
        tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        beta = FOLD_BETA[fold]
        if beta not in smoothers:
            smoothers[beta] = screened_operator(faces, beta)
        fold_mean = residual[tr].mean(axis=0)
        proposal = torch.as_tensor(np.broadcast_to(fold_mean[None], (len(te), 468, 3)).copy(),
                                   dtype=torch.float32, device=DEVICE) * FOLD_GAMMA[fold]
        mean_only[te], audit = smooth_and_guard(raw[te], proposal, faces, smoothers[beta])
        guards.append({'fold': fold, 'trainSubjects': len(tr), 'heldoutSubjects': len(te),
                       'gamma': FOLD_GAMMA[fold], 'screenedBeta': beta, 'trainOnlyMeanResidualL2': float(np.linalg.norm(fold_mean)),
                       'guard': audit})
        progress(status='IN_PROGRESS', foldsProcessed=fold + 1, foldsExpected=5,
                 retainedTriangleFlips=sum(x['guard']['retainedTriangleFlips'] for x in guards))
        print(f'W99 fold {fold+1}/5 mean-residual correction guarded; retained flips={audit["retainedTriangleFlips"]}', flush=True)
    if not np.isfinite(mean_only).all():
        raise RuntimeError('W99 mean-only OOF candidate is incomplete')
    if sum(count_flips(matched[i], raw[i], faces) for i in range(len(ids))):
        raise RuntimeError('W3 matched candidate no longer passes zero-flip check')

    raw_v, matched_v, mean_v = (metrics(x, target, labels, refs, target_ratio) for x in (raw, matched, mean_only))
    raw_v['predTo5023TriangleRmseMm'] = scan_rms(raw, scans, scan_faces)
    matched_v['predTo5023TriangleRmseMm'] = scan_rms(matched, scans, scan_faces)
    mean_v['predTo5023TriangleRmseMm'] = scan_rms(mean_only, scans, scan_faces)
    keys = ('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm', 'refRatioApePercent', 'baryRefApePercent')
    comparisons = {k: {'meanOnlyMinusRaw': bootstrap(mean_v[k], raw_v[k], SEED + i),
                       'matchedMinusMeanOnly': bootstrap(matched_v[k], mean_v[k], SEED + 10 + i),
                       'matchedMinusRaw': bootstrap(matched_v[k], raw_v[k], SEED + 20 + i)} for i, k in enumerate(keys)}
    matched_advantage = comparisons['predTo5023TriangleRmseMm']['matchedMinusMeanOnly']['ci95'][1] < 0
    mean_gain = comparisons['predTo5023TriangleRmseMm']['meanOnlyMinusRaw']['ci95'][1] < 0
    mean_flips = sum(x['guard']['retainedTriangleFlips'] for x in guards)
    result = {'status': 'COMPLETE', 'experiment': 'agent2_w99_mean_residual_photometric_control',
              'dataset': 'RDF-232 subject-disjoint five-fold OOF only; no RDF-11/external access',
              'subjects': len(ids), 'folds': 5, 'seed': SEED, 'gpu': {'name': torch.cuda.get_device_name(DEVICE),
              'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3},
              'w3PredictionCacheSha256': digest, 'topologySource': topology_source,
              'correction': 'Outer-training-subject mean of (geometric target - OOF v9 raw mesh), held-out broadcast, W3 gamma/beta, 0.15 cm cap and exact topology guard; no RGB/SH9 features.',
              'comparison': comparisons, 'meanOnlyRetainedTriangleFlips': mean_flips,
              'matchedRetainedTriangleFlips': 0, 'meanOnlyExplainsScanGainGate': bool(mean_gain),
              'matchedBeatsMeanOnlyScanGate': bool(matched_advantage), 'foldAudit': guards,
              'perSubject': [{'subject': int(ids[i]), 'fold': int(folds[i]),
                 'rawScanRmsMm': float(raw_v['predTo5023TriangleRmseMm'][i]),
                 'matchedScanRmsMm': float(matched_v['predTo5023TriangleRmseMm'][i]),
                 'meanOnlyScanRmsMm': float(mean_v['predTo5023TriangleRmseMm'][i]),
                 'matchedMinusMeanOnlyMm': float(matched_v['predTo5023TriangleRmseMm'][i]-mean_v['predTo5023TriangleRmseMm'][i])}
                 for i in range(len(ids))],
              'runtimeSec': round(time.monotonic() - started, 3),
              'claimBoundary': 'RDF-232 OOF control attribution only, with fold-retrained v9 baseline. No external transfer, current-v11.2 comparison, physical-scan generalization, or production claim.'}
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    progress(status='COMPLETE', foldsProcessed=5, meanOnlyRetainedTriangleFlips=mean_flips,
             meanOnlyExplainsScanGainGate=bool(mean_gain), matchedBeatsMeanOnlyScanGate=bool(matched_advantage),
             result=str(RESULT))
    print(json.dumps({k: v for k, v in result.items() if k != 'perSubject'}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
