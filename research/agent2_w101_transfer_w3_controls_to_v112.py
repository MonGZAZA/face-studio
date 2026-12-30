"""W101: pair W3 frozen residual controls against exact v11.2 RDF-232 OOF."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts' / 'agent2_research'))
ART = ROOT / 'artifacts' / 'agent2_colab_explorer'
V112 = ROOT / 'artifacts' / 'v11_2_campaign' / 'v11_2_rdf232_oof_cache.npz'
DRIVE_V112 = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_v11_2_rdf232_oof_cache.npz')
W3 = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_residual_cgf_oof_predictions.npz')
GEOMETRY = ROOT / 'research-data' / 'cgf-geometric-cache.npz'
SCANS = ROOT / 'artifacts' / 'v9_campaign' / 'rdf_5023_scan_cache.npz'
RESULT = ART / 'agent2_w101_transfer_w3_controls_to_v112_result.json'
SEED = 20261301


def main():
    t0 = time.monotonic()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W101 requires Colab Pro NVIDIA L4')
    if not V112.is_file() and DRIVE_V112.is_file():
        V112.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DRIVE_V112, V112)
    for path in (V112, W3, GEOMETRY, SCANS):
        if not path.is_file():
            raise FileNotFoundError(path)
    from agent2_wave3_shading_residual_oof_l4 import ape, bootstrap, ratio, scan_rms, screened_operator
    from agent2_w98_photometric_feature_derangement_null import count_flips, guard_proposal, load_faces

    v112_hash = hashlib.sha256(V112.read_bytes()).hexdigest()
    w3_hash = hashlib.sha256(W3.read_bytes()).hexdigest()
    with np.load(V112, allow_pickle=False) as z:
        ids, folds = z['subject_ids'].astype(int), z['fold_id'].astype(int)
        target, base = z['target'].astype(np.float32), z['prediction'].astype(np.float32)
    with np.load(W3, allow_pickle=False) as z:
        w3_ids, w3_folds = z['subject'].astype(int), z['fold'].astype(int)
        w3_raw, w3_match = z['raw'].astype(np.float32), z['candidate'].astype(np.float32)
    geo, scans_cache = np.load(GEOMETRY, allow_pickle=False), np.load(SCANS, allow_pickle=False)
    if not (np.array_equal(ids, w3_ids)
            and np.array_equal(ids, geo['tr_b_subject'].astype(int))
            and np.allclose(target, geo['tr_b_target'], atol=0, rtol=0)):
        raise ValueError('W101 exact subject/target alignment failed')
    if len(np.unique(w3_folds)) != 5 or len(np.unique(folds)) != 5:
        raise ValueError('W101 expected five valid OOF fold labels in both caches')
    faces, topology = load_faces()
    scan_pos = {int(s): i for i, s in enumerate(scans_cache['tr_sids'].astype(int))}
    if set(scan_pos) != set(ids.tolist()):
        raise ValueError('W101 scan subject coverage mismatch')
    scans = np.stack([scans_cache['tr_verts'][scan_pos[int(s)]] for s in ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scans_cache['faces'].astype(np.int64), device='cuda')
    device = torch.device('cuda')
    matched, mean_only = np.full_like(base, np.nan), np.full_like(base, np.nan)
    audit = []
    smoother = screened_operator(faces, .05)
    for fold in range(5):
        tr, te = np.flatnonzero(w3_folds != fold), np.flatnonzero(w3_folds == fold)
        residual_mean = (target[tr] - w3_raw[tr]).mean(axis=0)
        mean_prop = np.broadcast_to(residual_mean[None], (len(te), 468, 3)).copy()
        mean_prop = torch.as_tensor(mean_prop, dtype=torch.float32, device=device)
        match_delta = torch.as_tensor(w3_match[te] - w3_raw[te], dtype=torch.float32, device=device)
        mean_delta = torch.einsum('ij,njk->nik', smoother, mean_prop)
        mean_delta *= torch.clamp(.15 / torch.linalg.vector_norm(mean_delta, dim=-1, keepdim=True).clamp_min(1e-12), max=1.)
        base_t = torch.as_tensor(base[te], dtype=torch.float32, device=device)
        m, ma = guard_proposal((base_t + match_delta).cpu().numpy(), base[te], faces)
        q, qa = guard_proposal((base_t + mean_delta).cpu().numpy(), base[te], faces)
        matched[te], mean_only[te] = m, q
        audit.append({'fold': fold, 'trainSubjects': len(tr), 'heldoutSubjects': len(te),
                      'matchedGuard': ma, 'meanOnlyGuard': qa})
        print(f'W101 fold {fold+1}/5 guarded; retained flips matched={ma["retainedTriangleFlips"]} mean={qa["retainedTriangleFlips"]}', flush=True)
    if not np.isfinite(matched).all() or not np.isfinite(mean_only).all():
        raise RuntimeError('W101 incomplete OOF candidate')

    labels = geo['region_labels'].astype(int)
    ref_ratio = geo['tr_b_ref_ratio'].astype(np.float64)
    anchor = np.asarray((129, 358, 133, 362), dtype=np.int64)
    target_ratio = ratio(target[:, anchor]).astype(np.float64)
    def metrics(meshes):
        whole = np.sqrt(np.mean(np.sum(((meshes - target) * 10.) ** 2, axis=-1), axis=1))
        nose_delta = ((meshes - target) * 10.)[:, labels == 3]
        nose = np.sqrt(np.mean(np.sum(nose_delta ** 2, axis=-1), axis=1))
        pred_ratio = ratio(meshes[:, anchor])
        return {'wholeRmseMm': whole, 'noseRmseMm': nose,
                'scan5023RmsMm': scan_rms(meshes, scans, scan_faces),
                'refRatioApePercent': ape(pred_ratio, ref_ratio),
                'baryRefApePercent': ape(pred_ratio, target_ratio)}
    raw_m, match_m, mean_m = metrics(base), metrics(matched), metrics(mean_only)
    comparisons = {}
    for i, key in enumerate(raw_m):
        comparisons[key] = {
            'matchedMinusV112': bootstrap(match_m[key], raw_m[key], SEED + i),
            'meanOnlyMinusV112': bootstrap(mean_m[key], raw_m[key], SEED + 10 + i),
            'matchedMinusMeanOnly': bootstrap(match_m[key], mean_m[key], SEED + 20 + i),
        }
    flips_match = sum(count_flips(matched[i], base[i], faces) for i in range(len(ids)))
    flips_mean = sum(count_flips(mean_only[i], base[i], faces) for i in range(len(ids)))
    if flips_match or flips_mean:
        raise RuntimeError(f'W101 retained flips matched={flips_match}, mean={flips_mean}')
    result = {'status': 'COMPLETE', 'experiment': 'agent2_w101_transfer_w3_controls_to_v112',
              'subjects': len(ids), 'folds': 5, 'seed': SEED,
              'gpu': {'name': torch.cuda.get_device_name(0), 'vramGiB': torch.cuda.get_device_properties(0).total_memory / 1024**3},
              'v112CacheSha256': v112_hash, 'w3CacheSha256': w3_hash, 'topology': topology,
              'subjectTargetAlignmentVerified': True, 'v112FoldCounts': np.bincount(folds, minlength=5).tolist(),
              'w3FoldCounts': np.bincount(w3_folds, minlength=5).tolist(),
              'foldMapsIdentical': bool(np.array_equal(folds, w3_folds)),
              'foldAlignmentNote': 'The two models use independent subject-disjoint five-fold OOF partitions; each transferred candidate is generated out of fold for its subject. Paired comparisons use identical subjects and targets.',
              'baselineMetrics': {k: float(v.mean()) for k, v in raw_m.items()},
              'matchedTransferMetrics': {k: float(v.mean()) for k, v in match_m.items()},
              'meanOnlyTransferMetrics': {k: float(v.mean()) for k, v in mean_m.items()},
              'comparisons': comparisons, 'matchedRetainedFlips': flips_match,
              'meanOnlyRetainedFlips': flips_mean, 'foldAudit': audit,
              'runtimeSec': round(time.monotonic() - t0, 2),
              'claimBoundary': 'RDF-232 OOF transfer study only; no locked RDF-11, external, physical-scan generalization, or production claim.'}
    ART.mkdir(parents=True, exist_ok=True)
    tmp = RESULT.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    tmp.replace(RESULT)
    print(json.dumps({k: result[k] for k in ('status', 'baselineMetrics', 'matchedTransferMetrics', 'meanOnlyTransferMetrics', 'comparisons', 'matchedRetainedFlips', 'meanOnlyRetainedFlips', 'runtimeSec')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
