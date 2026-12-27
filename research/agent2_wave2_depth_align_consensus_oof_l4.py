"""Fold-isolated Depth Anything V2 ray-cone correction on RDF-232 OOF meshes."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT / 'scripts'))
from build_cgf_geometric_cache import RIGID_UPPER_FACE
from resolve_ratio_secant_gap import ANCHORS, ape, ratio
from cgf_net import closest_point_on_scan_gpu
from agent2_wave1_tta_surface_l4 import count_flips, guard_proposal

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

OUT = ART / 'agent2_wave2_depth_align_consensus_oof_result.json'
PRED = ART / 'agent2_wave2_depth_align_consensus_oof_predictions.npz'
GAMMAS = (0.0, 0.125, 0.25, 0.5, 1.0)


def bilinear(depth, x, y):
    h, w = depth.shape
    px = np.clip(x * (w - 1), 0, w - 1)
    py = np.clip(y * (h - 1), 0, h - 1)
    x0 = np.floor(px).astype(int); y0 = np.floor(py).astype(int)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    ax = px - x0; ay = py - y0
    return ((1 - ax) * (1 - ay) * depth[y0, x0] + ax * (1 - ay) * depth[y0, x1] +
            (1 - ax) * ay * depth[y1, x0] + ax * ay * depth[y1, x1])


def robust_affine(x, y):
    weights = np.ones(len(x), dtype=np.float64)
    def fit(w):
        total = max(float(w.sum()), 1e-12)
        xmean = float(np.sum(w * x) / total)
        ymean = float(np.sum(w * y) / total)
        centered = x - xmean
        slope = float(np.sum(w * centered * (y - ymean)) /
                      max(float(np.sum(w * centered * centered)), 1e-12))
        return np.asarray((slope, ymean - slope * xmean), dtype=np.float64)
    coef = fit(weights)
    for _ in range(8):
        residual = coef[0] * x + coef[1] - y
        scale = max(float(np.median(np.abs(residual)) * 1.4826), 1e-5)
        weights = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(residual), 1e-12))
        coef = fit(weights)
    return coef


def make_delta(raw_lm, b0, depth_stack, rays, visibility):
    rays = np.asarray(rays, dtype=np.float64)
    visibility = np.asarray(visibility, dtype=np.float64)
    residuals = np.zeros((5, 468), dtype=np.float64)
    for view in range(5):
        points = raw_lm[view, :468, :2].astype(np.float64)
        sampled = bilinear(depth_stack[view], points[:, 0], points[:, 1])
        baseline_depth = b0.astype(np.float64) @ rays[view].astype(np.float64)
        coef = robust_affine(sampled[RIGID_UPPER_FACE], baseline_depth[RIGID_UPPER_FACE])
        residuals[view] = coef[0] * sampled + coef[1] - baseline_depth
    normal = np.einsum('vk,vi,vj->kij', visibility, rays, rays)
    normal += np.eye(3, dtype=np.float64)[None, :, :] * 1e-4
    rhs = np.einsum('vk,vk,vi->ki', visibility, residuals, rays)
    delta = np.linalg.solve(normal, rhs[..., None])[..., 0]
    lengths = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1.0, 0.15 / np.maximum(lengths, 1e-12))[:, None]  # 1.5 mm max displacement
    return delta.astype(np.float32)


def metrics(meshes, targets, refs, target_ratios, labels, scans, scan_faces):
    result = {
        'wholeRmseMm': np.sqrt(np.mean(np.sum(((meshes - targets) * 10) ** 2, axis=-1), axis=1)),
        'noseRmseMm': np.sqrt(np.mean(np.sum(((meshes - targets) * 10)[:, labels == 3] ** 2, axis=-1), axis=1)),
    }
    scan_faces_t = torch.as_tensor(scan_faces, dtype=torch.long, device=DEVICE)
    result['predTo5023TriangleRmseMm'] = np.zeros(len(meshes), dtype=np.float64)
    with torch.no_grad():
        for index in range(len(meshes)):
            pred = torch.as_tensor(meshes[index], dtype=torch.float32, device=DEVICE)
            scan = torch.as_tensor(scans[index], dtype=torch.float32, device=DEVICE)
            _, _, distance = closest_point_on_scan_gpu(pred, scan, scan_faces_t, chunk=768)
            result['predTo5023TriangleRmseMm'][index] = float(torch.sqrt(torch.mean(distance * distance)).item() * 10)
            if (index + 1) % 8 == 0 or index + 1 == len(meshes):
                print(f'Exact 5023-scan scoring {index + 1}/{len(meshes)}', flush=True)
    tgt_ratio = ratio(meshes[:, ANCHORS, :]).astype(np.float64)
    result['refRatioApePercent'] = ape(tgt_ratio, refs)
    result['baryRefApePercent'] = ape(tgt_ratio, target_ratios)
    return result, tgt_ratio


def bootstrap(left, right, seed):
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
    return {'pairedDeltaCandidateMinusRaw': float(delta.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': int(len(delta)), 'bootstrapResamples': 10_000}


def main() -> int:
    started = time.monotonic()
    if DEVICE.type != 'cuda' or not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Depth alignment OOF must use Colab NVIDIA L4 CUDA')
    gpu = {'name': torch.cuda.get_device_name(DEVICE),
           'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3}
    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    with np.load(ART / 'agent2_wave1_flip_tta_rdf232_landmarks.npz', allow_pickle=False) as source:
        ids = source['identity'].astype(str).tolist()
        raw_lm = source['raw_l4'].astype(np.float32)
        sizes = source['view_sizes'].astype(np.int32)
    with np.load(ART / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz', allow_pickle=False) as source:
        fusion_ids = source['identity'].astype(str).tolist()
        b0 = source['raw_b0'].astype(np.float32)
        faces = source['triangles'].astype(np.int64)
    with np.load(ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz', allow_pickle=False) as source:
        oof_ids = source['subject'].astype(int)
        fold = source['fold'].astype(np.int32)
        baseline = source['raw'].astype(np.float32)
    depth_file = np.load(ART / 'agent2_wave2_depth_anything_rdf232_rdf11_maps.npz', allow_pickle=False)
    depth_lookup = {(str(identity), int(view)): i for i, (cohort, identity, view) in
                    enumerate(zip(depth_file['cohort'], depth_file['identity'], depth_file['viewIndex']))
                    if str(cohort) == 'rdf232'}
    if ids != fusion_ids or ids != [f'rdf232_{int(sid):03d}' for sid in cache['tr_b_subject']]:
        raise ValueError('Depth, fuseShape, and RDF-232 cache identity order mismatch')
    depth_maps = depth_file['depth']
    if not np.array_equal(oof_ids, cache['tr_b_subject'].astype(int)) or np.any(fold < 0):
        raise ValueError('Fold-local raw OOF baseline is not cache aligned')
    depth_stack = np.stack([[depth_maps[depth_lookup[(identity, view)]] for view in range(5)]
                            for identity in ids]).astype(np.float32)
    print('Loaded and aligned RGB-only depth, B0, fold, and scan caches', flush=True)
    delta_path = ART / 'agent2_wave2_depth_align_consensus_delta_checkpoint.npz'
    delta = np.zeros((len(ids), 468, 3), dtype=np.float32)
    for i in range(len(ids)):
        delta[i] = make_delta(raw_lm[i], b0[i], depth_stack[i],
                              cache['tr_b_d_rays'][i], cache['tr_b_vis'][i])
        if (i + 1) % 16 == 0 or i + 1 == len(ids):
            print(f'Depth ray geometry {i + 1}/{len(ids)}', flush=True)
            (ART / 'agent2_wave2_depth_align_consensus_oof_progress.json').write_text(
                json.dumps({'status': 'BUILDING_DELTAS', 'completedSubjects': i + 1,
                            'totalSubjects': len(ids)}, indent=2) + '\n', encoding='utf-8')
    with delta_path.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, depth_delta=delta)
    delta_path.with_suffix('.partial').replace(delta_path)
    target = cache['tr_b_target'].astype(np.float32)
    refs = cache['tr_b_ref_ratio'].astype(np.float64)
    target_ratios = ratio(target[:, ANCHORS, :]).astype(np.float64)
    labels = cache['region_labels'].astype(int)
    scan_ids = scans_cache['tr_sids'].astype(int)
    scan_positions = {int(sid): index for index, sid in enumerate(scan_ids)}
    if set(scan_positions) != set(map(int, cache['tr_b_subject'])):
        raise ValueError('RDF-232 registered scans do not match geometry subjects')
    scans = np.stack([scans_cache['tr_verts'][scan_positions[int(sid)]] for sid in cache['tr_b_subject']]).astype(np.float32)
    guarded_by_gamma = {}
    guard_audit_by_gamma = {}
    for gamma in GAMMAS:
        guarded_by_gamma[gamma], guard_audit_by_gamma[gamma] = guard_proposal(
            baseline + gamma * delta, b0, faces)
        print(f'Guarded all-subject gamma={gamma:.3f}: '
              f"rawFlips={guard_audit_by_gamma[gamma]['rawProposalFlips']}, "
              f"guardedSubjects={guard_audit_by_gamma[gamma]['guardedSubjects']}, "
              f"meanAlpha={guard_audit_by_gamma[gamma]['meanRetainedAlpha']:.4f}", flush=True)
    gamma_by_subject = np.full(len(ids), np.nan, dtype=np.float32)
    candidate = np.full_like(baseline, np.nan)
    fold_results = []
    for fold_id in range(5):
        train = fold != fold_id
        test = fold == fold_id
        gamma_scores = []
        train_flips_by_gamma = {}
        for gamma in GAMMAS:
            proposal = guarded_by_gamma[gamma][train]
            raw_flips = sum(count_flips(baseline[index] + gamma * delta[index], b0[index], faces)
                            for index in np.flatnonzero(train))
            train_flips_by_gamma[str(gamma)] = int(raw_flips)
            whole = np.sqrt(np.mean(np.sum(((proposal - target[train]) * 10) ** 2, axis=-1), axis=1))
            gamma_scores.append(float(whole.mean()))
            print(f'Fold {fold_id + 1}/5 gamma={gamma:.3f} guarded training scored; '
                  f'proposalFlips={raw_flips}', flush=True)
        gamma = GAMMAS[int(np.argmin(gamma_scores))]
        guarded, guard_audit = guard_proposal(baseline[test] + gamma * delta[test], b0[test], faces)
        candidate[test] = guarded
        gamma_by_subject[test] = gamma
        fold_results.append({'fold': fold_id, 'trainSubjects': int(train.sum()),
                             'heldoutSubjects': int(test.sum()), 'selectedGammaByTrainWholeRmseMm': gamma,
                             'trainWholeRmseByGamma': {str(g): (float(value) if np.isfinite(value) else None)
                                                       for g, value in zip(GAMMAS, gamma_scores)},
                             'trainCandidateFlipsByGamma': train_flips_by_gamma,
                             'allSubjectsGuardAuditByGamma': {
                                 str(g): guard_audit_by_gamma[g] for g in GAMMAS},
                             'heldoutTopologyGuard': guard_audit})
        print(f'Depth ray correction fold {fold_id + 1}/5: gamma={gamma:.3f}, heldout={test.sum()}', flush=True)
        (ART / 'agent2_wave2_depth_align_consensus_oof_progress.json').write_text(
            json.dumps({'status': 'IN_PROGRESS', 'completedFolds': fold_id + 1,
                        'folds': fold_results}, indent=2) + '\n', encoding='utf-8')
    if not np.isfinite(candidate).all():
        raise RuntimeError('Depth OOF predictions are incomplete')
    with (ART / 'agent2_wave1_rdf232_tta_cgf_oof_result.json').open(encoding='utf-8') as stream:
        raw_result = json.load(stream)
    raw_rows = {int(row['subject']): row['raw'] for row in raw_result['rows']}
    base_metrics = {key: np.asarray([raw_rows[int(sid)][key] for sid in oof_ids], dtype=np.float64)
                    for key in ('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm',
                                'refRatioApePercent', 'baryRefApePercent')}
    base_ratio = ratio(baseline[:, ANCHORS, :]).astype(np.float64)
    depth_metrics, depth_ratio = metrics(candidate, target, refs, target_ratios, labels, scans, scans_cache['faces'])
    paired = {key: bootstrap(depth_metrics[key], base_metrics[key], 261227)
              for key in ('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm',
                          'refRatioApePercent', 'baryRefApePercent')}
    rows = [{'subject': int(oof_ids[i]), 'fold': int(fold[i]), 'selectedGamma': float(gamma_by_subject[i]),
             'refRatio': float(refs[i]), 'baryRef': float(target_ratios[i]),
             'rawTgtRatio': float(base_ratio[i]), 'depthTgtRatio': float(depth_ratio[i]),
             'raw': {key: float(value[i]) for key, value in base_metrics.items()},
             'depthGuarded': {key: float(value[i]) for key, value in depth_metrics.items()}}
            for i in range(len(ids))]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave2_depth_align_consensus_oof',
              'dataset': 'RDF-232 subject-disjoint GroupKFold; RDF-11 locked and excluded from tuning',
              'subjects': len(ids), 'folds': 5, 'model': 'Depth Anything V2 Small relative depth; frozen Apache-2.0 checkpoint',
              'protocol': 'sample per-view relative depth at raw 468 image landmarks; robustly affine-align each view to B0 along its uncalibrated ray using RIGID_UPPER_FACE only; solve a per-vertex five-ray weighted correction; cap displacement at 1.5 mm; topology-guard each gamma candidate against raw B0 before selecting gamma by fold-training whole RMSE; guard held-out outputs against raw B0',
              'trainingUsedScanTargets': 'Only RDF-232 fold-training registered targets selected gamma; held-out targets and RDF-11 were not used for selection.',
              'inferenceUsesCameraCalibrationOrCameraIds': False,
              'metricDepthClaim': False,
              'ratioDefinitions': {'refRatio': 'native scan reference ratio', 'baryRef': 'registered mapped-target ratio',
                                   'tgtRatio': 'predicted mesh ratio; APE against refRatio and baryRef reported separately'},
              'pairedDepthMinusRaw': paired, 'foldsDetail': fold_results,
              'retainedTriangleFlips': sum(row['heldoutTopologyGuard']['retainedTriangleFlips'] for row in fold_results),
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started, 'rows': rows}
    ART.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=oof_ids, fold=fold, selected_gamma=gamma_by_subject,
                            raw=baseline, depth_guarded=candidate, depth_delta=delta)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'pairedDepthMinusRaw': paired,
                      'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
