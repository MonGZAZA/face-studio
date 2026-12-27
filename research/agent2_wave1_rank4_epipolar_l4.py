"""Run subject-wise rank-4 weak-perspective/Sampson IRLS on RDF-232 L4 detections."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
IN = ART / 'agent2_wave1_flip_tta_rdf232_landmarks.npz'
OUT = ART / 'agent2_wave1_rdf232_rank4_result.json'
PRED = ART / 'agent2_wave1_rdf232_rank4_landmarks.npz'


def require_l4() -> dict:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Rank-4 experiment must be orchestrated on the Colab NVIDIA L4 worker')
    p = torch.cuda.get_device_properties(0)
    return {'name': torch.cuda.get_device_name(0), 'vramGiB': p.total_memory / 1024**3}


def rank4_fit(matrix: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if weights is None:
        u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    else:
        u, s, vt = np.linalg.svd(matrix * np.sqrt(weights), full_matrices=False)
    fit = (u[:, :4] * s[:4]) @ vt[:4]
    if weights is not None:
        fit /= np.maximum(np.sqrt(weights), 1e-3)
    return fit


def normalize(points):
    center = points.mean(axis=0)
    scale = np.sqrt(2.0) / max(float(np.linalg.norm(points - center, axis=1).mean()), 1e-8)
    t = np.asarray([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]], dtype=float)
    return (t @ np.column_stack((points, np.ones(len(points)))).T).T[:, :2], t


def fit_fundamental(left, right, weights):
    l, tl = normalize(left); r, tr = normalize(right)
    x, y = l.T; xp, yp = r.T
    design = np.column_stack((xp*x, xp*y, xp, yp*x, yp*y, yp, x, y, np.ones(len(x))))
    _, _, vt = np.linalg.svd(design * np.sqrt(weights[:, None]), full_matrices=False)
    f = vt[-1].reshape(3, 3)
    u, s, v = np.linalg.svd(f); s[-1] = 0
    f = (u * s) @ v
    f = tr.T @ f @ tl
    u, s, v = np.linalg.svd(f); s[-1] = 0
    f = (u * s) @ v
    return f / max(np.linalg.norm(f), 1e-12)


def sampson(left, right, f):
    xl = np.column_stack((left, np.ones(len(left))))
    xr = np.column_stack((right, np.ones(len(right))))
    fx = (f @ xl.T).T; ftx = (f.T @ xr.T).T
    residual = np.sum(xr * fx, axis=1)
    denom = fx[:, 0]**2 + fx[:, 1]**2 + ftx[:, 0]**2 + ftx[:, 1]**2
    return residual / np.sqrt(np.maximum(denom, 1e-12))


def robust_fundamental(left, right, iterations=8):
    w = np.ones(len(left)); f = fit_fundamental(left, right, w)
    for _ in range(iterations):
        residual = np.abs(sampson(left, right, f))
        scale = max(float(np.median(residual) * 1.4826), 1e-7)
        w = np.minimum(1.0, 1.5 * scale / np.maximum(residual, 1e-12))
        f = fit_fundamental(left, right, w)
    residual = np.abs(sampson(left, right, f))
    return f, {'medianSampson': float(np.median(residual)), 'p95Sampson': float(np.quantile(residual, .95)),
               'huberRejectedLandmarks': int((w < .999).sum())}


def denoise(points, iterations=12, huber_delta=1.5):
    values = np.asarray(points, dtype=np.float64)
    if values.shape != (5, 468, 2) or not np.isfinite(values).all():
        raise ValueError('Expected finite [5,468,2] RDF-232 subject landmarks')
    matrix = values.transpose(0, 2, 1).reshape(10, 468)
    fit = rank4_fit(matrix)
    weights = np.ones_like(matrix)
    fundamentals = {}; f_metrics = []
    for _ in range(iterations):
        residual = matrix - fit
        point_residual = np.sqrt((residual[0::2]**2 + residual[1::2]**2).mean(axis=0))
        scale = max(float(np.median(point_residual) * 1.4826), 1e-6)
        point_weight = np.minimum(1.0, huber_delta * scale / np.maximum(point_residual, 1e-12))
        if not fundamentals:
            epi = np.zeros(468)
            for i in range(5):
                for j in range(i + 1, 5):
                    f, metrics = robust_fundamental(values[i], values[j])
                    fundamentals[(i, j)] = f; f_metrics.append(metrics)
                    epi += np.abs(sampson(values[i], values[j], f))
            epi /= len(fundamentals)
            epi_scale = max(float(np.median(epi) * 1.4826), 1e-7)
            point_weight *= np.minimum(1.0, 1.5 * epi_scale / np.maximum(epi, 1e-12))
        weights = np.repeat(point_weight[None], 10, axis=0)
        fit = rank4_fit(matrix, weights)
    result = fit.reshape(5, 2, 468).transpose(0, 2, 1).astype(np.float32)
    resid = np.linalg.norm(values - result, axis=2)
    raw_centered = values - values.mean(axis=1, keepdims=True)
    den_centered = result - result.mean(axis=1, keepdims=True)
    return result, {
        'rawRobustResidualMedian': float(np.median(resid)),
        'rawRobustResidualP95': float(np.quantile(resid, .95)),
        'downweightedLandmarks': int((np.median(weights, axis=0) < .999).sum()),
        'rawCrossViewCenteredRms': float(np.sqrt(np.mean((raw_centered - raw_centered.mean(axis=0))**2))),
        'denoisedCrossViewCenteredRms': float(np.sqrt(np.mean((den_centered - den_centered.mean(axis=0))**2))),
        'meanPairwiseSampsonP95': float(np.mean([m['p95Sampson'] for m in f_metrics])),
        'meanPairwiseHuberRejectedLandmarks': float(np.mean([m['huberRejectedLandmarks'] for m in f_metrics])),
    }


def main():
    started = time.monotonic(); gpu = require_l4()
    with np.load(IN, allow_pickle=False) as z:
        ids = z['identity'].astype(str).tolist()
        raw_lm = z['raw_l4'].astype(np.float32)
        sizes = z['view_sizes'].astype(np.int32)
    if len(ids) != 232 or raw_lm.shape != (232, 5, 478, 3):
        raise ValueError(f'RDF-232 raw landmark payload has unexpected shape: {raw_lm.shape}')
    cache_ids = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)['tr_b_subject'].astype(int)
    if ids != [f'rdf232_{int(value):03d}' for value in cache_ids]:
        raise ValueError('RDF-232 detector order does not match the registered geometric cache')
    raw_xy = raw_lm[:, :, :468, :2].copy()
    denoised = np.empty_like(raw_xy)
    rows = []
    for i, stack in enumerate(raw_xy):
        denoised[i], diag = denoise(stack)
        rows.append({'identity': ids[i], 'subject': int(ids[i].rsplit('_', 1)[1]), **diag})
        if (i + 1) % 20 == 0:
            print(f'rank4/Sampson {i + 1}/232', flush=True)
    raw_center = np.stack([r['rawCrossViewCenteredRms'] for r in rows])
    den_center = np.stack([r['denoisedCrossViewCenteredRms'] for r in rows])
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave1_rdf232_rank4_epipolar',
              'dataset': 'RDF-232 training identities; subject-wise, no fitted cross-subject parameters',
              'subjects': len(ids), 'viewsPerSubject': 5, 'rank': 4,
              'method': 'weak-perspective 10x468 rank-4 reconstruction with per-subject Huber IRLS and pairwise normalized eight-point fundamental/Sampson robust gating',
              'inferenceUsesCameraCalibrationOrCameraIds': False,
              'meanRawCrossViewCenteredRms': float(raw_center.mean()),
              'meanDenoisedCrossViewCenteredRms': float(den_center.mean()),
              'pairedCrossViewCenteredRmsReduction': float((raw_center-den_center).mean()),
              'meanPairwiseSampsonP95': float(np.mean([r['meanPairwiseSampsonP95'] for r in rows])),
              'meanDownweightedLandmarks': float(np.mean([r['downweightedLandmarks'] for r in rows])),
              'elapsedSeconds': float(time.monotonic()-started), 'gpu': gpu,
              'claimBoundary': 'Consistency diagnostic only. Accuracy is determined by the subsequent exact fuseShape and fold-isolated CGF/scan scoring.',
              'rows': rows}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    rank4_lm = raw_lm.copy()
    rank4_lm[:, :, :468, :2] = denoised
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, identity=np.asarray(ids), raw_l4=raw_lm,
                            rank4_xy=denoised, rank4_l4=rank4_lm, view_sizes=sizes)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({k: result[k] for k in ('status','subjects','meanRawCrossViewCenteredRms',
                                             'meanDenoisedCrossViewCenteredRms','meanPairwiseSampsonP95','elapsedSeconds')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
