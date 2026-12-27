"""RDF-232 per-subject four-of-five LTS rank-4/Sampson denoiser on Colab L4."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

import agent2_wave1_rank4_epipolar_l4 as base

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
IN = ART / 'agent2_wave1_flip_tta_rdf232_landmarks.npz'
OUT = ART / 'agent2_wave1_rdf232_rank4_lts_result.json'
PRED = ART / 'agent2_wave1_rdf232_rank4_lts_landmarks.npz'


def basis(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weighted = matrix * np.sqrt(np.maximum(weights, 0.0))
    _, _, vt = np.linalg.svd(weighted, full_matrices=False)
    return vt[:4]


def denoise(points: np.ndarray) -> tuple[np.ndarray, dict]:
    values = np.asarray(points, dtype=np.float64)
    if values.shape != (5, 468, 2) or not np.isfinite(values).all():
        raise ValueError('Expected finite [5,468,2] RDF-232 subject landmarks')
    matrix = values.transpose(0, 2, 1).reshape(10, 468)
    view_scores = []
    view_bases = []
    for omitted in range(5):
        keep = [view for view in range(5) if view != omitted]
        rows = np.asarray([axis + 2 * view for view in keep for axis in range(2)])
        candidate_basis = basis(matrix[rows], np.ones_like(matrix[rows]))
        projected = matrix[rows] @ candidate_basis.T @ candidate_basis
        per_point = np.sqrt(np.mean((matrix[rows] - projected) ** 2, axis=0))
        score = float(np.median(per_point) * 1.4826)
        view_scores.append(score)
        view_bases.append(candidate_basis)
    omitted = int(np.argmin(view_scores))
    keep = np.asarray([view for view in range(5) if view != omitted])
    selected_basis = view_bases[omitted]
    point_weights = np.ones(468, dtype=np.float64)
    selected_pairs = [(int(a), int(b)) for ix, a in enumerate(keep) for b in keep[ix + 1:]]
    epi = np.zeros(468, dtype=np.float64)
    epi_metrics = []
    for left, right in selected_pairs:
        f, metric = base.robust_fundamental(values[left], values[right])
        epi += np.abs(base.sampson(values[left], values[right], f))
        epi_metrics.append(metric)
    epi /= len(selected_pairs)
    epi_scale = max(float(np.median(epi) * 1.4826), 1e-7)
    epi_weight = np.minimum(1.0, 1.5 * epi_scale / np.maximum(epi, 1e-12))
    lts_view_mask = np.repeat(np.asarray([float(i in keep) for i in range(5)]), 2)
    for _ in range(12):
        projected = matrix @ selected_basis.T @ selected_basis
        residual = matrix - projected
        point_residual = np.sqrt((residual[0::2] ** 2 + residual[1::2] ** 2).mean(axis=0))
        scale = max(float(np.median(point_residual) * 1.4826), 1e-6)
        point_weights = np.minimum(1.0, 1.5 * scale / np.maximum(point_residual, 1e-12))
        weights = lts_view_mask[:, None] * np.repeat((point_weights * epi_weight)[None], 10, axis=0)
        selected_basis = basis(matrix, weights)
    fitted = matrix @ selected_basis.T @ selected_basis
    result = fitted.reshape(5, 2, 468).transpose(0, 2, 1).astype(np.float32)
    raw_centered = values - values.mean(axis=1, keepdims=True)
    den_centered = result - result.mean(axis=1, keepdims=True)
    return result, {
        'ltsOmittedViewIndex': omitted,
        'ltsOmittedViewScore': view_scores[omitted],
        'ltsNextBestScore': float(sorted(view_scores)[1]),
        'ltsViewScores': [float(x) for x in view_scores],
        'selectedPairwiseSampsonP95': float(np.mean([m['p95Sampson'] for m in epi_metrics])),
        'downweightedLandmarks': int((point_weights * epi_weight < .999).sum()),
        'rawCrossViewCenteredRms': float(np.sqrt(np.mean((raw_centered - raw_centered.mean(axis=0)) ** 2))),
        'denoisedCrossViewCenteredRms': float(np.sqrt(np.mean((den_centered - den_centered.mean(axis=0)) ** 2))),
    }


def main() -> int:
    started = time.monotonic()
    gpu = base.require_l4()
    with np.load(IN, allow_pickle=False) as data:
        ids = data['identity'].astype(str).tolist()
        raw_lm = data['raw_l4'].astype(np.float32)
        sizes = data['view_sizes'].astype(np.int32)
    cache_ids = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)['tr_b_subject'].astype(int)
    expected_ids = [f'rdf232_{int(value):03d}' for value in cache_ids]
    if ids != expected_ids or raw_lm.shape != (232, 5, 478, 3):
        raise ValueError('RDF-232 LTS payload identities or shape do not match the registered cache')
    rank4 = np.empty((232, 5, 468, 2), dtype=np.float32)
    rows = []
    for index in range(232):
        rank4[index], diagnostics = denoise(raw_lm[index, :, :468, :2])
        rows.append({'identity': ids[index], 'subject': int(ids[index].rsplit('_', 1)[1]), **diagnostics})
        if (index + 1) % 20 == 0:
            print(f'LTS rank4/Sampson {index + 1}/232', flush=True)
    rank4_lm = raw_lm.copy()
    rank4_lm[:, :, :468, :2] = rank4
    result = {
        'status': 'COMPLETE', 'experiment': 'agent2_wave1_rdf232_rank4_lts_epipolar',
        'dataset': 'RDF-232 training identities; independent per-subject four-of-five LTS; no cross-subject fit',
        'subjects': 232, 'viewsPerSubject': 5, 'rank': 4, 'ltsSubsetViews': 4,
        'method': 'choose the four-view rank-4 subset with the smallest median robust residual, then fit its weighted basis using Huber and pairwise normalized-eight-point/Sampson weights; project all five views to the selected basis',
        'inferenceUsesCameraCalibrationOrCameraIds': False,
        'omittedViewCounts': {str(view): sum(row['ltsOmittedViewIndex'] == view for row in rows) for view in range(5)},
        'meanRawCrossViewCenteredRms': float(np.mean([row['rawCrossViewCenteredRms'] for row in rows])),
        'meanDenoisedCrossViewCenteredRms': float(np.mean([row['denoisedCrossViewCenteredRms'] for row in rows])),
        'claimBoundary': 'Consistency and trim diagnostics only; accuracy requires exact fuseShape and fold-isolated CGF/scan scoring.',
        'gpu': gpu, 'elapsedSeconds': time.monotonic() - started, 'rows': rows,
    }
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, identity=np.asarray(ids), raw_l4=raw_lm,
                            rank4_xy=rank4, rank4_l4=rank4_lm, view_sizes=sizes)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({k: result[k] for k in ('status', 'subjects', 'omittedViewCounts',
                                             'meanRawCrossViewCenteredRms',
                                             'meanDenoisedCrossViewCenteredRms', 'elapsedSeconds')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
