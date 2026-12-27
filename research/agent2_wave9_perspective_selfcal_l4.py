"""Screen a zero-calibration perspective correction on cached five-view geometry."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'research'))
from cgf_net import local_jacobian_topology_guard, perspective_unwarp_views


def boot_delta(candidate: np.ndarray, reference: np.ndarray, seed: int) -> dict:
    delta = candidate - reference
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(10000, len(delta)))
    ci = np.quantile(delta[idx].mean(axis=1), [.025, .975])
    return {'candidateMinusRawMeanMm': float(delta.mean()), 'ci95Mm': [float(x) for x in ci],
            'subjects': int(len(delta)), 'bootstrapResamples': 10000}


def subject_errors(mesh: np.ndarray, target: np.ndarray, vis: np.ndarray, nose: np.ndarray) -> tuple[float, float]:
    w = np.clip(vis.astype(np.float64), 0.0, 1.0)
    sq = np.sum((mesh - target[None]) ** 2, axis=-1)
    whole = np.sqrt((sq * w).sum() / max(w.sum(), 1e-8)) * 10
    wn = w[:, nose]
    nose_sq = sq[:, nose]
    nose_error = np.sqrt((nose_sq * wn).sum() / max(wn.sum(), 1e-8)) * 10
    return float(whole), float(nose_error)


def screen(name: str, views: np.ndarray, vis: np.ndarray, targets: np.ndarray, subjects: np.ndarray,
           baseline: np.ndarray, rigid: np.ndarray, nose: np.ndarray, faces: np.ndarray, adj: np.ndarray) -> dict:
    raw_whole, corr_whole, raw_nose, corr_nose, displacement = [], [], [], [], []
    raw_fused, corr_fused = [], []
    for i in range(len(subjects)):
        raw = views[i].astype(np.float32)
        corrected = perspective_unwarp_views(raw, rigid, n_steps=3)
        ew, en = subject_errors(raw, targets[i], vis[i], nose)
        cw, cn = subject_errors(corrected, targets[i], vis[i], nose)
        raw_whole.append(ew); raw_nose.append(en); corr_whole.append(cw); corr_nose.append(cn)
        displacement.append(float(np.sqrt(np.mean((corrected - raw) ** 2)) * 10))
        weights = np.clip(vis[i].astype(np.float64), 0.0, 1.0)
        den = np.maximum(weights.sum(axis=0, keepdims=True).T, 1e-6)
        raw_fused.append((raw * weights[..., None]).sum(axis=0) / den)
        corr_fused.append((corrected * weights[..., None]).sum(axis=0) / den)
    raw_fused = np.asarray(raw_fused, np.float32)
    corr_fused = np.asarray(corr_fused, np.float32)
    base = torch.as_tensor(baseline, device='cuda', dtype=torch.float32)
    proposals = torch.as_tensor(corr_fused, device='cuda', dtype=torch.float32)
    ft = torch.as_tensor(faces, device='cuda', dtype=torch.long)
    at = torch.as_tensor(adj, device='cuda', dtype=torch.float32)
    bn = torch.cross(base[:, ft[:, 1]] - base[:, ft[:, 0]], base[:, ft[:, 2]] - base[:, ft[:, 0]], dim=-1)
    pn = torch.cross(proposals[:, ft[:, 1]] - proposals[:, ft[:, 0]], proposals[:, ft[:, 2]] - proposals[:, ft[:, 0]], dim=-1)
    pre_flips = int(((bn * pn).sum(dim=-1) <= 0).sum().item())
    safe, retention, flips = local_jacobian_topology_guard(base, proposals-base, ft, at, min_ratio=.10, steps=12)
    safe = safe.cpu().numpy()
    raw_fused_error = np.sqrt(np.mean(np.sum(((raw_fused-targets)*10)**2, axis=-1), axis=1))
    corr_fused_error = np.sqrt(np.mean(np.sum(((safe-targets)*10)**2, axis=-1), axis=1))
    raw_nose_fused = np.sqrt(np.mean(np.sum(((raw_fused[:,nose]-targets[:,nose])*10)**2, axis=-1), axis=1))
    corr_nose_fused = np.sqrt(np.mean(np.sum(((safe[:,nose]-targets[:,nose])*10)**2, axis=-1), axis=1))
    return {'cohort': name, 'subjects': int(len(subjects)),
            'viewWeightedWholeRmseCandidateMinusRaw': boot_delta(np.asarray(corr_whole), np.asarray(raw_whole), 20261229),
            'viewWeightedNoseRmseCandidateMinusRaw': boot_delta(np.asarray(corr_nose), np.asarray(raw_nose), 20261230),
            'visibilityMeanFusedWholeRmseCandidateMinusRaw': boot_delta(corr_fused_error, raw_fused_error, 20261231),
            'visibilityMeanFusedNoseRmseCandidateMinusRaw': boot_delta(corr_nose_fused, raw_nose_fused, 20270101),
            'meanViewCorrectionRmsMm': float(np.mean(displacement)),
            'topologyGuard': {'rawCandidateFlips': pre_flips, 'retainedFlips': int(flips.sum().item()),
                              'meanDisplacementRetention': float(retention.mean().item())},
            'subjectErrors': [{'subject': int(subjects[i]), 'rawViewWholeMm': raw_whole[i], 'correctedViewWholeMm': corr_whole[i],
                               'rawViewNoseMm': raw_nose[i], 'correctedViewNoseMm': corr_nose[i],
                               'viewCorrectionRmsMm': displacement[i]} for i in range(len(subjects))]}


def load_b0(path: Path) -> tuple[dict[int, np.ndarray], np.ndarray]:
    z = np.load(path, allow_pickle=False)
    ids = [int(str(x).rsplit('_', 1)[1]) for x in z['identity']]
    return {sid: z['raw_b0'][i] for i, sid in enumerate(ids)}, z['triangles'].astype(np.int64)


def main() -> None:
    g = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in g['region_names']]
    rigid = np.flatnonzero(np.isin(g['region_labels'], [names.index('forehead'), names.index('left_eye'), names.index('right_eye')]))
    nose = g['region_labels'] == names.index('nose')
    tr_b0, faces = load_b0(OUT / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz')
    va_b0, va_faces = load_b0(OUT / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz')
    if not np.array_equal(faces, va_faces):
        raise RuntimeError('production triangle topology differs across cohorts')
    train_ids = g['tr_b_subject'].astype(int)
    locked_ids = g['va_b_subject'].astype(int)
    trbase = np.stack([tr_b0[int(s)] for s in train_ids])
    vabase = np.stack([va_b0[int(s)] for s in locked_ids])
    train = screen('RDF-232 OOF-compatible signal screen', g['tr_b_X_views'], g['tr_b_vis'], g['tr_b_target'], train_ids,
                   trbase, rigid, nose, faces, g['adj_1ring'])
    locked = screen('RDF-11 locked signal screen', g['va_b_X_views'], g['va_b_vis'], g['va_b_target'], locked_ids,
                    vabase, rigid, nose, faces, g['adj_1ring'])
    result = {'experiment': 'agent2_wave9_perspective_selfcalibration_signal_screen',
              'protocol': 'existing read-only perspective_unwarp_views applied independently to five uncalibrated cached per-view canonical landmarks; fixed forehead/eye rigid set; visibility-weighted per-view and fused proxy errors against registered 468 scan targets; no calibration, camera ID or heldout fitting; production B0 local Jacobian topology guard',
              'rigidVertices': int(len(rigid)), 'noseVertices': int(nose.sum()), 'train': train, 'locked': locked,
              'claimBoundary': 'This is a signal screen on cached per-view canonical landmarks with a simple visibility-weighted mean proxy; it is not exact production fuseShape or a deployed inference result.'}
    path = OUT / 'agent2_wave9_perspective_selfcalibration_result.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
