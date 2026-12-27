"""Locked RDF-11 evaluation of the RDF-232-selected SH9 shading residual."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)

from agent2_wave1_tta_surface_l4 import guard_proposal
from agent2_wave3_shading_residual_oof_l4 import (
    DRIVE_FEATURES, FEATURES, ape, bootstrap, fit_residual, predict_residual, ratio, scan_rms,
    screened_operator,
)


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Locked Wave 3 evaluation must run on Colab NVIDIA L4')
    if not FEATURES.is_file() and DRIVE_FEATURES.is_file():
        FEATURES.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DRIVE_FEATURES, FEATURES)
    if not FEATURES.is_file():
        raise FileNotFoundError(f'Staged Wave 3 feature cache missing: {FEATURES}')
    geom = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    with np.load(FEATURES, allow_pickle=False) as z:
        tr_ids, tr_x = z['tr_subject'].astype(int), z['tr_features'].astype(np.float32)
        va_ids, va_x = z['va_subject'].astype(int), z['va_features'].astype(np.float32)
    tr_ids_geom, va_ids_geom = geom['tr_b_subject'].astype(int), geom['va_b_subject'].astype(int)
    if not np.array_equal(tr_ids, tr_ids_geom) or not np.array_equal(va_ids, va_ids_geom):
        raise ValueError('Wave 3 train/locked photometric feature IDs do not align to geometry cache')
    with np.load(ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz', allow_pickle=False) as z:
        baseline_ids, train_raw = z['subject'].astype(int), z['raw'].astype(np.float32)
    if not np.array_equal(baseline_ids, tr_ids):
        raise ValueError('RDF-232 OOF residual targets are not in feature-cache subject order')
    with np.load(ART / 'agent2_wave1_flip_tta_rdf11_surface_predictions.npz', allow_pickle=False) as z:
        surface_ids, raw = z['subject'].astype(int), z['CGF_v9_raw'].astype(np.float32)
    if not np.array_equal(surface_ids, va_ids):
        raise ValueError('Locked RDF-11 CGF-v9 predictions are not aligned to the feature cache')
    labels = geom['region_labels'].astype(int)
    regions = np.unique(labels)
    model = fit_residual(tr_x, geom['tr_b_target'].astype(np.float32) - train_raw,
                         labels, regions, ridge=0.1)
    delta = predict_residual(model, va_x, labels)
    faces = np.load(ART / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz', allow_pickle=False)['triangles'].astype(np.int64)
    smoother = screened_operator(faces, 0.05)
    smoothed = torch.einsum('ij,njk->nik', smoother, delta).cpu().numpy()
    norm = np.linalg.norm(smoothed, axis=-1, keepdims=True)
    smoothed *= np.minimum(1.0, 0.15 / np.maximum(norm, 1e-12))
    candidate, guard = guard_proposal(raw + smoothed, raw, faces)
    if guard['retainedTriangleFlips']:
        raise RuntimeError('Locked SH9 guard retained triangle flips')

    target = geom['va_b_target'].astype(np.float32)
    refs = geom['va_b_ref_ratio'].astype(np.float64)
    target_ratio = ratio(target[:, ANCHORS]).astype(np.float64)
    raw_ratio = ratio(raw[:, ANCHORS]).astype(np.float64)
    candidate_ratio = ratio(candidate[:, ANCHORS]).astype(np.float64)
    labels_mask = labels == 3
    raw_whole = np.sqrt(np.mean(np.sum(((raw - target) * 10.0) ** 2, axis=-1), axis=1))
    cand_whole = np.sqrt(np.mean(np.sum(((candidate - target) * 10.0) ** 2, axis=-1), axis=1))
    raw_nose = np.sqrt(np.mean(np.sum(((raw - target) * 10.0)[:, labels_mask] ** 2, axis=-1), axis=1))
    cand_nose = np.sqrt(np.mean(np.sum(((candidate - target) * 10.0)[:, labels_mask] ** 2, axis=-1), axis=1))
    scans_ids = scans_cache['va_sids'].astype(int)
    pos = {int(sid): i for i, sid in enumerate(scans_ids)}
    if set(pos) != set(va_ids.tolist()):
        raise ValueError('Locked RDF-11 registered scans are incomplete')
    scans = np.stack([scans_cache['va_verts'][pos[int(sid)]] for sid in va_ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scans_cache['faces'].astype(np.int64), device=DEVICE)
    raw_scan, cand_scan = scan_rms(raw, scans, scan_faces), scan_rms(candidate, scans, scan_faces)
    raw_metrics = {'wholeRmseMm': raw_whole, 'noseRmseMm': raw_nose,
                   'predTo5023TriangleRmseMm': raw_scan,
                   'refRatioApePercent': ape(raw_ratio, refs),
                   'baryRefApePercent': ape(raw_ratio, target_ratio)}
    cand_metrics = {'wholeRmseMm': cand_whole, 'noseRmseMm': cand_nose,
                    'predTo5023TriangleRmseMm': cand_scan,
                    'refRatioApePercent': ape(candidate_ratio, refs),
                    'baryRefApePercent': ape(candidate_ratio, target_ratio)}
    paired = {key: bootstrap(cand_metrics[key], raw_metrics[key], 261321) for key in raw_metrics}
    rows = [{'subject': int(va_ids[i]), 'refRatio': float(refs[i]), 'baryRef': float(target_ratio[i]),
             'rawTgtRatio': float(raw_ratio[i]), 'shadingTgtRatio': float(candidate_ratio[i]),
             'raw': {k: float(v[i]) for k, v in raw_metrics.items()},
             'shadingGuarded': {k: float(v[i]) for k, v in cand_metrics.items()}}
            for i in range(len(va_ids))]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave3_shading_locked_rdf11',
              'dataset': 'RDF-11 locked evaluation only; ridge=0.1, gamma=1, screened graph beta=0.05 selected by nested RDF-232 subject-group OOF',
              'subjects': len(va_ids), 'trainingUsesRdf11Targets': False,
              'pairedShadingMinusRaw': paired, 'topologyGuard': guard,
              'retainedTriangleFlips': guard['retainedTriangleFlips'],
              'gpu': {'name': torch.cuda.get_device_name(DEVICE),
                      'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3},
              'elapsedSeconds': time.monotonic() - started, 'rows': rows,
              'claimBoundary': 'Locked eval of an SH9 cue-driven residual mapper with screened graph smoothing; not full dense Poisson integration.'}
    out = ART / 'agent2_wave3_shading_locked_rdf11_result.json'
    pred = ART / 'agent2_wave3_shading_locked_rdf11_predictions.npz'
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with pred.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=va_ids, raw=raw, candidate=candidate,
                            ref_ratio=refs, bary_ref=target_ratio)
    pred.with_suffix('.partial').replace(pred)
    print(json.dumps({'status': result['status'], 'pairedShadingMinusRaw': paired,
                      'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
