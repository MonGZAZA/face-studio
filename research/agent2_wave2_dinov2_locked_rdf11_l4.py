"""Locked RDF-11 external evaluation of the RDF-232-selected DINOv2 residual."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
from agent2_wave2_dinov2_residual_oof_l4 import bootstrap, fit_predict, scan_rms
from agent2_wave1_tta_surface_l4 import guard_proposal
from resolve_ratio_secant_gap import ANCHORS, ape, ratio

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FEATURES = ART / 'agent2_wave2_dinov2_small_landmark_features.npz'
OUT = ART / 'agent2_wave2_dinov2_small_locked_rdf11_result.json'
PRED = ART / 'agent2_wave2_dinov2_small_locked_rdf11_predictions.npz'


def aggregate(features, visibility):
    den = np.maximum(visibility.sum(axis=1), 1e-6)
    return np.einsum('svk,svkd->skd', visibility, features) / den[:, :, None]


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('DINOv2 locked RDF-11 evaluation requires Colab NVIDIA L4')
    gpu = {'name': torch.cuda.get_device_name(DEVICE),
           'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3}
    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    with np.load(FEATURES, allow_pickle=False) as z:
        f_all = z['features'].astype(np.float32)
        cohort = z['cohort'].astype(str)
        ids_all = z['identity'].astype(str)
        view_idx = z['viewIndex'].astype(int)
    lookup = {(identity, view): i for i, (identity, c, view) in
              enumerate(zip(ids_all, cohort, view_idx))}
    tr_ids = cache['tr_b_subject'].astype(int)
    va_ids = cache['va_b_subject'].astype(int)
    tr_views = np.stack([[f_all[lookup[(f'rdf232_{int(sid):03d}', v)]] for v in range(5)] for sid in tr_ids])
    va_views = np.stack([[f_all[lookup[(f'rdf11_{int(sid):03d}', v)]] for v in range(5)] for sid in va_ids])
    tr_features = aggregate(tr_views, cache['tr_b_vis'].astype(np.float32))
    va_features = aggregate(va_views, cache['va_b_vis'].astype(np.float32))
    tr_baseline_path = ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz'
    with np.load(tr_baseline_path, allow_pickle=False) as z:
        tr_subject = z['subject'].astype(int)
        tr_baseline = z['raw'].astype(np.float32)
    if not np.array_equal(tr_subject, tr_ids):
        raise ValueError('RDF-232 DINO residual targets are not aligned to the geometric cache')
    tr_target = cache['tr_b_target'].astype(np.float32)
    region_labels = cache['region_labels'].astype(int)
    region_names = [str(x) for x in cache['region_names']]
    region_masks = [region_labels == i for i in range(len(region_names))]
    delta = fit_predict(tr_features, tr_target - tr_baseline, va_features,
                        region_masks, ridge=3.0)
    gamma = 1.0  # modal value selected by the nested RDF-232 OOF folds

    with np.load(ART / 'agent2_wave1_flip_tta_rdf11_surface_predictions.npz', allow_pickle=False) as z:
        surface_ids = z['subject'].astype(int)
        raw_cgf = z['CGF_v9_raw'].astype(np.float32)
    if not np.array_equal(surface_ids, va_ids):
        raise ValueError('Locked CGF-v9 RDF-11 predictions do not match the target cache')
    with np.load(ART / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz', allow_pickle=False) as z:
        faces = z['triangles'].astype(np.int64)
    proposal = raw_cgf + gamma * delta
    candidate, guard = guard_proposal(proposal, raw_cgf, faces)
    if guard['retainedTriangleFlips'] or any(
            np.any(np.einsum('ij,ij->i',
                np.cross(raw_cgf[i, faces[:, 1]] - raw_cgf[i, faces[:, 0]],
                         raw_cgf[i, faces[:, 2]] - raw_cgf[i, faces[:, 0]]),
                np.cross(candidate[i, faces[:, 1]] - candidate[i, faces[:, 0]],
                         candidate[i, faces[:, 2]] - candidate[i, faces[:, 0]])) <= 0)
            for i in range(len(candidate))):
        raise RuntimeError('Locked DINOv2 residual guard failed its zero-flip invariant')
    target = cache['va_b_target'].astype(np.float32)
    refs = cache['va_b_ref_ratio'].astype(np.float64)
    target_ratio = ratio(target[:, ANCHORS, :]).astype(np.float64)
    raw_ratio = ratio(raw_cgf[:, ANCHORS, :]).astype(np.float64)
    candidate_ratio = ratio(candidate[:, ANCHORS, :]).astype(np.float64)
    raw_whole = np.sqrt(np.mean(np.sum(((raw_cgf - target) * 10) ** 2, axis=-1), axis=1))
    cand_whole = np.sqrt(np.mean(np.sum(((candidate - target) * 10) ** 2, axis=-1), axis=1))
    labels = cache['region_labels'].astype(int)
    raw_nose = np.sqrt(np.mean(np.sum(((raw_cgf - target) * 10)[:, labels == 3] ** 2, axis=-1), axis=1))
    cand_nose = np.sqrt(np.mean(np.sum(((candidate - target) * 10)[:, labels == 3] ** 2, axis=-1), axis=1))
    scan_ids = scans_cache['va_sids'].astype(int)
    scan_pos = {int(sid): i for i, sid in enumerate(scan_ids)}
    if set(scan_pos) != set(va_ids.tolist()):
        raise ValueError('Locked registered scans do not match RDF-11 targets')
    scans = np.stack([scans_cache['va_verts'][scan_pos[int(sid)]] for sid in va_ids]).astype(np.float32)
    faces_t = torch.as_tensor(scans_cache['faces'].astype(np.int64), device=DEVICE)
    raw_scan = scan_rms(raw_cgf, scans, faces_t)
    candidate_scan = scan_rms(candidate, scans, faces_t)
    raw_metrics = {'wholeRmseMm': raw_whole, 'noseRmseMm': raw_nose,
                   'predTo5023TriangleRmseMm': raw_scan,
                   'refRatioApePercent': ape(raw_ratio, refs),
                   'baryRefApePercent': ape(raw_ratio, target_ratio)}
    candidate_metrics = {'wholeRmseMm': cand_whole, 'noseRmseMm': cand_nose,
                         'predTo5023TriangleRmseMm': candidate_scan,
                         'refRatioApePercent': ape(candidate_ratio, refs),
                         'baryRefApePercent': ape(candidate_ratio, target_ratio)}
    paired = {key: bootstrap(candidate_metrics[key], raw_metrics[key], 261229)
              for key in raw_metrics}
    rows = [{'subject': int(va_ids[i]), 'refRatio': float(refs[i]),
             'baryRef': float(target_ratio[i]), 'rawTgtRatio': float(raw_ratio[i]),
             'dinoTgtRatio': float(candidate_ratio[i]),
             'raw': {key: float(value[i]) for key, value in raw_metrics.items()},
             'dinoGuarded': {key: float(value[i]) for key, value in candidate_metrics.items()}}
            for i in range(len(va_ids))]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave2_dinov2_small_locked_rdf11',
              'dataset': 'RDF-11 locked evaluation only; all weights and mapper hyperparameters selected from RDF-232 nested subject-group OOF',
              'subjects': len(va_ids), 'teacher': 'Frozen facebook/dinov2-small; ridge 3.0, gamma 1.0 modal outer-fold selection from RDF-232 only',
              'trainingUsesRdf11Targets': False, 'inferenceUsesCameraCalibrationOrCameraIds': False,
              'pairedDinoMinusRaw': paired, 'topologyGuard': guard,
              'retainedTriangleFlips': guard['retainedTriangleFlips'],
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started, 'rows': rows}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=va_ids, raw=raw_cgf, dino_guarded=candidate,
                            dino_delta=delta, ref_ratio=refs, bary_ref=target_ratio)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'pairedDinoMinusRaw': paired,
                      'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
