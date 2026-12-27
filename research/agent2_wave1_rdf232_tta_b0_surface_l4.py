"""Score raw versus TTA production B0 on RDF-232; no learned checkpoint is fitted."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
OUT = ART / 'agent2_wave1_rdf232_tta_b0_surface_result.json'
PRED = ART / 'agent2_wave1_rdf232_tta_b0_surface_predictions.npz'

sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'research'))

from cgf_net import closest_point_on_scan_gpu
from resolve_ratio_secant_gap import ANCHORS, ape, ratio
from agent2_wave1_tta_surface_l4 import count_flips, guard_proposal


def require_l4() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError('RDF-232 B0 dense surface scoring requires Colab L4')
    prop = torch.cuda.get_device_properties(0)
    gpu = {'name': torch.cuda.get_device_name(0), 'vramGiB': prop.total_memory / 1024**3}
    if 'L4' not in gpu['name'] or gpu['vramGiB'] < 20:
        raise RuntimeError(f'Expected NVIDIA L4, got {gpu}')
    return gpu


def bootstrap(left: np.ndarray, right: np.ndarray, seed: int = 261228) -> dict:
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
    return {'pairedDeltaTtaMinusRaw': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': int(len(delta)), 'bootstrapResamples': 10_000}


def main() -> int:
    gpu = require_l4()
    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    tta_result = json.loads((ART / 'agent2_wave1_flip_tta_rdf232_result.json').read_text(encoding='utf-8'))
    with np.load(ART / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz', allow_pickle=False) as z:
        fusion_ids = z['identity'].astype(str).tolist()
        raw = z['raw_b0'].astype(np.float32)
        tta = z['tta_b0'].astype(np.float32)
        faces = z['triangles'].astype(np.int64)
    ids = cache['tr_b_subject'].astype(int).tolist()
    scan_ids = scans['tr_sids'].astype(int).tolist()
    identity_names = [f'rdf232_{sid:03d}' for sid in ids]
    if len(ids) != 232 or len(set(ids)) != 232 or fusion_ids != identity_names or set(scan_ids) != set(ids):
        raise ValueError('RDF-232 TTA, geometric cache, and dense scan identities are not aligned')
    if raw.shape != (232, 468, 3) or tta.shape != raw.shape or not np.isfinite(raw).all() or not np.isfinite(tta).all():
        raise ValueError('Expected finite RDF-232 raw/TTA B0 meshes')
    target = cache['tr_b_target'].astype(np.float32)
    ref_ratio = cache['tr_b_ref_ratio'].astype(np.float64)
    labels = cache['region_labels'].astype(int)
    scan_pos = {sid: i for i, sid in enumerate(scan_ids)}
    scan_verts = np.stack([scans['tr_verts'][scan_pos[sid]] for sid in ids]).astype(np.float32)
    scan_faces_t = torch.as_tensor(scans['faces'], device='cuda', dtype=torch.long)

    safe_tta, guard = guard_proposal(tta, raw, faces)
    if sum(count_flips(raw[i], raw[i], faces) for i in range(len(raw))):
        raise RuntimeError('Degenerate RDF-232 raw B0 reference mesh')
    target_ratio = ratio(target[:, ANCHORS, :]).astype(np.float64)
    predictions = {'raw': raw, 'tta_guarded': safe_tta}
    subject_values = {}
    for name, meshes in predictions.items():
        errors = (meshes - target) * 10.0
        whole = np.sqrt(np.mean(np.sum(errors * errors, axis=-1), axis=1))
        nose = np.sqrt(np.mean(np.sum(errors[:, labels == 3] ** 2, axis=-1), axis=1))
        tgt_ratio = ratio(meshes[:, ANCHORS, :]).astype(np.float64)
        scan_rms = np.zeros(len(ids), dtype=np.float64)
        with torch.no_grad():
            for i in range(len(ids)):
                p = torch.as_tensor(meshes[i], device='cuda', dtype=torch.float32)
                sv = torch.as_tensor(scan_verts[i], device='cuda', dtype=torch.float32)
                _, _, distances = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
                scan_rms[i] = float(torch.sqrt(torch.mean(distances * distances)).item() * 10.0)
        subject_values[name] = {'wholeRmseMm': whole, 'noseRmseMm': nose,
                                'predTo5023TriangleRmseMm': scan_rms,
                                'predictedRatio': tgt_ratio,
                                'refRatioApePercent': ape(tgt_ratio, ref_ratio),
                                'baryRefApePercent': ape(tgt_ratio, target_ratio)}

    deltas = {metric: bootstrap(subject_values['tta_guarded'][metric], subject_values['raw'][metric])
              for metric in ('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm',
                             'refRatioApePercent', 'baryRefApePercent')}
    rows = []
    for i, sid in enumerate(ids):
        rows.append({'subject': int(sid), 'refRatio': float(ref_ratio[i]), 'baryRef': float(target_ratio[i]),
                     'raw': {key: (float(val[i]) if isinstance(val, np.ndarray) else val)
                             for key, val in subject_values['raw'].items()},
                     'ttaGuarded': {key: (float(val[i]) if isinstance(val, np.ndarray) else val)
                                    for key, val in subject_values['tta_guarded'].items()}})
    result = {
        'status': 'COMPLETE', 'experiment': 'agent2_wave1_rdf232_tta_b0_surface',
        'dataset': 'RDF-232 official train identities; score each production B0 operator output against its mapped target and registered scan',
        'subjects': len(ids), 'viewsPerSubject': 5,
        'training': 'none; production B0 fuseShape is deterministic and has no learned fit; this result is B0-only and does not claim CGF OOF',
        'inferenceUsesCameraCalibrationOrCameraIds': False,
        'metricDefinitions': {
            'refRatio': 'native scan reference ratio from the existing cache',
            'baryRef': 'ratio of the registered mapped 468 target at the four declared anchors',
            'tgtRatio': 'ratio measured on the predicted mesh at those four anchors',
            'predTo5023TriangleRmseMm': 'one-way RMS from predicted 468 vertices to exact registered 5023-scan triangles'},
        'pairedTtaMinusRaw': deltas, 'topologyGuard': guard,
        'retainedTriangleFlips': guard['retainedTriangleFlips'],
        'ttaDetector': {k: tta_result.get(k) for k in ('validViews', 'failedViews', 'incompleteAugmentationViews',
                                                        'fullSixVariantViews', 'meanBaselineToTtaRmsShiftPx',
                                                        'meanDetectedVariantRmsDisagreementPx')},
        'peakCudaAllocatedMiB': float(torch.cuda.max_memory_allocated() / 1024**2), 'gpu': gpu, 'rows': rows,
    }
    ART.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=np.asarray(ids), raw=raw, tta_guarded=safe_tta)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'subjects': len(ids), 'pairedTtaMinusRaw': deltas,
                      'topologyGuard': guard, 'peakCudaAllocatedMiB': result['peakCudaAllocatedMiB']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
