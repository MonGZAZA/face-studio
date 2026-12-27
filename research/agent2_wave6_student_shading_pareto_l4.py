"""Blend DINO student and SH9 residual challengers; select on RDF-232 OOF, test RDF-11 once."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
ART = ROOT / 'artifacts/agent2_colab_explorer'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)
FILES = {
    'student_oof': 'agent2_wave2_dinov2_student_distill_cgf_oof_predictions.npz',
    'shading_oof': 'agent2_wave3_shading_residual_cgf_oof_predictions.npz',
    'student_locked': 'agent2_wave2_dinov2_student_locked_rdf11_predictions.npz',
    'shading_locked': 'agent2_wave3_shading_locked_rdf11_predictions.npz',
}


def load_npz(name):
    path = ART / FILES[name]
    if not path.is_file():
        drive = Path('/content/drive/MyDrive/face-studio-colab/data') / FILES[name]
        if not drive.is_file():
            raise FileNotFoundError(f'Missing staged Pareto input {path} and {drive}')
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(drive, path)
    return np.load(path, allow_pickle=False)


def ratio(points):
    return np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1) / np.maximum(
        np.linalg.norm(points[..., 2, :] - points[..., 3, :], axis=-1), 1e-12)


def ape(prediction, reference):
    return 100.0 * np.abs(prediction / np.maximum(reference, 1e-12) - 1.0)


def bootstrap(candidate, raw, seed):
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(raw, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = delta[rng.integers(len(delta), size=(10_000, len(delta)))].mean(axis=1)
    ci = np.quantile(samples, (0.025, 0.975))
    return {'pairedDeltaCandidateMinusRaw': float(delta.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': len(delta), 'bootstrapResamples': 10_000}


def scan_rms(meshes, scans, scan_faces):
    from cgf_net import closest_point_on_scan_gpu
    output = np.zeros(len(meshes), dtype=np.float64)
    with torch.no_grad():
        for i, (mesh, scan) in enumerate(zip(meshes, scans)):
            p = torch.as_tensor(mesh, dtype=torch.float32, device=DEVICE)
            s = torch.as_tensor(scan, dtype=torch.float32, device=DEVICE)
            _, _, dist = closest_point_on_scan_gpu(p, s, scan_faces, chunk=768)
            output[i] = float(torch.sqrt(torch.mean(dist * dist)).item() * 10.0)
            if (i + 1) % 32 == 0 or i + 1 == len(meshes):
                print(f'Pareto exact scan score {i + 1}/{len(meshes)}', flush=True)
    return output


def guarded_blend(raw, student_delta, shading_delta, lam, faces):
    from agent2_wave1_tta_surface_l4 import guard_proposal
    proposal = raw + (1.0 - lam) * student_delta + lam * shading_delta
    candidate, guard = guard_proposal(proposal, raw, faces)
    return candidate, guard


def metric_arrays(raw, candidate, target, labels, refs):
    target_ratio = ratio(target[:, ANCHORS]).astype(np.float64)
    raw_ratio = ratio(raw[:, ANCHORS]).astype(np.float64)
    cand_ratio = ratio(candidate[:, ANCHORS]).astype(np.float64)
    raw_whole = np.sqrt(np.mean(np.sum(((raw - target) * 10.0) ** 2, axis=-1), axis=1))
    cand_whole = np.sqrt(np.mean(np.sum(((candidate - target) * 10.0) ** 2, axis=-1), axis=1))
    raw_nose = np.sqrt(np.mean(np.sum(((raw - target) * 10.0)[:, labels == 3] ** 2, axis=-1), axis=1))
    cand_nose = np.sqrt(np.mean(np.sum(((candidate - target) * 10.0)[:, labels == 3] ** 2, axis=-1), axis=1))
    return ({'wholeRmseMm': raw_whole, 'noseRmseMm': raw_nose,
             'refRatioApePercent': ape(raw_ratio, refs), 'baryRefApePercent': ape(raw_ratio, target_ratio)},
            {'wholeRmseMm': cand_whole, 'noseRmseMm': cand_nose,
             'refRatioApePercent': ape(cand_ratio, refs), 'baryRefApePercent': ape(cand_ratio, target_ratio)},
            raw_ratio, cand_ratio, target_ratio)


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Wave 6 Pareto evaluation must run on Colab NVIDIA L4')
    student_oof, shading_oof = load_npz('student_oof'), load_npz('shading_oof')
    student_locked, shading_locked = load_npz('student_locked'), load_npz('shading_locked')
    geom = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    with student_oof as a, shading_oof as b:
        ids = a['subject'].astype(int); baseline = a['raw'].astype(np.float32)
        fold = a['fold'].astype(int); student_delta = a['student_delta'].astype(np.float32)
        if not np.array_equal(ids, b['subject'].astype(int)) or not np.allclose(baseline, b['raw'], atol=1e-7):
            raise ValueError('Student and shading OOF prediction identities/baselines differ')
        shading_delta = b['candidate'].astype(np.float32) - baseline
    with student_locked as a, shading_locked as b:
        va_ids = a['subject'].astype(int); raw_va = a['raw'].astype(np.float32)
        student_delta_va = a['student_delta'].astype(np.float32)
        if not np.array_equal(va_ids, b['subject'].astype(int)) or not np.allclose(raw_va, b['raw'], atol=1e-7):
            raise ValueError('Student and shading locked predictions identities/baselines differ')
        shading_delta_va = b['candidate'].astype(np.float32) - raw_va
    if not np.array_equal(ids, geom['tr_b_subject'].astype(int)) or not np.array_equal(va_ids, geom['va_b_subject'].astype(int)):
        raise ValueError('Pareto candidate IDs do not match geometric cache order')
    labels = geom['region_labels'].astype(int)
    tr_target = geom['tr_b_target'].astype(np.float32)
    tr_refs = geom['tr_b_ref_ratio'].astype(np.float64)
    va_target = geom['va_b_target'].astype(np.float32)
    va_refs = geom['va_b_ref_ratio'].astype(np.float64)
    faces_tr = np.load(ART / 'agent2_wave1_flip_tta_rdf232_fuseshape.npz', allow_pickle=False)['triangles'].astype(np.int64)
    faces_va = np.load(ART / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz', allow_pickle=False)['triangles'].astype(np.int64)
    tr_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    def scan_stack(cache, selected_ids, side):
        ids_scan = cache[f'{side}_sids'].astype(int); pos = {int(s): i for i, s in enumerate(ids_scan)}
        if set(pos) != set(selected_ids.tolist()): raise ValueError(f'{side} registered scan IDs are incomplete')
        return np.stack([cache[f'{side}_verts'][pos[int(s)]] for s in selected_ids]).astype(np.float32)
    tr_scans = scan_stack(scans_cache, ids, 'tr')
    va_scans = scan_stack(scans_cache, va_ids, 'va')
    scan_faces = torch.as_tensor(scans_cache['faces'].astype(np.int64), device=DEVICE)

    oof_by_lam = {}; guards = {}
    for lam in LAMBDAS:
        pred = np.empty_like(baseline); flips = 0
        for f in range(5):
            mask = fold == f
            pred[mask], guard = guarded_blend(baseline[mask], student_delta[mask], shading_delta[mask], lam, faces_tr)
            flips += guard['retainedTriangleFlips']
        raw_metrics, cand_metrics, raw_ratio, cand_ratio, target_ratio = metric_arrays(
            baseline, pred, tr_target, labels, tr_refs)
        raw_metrics['predTo5023TriangleRmseMm'] = scan_rms(baseline, tr_scans, scan_faces)
        cand_metrics['predTo5023TriangleRmseMm'] = scan_rms(pred, tr_scans, scan_faces)
        paired = {k: bootstrap(cand_metrics[k], raw_metrics[k], 261331) for k in raw_metrics}
        oof_by_lam[lam] = {'candidate': pred, 'rawMetrics': raw_metrics, 'candidateMetrics': cand_metrics,
                           'paired': paired, 'rawTgtRatio': raw_ratio, 'candidateTgtRatio': cand_ratio,
                           'baryRef': target_ratio, 'retainedTriangleFlips': flips}
        print(f'blend lambda={lam:.2f} OOF whole delta={paired["wholeRmseMm"]["pairedDeltaCandidateMinusRaw"]:.4f} mm; flips={flips}', flush=True)
    selected = min(LAMBDAS, key=lambda lam: oof_by_lam[lam]['candidateMetrics']['wholeRmseMm'].mean())
    raw_metrics, cand_metrics, raw_ratio, cand_ratio, target_ratio = metric_arrays(
        raw_va, raw_va, va_target, labels, va_refs)
    raw_metrics['predTo5023TriangleRmseMm'] = scan_rms(raw_va, va_scans, scan_faces)
    candidate_va, guard = guarded_blend(raw_va, student_delta_va, shading_delta_va, selected, faces_va)
    _, cand_metrics, raw_ratio, cand_ratio, target_ratio = metric_arrays(raw_va, candidate_va, va_target, labels, va_refs)
    cand_metrics['predTo5023TriangleRmseMm'] = scan_rms(candidate_va, va_scans, scan_faces)
    locked_paired = {k: bootstrap(cand_metrics[k], raw_metrics[k], 261332) for k in raw_metrics}
    rows = [{'subject': int(va_ids[i]), 'refRatio': float(va_refs[i]), 'baryRef': float(target_ratio[i]),
             'rawTgtRatio': float(raw_ratio[i]), 'hybridTgtRatio': float(cand_ratio[i]),
             'raw': {k: float(v[i]) for k, v in raw_metrics.items()},
             'hybridGuarded': {k: float(v[i]) for k, v in cand_metrics.items()}}
            for i in range(len(va_ids))]
    sweep = [{'lambdaShading': float(lam),
              'oofWholeRmseMeanMm': float(oof_by_lam[lam]['candidateMetrics']['wholeRmseMm'].mean()),
              'oofWholePaired': oof_by_lam[lam]['paired']['wholeRmseMm'],
              'oofScanPaired': oof_by_lam[lam]['paired']['predTo5023TriangleRmseMm'],
              'retainedTriangleFlips': oof_by_lam[lam]['retainedTriangleFlips']} for lam in LAMBDAS]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave6_student_shading_pareto',
              'training': 'Convex blend of independently cross-fitted DINO student and SH9 residual corrections; lambda selected by minimum RDF-232 OOF whole RMSE',
              'selectedLambdaShading': float(selected), 'selectedLambdaStudent': float(1.0 - selected),
              'rdf232Subjects': len(ids), 'rdf11LockedSubjects': len(va_ids),
              'rdf232FoldCount': len(np.unique(fold)), 'oofBlendSweep': sweep,
              'lockedHybridMinusRaw': locked_paired, 'lockedGuard': guard,
              'retainedTriangleFlips': guard['retainedTriangleFlips'],
              'lockedMeanTgtRatioRaw': float(np.mean(raw_ratio)),
              'lockedMeanTgtRatioHybrid': float(np.mean(cand_ratio)),
              'lockedMeanRefRatio': float(np.mean(va_refs)),
              'lockedMeanBaryRef': float(np.mean(target_ratio)),
              'gpu': {'name': torch.cuda.get_device_name(DEVICE),
                      'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3},
              'elapsedSeconds': time.monotonic() - started, 'rows': rows,
              'claimBoundary': 'Blend weight selected on RDF-232 OOF and evaluated once on locked RDF-11. OOF blend metrics are selection data; locked RDF-11 is the independent test. Both base challengers had zero retained flips.'}
    out = ART / 'agent2_wave6_student_shading_pareto_result.json'
    pred_out = ART / 'agent2_wave6_student_shading_pareto_predictions.npz'
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with pred_out.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=va_ids, raw=raw_va, hybrid=candidate_va,
                            selected_lambda_shading=np.asarray(selected), ref_ratio=va_refs,
                            bary_ref=target_ratio)
    pred_out.with_suffix('.partial').replace(pred_out)
    print(json.dumps({'status': result['status'], 'selectedLambdaShading': selected,
                      'lockedHybridMinusRaw': locked_paired,
                      'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
