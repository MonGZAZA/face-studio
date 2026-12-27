"""Train one fold-local v9 CGF model and compare raw/TTA held-out RDF-232 outputs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'research'))

from agent2_wave1_tta_surface_l4 import add_view_features, guard_proposal
from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from build_counterfactual_8region_dataset import REGION_NAMES, build_8region_partition
from cgf_net import (LM_ALA_L, LM_ALA_R, LM_TIP, LtsBest3of5GateV9,
                     assert_zero_flips, closest_point_on_scan_gpu,
                     compute_harmonic_coupling_Hsr, local_jacobian_topology_guard,
                     build_fiber_bundle_masks)
from resolve_ratio_secant_gap import ANCHORS, ape, ratio
from run_cgf_v9_track1_dense_scan import (
    DEVICE, SEED, _stage1_bundle_v9, fit_topology_safe_breg,
    make_group_folds, train_stage1_v8_vrex, train_stage2_v9,
)
from run_cgf_v5_1_paper_lock import build_2ring_mask

OUT = ART / 'agent2_wave1_rdf232_tta_cgf_oof_result.json'
PRED = ART / 'agent2_wave1_rdf232_tta_cgf_oof_predictions.npz'
CHECKPOINTS = ART / 'agent2_wave1_rdf232_tta_cgf_oof_folds'


def require_l4() -> dict:
    if DEVICE.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Fold-isolated CGF TTA OOF must run on Colab L4 CUDA')
    prop = torch.cuda.get_device_properties(DEVICE)
    info = {'name': torch.cuda.get_device_name(DEVICE), 'vramGiB': prop.total_memory / 1024**3}
    if 'L4' not in info['name'] or info['vramGiB'] < 20:
        raise RuntimeError(f'Expected NVIDIA L4, got {info}')
    return info


def tensor(value):
    return torch.as_tensor(value, device=DEVICE)


def evaluate_model(enc, fus, gate, ref, inputs, alpha, laplacian, rigid, faces, adj):
    with torch.no_grad():
        hv, ue, stage1, pch, clean, _ = _stage1_bundle_v9(enc, fus, gate, inputs, alpha, laplacian, rigid)
        d_shape, d_scale, _, _ = ref.forward_shrunk_parts(
            stage1, hv, ue, pch, alpha_null=1.0, clean_mask=clean)
        d_scale = d_scale.view(-1, 1, 1) * (stage1 - stage1.mean(dim=1, keepdim=True))
        proposal = stage1 + ref.b_reg + d_shape + d_scale
        safe, retained, flips = local_jacobian_topology_guard(stage1, proposal - stage1, faces, adj, 0.10, 12)
        assert_zero_flips(safe, stage1, faces, 'agent2_rdf232_tta_cgf_oof_stage1')
        return safe.cpu().numpy(), flips.cpu().numpy()


def scan_rms(meshes, scans, faces_t):
    result = np.zeros(len(meshes), dtype=np.float64)
    with torch.no_grad():
        for i in range(len(meshes)):
            p = tensor(meshes[i].astype(np.float32))
            s = tensor(scans[i].astype(np.float32))
            _, _, d = closest_point_on_scan_gpu(p, s, faces_t, chunk=768)
            result[i] = float(torch.sqrt(torch.mean(d * d)).item() * 10.0)
    return result


def boot(left, right, seed):
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(delta), size=(10_000, len(delta)))
    ci = np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])
    return {'pairedDeltaCandidateMinusRaw': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': int(len(delta)), 'bootstrapResamples': 10_000}


def main() -> int:
    started = time.monotonic()
    gpu = require_l4()
    mode = sys.argv[1] if len(sys.argv) > 1 else 'tta'
    if mode not in ('tta', 'rank4', 'rank4_lts', 'fan', 'spiga'):
        raise ValueError(f'Unknown detector condition: {mode}')
    condition = mode if mode in ('rank4', 'rank4_lts', 'fan', 'spiga') else 'tta'
    out_path = ART / f'agent2_wave1_rdf232_{condition}_cgf_oof_result.json'
    pred_path = ART / f'agent2_wave1_rdf232_{condition}_cgf_oof_predictions.npz'
    checkpoint_dir = ART / f'agent2_wave1_rdf232_{condition}_cgf_oof_folds'
    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    scans = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    manifest = json.loads((ROOT / 'data/external_bench/agent2_rdf232/input_manifest.json').read_text(encoding='utf-8'))
    image_root = ROOT / 'data/external_bench/agent2_rdf232'
    landmark_name = {'rank4': 'agent2_wave1_rdf232_rank4_landmarks.npz',
                     'rank4_lts': 'agent2_wave1_rdf232_rank4_lts_landmarks.npz',
                     'fan': 'agent2_wave1_rdf232_2dfan_landmarks.npz',
                     'spiga': 'agent2_wave1_rdf232_spiga_landmarks.npz',
                     'tta': 'agent2_wave1_flip_tta_rdf232_landmarks.npz'}[condition]
    landmark_path = ART / landmark_name
    with np.load(landmark_path, allow_pickle=False) as z:
        detector_ids = z['identity'].astype(str).tolist()
        candidate_key = {'rank4': 'rank4_l4', 'rank4_lts': 'rank4_l4', 'fan': 'fan_l4',
                         'spiga': 'spiga_l4', 'tta': 'tta'}[condition]
        candidate_lm = z[candidate_key].astype(np.float32)
        raw_lm = z['raw_l4'].astype(np.float32)
        sizes = z['view_sizes'].astype(np.int32)
    fusion_path = ART / (f'agent2_wave1_rdf232_{condition}_fuseshape.npz' if condition in ('rank4', 'rank4_lts', 'fan', 'spiga') else 'agent2_wave1_flip_tta_rdf232_fuseshape.npz')
    with np.load(fusion_path, allow_pickle=False) as z:
        fusion_ids = z['identity'].astype(str).tolist()
        candidate_b0 = z['tta_b0'].astype(np.float32)
        candidate_loo = z['tta_loo'].astype(np.float32)
        raw_b0_fullres = z['raw_b0'].astype(np.float32)
        raw_loo_fullres = z['raw_loo'].astype(np.float32)
        faces_np = z['triangles'].astype(np.int64)
    ids = cache['tr_b_subject'].astype(int)
    id_names = [f'rdf232_{sid:03d}' for sid in ids]
    if detector_ids != id_names or fusion_ids != id_names or len(set(ids.tolist())) != 232:
        raise ValueError('Fold inputs, detector TTA, fuseShape and cache identities are not aligned')

    n = len(ids)
    data = {key: cache[f'tr_b_{key}'] for key in
            ('X', 'X_views', 'd_rays', 'vis', 'm_full', 'm_loo', 'target', 'ref_ratio', 'subject')}
    counter = {key: cache[f'tr_c_{key}'] for key in
               ('X', 'subject', 'is_base', 'ctx_idx', 'u_reg', 'u_whole', 'u_mask')}
    template = cache['template']
    normals = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    labels = cache['region_labels'].astype(int)
    region_names = [str(x) for x in cache['region_names']]
    region_indices = [np.flatnonzero(labels == i) for i in range(len(region_names))]
    _, _, _, region_normals = build_8region_partition(template)
    candidate_inputs = add_view_features(candidate_lm, candidate_b0, candidate_loo, sizes, manifest, template, faces_np,
                                   region_indices, region_normals, image_root)
    # Build a fresh full-resolution raw detector input too, so raw-vs-TTA is paired
    # through the same runtime and exact production fusion operator.
    raw_inputs = add_view_features(raw_lm, raw_b0_fullres, raw_loo_fullres, sizes, manifest, template,
                                   faces_np, region_indices, region_normals, image_root)

    scan_ids = scans['tr_sids'].astype(int).tolist()
    scan_pos = {sid: i for i, sid in enumerate(scan_ids)}
    if set(scan_ids) != set(ids.tolist()):
        raise ValueError('RDF-232 registered scan and geometry identities differ')
    scan_verts = np.stack([scans['tr_verts'][scan_pos[int(sid)]] for sid in ids]).astype(np.float32)
    scan_faces_t = torch.as_tensor(scans['faces'].astype(np.int64), device=DEVICE)
    alpha = tensor(cache['region_alpha'])
    laplacian = tensor(cache['L_cot'])
    rigid = tensor(RIGID_UPPER_FACE)
    face_t = tensor(faces_np)
    adj = tensor(cache['adj_1ring'])
    ridge_mask, _, _ = build_fiber_bundle_masks(labels, template, faces_np)
    h_sr = compute_harmonic_coupling_Hsr(cache['L_cot'], ridge_mask)
    inverse_local = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * laplacian.float())
    mask_ala = tensor(build_2ring_mask([LM_ALA_L, LM_ALA_R], faces_np)).reshape(-1, 1)
    mask_tip = tensor(build_2ring_mask([LM_TIP], faces_np)).reshape(-1, 1)
    s_ala = (mask_ala * inverse_local) * mask_ala.T
    s_tip = (mask_tip * inverse_local) * mask_tip.T
    _, _, _, folds = None, None, None, make_group_folds(data['subject'], 5, SEED)
    fold_pred_raw = np.full_like(data['target'], np.nan, dtype=np.float32)
    fold_pred_candidate = np.full_like(data['target'], np.nan, dtype=np.float32)
    fold_ids = np.full(n, -1, dtype=np.int32)
    fold_records = []
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for fi, (tr_idx, te_idx) in enumerate(folds):
        path = checkpoint_dir / f'fold_{fi}.npz'
        expected_subjects = ids[te_idx]
        if path.is_file():
            with np.load(path, allow_pickle=False) as z:
                if not np.array_equal(z['subject'], expected_subjects):
                    raise ValueError(f'Fold {fi} checkpoint subject order mismatch')
                raw_pred, candidate_pred = z['raw'], z[condition]
            fold_pred_raw[te_idx] = raw_pred
            fold_pred_candidate[te_idx] = candidate_pred
            fold_ids[te_idx] = fi
            fold_records.append({'fold': fi, 'subjects': len(te_idx), 'status': 'RESUMED'})
            print(f'Resumed fold {fi + 1}/5', flush=True)
            continue
        btr = {k: v[tr_idx] for k, v in data.items()}
        bte = {k: v[te_idx] for k, v in data.items()}
        train_subjects = set(map(int, btr['subject']))
        c_idx = np.flatnonzero(np.isin(counter['subject'], list(train_subjects)))
        ctr = {k: v[c_idx] for k, v in counter.items()}
        fseed = SEED + fi * 37
        enc, fus = train_stage1_v8_vrex(
            btr, ctr, laplacian, tensor(normals), alpha, rigid, region_indices,
            [tensor(x) for x in region_indices], lambda_vrex=0.25,
            phase_a_epochs=20, phase_b_epochs=65, seed=fseed)
        gate = LtsBest3of5GateV9().fit(btr['X_views'], laplacian, rigid, clean_keep_q=0.996)
        ref = train_stage2_v9(
            enc, fus, gate, btr, scan_verts[tr_idx], scan_faces_t, laplacian, tensor(normals), ridge_mask,
            h_sr, s_ala, s_tip,
            face_t, tensor(cache['edges']), alpha, rigid, k_modes=40, drop_p=0.06,
            shrink_tau=0.015, use_5023_loss=True, e3_control=False, seed=fseed)

        input_raw = {k: (raw_inputs[k][te_idx] if k in raw_inputs else bte[k])
                     for k in ('X', 'X_views', 'd_rays', 'vis', 'm_full', 'm_loo')}
        input_candidate = {k: candidate_inputs[k][te_idx] for k in ('X', 'X_views', 'd_rays', 'vis', 'm_full', 'm_loo')}
        raw_pred, raw_flips = evaluate_model(enc, fus, gate, ref, input_raw, alpha, laplacian, rigid, face_t, adj)
        candidate_pred, candidate_flips = evaluate_model(enc, fus, gate, ref, input_candidate, alpha, laplacian, rigid, face_t, adj)
        raw_pred, raw_guard = guard_proposal(raw_pred, raw_b0_fullres[te_idx], faces_np)
        candidate_pred, candidate_guard = guard_proposal(candidate_pred, raw_b0_fullres[te_idx], faces_np)
        if raw_guard['retainedTriangleFlips'] or candidate_guard['retainedTriangleFlips']:
            raise RuntimeError(f'Fold {fi} topology guard invariant failed')
        with path.with_suffix('.partial').open('wb') as stream:
            np.savez_compressed(stream, subject=expected_subjects, raw=raw_pred, **{condition: candidate_pred},
                                rawInternalFlips=np.asarray(raw_flips), candidateInternalFlips=np.asarray(candidate_flips))
        path.with_suffix('.partial').replace(path)
        fold_pred_raw[te_idx] = raw_pred
        fold_pred_candidate[te_idx] = candidate_pred
        fold_ids[te_idx] = fi
        fold_records.append({'fold': fi, 'subjects': len(te_idx), 'trainSubjects': len(tr_idx),
                             'seed': fseed, 'status': 'COMPLETE', 'rawGuard': raw_guard,
                             'candidateGuard': candidate_guard, 'retainedTriangleFlips': 0})
        print(f'Completed fold {fi + 1}/5: held-out={len(te_idx)}, train={len(tr_idx)}', flush=True)
        del enc, fus, gate, ref
        torch.cuda.empty_cache()
        progress = {'status': 'IN_PROGRESS', 'experiment': f'agent2_wave1_rdf232_{condition}_cgf_oof',
                    'completedFolds': fi + 1, 'folds': fold_records, 'lastCompletedFold': fi}
        (ART / f'agent2_wave1_rdf232_{condition}_cgf_oof_progress.json').write_text(
            json.dumps(progress, indent=2) + '\n', encoding='utf-8')

    if np.any(fold_ids < 0) or not np.isfinite(fold_pred_raw).all() or not np.isfinite(fold_pred_candidate).all():
        raise RuntimeError('RDF-232 OOF folds are incomplete')
    safe_candidate, pooled_guard = guard_proposal(fold_pred_candidate, raw_b0_fullres, faces_np)
    raw_metrics = {'wholeRmseMm': np.sqrt(np.mean(np.sum(((fold_pred_raw-data['target'])*10)**2, axis=-1), axis=1)),
                   'noseRmseMm': np.sqrt(np.mean(np.sum(((fold_pred_raw-data['target'])*10)[:, labels == 3]**2, axis=-1), axis=1))}
    candidate_metrics = {'wholeRmseMm': np.sqrt(np.mean(np.sum(((safe_candidate-data['target'])*10)**2, axis=-1), axis=1)),
                   'noseRmseMm': np.sqrt(np.mean(np.sum(((safe_candidate-data['target'])*10)[:, labels == 3]**2, axis=-1), axis=1))}
    raw_metrics['predTo5023TriangleRmseMm'] = scan_rms(fold_pred_raw, scan_verts, scan_faces_t)
    candidate_metrics['predTo5023TriangleRmseMm'] = scan_rms(safe_candidate, scan_verts, scan_faces_t)
    raw_ratio = ratio(fold_pred_raw[:, ANCHORS, :]).astype(np.float64)
    candidate_ratio = ratio(safe_candidate[:, ANCHORS, :]).astype(np.float64)
    raw_metrics['refRatioApePercent'] = ape(raw_ratio, data['ref_ratio'])
    candidate_metrics['refRatioApePercent'] = ape(candidate_ratio, data['ref_ratio'])
    target_ratio = ratio(data['target'][:, ANCHORS, :]).astype(np.float64)
    raw_metrics['baryRefApePercent'] = ape(raw_ratio, target_ratio)
    candidate_metrics['baryRefApePercent'] = ape(candidate_ratio, target_ratio)
    paired = {key: boot(candidate_metrics[key], raw_metrics[key], 261229)
              for key in ('wholeRmseMm', 'noseRmseMm', 'predTo5023TriangleRmseMm',
                          'refRatioApePercent', 'baryRefApePercent')}
    rows = [{'subject': int(ids[i]), 'fold': int(fold_ids[i]),
             'refRatio': float(data['ref_ratio'][i]), 'baryRef': float(target_ratio[i]),
             'raw': {k: float(v[i]) for k, v in raw_metrics.items()},
             'rawTgtRatio': float(raw_ratio[i]),
             f'{condition}Guarded': {k: float(v[i]) for k, v in candidate_metrics.items()},
             f'{condition}TgtRatio': float(candidate_ratio[i])}
            for i in range(n)]
    result = {'status': 'COMPLETE', 'experiment': f'agent2_wave1_rdf232_{condition}_cgf_oof',
              'dataset': 'RDF-232 subject-disjoint GroupKFold; RDF-11 locked cohort excluded',
              'subjects': n, 'folds': 5,
              'training': f'v9 5,023-scan model retrained independently inside each fold on raw cache inputs; {condition} applied only at held-out inference',
              'inferenceUsesCameraCalibrationOrCameraIds': False,
              'ratioDefinitions': {'refRatio': 'native scan reference ratio from the existing geometry cache',
                                   'baryRef': 'ratio measured on the registered mapped 468 target at the four declared production anchors',
                                   'tgtRatio': 'ratio measured on each predicted mesh at the same four production anchors',
                                   'reportedRatioErrors': 'APE(tgtRatio, refRatio) and APE(tgtRatio, baryRef), separately'},
              f'paired{condition.title()}MinusRaw': paired, 'foldsDetail': fold_records,
              'topologyGuard': pooled_guard, 'retainedTriangleFlips': pooled_guard['retainedTriangleFlips'],
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started, 'rows': rows}
    out_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with pred_path.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=ids, fold=fold_ids, raw=fold_pred_raw, candidate_guarded=safe_candidate)
    pred_path.with_suffix('.partial').replace(pred_path)
    print(json.dumps({'status': result['status'], 'subjects': n, f'paired{condition.title()}MinusRaw': paired,
                      'retainedTriangleFlips': pooled_guard['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
