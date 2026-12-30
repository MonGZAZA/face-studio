"""Leakage-safe nested policy audit for the fixed iris residual correction."""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'


def build_2ring_mask(seed_verts, faces, n_verts=468):
    """Exact local implementation of the 2-ring mask used by the v11.2 runner."""
    adj = [set() for _ in range(n_verts)]
    for i, j, k in faces:
        a, b, c = int(i), int(j), int(k)
        adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))
    cur = set(seed_verts)
    for _ in range(2):
        nxt = set(cur)
        for v in cur:
            nxt.update(adj[v])
        cur = nxt
    mask = np.zeros(n_verts, dtype=np.float32)
    mask[sorted(cur)] = 1.0
    return mask


# The isolated research branch does not carry the old v5 module as a separate
# file. Provide only its unchanged mask helper so importing the read-only v11.2
# runner does not pull in unrelated historical training code.
mask_module = types.ModuleType('run_cgf_v5_1_paper_lock')
mask_module.build_2ring_mask = build_2ring_mask
sys.modules['run_cgf_v5_1_paper_lock'] = mask_module

def _group_folds(subjects, n_splits=5, seed=20261228):
    subjects = np.asarray(subjects)
    unique = np.unique(subjects)
    permuted = np.random.default_rng(seed).permutation(unique)
    remap = {int(s): i for i, s in enumerate(permuted)}
    groups = np.asarray([remap[int(s)] for s in subjects])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(subjects)), groups=groups))

def _resolve_cache(rel_path, drive_name):
    for path in (ROOT / rel_path, Path('/content/nvme_cache') / drive_name,
                 Path('/content/drive/MyDrive/face-studio-colab/data') / drive_name):
        if path.exists():
            return path
    raise FileNotFoundError(f'cache not found: {rel_path}')

def _subset_dict(data, prefix, idx):
    return {k: data[f'{prefix}{k}'][idx] for k in
            ('X', 'X_views', 'd_rays', 'vis', 'm_full', 'm_loo', 'target', 'ref_ratio', 'subject')}

v10_module = types.ModuleType('run_cgf_v10_phase1_v91')
v10_module.make_group_folds = _group_folds
v10_module.resolve_cache = _resolve_cache
v10_module.subset_dict = _subset_dict
v10_module.synth_canonical_env = lambda b: b
v10_module.eval_5023_rms_mm = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('unused legacy metric helper'))
v10_module.paired_boot_ci = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('unused legacy bootstrap helper'))
sys.modules['run_cgf_v10_phase1_v91'] = v10_module
external_score_stub = types.ModuleType('score_3dwf_l4')
external_score_stub.DATA = OUT
sys.modules['score_3dwf_l4'] = external_score_stub
# W24's metric/guard helpers are reused below; its MediaPipe/OpenCV detector
# path is not. Keep those optional capture-only imports out of this job.
sys.modules.setdefault('mediapipe', types.ModuleType('mediapipe'))
sys.modules.setdefault('cv2', types.ModuleType('cv2'))

sys.path[:0] = [str(ROOT / 'research'), str(ROOT / 'scripts/agent2_colab')]

import agent2_wave55_v112_fold_retrain_l4 as w55
import agent2_wave17_bilateral_iris_l4 as wave17
import agent2_wave24_temporal_sweep_eye_fallback_l4 as wave24
from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    AsymmetricRayNullspaceGateV11, LtsBest3of5GateV91,
    build_fiber_bundle_masks, compute_harmonic_coupling_Hsr,
)
from run_cgf_phase1_stage1_ablation import DEVICE
from run_cgf_v10_phase1_v91 import make_group_folds, resolve_cache, subset_dict
from run_cgf_v11_dev import build_ref_feat, stage1_v11_bundle, synth_turntable_mp_env, train_studio_trunk

SEED = 20261228
ALPHAS = (0.0, 0.25, 0.5)
MARGIN_MM = 0.05


def metric_arrays(values, rows):
    names = ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe', 'tgtRatio')
    out = {}
    for name in names:
        out[name] = {
            'off': np.asarray([values[i]['off'][name] for i in range(len(rows))], dtype=np.float64),
            'candidate': np.asarray([values[i]['candidate'][name] for i in range(len(rows))], dtype=np.float64),
        }
    return out


def run():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('This experiment requires the Colab NVIDIA L4.')

    geo_path = resolve_cache('research-data/cgf-geometric-cache.npz', 'cgf-geometric-cache.npz')
    scan_path = resolve_cache('artifacts/v9_campaign/rdf_5023_scan_cache.npz', 'rdf_5023_scan_cache.npz')
    wild_path = resolve_cache('artifacts/v10_campaign/wild_3d_multidomain_cache.npz', 'wild_3d_multidomain_cache.npz')
    d, sc, wd = (np.load(p, allow_pickle=False) for p in (geo_path, scan_path, wild_path))
    subjects = d['tr_b_subject'].astype(int)
    n = len(subjects)
    if n != 232 or len(np.unique(subjects)) != n:
        raise RuntimeError(f'RDF-232 subject manifest mismatch: n={n}, unique={len(np.unique(subjects))}')

    pairs_path = OUT / 'agent2_wave60_pairs.f32'
    if not pairs_path.exists():
        staged_pairs = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_research/agent2_wave60_pairs.f32')
        if staged_pairs.exists():
            pairs_path.parent.mkdir(parents=True, exist_ok=True)
            pairs_path.write_bytes(staged_pairs.read_bytes())
    if not pairs_path.exists():
        raise FileNotFoundError(f'missing frozen inference-only iris correction: {pairs_path}')
    pairs = np.fromfile(pairs_path, dtype='<f4')
    expected = n * 2 * 468 * 3
    if pairs.size != expected:
        raise RuntimeError(f'W60 correction size mismatch: {pairs.size} != {expected}')
    pairs = pairs.reshape(n, 2, 468, 3)
    base = d['tr_b_m_full'].astype(np.float32)
    if np.max(np.abs(pairs[:, 0] - base)) > 1e-4:
        raise RuntimeError('W60 B0 parity check failed')

    expected_ids = [f'rdf232_{s:03d}' for s in subjects]
    identity = np.asarray([f'rdf232_{int(s):03d}' for s in subjects])
    scan_ids = sc['tr_sids'].astype(int)
    rdf_info = {
        'name': 'RDF-232', 'identity': identity, 'b0': base,
        'faces': d['triangles'].astype(np.int64),
        'adj': d['adj_1ring'], 'region': d['region_labels'], 'target': d['tr_b_target'],
        'refs': d['tr_b_ref_ratio'], 'scanVerts': sc['tr_verts'], 'scanFaces': sc['faces'],
        'scanMap': {int(s): i for i, s in enumerate(scan_ids)},
    }
    if list(rdf_info['identity']) != expected_ids:
        raise RuntimeError('W60 cohort subject order mismatch')
    infos = {'rdf232': rdf_info}
    empty = {'identity': np.asarray([], dtype=str), 'faces': np.empty((0, 3), np.int64),
             'adj': d['adj_1ring'], 'b0': np.empty((0, 468, 3), np.float32)}
    infos['rdf11'] = dict(empty)
    infos['3dwf'] = dict(empty)
    rows_all = [{'cohort': 'rdf232', 'subject': sid, 'policy': 'original5'} for sid in expected_ids]
    correction_safe, correction_topology = wave24.guard(pairs, rows_all, infos)
    if correction_topology['rdf232']['retainedFlips']['candidate'] != 0:
        raise RuntimeError('fixed iris correction failed zero-retained-flip gate')
    correction_residual = correction_safe[:, 1] - base

    template = d['template']
    faces_np = d['triangles'].astype(np.int64)
    edges_t = torch.as_tensor(d['edges'].astype(np.int64), device=DEVICE)
    normals = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.as_tensor(normals, device=DEVICE)
    faces_t = torch.as_tensor(faces_np, device=DEVICE)
    L_cot_np = d['L_cot']
    L_cot_t = torch.as_tensor(L_cot_np, device=DEVICE)
    adj_t = torch.as_tensor(d['adj_1ring'], device=DEVICE)
    alpha_t = torch.as_tensor(d['region_alpha'], device=DEVICE)
    rigid_t = torch.as_tensor(RIGID_UPPER_FACE, device=DEVICE)
    region_labels = d['region_labels'].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(8)]
    region_idx_t = [torch.as_tensor(ix, device=DEVICE) for ix in region_indices]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.as_tensor(build_2ring_mask([w55.LM_ALA_R, w55.LM_ALA_L], faces_np), device=DEVICE).view(468, 1)
    m_tip = torch.as_tensor(build_2ring_mask([w55.LM_TIP], faces_np), device=DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T
    scan_faces_t = torch.as_tensor(sc['faces'].astype(np.int64), device=DEVICE)
    scans = sc['tr_verts']

    def fit_predict(train_idx, test_idx, seed):
        tr_subjects = set(subjects[train_idx].tolist())
        te_subjects = set(subjects[test_idx].tolist())
        if tr_subjects & te_subjects:
            raise RuntimeError('subject overlap in nested fit')
        btr = subset_dict(d, 'tr_b_', train_idx)
        bte = subset_dict(d, 'tr_b_', test_idx)
        context_mask = np.isin(d['tr_c_subject'], list(tr_subjects))
        ctr = {k: d[f'tr_c_{k}'][context_mask] for k in
               ('X', 'subject', 'is_base', 'ctx_idx', 'u_reg', 'u_whole', 'u_mask')}
        widx = np.flatnonzero(np.isin(wd['w_sids'], list(tr_subjects)))
        if len(widx) == 0:
            raise RuntimeError('no fold-disjoint wild training subjects')
        rng = np.random.default_rng(seed)
        bwtr = w55.enrich_wild_phone_batch(w55.build_wild_unwarped(wd, widx, RIGID_UPPER_FACE), rng)
        btr_tt = synth_turntable_mp_env(btr, rng)
        enc, fus = w55.train_stage1_v8_vrex(
            btr, ctr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=0.25, phase_a_epochs=20, phase_b_epochs=65, seed=seed)
        gate = LtsBest3of5GateV91().fit(btr['X_views'], L_cot_t, rigid_t, clean_keep_q=0.996)
        ref, _ = train_studio_trunk(
            enc, fus, gate, btr, scans[train_idx], scan_faces_t, L_cot_t, normals_t,
            ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
            seed=seed)
        expert, _, st_r, st_t, st_w = w55.train_wild_expert_v11_1(
            enc, fus, gate, ref, btr, synth_turntable_mp_env(btr, rng), bwtr,
            alpha_t, L_cot_t, rigid_t, seed=seed)
        zf_r = w55.build_v8_gate_zfeat(st_r[3], st_r[6], st_r[7], st_r[8],
                                      ref.p_mean, ref.p_std, st_r[4]).cpu().numpy()
        zf_t = w55.build_v8_gate_zfeat(st_t[3], st_t[6], st_t[7], st_t[8],
                                      ref.p_mean, ref.p_std, st_t[4]).cpu().numpy()
        rg = AsymmetricRayNullspaceGateV11().fit_v11(
            st_r[6].cpu().numpy(), zf_r, st_r[9].cpu().numpy(),
            st_r[7].cpu().numpy(), st_w[7].cpu().numpy(), st_r[8].cpu().numpy(),
            (zf_t, st_t[7].cpu().numpy(), st_t[8].cpu().numpy(), st_t[9].cpu().numpy()))
        pred, _, flips, *_ = w55.predict_v11_1(
            enc, fus, gate, rg, ref, expert, bte, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, 'rdf')
        if flips != 0:
            raise RuntimeError(f'v11.2 nested prediction has retained flips: {flips}')
        del enc, fus, gate, ref, expert, rg
        torch.cuda.empty_cache()
        return pred.astype(np.float32)

    outer_folds = make_group_folds(subjects, n_splits=5, seed=SEED)
    oof_off = np.zeros_like(base)
    oof_selected = np.zeros_like(base)
    oof_shuffle = np.zeros_like(base)
    selected_alpha = np.full(n, np.nan, dtype=np.float32)
    fold_reports = []
    fit_count = 0

    for outer_i, (outer_train, outer_test) in enumerate(outer_folds):
        inner_folds = list(GroupKFold(n_splits=4).split(outer_train, groups=subjects[outer_train]))
        inner_pred = np.zeros((len(outer_train), 468, 3), dtype=np.float32)
        for inner_i, (itr_local, iva_local) in enumerate(inner_folds):
            itr, iva = outer_train[itr_local], outer_train[iva_local]
            inner_pred[iva_local] = fit_predict(itr, iva, SEED + outer_i * 100 + inner_i)
            fit_count += 1
            print(f'outer {outer_i + 1}/5 inner {inner_i + 1}/4 complete; fits={fit_count}/25', flush=True)

        inner_rows = [rows_all[i] for i in outer_train]
        alpha_summaries = {}
        alpha_metric_cache = {}
        inner_base_pair, inner_base_top = wave24.guard(
            np.stack((base[outer_train], inner_pred), axis=1), inner_rows, infos)
        if inner_base_top['rdf232']['retainedFlips']['off'] or inner_base_top['rdf232']['retainedFlips']['candidate']:
            raise RuntimeError(f'inner alpha-zero topology gate failed outer={outer_i + 1}')
        inner_base_values = wave24.metrics_for('rdf232', inner_rows, inner_base_pair, infos)
        for ai, alpha in enumerate(ALPHAS):
            proposal = inner_pred + float(alpha) * correction_residual[outer_train]
            pair = np.stack((base[outer_train], proposal), axis=1)
            safe, topo = wave24.guard(pair, inner_rows, infos)
            if topo['rdf232']['retainedFlips']['off'] or topo['rdf232']['retainedFlips']['candidate']:
                raise RuntimeError(f'inner topology gate failed outer={outer_i + 1} alpha={alpha}')
            vals = wave24.metrics_for('rdf232', inner_rows, safe, infos)
            arr = {name: {
                'baseline': np.asarray([inner_base_values[i]['candidate'][name] for i in range(len(inner_rows))]),
                'candidate': np.asarray([vals[i]['candidate'][name] for i in range(len(inner_rows))]),
            } for name in ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe', 'tgtRatio')}
            delta = {k: float(np.mean(arr[k]['candidate'] - arr[k]['baseline'])) for k in arr}
            alpha_metric_cache[alpha] = (arr, topo)
            alpha_summaries[str(alpha)] = {'meanDelta': delta, 'topology': topo['rdf232']}

        eligible = [a for a in ALPHAS if
                    alpha_metric_cache[a][0]['whole']['candidate'].mean() - alpha_metric_cache[a][0]['whole']['baseline'].mean() <= MARGIN_MM
                    and alpha_metric_cache[a][0]['nose']['candidate'].mean() - alpha_metric_cache[a][0]['nose']['baseline'].mean() <= MARGIN_MM]
        chosen = min(eligible, key=lambda a: alpha_metric_cache[a][0]['exactScanMm']['candidate'].mean()) if eligible else 0.0

        outer_pred = fit_predict(outer_train, outer_test, SEED + outer_i * 100 + 90)
        fit_count += 1
        residual = correction_residual[outer_test]
        shuffled = residual[np.random.default_rng(SEED + outer_i).permutation(len(outer_test))]
        outer_rows = [rows_all[i] for i in outer_test]
        outer_base = base[outer_test]
        outer_pair0, topo0 = wave24.guard(np.stack((outer_base, outer_pred), axis=1), outer_rows, infos)
        outer_pair, topo = wave24.guard(
            np.stack((outer_base, outer_pred + chosen * residual), axis=1), outer_rows, infos)
        shuffle_pair, topo_shuffle = wave24.guard(
            np.stack((outer_base, outer_pred + chosen * shuffled), axis=1), outer_rows, infos)
        if any(rep['rdf232']['retainedFlips']['candidate'] or rep['rdf232']['retainedFlips']['off']
               for rep in (topo0, topo, topo_shuffle)):
            raise RuntimeError(f'outer topology gate failed outer={outer_i + 1}')
        vals = wave24.metrics_for('rdf232', outer_rows, outer_pair, infos)
        vals0 = wave24.metrics_for('rdf232', outer_rows, outer_pair0, infos)
        arr = {name: {
            'baseline': np.asarray([vals0[i]['candidate'][name] for i in range(len(outer_rows))]),
            'candidate': np.asarray([vals[i]['candidate'][name] for i in range(len(outer_rows))]),
        } for name in ('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe', 'tgtRatio')}
        oof_off[outer_test] = outer_pair0[:, 1]
        oof_selected[outer_test] = outer_pair[:, 1]
        oof_shuffle[outer_test] = shuffle_pair[:, 1]
        selected_alpha[outer_test] = chosen
        fold_reports.append({
            'outerFold': outer_i + 1, 'outerTrainSubjects': len(outer_train),
            'outerTestSubjects': len(outer_test), 'selectedAlpha': chosen,
            'innerPolicy': {'alphaResults': alpha_summaries, 'eligibleAlphas': list(eligible),
                            'selectionRule': 'among candidates with mean whole and nose change <= +0.05 mm, minimize exactScanMm; fallback alpha=0'},
            'outerTopology': {'alpha0': topo0['rdf232'], 'selected': topo['rdf232'],
                              'shuffled': topo_shuffle['rdf232']},
            'outerMeanChangesSelectedVsAlpha0': {
                k: float(np.mean(arr[k]['candidate'] - arr[k]['baseline'])) for k in arr},
        })
        print(f'outer {outer_i + 1}/5 complete; alpha={chosen}; fits={fit_count}/25', flush=True)

    # Re-evaluate pooled paired subject metrics and fixed-seed 10,000-subject bootstrap.
    final_rows = rows_all
    off_pair, pooled_top_off = wave24.guard(np.stack((base, oof_off), axis=1), final_rows, infos)
    selected_pair, pooled_top_selected = wave24.guard(np.stack((base, oof_selected), axis=1), final_rows, infos)
    shuffle_pair, pooled_top_shuffle = wave24.guard(np.stack((base, oof_shuffle), axis=1), final_rows, infos)
    pooled_top = {'alpha0': pooled_top_off['rdf232'], 'selected': pooled_top_selected['rdf232'],
                  'shuffled': pooled_top_shuffle['rdf232']}
    if any(rep['retainedFlips']['off'] or rep['retainedFlips']['candidate'] for rep in pooled_top.values()):
        raise RuntimeError('pooled outer OOF retained a triangle flip')
    off_values = wave24.metrics_for('rdf232', final_rows, off_pair, infos)
    selected_values = wave24.metrics_for('rdf232', final_rows, selected_pair, infos)
    shuffle_values = wave24.metrics_for('rdf232', final_rows, shuffle_pair, infos)
    metrics = {}
    for j, name in enumerate(('whole', 'nose', 'exactScanMm', 'refRatioApe', 'baryRefApe', 'tgtRatio')):
        off = np.asarray([off_values[i]['candidate'][name] for i in range(n)])
        cand = np.asarray([selected_values[i]['candidate'][name] for i in range(n)])
        shuf = np.asarray([shuffle_values[i]['candidate'][name] for i in range(n)])
        metrics[name] = {
            'selectedVsAlpha0': wave24.paired(cand, off, 206400 + j),
            'shuffledResidualVsAlpha0': wave24.paired(shuf, off, 206500 + j),
            'meanAlpha0': float(off.mean()), 'meanSelected': float(cand.mean()),
            'meanShuffled': float(shuf.mean()),
        }

    result = {
        'experiment': 'agent2_w64_nested_iris_residual_policy',
        'protocol': '5 outer subject GroupKFold folds; 4 inner subject folds within each outer training partition; 25 independent v11.2 fits; choose alpha in {0,0.25,0.5} only on inner OOF outcomes; whole and nose noninferiority margins +0.05 mm; then evaluate selected alpha once on untouched outer subjects.',
        'subjects': n, 'folds': fold_reports, 'selectedAlphaCounts': {str(a): int(np.sum(selected_alpha == a)) for a in ALPHAS},
        'metrics': metrics, 'pooledTopology': pooled_top,
        'fixedCorrectionTopology': correction_topology['rdf232'],
        'baselineParityMaxAbs': float(np.max(np.abs(pairs[:, 0] - base))),
        'modelFits': fit_count, 'gpuName': torch.cuda.get_device_name(0),
        'runtimeSec': round(time.time() - started, 3),
        'scopeCaveat': 'RDF-232 nested CV only; the fixed correction is inference-only and derived from five original 478-point inputs. No RDF-11 or external evaluation. Architecture rerun is not the deployed browser checkpoint.',
    }
    out = OUT / 'agent2_w64_nested_iris_residual_policy_result.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    if '--preflight' in sys.argv:
        staged_pairs = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_research/agent2_wave60_pairs.f32')
        print(json.dumps({'preflight': 'imports passed', 'gpu': torch.cuda.get_device_name(0)
                          if torch.cuda.is_available() else 'none',
                          'cacheGeo': str(resolve_cache('research-data/cgf-geometric-cache.npz', 'cgf-geometric-cache.npz')),
                          'cacheScan': str(resolve_cache('artifacts/v9_campaign/rdf_5023_scan_cache.npz', 'rdf_5023_scan_cache.npz')),
                          'cacheWild': str(resolve_cache('artifacts/v10_campaign/wild_3d_multidomain_cache.npz', 'wild_3d_multidomain_cache.npz')),
                          'stagedCorrectionBytes': staged_pairs.stat().st_size if staged_pairs.exists() else None}, indent=2), flush=True)
    else:
        run()
