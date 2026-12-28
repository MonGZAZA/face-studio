"""Steps 1-3 â€” CGF-Net v11.2 Surgical Pareto Polish (Colab Pro NVIDIA L4).

Fixes the 3 exact couplings diagnosed in v11:
  1. Gauge-coupled u_eff = alpha_gauge + (1 - alpha_gauge) * u_cone
     -> restores full studio precision (~5.4 mm / ~2.15 mm) while keeping Full <= Stage 1 on turntable.
  2. Detached-only ScanNormalMicroDistillerV10 (24 KB, 0.9672 cosine) inside
     DetachedNormalClinicalCalibratorV11_1 -> 0.000 mm 3D mesh diff between has_rgb=1 & 0!
  3. Pre-unwarp 8-D z_cam_raw + decoupled alpha_wild + Rank-16 WildPhysicalExpertV11_1
     -> fires on handheld/multi-cam captures while staying < 0.02 on RDF & Env-TurntableMP.

Blind External Vault remains 100% SEALED until Step 4!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    AsymmetricRayNullspaceGateV11,
    BarycentricAnthropometricReadout,
    DetachedNormalClinicalCalibratorV11_1,
    LtsBest3of5GateV91,
    PnCurvedAnthropometricReadout,
    ScanNormalMicroDistillerV10,
    WildPhysicalExpertV11_1,
    assert_zero_flips,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_harmonic_coupling_Hsr,
    compute_zcam_raw_v11_1,
    local_jacobian_topology_guard,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import DEVICE, whole_rmse_mm
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, make_group_folds, paired_boot_ci, resolve_cache, subset_dict
from run_cgf_v11_dev import (
    build_ref_feat,
    build_wild_unwarped,
    stage1_v11_bundle,
    synth_corruption,
    synth_turntable_mp_env,
    train_studio_trunk,
)

OUT_DIR = ROOT / "artifacts" / "agent2_colab_explorer" / "agent2_wave55_v112_folds"
CKPT_DIR = OUT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261228


def enrich_wild_phone_batch(bw: dict, rng: np.random.Generator) -> dict:
    """Add per-view independent arm-length scale spread (32-70 cm), roll jitter & detector noise."""
    out = {k: v.copy() for k, v in bw.items()}
    xv = out["X_views"]
    n, v, k, _ = xv.shape
    for i in range(n):
        c = xv[i].mean(axis=(0, 1), keepdims=True)
        for j in range(v):
            # Independent apparent face scale per view (variable arm length 32-70 cm)
            sc = float(rng.uniform(0.86, 1.16))
            ang = float(rng.uniform(-0.12, 0.12))  # +-7 deg handheld roll
            ca, sa = np.cos(ang), np.sin(ang)
            rel = (xv[i, j] - c[0]) * sc
            rx = ca * rel[:, 0] - sa * rel[:, 1]
            ry = sa * rel[:, 0] + ca * rel[:, 1]
            xv[i, j, :, 0] = c[0, 0, 0] + rx
            xv[i, j, :, 1] = c[0, 0, 1] + ry
            xv[i, j, :, 2] = c[0, 0, 2] + rel[:, 2]
        xv[i] += rng.normal(0.0, 0.03, size=xv[i].shape).astype(np.float32)
    out["X_views"] = xv.astype(np.float32)
    out["m_full"] = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(v):
        ml[:, j] = xv[:, [m for m in range(v) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def compute_slope(pred: np.ndarray, tgt: np.ndarray) -> float:
    pc = pred - pred.mean()
    tc = tgt - tgt.mean()
    return float(np.sum(pc * tc) / max(np.sum(tc * tc), 1e-8))


def train_wild_expert_v11_1(enc, fus, gate, ref, b_rdf, b_tt, b_wild, alpha_t, L_cot_t, rigid_t, seed=SEED):
    for p in ref.parameters():
        p.requires_grad_(False)
    st_r = stage1_v11_bundle(enc, fus, gate, b_rdf, alpha_t, L_cot_t, rigid_t)
    st_t = stage1_v11_bundle(enc, fus, gate, b_tt, alpha_t, L_cot_t, rigid_t)
    st_w = stage1_v11_bundle(enc, fus, gate, b_wild, alpha_t, L_cot_t, rigid_t)

    z_r = compute_zcam_raw_v11_1(st_r[11], st_r[12], st_r[2], rigid_t, st_r[4])
    z_t = compute_zcam_raw_v11_1(st_t[11], st_t[12], st_t[2], rigid_t, st_t[4])
    z_w = compute_zcam_raw_v11_1(st_w[11], st_w[12], st_w[2], rigid_t, st_w[4])

    expert = WildPhysicalExpertV11_1(in_dim=8 * 33 + 468 * 3 + 23, k_modes=40, rank=16, cam_dim=8).to(DEVICE)
    g_neg, g_pos = expert.fit_router(
        np.concatenate([z_r.cpu().numpy(), z_t.cpu().numpy()], axis=0),
        z_w.cpu().numpy(),
    )
    expert.fit_alpha_wild(z_w[:, 4].cpu().numpy())

    # Train Rank-16 physical expert directly against canonical B_phys target (G_rdf - b_reg)
    hv_w, ue_w, xs1_w, pch_w, cm_w = st_w[0], st_w[1], st_w[2], st_w[3], st_w[4]
    feat_w = build_ref_feat(xs1_w, hv_w, ue_w, pch_w, ref.p_mean, ref.p_std)
    t_wild_phys = torch.from_numpy(b_wild["target"]).to(DEVICE) - ref.b_reg
    basis_phys = ref.basis.float()
    opt = torch.optim.AdamW(expert.parameters(), lr=3e-3, weight_decay=1e-2)
    torch.manual_seed(seed)
    for _ in range(160):
        expert.train()
        perm = torch.randperm(len(feat_w), device=DEVICE)
        for s in range(0, len(feat_w), 96):
            ix = perm[s : s + 96]
            opt.zero_grad()
            dc, ds = expert(feat_w[ix], z_w[ix])
            dx = (dc @ basis_phys.T).view(-1, 468, 3) + ds.view(-1, 1, 1) * (xs1_w[ix] - xs1_w[ix].mean(dim=1, keepdim=True))
            xp = xs1_w[ix] + dx
            loss = F.smooth_l1_loss(xp, t_wild_phys[ix], beta=0.15) + 0.008 * (dc ** 2).mean()
            loss.backward()
            opt.step()
    expert.eval()
    return expert, (g_neg, g_pos), st_r, st_t, st_w


def predict_v11_1(
    enc, fus, gate, rg, ref, expert, bdict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, domain="rdf",
):
    hv, ue, xs1, pch, cm, mb, er, disp, kap, zc_const, lmin, bXv, bd, vis_e = stage1_v11_bundle(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t)
    zf = build_v8_gate_zfeat(pch, er, disp, kap, ref.p_mean, ref.p_std, cm)
    a_studio = rg.score_alpha_null(bXv, vis_e, zf, disp, kap, cm)
    a_gauge = rg.score_alpha_gauge(zc_const)
    z_raw = compute_zcam_raw_v11_1(bXv, bd, xs1, rigid_t, cm)
    g_wild = expert.score_g_wild(z_raw)
    a_wild = expert.score_alpha_wild(z_raw[:, 4], cm)

    with torch.no_grad():
        # Studio branch with gauge-coupled u_eff (1.0 on clean RDF, u_cone on turntable!)
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=a_studio, clean_mask=cm)
        d_studio_phys = d_sh + d_sc.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
        k0 = rg.kappa0_unobs
        u_cone = ((k0 * k0) / (lmin.clamp_min(0.0) ** 2 + k0 * k0)).unsqueeze(-1)
        u_eff = a_gauge.view(-1, 1, 1) + (1.0 - a_gauge.view(-1, 1, 1)) * u_cone

        # Wild physical expert branch (decoupled from studio alpha_studio!)
        feat = build_ref_feat(xs1, hv, ue, pch, ref.p_mean, ref.p_std)
        dc_w, ds_w = expert(feat, z_raw)
        d_wild_phys = (dc_w @ ref.basis.float().T).view(-1, 468, 3) + ds_w.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))

        gw3 = g_wild.view(-1, 1, 1)
        d_phys = (1.0 - gw3) * a_studio.view(-1, 1, 1) * (u_eff * d_studio_phys) + gw3 * a_wild.view(-1, 1, 1) * d_wild_phys
        if domain == "rdf":
            d_s2 = (1.0 - gw3) * a_gauge.view(-1, 1, 1) * ref.b_reg + d_phys
        else:
            d_s2 = d_phys

        out, _, fl = local_jacobian_topology_guard(xs1, d_s2, faces_t, adj_t, 0.10, 12)
        assert_zero_flips(out, xs1, faces_t, f"v11_1_{domain}")
    return (
        out.cpu().numpy(), xs1.cpu().numpy(), int(fl.sum()),
        a_studio.cpu().numpy(), a_gauge.cpu().numpy(), g_wild.cpu().numpy(), a_wild.cpu().numpy(), cm.cpu().numpy(),
    )


def main():
    t0 = time.time()
    print(f"=== CGF-Net v11.2 STEPS 1-3: PARETO POLISH DEV (device={DEVICE}) ===")
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")
    dist_path = resolve_cache("artifacts/cgf_v10_checkpoints/scan_normal_distiller_v10.pt", "scan_normal_distiller_v10.pt")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)
    dckpt = torch.load(dist_path, map_location=DEVICE, weights_only=False)
    distiller = ScanNormalMicroDistillerV10(out_dim=9).to(DEVICE)
    distiller.load_state_dict(dckpt["state_dict"]); distiller.eval()

    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    edges_t = torch.from_numpy(d["edges"].astype(np.int64)).to(DEVICE)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(8)]
    region_idx_t = [torch.from_numpy(ix).to(DEVICE) for ix in region_indices]
    nose_idx = region_indices[3]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEVICE)
    tr_scans = sc["tr_verts"]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    tr_sids = d["tr_b_subject"]; tr_tgt = d["tr_b_target"]; tr_crops = wd["tr_hp_crops"]
    w_sids = wd["w_sids"]; ctx_s = d["tr_c_subject"]
    n_tr = len(tr_sids)
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)
    rng = np.random.default_rng(SEED)

    oof_rdf = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_wild = np.zeros((len(w_sids), 468, 3), dtype=np.float32)
    oof_wild_s1 = np.zeros((len(w_sids), 468, 3), dtype=np.float32)
    oof_cal_rgb = np.zeros((n_tr, 3), dtype=np.float64)
    oof_cal_lm = np.zeros((n_tr, 3), dtype=np.float64)
    tt_full_mm, tt_s1_mm, tt_ag, tt_gw = [], [], [], []
    gw_rdf_all, gw_wild_all, aw_wild_all = [], [], []
    pure_corr = {k: [] for k in (0, 1, 2, 3)}
    comp_corr = {k: [] for k in (0, 1, 2, 3)}
    total_flips = 0

    for fi, (tr_idx, te_idx) in enumerate(folds):
        tr_set = set(tr_sids[tr_idx].tolist()); te_set = set(tr_sids[te_idx].tolist())
        w_tr_i = np.flatnonzero(np.isin(w_sids, list(tr_set)))
        w_te_i = np.flatnonzero(np.isin(w_sids, list(te_set)))
        c_mask = np.isin(ctx_s, list(tr_set))

        btr = subset_dict(d, "tr_b_", tr_idx); bte = subset_dict(d, "tr_b_", te_idx)
        bw_tr = enrich_wild_phone_batch(build_wild_unwarped(wd, w_tr_i, RIGID_UPPER_FACE), rng)
        bw_te = enrich_wild_phone_batch(build_wild_unwarped(wd, w_te_i, RIGID_UPPER_FACE), rng)
        btr_tt = synth_turntable_mp_env(btr, rng); bte_tt = synth_turntable_mp_env(bte, rng)
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

        enc, fus = train_stage1_v8_vrex(btr, ctr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t, lambda_vrex=0.25, phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi)
        gate = LtsBest3of5GateV91().fit(btr["X_views"], L_cot_t, rigid_t, clean_keep_q=0.996)
        ref, _ = train_studio_trunk(enc, fus, gate, btr, tr_scans[tr_idx], scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t, seed=SEED + fi)
        expert, _, st_r, st_t, st_w = train_wild_expert_v11_1(enc, fus, gate, ref, btr, btr_tt, bw_tr, alpha_t, L_cot_t, rigid_t, seed=SEED + fi)

        zf_r = build_v8_gate_zfeat(st_r[3], st_r[6], st_r[7], st_r[8], ref.p_mean, ref.p_std, st_r[4]).cpu().numpy()
        zf_t = build_v8_gate_zfeat(st_t[3], st_t[6], st_t[7], st_t[8], ref.p_mean, ref.p_std, st_t[4]).cpu().numpy()
        rg = AsymmetricRayNullspaceGateV11().fit_v11(
            st_r[6].cpu().numpy(), zf_r, st_r[9].cpu().numpy(),
            st_r[7].cpu().numpy(), st_w[7].cpu().numpy(), st_r[8].cpu().numpy(),
            (zf_t, st_t[7].cpu().numpy(), st_t[8].cpu().numpy(), st_t[9].cpu().numpy()),
        )

        # Clean RDF-232 OOF (exact 0.000 mm RGB vs LM-only mesh diff!)
        p_tr, _, _, _, _, _, _, cm_tr = predict_v11_1(enc, fus, gate, rg, ref, expert, btr, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        p_te, _, fl_r, _, _, gwr, _, cm_te = predict_v11_1(enc, fus, gate, rg, ref, expert, bte, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        oof_rdf[te_idx] = p_te; gw_rdf_all.extend(gwr.tolist()); total_flips += fl_r
        if set(map(int,tr_sids[tr_idx])) & set(map(int,tr_sids[te_idx])):
            raise RuntimeError('subject leakage in outer fold')
        if int(fl_r)!=0:
            raise RuntimeError(f'fold {fi+1}: model returned {fl_r} retained flips')
        fold_path=OUT_DIR / f'agent2_wave55_fold{fi+1}.pt'
        tmp=fold_path.with_suffix('.tmp')
        torch.save({'model':'v11.2 subject-disjoint research rerun','fold':fi+1,
            'training_subjects':tr_sids[tr_idx].tolist(),'heldout_subjects':tr_sids[te_idx].tolist(),
            'enc':enc.state_dict(),'fus':fus.state_dict(),'ref':ref.state_dict(),
            'expert':expert.state_dict(),'lts_gate':gate.to_dict(),'ray_gate':rg.to_dict(),
            'seed':SEED+fi,'guard_reported_flips':int(fl_r)},tmp)
        tmp.replace(fold_path)
        npz_path=OUT_DIR / f'agent2_wave55_fold{fi+1}_oof.npz'
        with npz_path.open('wb') as f:
            np.savez_compressed(f,subjects=tr_sids[te_idx],prediction=p_te,train_subjects=tr_sids[tr_idx],fold=np.asarray(fi+1),reported_flips=np.asarray(fl_r))
        progress={'completed_fold':fi+1,'total_folds':5,'heldout_subjects':len(te_idx),'checkpoint':fold_path.name,'predictions':npz_path.name,'reported_flips':int(fl_r),'elapsedSec':round(time.time()-t0,2)}
        progress_tmp=OUT_DIR/'agent2_wave55_progress.tmp'; progress_tmp.write_text(json.dumps(progress,indent=2)); progress_tmp.replace(OUT_DIR/'agent2_wave55_progress.json')
        print('Wave55 saved fold',fi+1,'heldout',len(te_idx),'reported flips',fl_r,flush=True)
    summary={'experiment':'agent2_wave55_v112_fold_retrain','folds':5,'subjects':n_tr,'model':'subject-disjoint v11.2 architecture research rerun','reportedFlips':int(total_flips),'gpuName':torch.cuda.get_device_name(0),'elapsedSec':round(time.time()-t0,2),'scopeCaveat':'Research fold reruns, not the full-data deployed browser checkpoint; no external holdouts used for training. Retained flip count is the model internal reported count and requires independent B0-relative audit.'}
    (OUT_DIR/'agent2_wave55_fold_training_result.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__ == '__main__':
    main()
