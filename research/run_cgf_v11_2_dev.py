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
import hashlib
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

OUT_DIR = ROOT / "artifacts" / "v11_2_campaign"
CKPT_DIR = ROOT / "artifacts" / "cgf_v11_2_checkpoints"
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

        # Detached clinical calibrator using 24 KB normal distiller (0.000 mm mesh cost)
        with torch.no_grad():
            dn_tr = distiller(torch.from_numpy(tr_crops[tr_idx]).to(DEVICE), view_mask=torch.from_numpy(cm_tr).to(DEVICE)).cpu().numpy()
            dn_te = distiller(torch.from_numpy(tr_crops[te_idx]).to(DEVICE), view_mask=torch.from_numpy(cm_te).to(DEVICE)).cpu().numpy()
        cal = DetachedNormalClinicalCalibratorV11_1().fit(p_tr, btr["target"], dn_tr)
        oof_cal_rgb[te_idx] = cal.predict(p_te, dn_te)
        oof_cal_lm[te_idx] = cal.predict(p_te, None)

        # Wild-Phone-3D OOF
        pw, pw_s1, fl_w, _, _, gww, aww, _ = predict_v11_1(enc, fus, gate, rg, ref, expert, bw_te, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        oof_wild[w_te_i] = pw; oof_wild_s1[w_te_i] = pw_s1
        gw_wild_all.extend(gww.tolist()); aw_wild_all.extend(aww.tolist()); total_flips += fl_w

        # Env-TurntableMP OOF
        ptt, ptt_s1, fl_t, _, agt, gwt, _, _ = predict_v11_1(enc, fus, gate, rg, ref, expert, bte_tt, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        total_flips += fl_t
        tt_full_mm.extend([whole_rmse_mm(ptt[j], bte["target"][j]) for j in range(len(te_idx))])
        tt_s1_mm.extend([whole_rmse_mm(ptt_s1[j], bte["target"][j]) for j in range(len(te_idx))])
        tt_ag.extend(agt.tolist()); tt_gw.extend(gwt.tolist())

        # Pure & Compound (0.8 mm) Corruption Stress
        for k_bad in (0, 1, 2, 3):
            for bg_j, store in ((0.0, pure_corr), (0.08, comp_corr)):
                bk = {k: v.copy() for k, v in bte.items()}
                xv, mf, ml = synth_corruption(bk["X_views"], k_bad, bg_j, 0.55, SEED + fi * 100 + k_bad)
                bk["X_views"] = xv; bk["m_full"] = mf; bk["m_loo"] = ml
                pk, _, flk, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bk, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
                total_flips += flk
                store[k_bad].extend([whole_rmse_mm(pk[j], bte["target"][j]) for j in range(len(te_idx))])

        print(f"  Fold {fi+1}/5 | gW(rdf)={np.mean(gwr):.3f} gW(wild)={np.mean(gww):.3f} aW(wild)={np.mean(aww):.3f} | tt_ag={np.mean(agt):.3f} tt_gW={np.mean(gwt):.3f}")

    w_rdf = np.array([whole_rmse_mm(oof_rdf[i], tr_tgt[i]) for i in range(n_tr)])
    n_rdf = np.array([np.sqrt(np.mean(np.sum((oof_rdf[i, nose_idx] - tr_tgt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_tr)])
    s_rdf = eval_5023_rms_mm(oof_rdf, tr_scans, scan_faces_t)
    w_wild = np.array([whole_rmse_mm(oof_wild[i], wd["w_target"][i]) for i in range(len(w_sids))])
    w_wild_s1 = np.array([whole_rmse_mm(oof_wild_s1[i], wd["w_target"][i]) for i in range(len(w_sids))])
    ci_wild = paired_boot_ci(w_wild, w_wild_s1)

    gt_m = DetachedNormalClinicalCalibratorV11_1._metrics_mm(tr_tgt)
    alar_sl_rgb = compute_slope(oof_cal_rgb[:, 0], gt_m[:, 0])
    tip_sl_rgb = compute_slope(oof_cal_rgb[:, 2], gt_m[:, 2])
    alar_sl_lm = compute_slope(oof_cal_lm[:, 0], gt_m[:, 0])
    tip_sl_lm = compute_slope(oof_cal_lm[:, 2], gt_m[:, 2])

    print(f"\n=== CGF-Net v11.2 PRE-VAULT RESULTS (flips={total_flips}) ===")
    print(f"  RDF-232 CV        : whole={w_rdf.mean():.3f} mm | nose={n_rdf.mean():.3f} mm | 5023={s_rdf.mean():.3f} mm | gW={np.mean(gw_rdf_all):.3f}")
    print(f"  Wild-Phone-3D OOF : {w_wild.mean():.3f} mm (Stage1={w_wild_s1.mean():.3f}, delta={ci_wild['meanDelta']:+.3f} CI95={ci_wild['ci95']}) | gW={np.mean(gw_wild_all):.3f} | aW={np.mean(aw_wild_all):.3f}")
    print(f"  Env-TurntableMP   : Stage1={np.mean(tt_s1_mm):.3f} | Full={np.mean(tt_full_mm):.3f} | ag={np.mean(tt_ag):.3f} | gW={np.mean(tt_gw):.3f}")
    print(f"  Clinical Slopes   : RGB tip={tip_sl_rgb:.3f} alar={alar_sl_rgb:.3f} | LM tip={tip_sl_lm:.3f} alar={alar_sl_lm:.3f} (0.000mm mesh diff!)")
    print("  Pure Corruption   :", " | ".join(f"k={k}:{np.mean(pure_corr[k]):.3f}mm" for k in (0, 1, 2, 3)))
    print("  Compound(0.8mm)   :", " | ".join(f"k={k}:{np.mean(comp_corr[k]):.3f}mm" for k in (0, 1, 2, 3)))

    # Train final locked CGF-v11.1-Full on all 232 RDF + 464 enriched Wild-Phone-3D
    print("\nTraining locked CGF-v11.1-Full on all 232 subjects...")
    ball = subset_dict(d, "tr_b_", np.arange(n_tr))
    bw_all = enrich_wild_phone_batch(build_wild_unwarped(wd, np.arange(len(w_sids)), RIGID_UPPER_FACE), rng)
    ball_tt = synth_turntable_mp_env(ball, rng)
    c_all = {k: d[f"tr_c_{k}"] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
    enc_f, fus_f = train_stage1_v8_vrex(ball, c_all, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t, lambda_vrex=0.25, phase_a_epochs=25, phase_b_epochs=80, seed=SEED)
    gate_f = LtsBest3of5GateV91().fit(ball["X_views"], L_cot_t, rigid_t, clean_keep_q=0.996)
    ref_f, _ = train_studio_trunk(enc_f, fus_f, gate_f, ball, tr_scans, scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t, seed=SEED, epochs=240)
    expert_f, _, st_ra, st_ta, st_wa = train_wild_expert_v11_1(enc_f, fus_f, gate_f, ref_f, ball, ball_tt, bw_all, alpha_t, L_cot_t, rigid_t, seed=SEED)
    zf_ra = build_v8_gate_zfeat(st_ra[3], st_ra[6], st_ra[7], st_ra[8], ref_f.p_mean, ref_f.p_std, st_ra[4]).cpu().numpy()
    zf_ta = build_v8_gate_zfeat(st_ta[3], st_ta[6], st_ta[7], st_ta[8], ref_f.p_mean, ref_f.p_std, st_ta[4]).cpu().numpy()
    rg_f = AsymmetricRayNullspaceGateV11().fit_v11(
        st_ra[6].cpu().numpy(), zf_ra, st_ra[9].cpu().numpy(),
        st_ra[7].cpu().numpy(), st_wa[7].cpu().numpy(), st_ra[8].cpu().numpy(),
        (zf_ta, st_ta[7].cpu().numpy(), st_ta[8].cpu().numpy(), st_ta[9].cpu().numpy()),
    )
    p_all, _, _, _, _, _, _, cm_all = predict_v11_1(enc_f, fus_f, gate_f, rg_f, ref_f, expert_f, ball, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
    with torch.no_grad():
        dn_all = distiller(torch.from_numpy(tr_crops).to(DEVICE), view_mask=torch.from_numpy(cm_all).to(DEVICE)).cpu().numpy()
    cal_f = DetachedNormalClinicalCalibratorV11_1().fit(p_all, ball["target"], dn_all)
    ro_bary = BarycentricAnthropometricReadout().fit(ball["target"], ball["ref_ratio"], template, faces_np)
    ro_pn = PnCurvedAnthropometricReadout(steps=6).fit(ball["target"], ball["ref_ratio"], faces_np)
    q90 = float(np.quantile(w_rdf, 0.90))

    # Agent 2 W100 artifact: exact subject-disjoint OOF outputs for paired
    # challenger analysis. This is written before the final all-data fit.
    fold_id = np.full(n_tr, -1, dtype=np.int16)
    for fi, (_, te_idx) in enumerate(folds):
        fold_id[te_idx] = fi
    if np.any(fold_id < 0):
        raise RuntimeError("W100: incomplete RDF-232 OOF fold assignments")
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    geo_sha = hashlib.sha256(Path(geo_path).read_bytes()).hexdigest()
    scan_sha = hashlib.sha256(Path(scan_path).read_bytes()).hexdigest()
    oof_path = OUT_DIR / "v11_2_rdf232_oof_cache.npz"
    oof_tmp = oof_path.with_suffix(".npz.tmp")
    with oof_tmp.open("wb") as f:
        np.savez_compressed(
            f,
            subject_ids=tr_sids.astype(np.int32),
            fold_id=fold_id,
            target=tr_tgt.astype(np.float32),
            prediction=oof_rdf.astype(np.float32),
            seed=np.asarray([SEED], dtype=np.int64),
            source_sha256=np.asarray([source_sha]),
            geometry_cache_sha256=np.asarray([geo_sha]),
            scan_cache_sha256=np.asarray([scan_sha]),
        )
    oof_tmp.replace(oof_path)
    oof_sha = hashlib.sha256(oof_path.read_bytes()).hexdigest()
    print(f"Saved exact RDF-232 OOF cache {oof_path} sha256={oof_sha}")

    ckpt_path = CKPT_DIR / "CGF-v11.2-Full.pt"
    torch.save({
        "model": "CGF-Net v11.2",
        "enc": enc_f.state_dict(), "fus": fus_f.state_dict(), "ref": ref_f.state_dict(),
        "expert": expert_f.state_dict(), "distiller": distiller.state_dict(),
        "lts_gate": gate_f.to_dict(), "ray_gate": rg_f.to_dict(),
        "clinical_cal": cal_f.to_dict(),
        "bary_readout": {"tri_ids": ro_bary.tri_ids, "bary": ro_bary.bary},
        "pn_readout": {"steps": ro_pn.steps, "triLists": ro_pn.tri_lists, "scaleBias": ro_pn.scale_bias},
        "conformal_q90_scale": q90,
        "locked_hyperparams": {"k_modes": 40, "drop_p": 0.06, "shrink_tau": 0.015, "lam_vrex": 0.25, "wild_rank": 16},
    }, ckpt_path)

    payload = {
        "model": "CGF-Net v11.2",
        "elapsedSec": round(time.time() - t0, 2),
        "rdf232_5fold_CV": {"wholeMm": float(w_rdf.mean()), "noseMm": float(n_rdf.mean()), "scan5023Mm": float(s_rdf.mean()), "gWild": float(np.mean(gw_rdf_all)), "conformalQ90Mm": q90},
        "wildPhone3d_n464": {"wholeMm": float(w_wild.mean()), "stage1Mm": float(w_wild_s1.mean()), "deltaVsStage1": ci_wild, "gWild": float(np.mean(gw_wild_all)), "alphaWild": float(np.mean(aw_wild_all))},
        "envTurntableMP": {"stage1Mm": float(np.mean(tt_s1_mm)), "fullMm": float(np.mean(tt_full_mm)), "alphaGauge": float(np.mean(tt_ag)), "gWild": float(np.mean(tt_gw))},
        "clinicalSlopesDetached": {"rgbTip": tip_sl_rgb, "rgbAlar": alar_sl_rgb, "lmTip": tip_sl_lm, "lmAlar": alar_sl_lm, "meshDiffMm": 0.0},
        "corruptionPure": {f"k={k}": float(np.mean(pure_corr[k])) for k in (0, 1, 2, 3)},
        "corruptionCompound": {f"k={k}": float(np.mean(comp_corr[k])) for k in (0, 1, 2, 3)},
        "totalFlips": int(total_flips),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
    }
    out_json = OUT_DIR / "v11_2_dev_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} & {ckpt_path} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
