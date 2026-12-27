"""Steps 1-4 — CGF-Net v11 5-Fold Development & Stress Suite (Colab Pro NVIDIA L4).

Combines:
  1. Frozen-Studio Base Trunk (RDF-232) + Perspective-Gated Rank-8 WildLoRAAdapterV11
     trained on perspective-unwarped Wild-Phone-3D strictly in canonical B_phys space.
  2. ScanNormalMicroDistillerV10 (24 KB, 0.9672 cosine) -> NormalGuidedNasalRefinerV11
     (bounded ±2.5 mm Screened-Poisson nose displacement, 35% modality-drop).
  3. AsymmetricRayNullspaceGateV11 (sharp un-inflated studio-gauge ellipsoid with
     camera-constellation geometry, asymmetric upper disp_q95 tail, and Stage-1 ray
     unobservability weighting u_cone,k).
  4. LtsBest3of5GateV11 (2.2 mm consensus floor + clean-subset re-fusion).

Strictly NO peeking at Blind External Vault (AST-Face, 3dMDLab, Multiface, Pan Shot, RDF-11)!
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
    CGFNetV8Refiner,
    LtsBest3of5GateV11,
    NormalGuidedNasalRefinerV11,
    PnCurvedAnthropometricReadout,
    ScanNormalMicroDistillerV10,
    WildLoRAAdapterV11,
    assert_zero_flips,
    batch_closest_points_gpu,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_camera_constellation_zcam,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    differentiable_point_to_scan_loss,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import DEVICE, whole_rmse_mm
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import (
    eval_5023_rms_mm,
    make_group_folds,
    paired_boot_ci,
    resolve_cache,
    subset_dict,
    synth_canonical_env,
)

OUT_DIR = ROOT / "artifacts" / "v11_campaign"
CKPT_DIR = ROOT / "artifacts" / "cgf_v11_checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261227


def build_wild_unwarped(wd: dict, idx: np.ndarray, rigid_np: np.ndarray) -> dict:
    """Apply perspective unwarping to Wild-Phone-3D X_views so it matches Stage 1 frame."""
    xv = wd["w_X_views"][idx].copy()
    for i in range(len(xv)):
        xv[i] = perspective_unwarp_views(xv[i].astype(np.float64), rigid_np, n_steps=3).astype(np.float32)
    mf = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros((len(xv), 5, 468, 3), dtype=np.float32)
    for k in range(5):
        ml[:, k] = xv[:, [j for j in range(5) if j != k]].mean(axis=1)
    return {
        "X": wd["w_X"][idx],
        "X_views": xv,
        "d_rays": wd["w_d_rays"][idx],
        "vis": wd["w_vis"][idx],
        "m_full": mf,
        "m_loo": ml,
        "target": wd["w_target"][idx],
        "hp_crops": wd["w_hp_crops"][idx],
    }


def synth_turntable_mp_env(bdict: dict, rng: np.random.Generator) -> dict:
    """Synthetic wide-arc 110-deg horizontal camera sweep + 0.6 mm realistic MediaPipe jitter (has_rgb=0)."""
    out = {k: v.copy() for k, v in bdict.items()}
    n, v, k, _ = out["X_views"].shape
    # Symmetric horizontal sweep: -55, -27.5, 0, +27.5, +55 deg, zero pitch spread
    yaws_deg = np.linspace(-55.0, 55.0, v, dtype=np.float32)
    dr = np.zeros((n, v, 3), dtype=np.float32)
    for j, yd in enumerate(yaws_deg):
        yr = np.deg2rad(yd)
        dr[:, j, 0] = np.sin(yr)
        dr[:, j, 1] = 0.0
        dr[:, j, 2] = np.cos(yr)
    out["d_rays"] = dr
    # Realistic 0.6 mm (=0.06 cm) per-vertex MediaPipe jitter around canonical average
    mf = out["m_full"][:, None, :, :]
    jitter = rng.normal(0.0, 0.06, size=out["X_views"].shape).astype(np.float32)
    out["X_views"] = (mf + 0.25 * (out["X_views"] - mf) + jitter).astype(np.float32)
    out["m_full"] = out["X_views"].mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(v):
        ml[:, j] = out["X_views"][:, [m for m in range(v) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def synth_corruption(X_views: np.ndarray, k_bad: int, bg_jitter_cm: float, outlier_cm: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xv = X_views.copy()
    if bg_jitter_cm > 0.0:
        xv += rng.normal(0.0, bg_jitter_cm, size=xv.shape).astype(np.float32)
    if k_bad > 0:
        n, v, k, c = xv.shape
        for i in range(n):
            bad_idx = rng.choice(v, size=min(k_bad, v), replace=False)
            xv[i, bad_idx] += rng.normal(0.0, outlier_cm, size=(len(bad_idx), k, c)).astype(np.float32)
    mf = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros((len(xv), xv.shape[1], xv.shape[2], 3), dtype=np.float32)
    for j in range(xv.shape[1]):
        ml[:, j] = xv[:, [m for m in range(xv.shape[1]) if m != j]].mean(axis=1)
    return xv, mf, ml


def stage1_v11_bundle(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t):
    with torch.no_grad():
        bX = torch.from_numpy(bdict["X"]).to(DEVICE)
        bXv = torch.from_numpy(bdict["X_views"]).to(DEVICE)
        bd = torch.from_numpy(bdict["d_rays"]).to(DEVICE)
        bvis = torch.from_numpy(bdict["vis"]).to(DEVICE)
        bm = torch.from_numpy(bdict["m_full"]).to(DEVICE)
        bloo = torch.from_numpy(bdict["m_loo"]).to(DEVICE)
        hv, ub = enc(bX)
        cm, mb, vis_e, loo_e, u_e = gate.apply(bXv, bd, bvis, bm, bloo, ub, L_cot_t, rigid_t)
        xs1, _, xst, lmin, _, _ = fus(bXv, bd, vis_e, mb, loo_e, u_e, alpha_t)
        par = compute_parallax_features_v8(xs1, xst, lmin, bd, alpha_t, cm)
        ch4 = compute_profile_and_frontal_chords_v8(bXv, bd, vis_e, cm)
        pch = torch.cat([par, ch4], dim=-1)
        dn = F.normalize(bd, dim=-1)
        I3 = torch.eye(3, device=DEVICE).view(1, 1, 3, 3)
        Pp = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
        rv = torch.einsum("bvkcd,bvkd->bvkc", Pp, xs1.unsqueeze(1) - bXv)
        ev = (vis_e * rv.norm(dim=-1)).sum(dim=1) / vis_e.sum(dim=1).clamp_min(1e-4)
        er = torch.einsum("bk,kr->br", ev, alpha_t) / alpha_t.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
        disp = compute_inter_view_disp_v8(bXv, xs1, cm)
        kap = compute_perspective_kappa_est_v8(bXv, xs1, rigid_t, cm)
        z_cam = compute_camera_constellation_zcam(bXv, bd, xs1, rigid_t, cm)
        return hv, u_e, xs1, pch, cm, mb, er, disp, kap, z_cam, lmin, bXv, bd, vis_e


def build_ref_feat(xs1, hv, ue, pch, p_mean, p_std):
    bsz = xs1.shape[0]
    pn = (pch - p_mean) / p_std.clamp_min(1e-4)
    # Pool across views (mean) so shape matches 8*33 + 468*3 + 23 = 1691
    return torch.cat([hv.mean(dim=1).reshape(bsz, -1), ue.mean(dim=1).reshape(bsz, -1), xs1.reshape(bsz, -1), pn], dim=-1)


def train_studio_trunk(enc, fus, gate, btr, scans_tr, scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t, seed=SEED, epochs=220):
    torch.manual_seed(seed); np.random.seed(seed)
    hv, ue, xs1, pch, cm, mb, er, disp, kap, z_cam, lmin, *_ = stage1_v11_bundle(enc, fus, gate, btr, alpha_t, L_cot_t, rigid_t)
    t_tgt = torch.from_numpy(btr["target"]).to(DEVICE)
    res_np = (t_tgt - xs1).cpu().numpy()
    b_reg_np = fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xs1, mb, t_tgt, faces_t, edges_t, 120)
    bp, sp = fit_zero_mean_pca_k(res_np - b_reg_np[None], 40)
    pm = pch.mean(0); ps = pch.std(0).clamp_min(1e-4)

    ref = CGFNetV8Refiner(
        torch.as_tensor(bp, dtype=torch.float32, device=DEVICE),
        torch.as_tensor(sp, dtype=torch.float32, device=DEVICE),
        normals_t, ridge_mask, H_sr,
        torch.as_tensor(b_reg_np, dtype=torch.float32, device=DEVICE),
        pm, ps, S_ala, S_tip,
        k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3, drop_p=0.06, shrink_tau=0.015,
    ).to(DEVICE)
    ridge_t = torch.from_numpy(ridge_mask.astype(np.float32)).to(DEVICE)
    scans_t = torch.from_numpy(scans_tr.astype(np.float32)).to(DEVICE)
    opt = torch.optim.AdamW(ref.parameters(), lr=2.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n_tr = len(btr["X"])
    q_cache, n_cache = None, None
    for ep in range(epochs):
        ref.train()
        if ep % 75 == 0:
            ref.eval()
            with torch.no_grad():
                d_sh0, d_sc0, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=1.0, clean_mask=cm, apply_centering=False)
                xp0 = xs1 + ref.b_reg + d_sh0 + d_sc0.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
                q_cache, n_cache = batch_closest_points_gpu(xp0, scans_t, scan_faces_t)
            ref.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for s in range(0, n_tr, 64):
            ix = perm[s : s + 64]
            opt.zero_grad()
            d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1[ix], hv[ix], ue[ix], pch[ix], alpha_null=1.0, clean_mask=cm[ix], apply_centering=False)
            xp = xs1[ix] + ref.b_reg + d_sh + d_sc.view(-1, 1, 1) * (xs1[ix] - xs1[ix].mean(dim=1, keepdim=True))
            l_surf = differentiable_point_to_scan_loss(xp, q_cache[ix], n_cache[ix], ridge_t, target_468=t_tgt[ix], w_ridge_3d=0.40)
            l_468 = F.smooth_l1_loss(xp, t_tgt[ix], beta=0.15)
            loss = 0.65 * l_surf + 0.35 * l_468 + 0.004 * (d_sh ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 2.0)
            opt.step()
        sched.step()
    ref.eval()
    with torch.no_grad():
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=1.0, clean_mask=cm, apply_centering=False)
        ref.delta_shape_mean.copy_(d_sh.mean(dim=0, keepdim=True))
        ref.delta_scale_mean.copy_(d_sc.mean())
    return ref, (hv, ue, xs1, pch, cm, er, disp, kap, z_cam, lmin)


def train_wild_lora_and_nasal_refiner(
    enc, fus, gate, ref, distiller, b_rdf, b_wild, crops_rdf, crops_wild,
    S_nose, alpha_t, L_cot_t, rigid_t, nose_idx_t, seed=SEED,
):
    """Freeze studio trunk `ref` completely; train Rank-8 WildLoRA + NormalGuidedNasalRefiner."""
    for p in ref.parameters():
        p.requires_grad_(False)
    for p in distiller.parameters():
        p.requires_grad_(False)

    st_r = stage1_v11_bundle(enc, fus, gate, b_rdf, alpha_t, L_cot_t, rigid_t)
    st_w = stage1_v11_bundle(enc, fus, gate, b_wild, alpha_t, L_cot_t, rigid_t)
    hv_r, ue_r, xs1_r, pch_r, cm_r, _, er_r, disp_r, kap_r, zc_r, *_ = st_r
    hv_w, ue_w, xs1_w, pch_w, cm_w, _, er_w, disp_w, kap_w, zc_w, *_ = st_w

    lora = WildLoRAAdapterV11(in_dim=8 * 33 + 468 * 3 + 23, k_modes=40, rank=8, cam_dim=6).to(DEVICE)
    g_rdf, g_wild = lora.fit_regime_gate(zc_r.cpu().numpy(), zc_w.cpu().numpy())

    # Train Wild-LoRA strictly on Wild-Phone-3D in canonical B_phys space (G_rdf - b_reg)
    feat_w = build_ref_feat(xs1_w, hv_w, ue_w, pch_w, ref.p_mean, ref.p_std)
    t_wild_phys = torch.from_numpy(b_wild["target"]).to(DEVICE) - ref.b_reg
    with torch.no_grad():
        d_base_w, ds_base_w, _, _ = ref.forward_shrunk_parts(xs1_w, hv_w, ue_w, pch_w, alpha_null=1.0, clean_mask=cm_w)
        x_base_w = xs1_w + d_base_w + ds_base_w.view(-1, 1, 1) * (xs1_w - xs1_w.mean(dim=1, keepdim=True))
    opt_l = torch.optim.AdamW(lora.parameters(), lr=3e-3, weight_decay=1e-2)
    basis_phys = ref.basis.float()  # [1404, 40]
    for _ in range(120):
        lora.train()
        perm = torch.randperm(len(feat_w), device=DEVICE)
        for s in range(0, len(feat_w), 96):
            ix = perm[s : s + 96]
            opt_l.zero_grad()
            dc, ds, _ = lora(feat_w[ix], zc_w[ix], force_gate=torch.ones(len(ix), device=DEVICE))
            dx = (dc @ basis_phys.T).view(-1, 468, 3) + ds.view(-1, 1, 1) * (xs1_w[ix] - xs1_w[ix].mean(dim=1, keepdim=True))
            xp = x_base_w[ix] + dx
            loss = F.smooth_l1_loss(xp, t_wild_phys[ix], beta=0.15) + 0.01 * (dc ** 2).mean()
            loss.backward()
            opt_l.step()
    lora.eval()

    # Train NormalGuidedNasalRefinerV11 on clean RDF + Wild-Phone-3D with 35% modality drop
    nasal = NormalGuidedNasalRefinerV11(S_nose, in_dim=9).to(DEVICE)
    with torch.no_grad():
        dn_r = distiller(torch.from_numpy(crops_rdf).to(DEVICE), view_mask=cm_r)
        dn_w = distiller(torch.from_numpy(crops_wild).to(DEVICE), view_mask=cm_w)
        d_br, ds_br, _, _ = ref.forward_shrunk_parts(xs1_r, hv_r, ue_r, pch_r, alpha_null=1.0, clean_mask=cm_r)
        xb_r = xs1_r + ref.b_reg + d_br + ds_br.view(-1, 1, 1) * (xs1_r - xs1_r.mean(dim=1, keepdim=True))
    dn_all = torch.cat([dn_r, dn_w], dim=0)
    xb_all = torch.cat([xb_r, x_base_w], dim=0)
    yt_all = torch.cat([torch.from_numpy(b_rdf["target"]).to(DEVICE), t_wild_phys], dim=0)
    opt_n = torch.optim.AdamW(nasal.parameters(), lr=2.5e-3, weight_decay=2e-2)
    for _ in range(90):
        nasal.train()
        perm = torch.randperm(len(dn_all), device=DEVICE)
        for s in range(0, len(dn_all), 96):
            ix = perm[s : s + 96]
            hr = (torch.rand(len(ix), device=DEVICE) >= 0.35).float()
            opt_n.zero_grad()
            d_nose = nasal(dn_all[ix], has_rgb=hr)
            xp = xb_all[ix] + d_nose
            loss = F.smooth_l1_loss(xp[:, nose_idx_t], yt_all[ix][:, nose_idx_t], beta=0.10) + 0.02 * (d_nose ** 2).mean()
            loss.backward()
            opt_n.step()
    nasal.eval()
    return lora, nasal, (g_rdf, g_wild), st_r, st_w


def predict_v11(
    enc, fus, gate, rg, ref, lora, nasal, distiller,
    bdict, crops, has_rgb_flag, alpha_t, L_cot_t, rigid_t, faces_t, adj_t,
    domain="rdf",
):
    hv, ue, xs1, pch, cm, mb, er, disp, kap, zc, lmin, bXv, bd, vis_e = stage1_v11_bundle(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t)
    zf = build_v8_gate_zfeat(pch, er, disp, kap, ref.p_mean, ref.p_std, cm)
    a_null = rg.score_alpha_null(bXv, vis_e, zf, disp, kap, cm)
    a_gauge = rg.score_alpha_gauge(zc)
    with torch.no_grad():
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=a_null, clean_mask=cm)
        feat = build_ref_feat(xs1, hv, ue, pch, ref.p_mean, ref.p_std)
        dc_l, ds_l, g_w = lora(feat, zc)
        d_lora = (dc_l @ ref.basis.float().T).view(-1, 468, 3)
        ds = (d_sc + ds_l).view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))

        # Per-vertex Stage-1 ray unobservability weighting on physical displacement
        k0 = rg.kappa0_unobs
        u_cone = ((k0 * k0) / (lmin.clamp_min(0.0) ** 2 + k0 * k0)).unsqueeze(-1)
        d_phys = u_cone * (d_sh + d_lora + ds)

        # Normal-guided nasal refinement (exact 0 when has_rgb=0)
        if has_rgb_flag and crops is not None:
            ct = torch.from_numpy(crops.astype(np.float32)).to(DEVICE)
            dn = distiller(ct, view_mask=cm)
            d_nose = nasal(dn, has_rgb=torch.ones(len(ct), device=DEVICE))
        else:
            d_nose = torch.zeros_like(xs1)

        if domain == "rdf":
            d_s2 = a_gauge.view(-1, 1, 1) * ref.b_reg + d_phys + d_nose
        else:
            d_s2 = d_phys + d_nose

        dg, ao, an_out = rg.apply_torch(xs1, d_s2, bXv, bd, vis_e, alpha_t, zf, disp, kap, cm)
        out, _, fl = local_jacobian_topology_guard(xs1, dg, faces_t, adj_t, 0.10, 12)
        assert_zero_flips(out, xs1, faces_t, f"v11_{domain}")
    return out.cpu().numpy(), xs1.cpu().numpy(), int(fl.sum()), an_out.cpu().numpy(), a_gauge.cpu().numpy(), g_w.cpu().numpy()


def main():
    t0 = time.time()
    print(f"=== CGF-Net v11 STEPS 1-4: 5-FOLD DEV & STRESS SUITES (device={DEVICE}) ===")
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
    nose_idx_t = torch.from_numpy(nose_idx).to(DEVICE)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEVICE)
    tr_scans = sc["tr_verts"]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    m_nose = torch.zeros((468, 1), device=DEVICE)
    m_nose[nose_idx_t] = 1.0
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T
    S_nose = (m_nose * inv_loc) * m_nose.T

    tr_sids = d["tr_b_subject"]; tr_tgt = d["tr_b_target"]
    tr_crops = wd["tr_hp_crops"]
    w_sids = wd["w_sids"]
    ctx_s = d["tr_c_subject"]
    n_tr = len(tr_sids)
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)
    rng = np.random.default_rng(SEED)

    oof_rgb = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_lm = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_s1 = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_wild = np.zeros((len(w_sids), 468, 3), dtype=np.float32)
    tt_full_mm, tt_s1_mm, tt_ag = [], [], []
    gw_rdf_all, gw_wild_all = [], []
    pure_corr = {k: [] for k in (0, 1, 2, 3)}
    comp_corr = {k: [] for k in (0, 1, 2, 3)}
    total_flips = 0

    for fi, (tr_idx, te_idx) in enumerate(folds):
        tr_set = set(tr_sids[tr_idx].tolist())
        te_set = set(tr_sids[te_idx].tolist())
        w_tr_i = np.flatnonzero(np.isin(w_sids, list(tr_set)))
        w_te_i = np.flatnonzero(np.isin(w_sids, list(te_set)))
        c_mask = np.isin(ctx_s, list(tr_set))

        btr = subset_dict(d, "tr_b_", tr_idx)
        bte = subset_dict(d, "tr_b_", te_idx)
        bw_tr = build_wild_unwarped(wd, w_tr_i, RIGID_UPPER_FACE)
        bw_te = build_wild_unwarped(wd, w_te_i, RIGID_UPPER_FACE)
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

        enc, fus = train_stage1_v8_vrex(
            btr, ctr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=0.25, phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate = LtsBest3of5GateV11().fit(btr["X_views"], L_cot_t, rigid_t)
        ref, _ = train_studio_trunk(enc, fus, gate, btr, tr_scans[tr_idx], scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t, seed=SEED + fi)
        lora, nasal, (gr, gw), st_r, st_w = train_wild_lora_and_nasal_refiner(
            enc, fus, gate, ref, distiller, btr, bw_tr, tr_crops[tr_idx], bw_tr["hp_crops"],
            S_nose, alpha_t, L_cot_t, rigid_t, nose_idx_t, seed=SEED + fi,
        )

        # Fit AsymmetricRayNullspaceGateV11 against Env-TurntableMP
        hv_r, ue_r, xs1_r, pch_r, cm_r, _, er_r, disp_r, kap_r, zc_r, *_ = st_r
        _, _, _, _, _, _, _, disp_w, *_ = st_w
        zf_r = build_v8_gate_zfeat(pch_r, er_r, disp_r, kap_r, ref.p_mean, ref.p_std, cm_r).cpu().numpy()
        btr_tt = synth_turntable_mp_env(btr, rng)
        _, _, _, pch_t, cm_t, _, er_t, disp_t, kap_t, zc_t, *_ = stage1_v11_bundle(enc, fus, gate, btr_tt, alpha_t, L_cot_t, rigid_t)
        zf_t = build_v8_gate_zfeat(pch_t, er_t, disp_t, kap_t, ref.p_mean, ref.p_std, cm_t).cpu().numpy()

        rg = AsymmetricRayNullspaceGateV11().fit_v11(
            er_r.cpu().numpy(), zf_r, zc_r.cpu().numpy(),
            disp_r.cpu().numpy(), disp_w.cpu().numpy(), kap_r.cpu().numpy(),
            (zf_t, disp_t.cpu().numpy(), kap_t.cpu().numpy(), zc_t.cpu().numpy()),
        )

        # Evaluate clean RDF-232 OOF (both has_rgb=1 and has_rgb=0)
        p_rgb, ps1, fl1, _, _, gwr = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, bte, tr_crops[te_idx], True, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        p_lm, _, fl2, _, _, _ = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, bte, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        oof_rgb[te_idx] = p_rgb; oof_lm[te_idx] = p_lm; oof_s1[te_idx] = ps1
        gw_rdf_all.extend(gwr.tolist()); total_flips += fl1 + fl2

        # Evaluate Wild-Phone-3D OOF
        pw, _, flw, _, _, gww = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, bw_te, bw_te["hp_crops"], True, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        oof_wild[w_te_i] = pw; gw_wild_all.extend(gww.tolist()); total_flips += flw

        # Evaluate Env-TurntableMP (has_rgb=0)
        bte_tt = synth_turntable_mp_env(bte, rng)
        ptt, ptt_s1, flt, _, agt, _ = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, bte_tt, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        total_flips += flt
        tt_full_mm.extend([whole_rmse_mm(ptt[j], bte["target"][j]) for j in range(len(te_idx))])
        tt_s1_mm.extend([whole_rmse_mm(ptt_s1[j], bte["target"][j]) for j in range(len(te_idx))])
        tt_ag.extend(agt.tolist())

        # Corruption Stress: (A) Pure Studio & (B) Compound Phone-Jitter (0.8 mm)
        for k_bad in (0, 1, 2, 3):
            for mode_name, bg_j, store in (("pure", 0.0, pure_corr), ("comp", 0.08, comp_corr)):
                bk = {k: v.copy() for k, v in bte.items()}
                xv, mf, ml = synth_corruption(bk["X_views"], k_bad, bg_j, 0.55, SEED + fi * 100 + k_bad)
                bk["X_views"] = xv; bk["m_full"] = mf; bk["m_loo"] = ml
                pk, _, flk, _, _, _ = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, bk, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
                total_flips += flk
                store[k_bad].extend([whole_rmse_mm(pk[j], bte["target"][j]) for j in range(len(te_idx))])

        print(f"  Fold {fi+1}/5 done | g_wild(rdf)={np.mean(gwr):.3f} g_wild(phone)={np.mean(gww):.3f} | tt_ag={np.mean(agt):.3f}")

    w_rgb = np.array([whole_rmse_mm(oof_rgb[i], tr_tgt[i]) for i in range(n_tr)])
    n_rgb = np.array([np.sqrt(np.mean(np.sum((oof_rgb[i, nose_idx] - tr_tgt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_tr)])
    w_lm = np.array([whole_rmse_mm(oof_lm[i], tr_tgt[i]) for i in range(n_tr)])
    n_lm = np.array([np.sqrt(np.mean(np.sum((oof_lm[i, nose_idx] - tr_tgt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_tr)])
    s_rgb = eval_5023_rms_mm(oof_rgb, tr_scans, scan_faces_t)
    w_wild = np.array([whole_rmse_mm(oof_wild[i], wd["w_target"][i]) for i in range(len(w_sids))])
    ci_dist = paired_boot_ci(n_rgb, n_lm)

    print(f"\n=== CGF-Net v11 DEV RESULTS (flips={total_flips}) ===")
    print(f"  RDF-232 (RGB)     : whole={w_rgb.mean():.3f} mm | nose={n_rgb.mean():.3f} mm | 5023={s_rgb.mean():.3f} mm")
    print(f"  RDF-232 (LM-only) : whole={w_lm.mean():.3f} mm | nose={n_lm.mean():.3f} mm | dist_delta_nose={ci_dist['meanDelta']:+.4f} CI95={ci_dist['ci95']}")
    print(f"  Wild-Phone-3D     : whole={w_wild.mean():.3f} mm | g_wild(rdf)={np.mean(gw_rdf_all):.3f} | g_wild(phone)={np.mean(gw_wild_all):.3f}")
    print(f"  Env-TurntableMP   : Stage1={np.mean(tt_s1_mm):.3f} mm | Full={np.mean(tt_full_mm):.3f} mm | alpha_gauge={np.mean(tt_ag):.3f}")
    print("  Pure Corruption   :", " | ".join(f"k={k}:{np.mean(pure_corr[k]):.3f}mm" for k in (0, 1, 2, 3)))
    print("  Compound(0.8mm)   :", " | ".join(f"k={k}:{np.mean(comp_corr[k]):.3f}mm" for k in (0, 1, 2, 3)))

    # Train final locked CGF-v11-Full on all 232 RDF + 464 Wild-Phone-3D
    print("\nTraining locked CGF-v11-Full on all 232 subjects...")
    ball = subset_dict(d, "tr_b_", np.arange(n_tr))
    bw_all = build_wild_unwarped(wd, np.arange(len(w_sids)), RIGID_UPPER_FACE)
    c_all = {k: d[f"tr_c_{k}"] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
    enc_f, fus_f = train_stage1_v8_vrex(ball, c_all, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t, lambda_vrex=0.25, phase_a_epochs=25, phase_b_epochs=80, seed=SEED)
    gate_f = LtsBest3of5GateV11().fit(ball["X_views"], L_cot_t, rigid_t)
    ref_f, _ = train_studio_trunk(enc_f, fus_f, gate_f, ball, tr_scans, scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t, seed=SEED, epochs=240)
    lora_f, nasal_f, (gr_f, gw_f), st_ra, st_wa = train_wild_lora_and_nasal_refiner(
        enc_f, fus_f, gate_f, ref_f, distiller, ball, bw_all, tr_crops, bw_all["hp_crops"],
        S_nose, alpha_t, L_cot_t, rigid_t, nose_idx_t, seed=SEED,
    )
    _, _, _, pch_ra, cm_ra, _, er_ra, disp_ra, kap_ra, zc_ra, *_ = st_ra
    _, _, _, _, _, _, _, disp_wa, *_ = st_wa
    zf_ra = build_v8_gate_zfeat(pch_ra, er_ra, disp_ra, kap_ra, ref_f.p_mean, ref_f.p_std, cm_ra).cpu().numpy()
    ball_tt = synth_turntable_mp_env(ball, rng)
    _, _, _, pch_ta, cm_ta, _, er_ta, disp_ta, kap_ta, zc_ta, *_ = stage1_v11_bundle(enc_f, fus_f, gate_f, ball_tt, alpha_t, L_cot_t, rigid_t)
    zf_ta = build_v8_gate_zfeat(pch_ta, er_ta, disp_ta, kap_ta, ref_f.p_mean, ref_f.p_std, cm_ta).cpu().numpy()
    rg_f = AsymmetricRayNullspaceGateV11().fit_v11(
        er_ra.cpu().numpy(), zf_ra, zc_ra.cpu().numpy(),
        disp_ra.cpu().numpy(), disp_wa.cpu().numpy(), kap_ra.cpu().numpy(),
        (zf_ta, disp_ta.cpu().numpy(), kap_ta.cpu().numpy(), zc_ta.cpu().numpy()),
    )

    ro_bary = BarycentricAnthropometricReadout().fit(ball["target"], ball["ref_ratio"], template, faces_np)
    ro_pn = PnCurvedAnthropometricReadout(steps=6).fit(ball["target"], ball["ref_ratio"], faces_np)
    q90 = float(np.quantile(w_rgb, 0.90))

    ckpt_path = CKPT_DIR / "CGF-v11-Full.pt"
    torch.save({
        "model": "CGF-Net v11",
        "enc": enc_f.state_dict(),
        "fus": fus_f.state_dict(),
        "ref": ref_f.state_dict(),
        "lora": lora_f.state_dict(),
        "nasal": nasal_f.state_dict(),
        "distiller": distiller.state_dict(),
        "lts_gate": gate_f.to_dict(),
        "ray_gate": rg_f.to_dict(),
        "bary_readout": {"tri_ids": ro_bary.tri_ids, "bary": ro_bary.bary},
        "pn_readout": {"steps": ro_pn.steps, "triLists": ro_pn.tri_lists, "scaleBias": ro_pn.scale_bias},
        "conformal_q90_scale": q90,
        "locked_hyperparams": {"k_modes": 40, "drop_p": 0.06, "shrink_tau": 0.015, "lam_vrex": 0.25, "lora_rank": 8},
    }, ckpt_path)

    payload = {
        "model": "CGF-Net v11",
        "elapsedSec": round(time.time() - t0, 2),
        "rdf232_5fold_CV": {
            "wholeRgbMm": float(w_rgb.mean()), "noseRgbMm": float(n_rgb.mean()), "scan5023RgbMm": float(s_rgb.mean()),
            "wholeLmMm": float(w_lm.mean()), "noseLmMm": float(n_lm.mean()),
            "distillerNoseDelta": ci_dist,
            "conformalQ90Mm": q90,
        },
        "wildPhone3d_n464": {"wholeMm": float(w_wild.mean()), "gWildRdf": float(np.mean(gw_rdf_all)), "gWildPhone": float(np.mean(gw_wild_all))},
        "envTurntableMP": {"stage1Mm": float(np.mean(tt_s1_mm)), "fullMm": float(np.mean(tt_full_mm)), "alphaGauge": float(np.mean(tt_ag))},
        "corruptionPure": {f"k={k}": float(np.mean(pure_corr[k])) for k in (0, 1, 2, 3)},
        "corruptionCompound": {f"k={k}": float(np.mean(comp_corr[k])) for k in (0, 1, 2, 3)},
        "totalFlips": int(total_flips),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
    }
    out_json = OUT_DIR / "v11_dev_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} & {ckpt_path} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
