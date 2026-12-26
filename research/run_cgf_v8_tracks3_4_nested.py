"""Tracks 3 & 4 — Spectral-Shrinkage Stage 2, Coupled TestTimeRayNullspaceGateV8,
OutlierMaskGateV8 & GcvRidgeClinicalCalibratorV8 on 3x5 Repeated Nested GroupKFold.

BLIND EXTERNAL VAULT RULE: Strictly ZERO access to AST-Face, 3dMDLab, Multiface,
or Pan Shot. All tuning, PCA bases, scalers, outlier masks, conformal gates, and
GCV ridge calibrators are fitted strictly inside inner subject-disjoint RDF-232 folds.

Output: artifacts/v8_campaign/track3_4_nested_cv.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    V8_CV_SEEDS,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    GcvRidgeClinicalCalibratorV8,
    OutlierMaskGateV8,
    TestTimeRayNullspaceGateV8,
    anatomical_metrics_batch,
    assert_zero_flips,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_craniofacial_stereo_observables_v8,
    compute_epipolar_zncc_v8,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_nasal_visual_hull_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    generate_v8_synthetic_ood_env,
    infer_stage1_v8,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    make_v8_inner_group_folds,
    make_v8_stratified_group_folds,
    pretrain_utility_encoder_v8,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DEVICE, evaluate, paired_boot
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_v5_1_paper_lock import build_2ring_mask, localized_2ring_newton_polish
from run_cgf_v6_track5_ray_nullspace import _synth_phone_corrupt_views

OUT_DIR = ROOT / "artifacts" / "v8_campaign"
RGB_CACHE = OUT_DIR.parent / "v7_campaign" / "rgb_patches_cache.npz"
OUT_JSON = OUT_DIR / "track3_4_nested_cv.json"


def _compute_zncc_hull_7(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
    x_s1: torch.Tensor,
    v_normals: torch.Tensor,
    crops: torch.Tensor,
) -> np.ndarray:
    """Return [N, 7] = [zncc_depth_mm, zncc_peak_corr, zncc_sharp, hull_tip, hull_bridge, hull_slope, hull_conf]."""
    with torch.no_grad():
        zn3 = compute_epipolar_zncc_v8(crops, X_views, d_rays, vis, x_s1, v_normals)
        vh4 = compute_nasal_visual_hull_v8(crops, X_views, d_rays, vis)
        return torch.cat([zn3, vh4], dim=-1).cpu().numpy().astype(np.float64)


def _stage1_bundle(enc, fus, out_gate: OutlierMaskGateV8 | None, bdict, alpha_t, L_cot_t, rigid_t):
    with torch.no_grad():
        bX = torch.from_numpy(bdict["X"]).to(DEVICE)
        bXv = torch.from_numpy(bdict["X_views"]).to(DEVICE)
        bd = torch.from_numpy(bdict["d_rays"]).to(DEVICE)
        bvis = torch.from_numpy(bdict["vis"]).to(DEVICE)
        bm = torch.from_numpy(bdict["m_full"]).to(DEVICE)
        bloo = torch.from_numpy(bdict["m_loo"]).to(DEVICE)
        hv, ub = enc(bX)
        if out_gate is not None:
            cm, mb, vis_e, loo_e, u_e = out_gate.apply(bXv, bd, bvis, bm, bloo, ub, L_cot_t, rigid_t)
        else:
            cm = torch.ones((len(bX), bXv.shape[1]), device=DEVICE)
            mb, vis_e, loo_e, u_e = bm, bvis, bloo, ub
        xs1, _, xst, lmin, _, _ = fus(bXv, bd, vis_e, mb, loo_e, u_e, alpha_t)
        par = compute_parallax_features_v8(xs1, xst, lmin, bd, alpha_t)
        ch4 = compute_profile_and_frontal_chords_v8(bXv, bd, vis_e)
        pch = torch.cat([par, ch4], dim=-1)
        # Regional tangent reprojection residual
        dn = F.normalize(bd, dim=-1)
        I3 = torch.eye(3, device=DEVICE).view(1, 1, 3, 3)
        Pp = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
        rv = torch.einsum("bvkcd,bvkd->bvkc", Pp, xs1.unsqueeze(1) - bXv)
        ev = (vis_e * rv.norm(dim=-1)).sum(dim=1) / vis_e.sum(dim=1).clamp_min(1e-4)
        er = torch.einsum("bk,kr->br", ev, alpha_t) / alpha_t.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
        disp = compute_inter_view_disp_v8(bXv, xs1, cm)
        kap = compute_perspective_kappa_est_v8(bXv, xs1, rigid_t, cm)
        return hv, u_e, xs1, xst, pch, ch4, er, disp, kap, cm, bXv, bd, vis_e, mb


def train_stage2_v8(
    enc, fus, out_gate, btr, L_cot_t, normals_np, normals_t, ridge_mask, H_sr,
    S_ala, S_tip, alpha_t, faces_t, edges_t, rigid_t,
    k_modes=40, drop_p=0.22, shrink_tau=0.04, seed=20261226,
):
    torch.manual_seed(seed); np.random.seed(seed)
    hv, ue, xs1, _, pch, _, _, _, _, cm, _, _, _, mb = _stage1_bundle(enc, fus, out_gate, btr, alpha_t, L_cot_t, rigid_t)
    t_tgt = torch.from_numpy(btr["target"]).to(DEVICE)
    res_np = (t_tgt - xs1).cpu().numpy()
    b_reg_np = fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xs1, mb, t_tgt, faces_t, edges_t, 120)
    bp, sp = fit_zero_mean_pca_k(res_np - b_reg_np[None], k_modes)
    pm = pch.mean(0); ps = pch.std(0).clamp_min(1e-4)

    ref = CGFNetV8Refiner(
        torch.as_tensor(bp, dtype=torch.float32, device=DEVICE),
        torch.as_tensor(sp, dtype=torch.float32, device=DEVICE),
        normals_t, ridge_mask, H_sr,
        torch.from_numpy(b_reg_np).to(DEVICE), pm, ps, S_ala, S_tip,
        k_modes=k_modes, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
        drop_p=drop_p, shrink_tau=shrink_tau,
    ).to(DEVICE)

    opt = torch.optim.AdamW(ref.parameters(), lr=2.2e-3, weight_decay=3e-3)
    b_reg_t = ref.b_reg
    n = len(xs1)
    ref.train()
    for _ in range(95):
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, 64):
            ix = perm[s:s + 64]
            d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1[ix], hv[ix], ue[ix], pch[ix], alpha_null=1.0, clean_mask=cm[ix], apply_centering=False)
            d_s = d_sc.view(-1, 1, 1) * (xs1[ix] - xs1[ix].mean(dim=1, keepdim=True))
            pred = xs1[ix] + b_reg_t + d_sh + d_s
            l_rec = F.smooth_l1_loss(pred, t_tgt[ix], beta=0.12)
            l_topo = jacobian_barrier_loss(pred, xs1[ix], faces_t, edges_t)
            loss = l_rec + 0.08 * l_topo
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0); opt.step()

    ref.eval()
    with torch.no_grad():
        d_sh_tr, d_sc_tr, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=1.0, clean_mask=cm, apply_centering=False)
        ref.delta_shape_mean.copy_(d_sh_tr.mean(dim=0, keepdim=True))
        ref.delta_scale_mean.copy_(d_sc_tr.mean())
    return ref


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    rgb = np.load(RGB_CACHE, allow_pickle=False)

    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE); edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    region_idx_t = [torch.from_numpy(ix).to(DEVICE) for ix in region_indices]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    nose_idx = region_indices[3]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b, tr_c = sb("tr"), sc("tr")
    tgt_m = anatomical_metrics_batch(torch.from_numpy(tr_b["target"].astype(np.float32))).numpy() * 10.0

    # Precompute ZNCC + Visual-Hull 7-D cues once (clean + HarshLight) on RDF-232
    crops_tr_np = rgb["tr_crop"]
    m_full_tr_t = torch.from_numpy(tr_b["m_full"]).to(DEVICE)
    with torch.no_grad():
        zncc_clean_all = _compute_zncc_hull_7(
            torch.from_numpy(tr_b["X_views"]).to(DEVICE),
            torch.from_numpy(tr_b["d_rays"]).to(DEVICE),
            torch.from_numpy(tr_b["vis"]).to(DEVICE),
            m_full_tr_t,
            normals_t,
            torch.from_numpy(crops_tr_np).to(DEVICE),
        )
        hl_env = generate_v8_synthetic_ood_env("Env-HarshLight", tr_b, region_indices, seed=2026, crops=crops_tr_np)
        zncc_hl_all = _compute_zncc_hull_7(
            torch.from_numpy(hl_env["X_views"]).to(DEVICE),
            torch.from_numpy(hl_env["d_rays"]).to(DEVICE),
            torch.from_numpy(hl_env["vis"]).to(DEVICE),
            m_full_tr_t,
            normals_t,
            torch.from_numpy(hl_env["crops"]).to(DEVICE),
        )
    with torch.no_grad():
        stereo_all = compute_craniofacial_stereo_observables_v8(
            torch.from_numpy(tr_b["X_views"]).to(DEVICE),
            torch.from_numpy(tr_b["d_rays"]).to(DEVICE),
            torch.from_numpy(tr_b["vis"]).to(DEVICE),
        ).cpu().numpy()

    # 3 repeats x 5-fold Stratified/Subject GroupKFold (15 outer evaluations on RDF-232)
    raw_folds = make_v8_stratified_group_folds(tr_b["subject"], tr_b["ref_ratio"], n_splits=5, seeds=V8_CV_SEEDS)
    repeats_folds = [[] for _ in range(len(V8_CV_SEEDS))]
    for rep_i, _sd, _fi, tr_i, te_i in raw_folds:
        repeats_folds[rep_i].append((tr_i, te_i))

    rep_metrics = {
        "clean": [], "train_gap": [], "clean_a_null": [], "ood_a_null": {"Env-Selfie": [], "Env-Narrow2V": [], "Env-Canonical": [], "Env-HarshLight": []},
        "k2_whole": [], "clean_unchanged_pct": [],
        "det_lm": [], "det_rgb_clean": [], "det_rgb_hl": [],
    }
    mode_mse_accum = np.zeros(40, dtype=np.float64)

    for rep_idx, folds in enumerate(repeats_folds):
        seed_r = V8_CV_SEEDS[rep_idx]
        oof_f = np.zeros_like(tr_b["m_full"]); oof_fl = np.zeros(len(tr_b["X"])); oof_rt = np.zeros(len(tr_b["X"]))
        oof_bary = np.zeros(len(tr_b["X"])); oof_an = np.zeros(len(tr_b["X"]))
        oof_det_lm = np.zeros((len(tr_b["X"]), 5))
        oof_det_rgb = np.zeros((len(tr_b["X"]), 5))
        oof_det_hl = np.zeros((len(tr_b["X"]), 5))
        tr_rmses_f = []
        k2_w_list = []
        unch_list = []
        ood_an_f = {"Env-Selfie": [], "Env-Narrow2V": [], "Env-Canonical": [], "Env-HarshLight": []}

        for fi, (tr_bi, te_bi) in enumerate(folds):
            btr, bte = sb("tr", tr_bi), sb("tr", te_bi)
            tr_s = set(btr["subject"].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
            ctr = sc("tr", tr_ci)
            fseed = seed_r + fi * 37

            # Track 1 Champion Stage 1 (noIRLS + V-REx lambda=1.0 modal inner-CV winner)
            enc, fus = train_stage1_v8_vrex(
                btr, ctr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
                lambda_vrex=1.0, phase_a_epochs=20, phase_b_epochs=65, seed=fseed,
            )

            # Fit OutlierMaskGateV8 strictly on clean training fold
            _, u0, _, _, _, _, _, _, _, _, bXv0, bd0, _, mb0 = _stage1_bundle(enc, fus, None, btr, alpha_t, L_cot_t, rigid_t)
            dm_c, um_c, dc_c, lp_c = OutlierMaskGateV8.compute_signals(bXv0, bd0, mb0, torch.from_numpy(btr["m_loo"]).to(DEVICE), u0, L_cot_t, rigid_t)
            out_gate = OutlierMaskGateV8().fit(dm_c.cpu().numpy(), um_c.cpu().numpy(), dc_c.cpu().numpy(), lp_c.cpu().numpy())

            # Track 3 Stage 2 with spectral shrinkage + higher dropout (anti-overfit)
            ref = train_stage2_v8(
                enc, fus, out_gate, btr, L_cot_t, normals_np, normals_t, ridge_mask, H_sr,
                S_ala, S_tip, alpha_t, faces_t, edges_t, rigid_t,
                k_modes=40, drop_p=0.28, shrink_tau=0.05, seed=fseed,
            )

            # Fit coupled TestTimeRayNullspaceGateV8 strictly on inner OOD shifts of training fold
            hv_tr, ue_tr, xs1_tr, _, pch_tr, ch4_tr, er_tr, disp_tr, kap_tr, cm_tr, bXv_tr, bd_tr, vis_tr, _ = _stage1_bundle(enc, fus, out_gate, btr, alpha_t, L_cot_t, rigid_t)
            with torch.no_grad():
                _, _, _, pn_tr = ref.forward_shrunk_parts(xs1_tr, hv_tr, ue_tr, pch_tr, alpha_null=1.0, clean_mask=cm_tr)
                zf_tr = build_v8_gate_zfeat(pch_tr, er_tr, disp_tr, kap_tr, ref.p_mean, ref.p_std, cm_tr).cpu().numpy()
                mu0 = zf_tr.mean(0); zc0 = zf_tr - mu0
                cv0 = 0.55 * (zc0.T @ zc0) / max(len(zc0) - 1, 1) + 0.45 * np.diag(np.diag((zc0.T @ zc0) / max(len(zc0) - 1, 1))) + 1e-3 * np.eye(zf_tr.shape[1])
                dc_oof = np.sqrt(np.maximum(np.sum((zc0 @ np.linalg.inv(cv0)) * zc0, axis=1), 0.0))

            shift_envs = {}
            for ename in ("Env-Selfie", "Env-Narrow2V", "Env-Canonical"):
                b_env = generate_v8_synthetic_ood_env(ename, btr, region_indices, seed=fseed + 100)
                hv_e, ue_e, xs1_e, _, pch_e, _, er_e, disp_e, kap_e, cm_e, _, _, _, _ = _stage1_bundle(enc, fus, out_gate, b_env, alpha_t, L_cot_t, rigid_t)
                with torch.no_grad():
                    _, _, _, pn_e = ref.forward_shrunk_parts(xs1_e, hv_e, ue_e, pch_e, alpha_null=1.0, clean_mask=cm_e)
                    zf_e = build_v8_gate_zfeat(pch_e, er_e, disp_e, kap_e, ref.p_mean, ref.p_std, cm_e).cpu().numpy()
                shift_envs[ename] = (zf_e, disp_e.cpu().numpy(), kap_e.cpu().numpy())

            ray_gate = TestTimeRayNullspaceGateV8().fit_inner_cv(
                er_tr.cpu().numpy(), zf_tr, dc_oof, disp_tr.cpu().numpy(), kap_tr.cpu().numpy(),
                shift_envs, min_clean_conf=0.970, target_shift_conf=0.045,
            )

            # Evaluate train RMSE for generalization gap audit
            with torch.no_grad():
                an_tr = ray_gate.score_alpha_null(bXv_tr, vis_tr, torch.from_numpy(zf_tr).to(DEVICE), disp_tr, kap_tr, cm_tr)
                d_sh_tr, d_sc_tr, _, _ = ref.forward_shrunk_parts(xs1_tr, hv_tr, ue_tr, pch_tr, alpha_null=an_tr, clean_mask=cm_tr)
                ds_tr = d_sc_tr.view(-1, 1, 1) * (xs1_tr - xs1_tr.mean(dim=1, keepdim=True))
                dg_tr, _, _ = ray_gate.apply_torch(xs1_tr, ref.b_reg + d_sh_tr + ds_tr, bXv_tr, bd_tr, vis_tr, alpha_t, torch.from_numpy(zf_tr).to(DEVICE), disp_tr, kap_tr, cm_tr)
                xp_tr_t, _, _ = local_jacobian_topology_guard(xs1_tr, dg_tr, faces_t, adj_t, 0.10, 12)
                assert_zero_flips(xp_tr_t, xs1_tr, faces_t, f"v8_tr_r{rep_idx}_f{fi}")
                tr_rmses_f.append(float(torch.sqrt(((xp_tr_t - torch.from_numpy(btr["target"]).to(DEVICE)) ** 2).sum(dim=-1).mean()).item() * 10.0))

            # Fit Track 4 GCV Ridge Clinical Calibrator strictly inside training fold
            xp_tr_np = xp_tr_t.cpu().numpy()
            ro = BarycentricAnthropometricReadout().fit(xp_tr_np, btr["ref_ratio"], template, faces_np)
            cal = GcvRidgeClinicalCalibratorV8(eiv_strength=1.15).fit(xp_tr_np, btr["target"], ch4_tr.cpu().numpy(), stereo_all[tr_bi], ro, zncc_hull_tr=zncc_clean_all[tr_bi])

            # Evaluate outer held-out fold (clean)
            hv_te, ue_te, xs1_te, _, pch_te, ch4_te, er_te, disp_te, kap_te, cm_te, bXv_te, bd_te, vis_te, _ = _stage1_bundle(enc, fus, out_gate, bte, alpha_t, L_cot_t, rigid_t)
            unch_list.append(float((cm_te.sum(dim=1) == float(bXv_te.shape[1])).float().mean().item() * 100.0))
            with torch.no_grad():
                _, _, _, pn_te = ref.forward_shrunk_parts(xs1_te, hv_te, ue_te, pch_te, alpha_null=1.0, clean_mask=cm_te)
                zf_te = build_v8_gate_zfeat(pch_te, er_te, disp_te, kap_te, ref.p_mean, ref.p_std, cm_te)
                an_te = ray_gate.score_alpha_null(bXv_te, vis_te, zf_te, disp_te, kap_te, cm_te)
                d_sh_te, d_sc_te, _, _ = ref.forward_shrunk_parts(xs1_te, hv_te, ue_te, pch_te, alpha_null=an_te, clean_mask=cm_te)
                ds_te = d_sc_te.view(-1, 1, 1) * (xs1_te - xs1_te.mean(dim=1, keepdim=True))
                dg_te, _, an_out = ray_gate.apply_torch(xs1_te, ref.b_reg + d_sh_te + ds_te, bXv_te, bd_te, vis_te, alpha_t, zf_te, disp_te, kap_te, cm_te)
                xp_te_t, rt_te, fl_te = local_jacobian_topology_guard(xs1_te, dg_te, faces_t, adj_t, 0.10, 12)
                assert_zero_flips(xp_te_t, xs1_te, faces_t, f"v8_te_r{rep_idx}_f{fi}")

                # Zero-cost 2-ring geodesic mesh polish gated by alpha_null^2
                xp_te_np = xp_te_t.cpu().numpy()
                p_rgb_te = cal.predict(xp_te_np, ch4_te.cpu().numpy(), stereo_all[te_bi], ro, zncc_hull=zncc_clean_all[te_bi], has_rgb=1.0)
                m_cur = anatomical_metrics_batch(xp_te_t).cpu().numpy() * 10.0
                dm2 = np.clip(0.50 * np.stack([p_rgb_te[:, 0] - m_cur[:, 0], p_rgb_te[:, 4] - m_cur[:, 4]], axis=1) / 10.0, -0.22, 0.22).astype(np.float32)
                dm2_t = torch.from_numpy(dm2).to(DEVICE) * (an_out ** 2).unsqueeze(-1)
                x_pol = localized_2ring_newton_polish(xp_te_t, dm2_t, S_ala, S_tip, n_steps=2)
                xp_te_t, rt_te, fl_te = local_jacobian_topology_guard(xp_te_t, x_pol - xp_te_t, faces_t, adj_t, 0.10, 12)
                assert_zero_flips(xp_te_t, xs1_te, faces_t, f"v8_pol_r{rep_idx}_f{fi}")

                # PCA mode OOF MSE audit (repeat 0 only)
                if rep_idx == 0:
                    c_list, _, _, _ = ref.forward_head_coeffs(xs1_te, hv_te, ue_te, pch_te, clean_mask=cm_te)
                    c_mean = torch.stack(c_list, dim=0).mean(dim=0)  # [B, 40]
                    res_te_flat = (torch.from_numpy(bte["target"]).to(DEVICE) - xs1_te - ref.b_reg).reshape(len(te_bi), -1)
                    # Basis projection of target residual vs predicted coeff squared contribution
                    mode_mse_accum += ((c_mean.cpu().numpy() ** 2).mean(axis=0)) * (len(te_bi) / len(tr_b["X"]))

            xp_te_np = xp_te_t.cpu().numpy()
            oof_f[te_bi] = xp_te_np; oof_rt[te_bi] = rt_te.cpu().numpy(); oof_fl[te_bi] = fl_te.cpu().numpy()
            oof_an[te_bi] = an_out.cpu().numpy()
            oof_bary[te_bi] = np.abs(ro.predict_ratios(xp_te_np) / bte["ref_ratio"] - 1.0) * 100.0
            oof_det_lm[te_bi] = cal.predict(xp_te_np, ch4_te.cpu().numpy(), stereo_all[te_bi], ro, has_rgb=0.0)
            oof_det_rgb[te_bi] = cal.predict(xp_te_np, ch4_te.cpu().numpy(), stereo_all[te_bi], ro, zncc_hull=zncc_clean_all[te_bi], has_rgb=1.0)
            oof_det_hl[te_bi] = cal.predict(xp_te_np, ch4_te.cpu().numpy(), stereo_all[te_bi], ro, zncc_hull=zncc_hl_all[te_bi], has_rgb=1.0)

            # Evaluate outer OOD alpha_null (zero leakage!)
            for ename in ("Env-Selfie", "Env-Narrow2V", "Env-Canonical"):
                be = generate_v8_synthetic_ood_env(ename, bte, region_indices, seed=fseed + 500)
                hv_e, ue_e, xs1_e, _, pch_e, _, er_e, disp_e, kap_e, cm_e, bXv_e, _, vis_e, _ = _stage1_bundle(enc, fus, out_gate, be, alpha_t, L_cot_t, rigid_t)
                with torch.no_grad():
                    _, _, _, pn_e = ref.forward_shrunk_parts(xs1_e, hv_e, ue_e, pch_e, alpha_null=1.0, clean_mask=cm_e)
                    zf_e = build_v8_gate_zfeat(pch_e, er_e, disp_e, kap_e, ref.p_mean, ref.p_std, cm_e)
                    an_e = ray_gate.score_alpha_null(bXv_e, vis_e, zf_e, disp_e, kap_e, cm_e)
                ood_an_f[ename].append(float(an_e.mean().item()))

            # Synthetic k=2 view corruption check on outer fold
            bk2 = dict(bte)
            bk2["X_views"] = _synth_phone_corrupt_views(torch.from_numpy(bte["X_views"]).to(DEVICE), seed=fseed + 999, k_corrupt=2).cpu().numpy()
            hv_k, ue_k, xs1_k, _, pch_k, _, er_k, disp_k, kap_k, cm_k, bXv_k, bd_k, vis_k, _ = _stage1_bundle(enc, fus, out_gate, bk2, alpha_t, L_cot_t, rigid_t)
            with torch.no_grad():
                _, _, _, pn_k = ref.forward_shrunk_parts(xs1_k, hv_k, ue_k, pch_k, alpha_null=1.0, clean_mask=cm_k)
                zf_k = build_v8_gate_zfeat(pch_k, er_k, disp_k, kap_k, ref.p_mean, ref.p_std, cm_k)
                an_k = ray_gate.score_alpha_null(bXv_k, vis_k, zf_k, disp_k, kap_k, cm_k)
                d_sh_k, d_sc_k, _, _ = ref.forward_shrunk_parts(xs1_k, hv_k, ue_k, pch_k, alpha_null=an_k, clean_mask=cm_k)
                ds_k = d_sc_k.view(-1, 1, 1) * (xs1_k - xs1_k.mean(dim=1, keepdim=True))
                dg_k, _, _ = ray_gate.apply_torch(xs1_k, ref.b_reg + d_sh_k + ds_k, bXv_k, bd_k, vis_k, alpha_t, zf_k, disp_k, kap_k, cm_k)
                xp_k, _, _ = local_jacobian_topology_guard(xs1_k, dg_k, faces_t, adj_t, 0.10, 12)
                assert_zero_flips(xp_k, xs1_k, faces_t, f"v8_k2_r{rep_idx}_f{fi}")
                k2_w_list.append(float(torch.sqrt(((xp_k - torch.from_numpy(bte["target"]).to(DEVICE)) ** 2).sum(dim=-1).mean()).item() * 10.0))

        ev_r = evaluate(oof_f, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        ev_r["baryRefMape"] = float(oof_bary.mean())
        gap = float(ev_r["wholeRmseMm"] - np.mean(tr_rmses_f))
        rep_metrics["clean"].append(ev_r)
        rep_metrics["train_gap"].append(gap)
        rep_metrics["clean_a_null"].append(float(oof_an.mean()))
        rep_metrics["k2_whole"].append(float(np.mean(k2_w_list)))
        rep_metrics["clean_unchanged_pct"].append(float(np.mean(unch_list)))
        for ename in ("Env-Selfie", "Env-Narrow2V", "Env-Canonical"):
            rep_metrics["ood_a_null"][ename].append(float(np.mean(ood_an_f[ename])))
        for dst, arr in (("det_lm", oof_det_lm), ("det_rgb_clean", oof_det_rgb), ("det_rgb_hl", oof_det_hl)):
            rep_metrics[dst].append({
                "tipSlope": float(linregress(tgt_m[:, 4], arr[:, 4]).slope),
                "tipR": float(np.corrcoef(tgt_m[:, 4], arr[:, 4])[0, 1]),
                "tipMaeMm": float(np.mean(np.abs(arr[:, 4] - tgt_m[:, 4]))),
                "alarSlope": float(linregress(tgt_m[:, 0], arr[:, 0]).slope),
                "alarR": float(np.corrcoef(tgt_m[:, 0], arr[:, 0])[0, 1]),
            })
        print(f"[Repeat {rep_idx}] whole={ev_r['wholeRmseMm']:.3f} nose={ev_r['noseRmseMm']:.3f} tgt={ev_r['targetRatioMapePercent']:.3f}% bary={ev_r['baryRefMape']:.3f}% gap={gap:.3f}mm a_null={oof_an.mean():.3f} k2={np.mean(k2_w_list):.3f}mm unch={np.mean(unch_list):.1f}% meshTip/Alar={ev_r['tipProjSlope']:.3f}/{ev_r['alarSlope']:.3f} flips=0")

    summary = {
        "track": "Tracks 3 & 4 — 3x5 Nested GroupKFold (Blind Vault Intact)",
        "elapsedSec": round(time.time() - t0, 2),
        "peakVramMb": round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 2) if torch.cuda.is_available() else 0.0,
        "zeroExternalLeakage": True,
        "clean3x5": {
            "wholeRmseMeanMm": float(np.mean([e["wholeRmseMm"] for e in rep_metrics["clean"]])),
            "wholeRmseStdMm": float(np.std([e["wholeRmseMm"] for e in rep_metrics["clean"]])),
            "noseRmseMeanMm": float(np.mean([e["noseRmseMm"] for e in rep_metrics["clean"]])),
            "noseRmseStdMm": float(np.std([e["noseRmseMm"] for e in rep_metrics["clean"]])),
            "tgtRatioMeanPct": float(np.mean([e["targetRatioMapePercent"] for e in rep_metrics["clean"]])),
            "baryRefMeanPct": float(np.mean([e["baryRefMape"] for e in rep_metrics["clean"]])),
            "refRatioMeanPct": float(np.mean([e["refRatioMapePercent"] for e in rep_metrics["clean"]])),
            "meshTipSlopeMean": float(np.mean([e["tipProjSlope"] for e in rep_metrics["clean"]])),
            "meshAlarSlopeMean": float(np.mean([e["alarSlope"] for e in rep_metrics["clean"]])),
            "totalFlips": int(sum(e["totalTopologyFlips"] for e in rep_metrics["clean"])),
        },
        "trainOofGapMeanMm": float(np.mean(rep_metrics["train_gap"])),
        "cleanAlphaNullMean": float(np.mean(rep_metrics["clean_a_null"])),
        "oodAlphaNullMeans": {k: float(np.mean(v)) for k, v in rep_metrics["ood_a_null"].items() if v},
        "k2CorruptionWholeMeanMm": float(np.mean(rep_metrics["k2_whole"])),
        "cleanUnchangedPctMean": float(np.mean(rep_metrics["clean_unchanged_pct"])),
        "detachedCalibrator3x5": {
            name: {k: float(np.mean([x[k] for x in rep_metrics[name]])) for k in rep_metrics[name][0]}
            for name in ("det_lm", "det_rgb_clean", "det_rgb_hl")
        },
        "pcaModeEnergyTop10": [round(float(x), 6) for x in mode_mse_accum[:10]],
        "pcaModeEnergyTail10": [round(float(x), 6) for x in mode_mse_accum[-10:]],
        "lockedHyperparams": {"k_modes": 40, "drop_p": 0.28, "shrink_tau": 0.05, "lam_vrex": 1.0, "eiv_strength": 1.15, "polish_alpha": 0.50},
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {summary['elapsedSec']:.1f}s (peak VRAM {summary['peakVramMb']:.1f} MB)")
    print(json.dumps(summary["clean3x5"], indent=2))
    print("trainOofGap:", round(summary["trainOofGapMeanMm"], 3), "mm | k2:", round(summary["k2CorruptionWholeMeanMm"], 3), "mm | unch:", round(summary["cleanUnchangedPctMean"], 1), "%")
    print("oodAlphaNull:", summary["oodAlphaNullMeans"])
    print("detached:", json.dumps(summary["detachedCalibrator3x5"], indent=2))


if __name__ == "__main__":
    main()
