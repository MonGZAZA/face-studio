"""Track 2 (CGF-Net v8) — Controlled RGB vs. LM-Only & Epipolar ZNCC / Visual-Hull.

Evaluates strictly on RDF-232 via 3 x 5 StratifiedGroupKFold (15 outer evaluations)
plus ALL 4 synthetic OOD environments (Env-Selfie, Env-Narrow2V, Env-Canonical,
Env-HarshLight) and has_rgb=0 fallback:
  (a) LMOnly
  (b) LM + ZNCC + VisualHull (7 zero-parameter RGB cues from crops only)
  (c) LM + RgbMicroNetV8 (<= 1,500 params, Env-HarshLight + 35% Modality-Drop)

Enforces the Explicit Deletion Rule:
  - Delete RgbMicroNetV8 from the 3D mesh head if it fails to beat LMOnly on BOTH
    clean 3x5 outer CV AND Env-HarshLight (or degrades any synthetic OOD env).
  - Audit ZNCC + VisualHull both inside the 3D mesh head and for Track 4's detached
    clinical calibrator under clean & Env-HarshLight.

ZERO access to va_* (RDF-11), AST-Face, 3dMDLab, Multiface, Pan Shot, or Texas 3DFRD.
Output: artifacts/v8_campaign/track2_rgb.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    NASAL_DORSUM_9,
    V8_CV_SEEDS,
    BarycentricAnthropometricReadout,
    RgbMicroNetV8,
    TestTimeRayNullspaceGate,
    anatomical_metrics_batch,
    assert_zero_flips,
    build_dorsum_to_nose_interp,
    build_fiber_bundle_masks,
    compute_epipolar_zncc_v8,
    compute_harmonic_coupling_Hsr,
    compute_nasal_visual_hull_v8,
    compute_parallax_features,
    compute_profile_and_frontal_chords,
    generate_v8_synthetic_ood_env,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    make_v8_stratified_group_folds,
    perturb_crops_harshlight_torch_v8,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DEVICE, evaluate, paired_boot
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_v5_1_paper_lock import CGFNetV51Refiner, build_2ring_mask, compute_inter_view_disp
from run_cgf_v5_track5_sym_surf import normal_cosine_loss
from run_cgf_v6_track5_ray_nullspace import _synth_phone_corrupt_views

OUT_DIR = ROOT / "artifacts" / "v8_campaign"
T1_JSON = OUT_DIR / "track1_stage1.json"
RGB_CACHE = ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz"
OUT_JSON = OUT_DIR / "track2_rgb.json"


def _compute_er_disp_and_z(
    xa: torch.Tensor,
    xv: torch.Tensor,
    dr: torch.Tensor,
    vis: torch.Tensor,
    pn: torch.Tensor,
    alpha_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dn = F.normalize(dr, dim=-1)
    I3 = torch.eye(3, device=xa.device, dtype=xa.dtype).view(1, 1, 3, 3)
    P_proj = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
    diff = xa.unsqueeze(1) - xv
    r_tan = torch.einsum("bvkcd,bvkd->bvkc", P_proj, diff)
    e_v = (vis * r_tan.norm(dim=-1)).sum(dim=1) / vis.sum(dim=1).clamp_min(1e-4)
    e_r = torch.einsum("bk,kr->br", e_v, alpha_t) / alpha_t.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
    disp = compute_inter_view_disp(xv, xa)
    z_feat = torch.cat([pn, torch.log(e_r.clamp_min(1e-4)), torch.log(disp.clamp_min(1e-4)).unsqueeze(-1)], dim=-1)
    return e_r, disp, z_feat


@torch.no_grad()
def _stage1_features(
    enc,
    fus,
    b_ev: dict[str, np.ndarray],
    alpha_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tX = torch.from_numpy(b_ev["X"]).to(DEVICE)
    tXv = torch.from_numpy(b_ev["X_views"]).to(DEVICE)
    tdr = torch.from_numpy(b_ev["d_rays"]).to(DEVICE)
    tvs = torch.from_numpy(b_ev["vis"]).to(DEVICE)
    tmf = torch.from_numpy(b_ev["m_full"]).to(DEVICE)
    tml = torch.from_numpy(b_ev["m_loo"]).to(DEVICE) if b_ev.get("m_loo") is not None else None
    h, u = enc(tX)
    xa, _, xst, lmin, _, _ = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)
    par = compute_parallax_features(xa, xst, lmin, tdr, alpha_t)
    ch = compute_profile_and_frontal_chords(tXv, tdr, tvs)
    pch23 = torch.cat([par, ch], dim=-1)
    return xa, h, u, pch23, tXv, tdr, tvs, tmf


def train_stage2_with_gate(
    enc,
    fus,
    b_tr: dict[str, np.ndarray],
    crops_tr: torch.Tensor | None,
    normals_np: np.ndarray,
    normals_t: torch.Tensor,
    ridge_mask: np.ndarray,
    H_sr: np.ndarray,
    S_ala: torch.Tensor,
    S_tip: torch.Tensor,
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    edges_t: torch.Tensor,
    region_labels: np.ndarray,
    region_indices: list[np.ndarray],
    use_zero_param_rgb: bool = False,
    seed: int = 20261226,
) -> tuple[CGFNetV51Refiner, TestTimeRayNullspaceGate, np.ndarray, np.ndarray]:
    """Train Stage-2 refiner + strictly outer-train-fitted TestTimeRayNullspaceGate."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    xa_tr, h_tr, u_tr, pch23_tr, xv_tr, dr_tr, vs_tr, mf_tr = _stage1_features(enc, fus, b_tr, alpha_t)
    tgt_tr = torch.from_numpy(b_tr["target"]).to(DEVICE)
    n = len(xa_tr)

    if use_zero_param_rgb and crops_tr is not None:
        zn_cl = compute_epipolar_zncc_v8(crops_tr, xv_tr, dr_tr, vs_tr, xa_tr, normals_t)
        hu_cl = compute_nasal_visual_hull_v8(crops_tr, xv_tr, dr_tr, vs_tr)
        rgb7_cl = torch.cat([zn_cl, hu_cl], dim=-1)
        crops_hl = perturb_crops_harshlight_torch_v8(crops_tr)
        zn_hl = compute_epipolar_zncc_v8(crops_hl, xv_tr, dr_tr, vs_tr, xa_tr, normals_t)
        hu_hl = compute_nasal_visual_hull_v8(crops_hl, xv_tr, dr_tr, vs_tr)
        rgb7_hl = torch.cat([zn_hl, hu_hl], dim=-1)
        pch_tr = torch.cat([pch23_tr, rgb7_cl], dim=-1)
        rgb7_mu = rgb7_cl.mean(0)
        rgb7_sd = rgb7_cl.std(0).clamp_min(1e-4)
        extra_dim = 7
    else:
        pch_tr = pch23_tr
        rgb7_cl = rgb7_hl = rgb7_mu = rgb7_sd = None
        extra_dim = 0

    res_np = (tgt_tr - xa_tr).cpu().numpy()
    b_reg_np = fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xa_tr, mf_tr, tgt_tr, faces_t, edges_t, 120)
    bp, sp = fit_zero_mean_pca_k(res_np - b_reg_np[None], 40)
    pm = pch_tr.mean(0)
    ps = pch_tr.std(0).clamp_min(1e-4)
    in_dim = 8 * 33 + 468 * 3 + 23 + extra_dim

    ref = CGFNetV51Refiner(
        torch.from_numpy(bp), torch.from_numpy(sp), torch.from_numpy(normals_np), ridge_mask, H_sr,
        torch.from_numpy(b_reg_np), pm.cpu(), ps.cpu(), S_ala.cpu(), S_tip.cpu(),
        k_modes=40, in_dim=in_dim, n_heads=3,
    ).to(DEVICE)

    vw = torch.ones((1, 468, 1), device=DEVICE)
    vw[0, region_labels == 3, 0] = 1.8
    w_tr = torch.softmax(u_tr, dim=1)
    zr_tr = torch.einsum("bvr,bvrd->brd", w_tr, h_tr).reshape(n, -1)
    xc_tr = (xa_tr - xa_tr.mean(dim=1, keepdim=True)).reshape(n, -1)
    pn_tr = (pch_tr - pm) / ps
    pn23_tr = pn_tr[:, :23]
    xc_c = xa_tr.mean(dim=1, keepdim=True)

    for hi, hd in enumerate(ref.heads):
        torch.manual_seed(int(seed) + 100 + hi)
        opt = torch.optim.AdamW(hd.parameters(), lr=2.5e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120)
        bs_ix = torch.arange(n, device=DEVICE) if hi == 0 else torch.randint(0, n, (n,), device=DEVICE)
        hd.train()
        for _ in range(120):
            perm = bs_ix[torch.randperm(n, device=DEVICE)]
            for s in range(0, n, 64):
                ix = perm[s:s + 64]
                if use_zero_param_rgb and rgb7_cl is not None:
                    # 35% Modality-Drop + 50% Env-HarshLight augmentation on the 7 RGB cues
                    use_hl = (torch.rand(len(ix), 1, device=DEVICE) < 0.5)
                    r7 = torch.where(use_hl, rgb7_hl[ix], rgb7_cl[ix])
                    r7_n = (r7 - rgb7_mu) / rgb7_sd
                    keep_rgb = (torch.rand(len(ix), 1, device=DEVICE) > 0.35).float()
                    pn_b = torch.cat([pn23_tr[ix], r7_n * keep_rgb], dim=-1)
                else:
                    pn_b = pn_tr[ix]
                feat_b = torch.cat([zr_tr[ix], u_tr[ix].mean(dim=1), xc_tr[ix], pn_b], dim=-1)
                zc, sc, lv = hd(feat_b)
                d_sh = ref._apply_shape_geom(zc, xa_tr[ix])
                d_sc = (0.06 * torch.tanh(sc).view(-1, 1, 1)) * (xa_tr[ix] - xc_c[ix])
                pred = xa_tr[ix] + ref.b_reg + d_sh + d_sc
                err = (((pred - tgt_tr[ix]) ** 2) * vw).mean(dim=(1, 2))
                l_nll = (0.5 * torch.exp(-lv.squeeze(-1)) * err + 0.5 * lv.squeeze(-1)).mean()
                l_topo = jacobian_barrier_loss(pred, mf_tr[ix], faces_t, edges_t, 0.22, 0.04, 0.5)
                l_nc = normal_cosine_loss(pred, tgt_tr[ix], faces_t)
                loss = l_nll + 0.08 * l_topo + 0.15 * l_nc + 0.005 * ((d_sh + d_sc) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(hd.parameters(), 1.0)
                opt.step()
            sched.step()
        hd.eval()

    with torch.no_grad():
        if use_zero_param_rgb and rgb7_cl is not None:
            pch_zero = torch.cat([pch23_tr, torch.zeros_like(rgb7_cl)], dim=-1)
            d_sh_tr, ds_tr, _ = ref.forward_raw_parts(xa_tr, h_tr, u_tr, pch_cl := pch_tr)
            del pch_cl, pch_zero
        else:
            d_sh_tr, ds_tr, _ = ref.forward_raw_parts(xa_tr, h_tr, u_tr, pch_tr)
        ref.delta_shape_mean.copy_(d_sh_tr.mean(dim=0, keepdim=True))
        ref.delta_scale_mean.copy_(ds_tr.mean())

        # Fit TestTimeRayNullspaceGate strictly on outer training fold + synthetic training shifts
        e_cl, d_cl, z_cl = _compute_er_disp_and_z(xa_tr, xv_tr, dr_tr, vs_tr, pn23_tr, alpha_t)
        shift_e, shift_z, shift_d = [], [], []
        for s_env, s_seed in (("Env-Canonical", seed + 11), ("Env-Selfie", seed + 22), ("Env-Narrow2V", seed + 33)):
            b_sh = generate_v8_synthetic_ood_env(s_env, b_tr, region_indices, seed=s_seed)
            xa_s, _, _, pch_s, xv_s, dr_s, vs_s, _ = _stage1_features(enc, fus, b_sh, alpha_t)
            pn_s = (pch_s - pm[:23]) / ps[:23]
            es, ds, zs = _compute_er_disp_and_z(xa_s, xv_s, dr_s, vs_s, pn_s, alpha_t)
            shift_e.append(es); shift_z.append(zs); shift_d.append(ds)
        # k=2 synthetic phone corruption on training fold
        xv_k2 = _synth_phone_corrupt_views(xv_tr, seed=seed + 44, k_corrupt=2)
        ek2, dk2, zk2 = _compute_er_disp_and_z(xa_tr, xv_k2, dr_tr, vs_tr, pn23_tr, alpha_t)
        shift_e.append(ek2); shift_z.append(zk2); shift_d.append(dk2)

        gate = TestTimeRayNullspaceGate().fit(
            e_cl.cpu().numpy(),
            z_cl.cpu().numpy(),
            torch.cat(shift_z, dim=0).cpu().numpy(),
            d_cl.cpu().numpy(),
            torch.cat(shift_d, dim=0).cpu().numpy(),
            target_shift_conf=0.05,
            min_clean_conf=0.975,
        )

    return ref, gate, pm[:23].cpu().numpy(), ps[:23].cpu().numpy()


@torch.no_grad()
def infer_stage2_with_gate(
    enc,
    fus,
    ref: CGFNetV51Refiner,
    gate: TestTimeRayNullspaceGate,
    b_ev: dict[str, np.ndarray],
    crops_ev: torch.Tensor | None,
    normals_t: torch.Tensor,
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    use_zero_param_rgb: bool = False,
    has_rgb_val: float = 1.0,
    context: str = "infer_s2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    xa, h, u, pch23, xv, dr, vs, mf = _stage1_features(enc, fus, b_ev, alpha_t)
    bsz = len(xa)
    if use_zero_param_rgb:
        hr = torch.full((bsz,), float(has_rgb_val), device=DEVICE)
        zn = compute_epipolar_zncc_v8(crops_ev, xv, dr, vs, xa, normals_t, has_rgb=hr)
        hu = compute_nasal_visual_hull_v8(crops_ev, xv, dr, vs, has_rgb=hr)
        r7 = torch.cat([zn, hu], dim=-1)
        # When has_rgb=0, set standardized RGB features directly to 0.0 (exact neutral fallback)
        r7_n = ((r7 - ref.p_mean[:, 23:]) / ref.p_std[:, 23:]) * hr.view(bsz, 1)
        pn23 = (pch23 - ref.p_mean[:, :23]) / ref.p_std[:, :23]
        pn_full = torch.cat([pn23, r7_n], dim=-1)
        # Pass un-normalized pch equivalent so refiner's (pch - p_mean)/p_std yields pn_full
        pch_in = pn_full * ref.p_std + ref.p_mean
    else:
        pch_in = pch23
        pn23 = (pch23 - ref.p_mean[:, :23]) / ref.p_std[:, :23]

    d_sh_raw, ds_raw, _ = ref.forward_raw_parts(xa, h, u, pch_in)
    d_sh = d_sh_raw - ref.delta_shape_mean
    ds = ds_raw - ref.delta_scale_mean
    d_scale = ds.view(-1, 1, 1) * (xa - xa.mean(dim=1, keepdim=True))
    delta_s2 = ref.b_reg + d_sh + d_scale

    _, disp, z_feat = _compute_er_disp_and_z(xa, xv, dr, vs, pn23, alpha_t)
    delta_gated, _, alpha_null = gate.apply_torch(xa, delta_s2, xv, dr, vs, alpha_t, z_feat, disp)
    x_raw = xa + delta_gated
    x_safe, rt, fl = local_jacobian_topology_guard(mf, x_raw - mf, faces_t, adj_t, 0.10, 12)
    assert_zero_flips(x_safe, mf, faces_t, context=context)
    return x_safe.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy(), alpha_null.cpu().numpy(), xa, xv, dr


def _summarize_repeats(per_repeat_metrics: list[dict]) -> dict:
    keys = (
        "wholeRmseMm",
        "noseRmseMm",
        "refRatioMapePercent",
        "targetRatioMapePercent",
        "baryRefMape",
        "tipProjSlope",
        "alarSlope",
        "meanAlphaNull",
        "totalTopologyFlips",
    )
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in per_repeat_metrics]
        if k == "totalTopologyFlips":
            out[k] = int(sum(int(r[k]) for r in per_repeat_metrics))
        else:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0)), "perRepeat": vals}
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    d = np.load(CACHE_PATH, allow_pickle=False)
    rgb = np.load(RGB_CACHE, allow_pickle=False)
    assert np.array_equal(d["tr_b_subject"], rgb["tr_sids"]), "RDF-232 subject alignment mismatch"

    t1_doc = json.loads(T1_JSON.read_text(encoding="utf-8"))
    lam_by_rf = {
        (int(row["repeat"]), int(row["fold"])): float(row["selectedLambdaVREx"])
        for row in t1_doc["innerCvLambdaSelection"]["perOuterFold"]
    }

    template = d["template"]
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_np = d["L_cot"]
    L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    region_idx_t = [torch.from_numpy(ix).to(DEVICE) for ix in region_indices]
    nose_idx = region_indices[3]
    nose_idx_t = torch.from_numpy(nose_idx).to(DEVICE)
    dorsum_idx_t = torch.tensor(list(NASAL_DORSUM_9), device=DEVICE, dtype=torch.long)
    W_dors_nose_t = torch.from_numpy(build_dorsum_to_nose_interp(template, nose_idx)).to(DEVICE)  # [N_nose, 9]

    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    # Strictly RDF-232 ONLY (tr_*)
    def sb_tr(ix=None):
        ks = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"tr_b_{k}"][ix] if ix is not None else d[f"tr_b_{k}"]) for k in ks}

    def sc_tr(ix=None):
        ks = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"tr_c_{k}"][ix] if ix is not None else d[f"tr_c_{k}"]) for k in ks}

    tr_b = sb_tr()
    tr_c = sc_tr()
    tr_crops_all = rgb["tr_crop"].astype(np.float32)  # [232, 5, 48, 48]
    n_subj = len(tr_b["X"])
    n_repeats = len(V8_CV_SEEDS)

    tmp_rgb_net = RgbMicroNetV8(tok_dim=12)
    rgb_net_params = int(sum(p.numel() for p in tmp_rgb_net.parameters()))
    del tmp_rgb_net
    assert rgb_net_params <= 1500
    print(f"RgbMicroNetV8 total trainable parameters: {rgb_net_params} (<= 1,500 budget)")

    folds = make_v8_stratified_group_folds(
        tr_b["subject"], tr_b["ref_ratio"], n_splits=5, n_quantiles=5, seeds=V8_CV_SEEDS
    )

    eval_envs = ("clean", "Env-Selfie", "Env-Narrow2V", "Env-Canonical", "Env-HarshLight")
    methods = (
        "LMOnly",
        "LM_ZNCC_Hull",
        "LM_ZNCC_Hull_Fallback",
        "LM_RgbMicroNetV8",
        "LM_RgbMicroNetV8_Fallback",
    )

    oof_preds = {m: {e: np.zeros((n_repeats, n_subj, 468, 3), dtype=np.float32) for e in eval_envs} for m in methods}
    oof_flips = {m: {e: np.zeros((n_repeats, n_subj), dtype=np.int64) for e in eval_envs} for m in methods}
    oof_bary = {m: {e: np.zeros((n_repeats, n_subj), dtype=np.float32) for e in eval_envs} for m in methods}
    oof_anull = {m: {e: np.zeros((n_repeats, n_subj), dtype=np.float32) for e in eval_envs} for m in methods}

    # For zero-parameter ZNCC + Visual-Hull signal audit on repeat 0 OOF Stage 1
    zncc_hull_cl_oof = np.zeros((n_subj, 7), dtype=np.float32)
    zncc_hull_hl_oof = np.zeros((n_subj, 7), dtype=np.float32)
    s1_cl_oof = np.zeros((n_subj, 468, 3), dtype=np.float32)

    print(f"=== Track 2 (v8): 3x5 Nested CV ({len(folds)} outer folds) on RDF-232 (device={DEVICE}) ===")
    for rep_idx, seed, fold_idx, tr_bi, te_bi in folds:
        ft0 = time.time()
        lam_vr = lam_by_rf[(rep_idx, fold_idx)]
        b_tr_fold = sb_tr(tr_bi)
        b_te_fold = sb_tr(te_bi)
        tr_subjs = set(b_tr_fold["subject"].tolist())
        te_subjs = set(b_te_fold["subject"].tolist())
        assert tr_subjs.isdisjoint(te_subjs)
        c_tr_fold = sc_tr(np.flatnonzero(np.isin(tr_c["subject"], list(tr_subjs))))

        crops_tr_np = tr_crops_all[tr_bi]
        crops_te_np = tr_crops_all[te_bi]
        crops_tr_t = torch.from_numpy(crops_tr_np).to(DEVICE)

        # 1. Stage 1 (noIRLS + V-REx)
        enc, fus = train_stage1_v8_vrex(
            b_tr_fold, c_tr_fold, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=lam_vr, use_vrex=True, phase_b_epochs=90, seed=seed + fold_idx, batch_size=64,
        )

        # Pre-generate held-out synthetic OOD environments strictly from outer held-out fold
        te_envs = {
            e: generate_v8_synthetic_ood_env(
                e, b_te_fold, region_indices, seed=seed + 200 + fold_idx, crops=crops_te_np
            )
            for e in eval_envs
        }

        # Record Stage-1 + ZNCC/Hull signals on repeat 0 for detached signal audit
        if rep_idx == 0:
            with torch.no_grad():
                xa_cl, _, _, _, xv_cl, dr_cl, vs_cl, _ = _stage1_features(enc, fus, te_envs["clean"], alpha_t)
                cr_cl_t = torch.from_numpy(te_envs["clean"]["crops"]).to(DEVICE)
                zn_cl = compute_epipolar_zncc_v8(cr_cl_t, xv_cl, dr_cl, vs_cl, xa_cl, normals_t)
                hu_cl = compute_nasal_visual_hull_v8(cr_cl_t, xv_cl, dr_cl, vs_cl)
                zncc_hull_cl_oof[te_bi] = torch.cat([zn_cl, hu_cl], dim=-1).cpu().numpy()
                s1_cl_oof[te_bi] = xa_cl.cpu().numpy()

                xa_hl, _, _, _, xv_hl, dr_hl, vs_hl, _ = _stage1_features(enc, fus, te_envs["Env-HarshLight"], alpha_t)
                cr_hl_t = torch.from_numpy(te_envs["Env-HarshLight"]["crops"]).to(DEVICE)
                zn_hl = compute_epipolar_zncc_v8(cr_hl_t, xv_hl, dr_hl, vs_hl, xa_hl, normals_t)
                hu_hl = compute_nasal_visual_hull_v8(cr_hl_t, xv_hl, dr_hl, vs_hl)
                zncc_hull_hl_oof[te_bi] = torch.cat([zn_hl, hu_hl], dim=-1).cpu().numpy()

        # 2. Candidate (a): LMOnly Stage 2
        ref_lm, gate_lm, _, _ = train_stage2_with_gate(
            enc, fus, b_tr_fold, None, normals_np, normals_t, ridge_mask, H_sr,
            S_ala, S_tip, alpha_t, faces_t, edges_t, region_labels, region_indices,
            use_zero_param_rgb=False, seed=seed + fold_idx,
        )
        xp_tr_lm, _, _, _, xa_tr_s1, xv_tr_s1, dr_tr_s1 = infer_stage2_with_gate(
            enc, fus, ref_lm, gate_lm, b_tr_fold, None, normals_t, alpha_t, faces_t, adj_t,
            use_zero_param_rgb=False, context=f"tr_lm_r{rep_idx}_f{fold_idx}",
        )
        ro_lm = BarycentricAnthropometricReadout().fit(xp_tr_lm, b_tr_fold["ref_ratio"], template, faces_np)

        # 3. Candidate (b): LM + ZNCC + VisualHull (zero-param cues in Stage 2)
        ref_zh, gate_zh, _, _ = train_stage2_with_gate(
            enc, fus, b_tr_fold, crops_tr_t, normals_np, normals_t, ridge_mask, H_sr,
            S_ala, S_tip, alpha_t, faces_t, edges_t, region_labels, region_indices,
            use_zero_param_rgb=True, seed=seed + fold_idx,
        )
        xp_tr_zh, _, _, _, _, _, _ = infer_stage2_with_gate(
            enc, fus, ref_zh, gate_zh, b_tr_fold, crops_tr_t, normals_t, alpha_t, faces_t, adj_t,
            use_zero_param_rgb=True, has_rgb_val=1.0, context=f"tr_zh_r{rep_idx}_f{fold_idx}",
        )
        ro_zh = BarycentricAnthropometricReadout().fit(xp_tr_zh, b_tr_fold["ref_ratio"], template, faces_np)

        # 4. Candidate (c): LM + RgbMicroNetV8 (<= 1,500 params, Env-HarshLight + 35% Modality-Drop + wd >= 1e-2)
        torch.manual_seed(int(seed) + fold_idx * 17)
        rgb_net = RgbMicroNetV8(tok_dim=12).to(DEVICE)
        opt_r = torch.optim.AdamW(rgb_net.parameters(), lr=2.5e-3, weight_decay=2e-2)
        t_xp_tr_lm = torch.from_numpy(xp_tr_lm.astype(np.float32)).to(DEVICE)
        t_tgt_tr = torch.from_numpy(b_tr_fold["target"].astype(np.float32)).to(DEVICE)
        t_vs_tr = torch.from_numpy(b_tr_fold["vis"]).to(DEVICE)
        t_res_dors = t_tgt_tr[:, dorsum_idx_t, :] - t_xp_tr_lm[:, dorsum_idx_t, :]
        t_res_nose = t_tgt_tr[:, nose_idx_t, :] - t_xp_tr_lm[:, nose_idx_t, :]
        tip_gt_tr = anatomical_metrics_batch(t_tgt_tr)[:, 4:5] * 10.0
        tip_lm_tr = anatomical_metrics_batch(t_xp_tr_lm)[:, 4:5] * 10.0
        t_res_tip = tip_gt_tr - tip_lm_tr

        rgb_net.train()
        n_tr = len(xp_tr_lm)
        for _ in range(80):
            perm = torch.randperm(n_tr, device=DEVICE)
            for s in range(0, n_tr, 32):
                ix = perm[s:s + 32]
                cr_aug = perturb_crops_harshlight_torch_v8(crops_tr_t[ix])
                hr = (torch.rand(len(ix), device=DEVICE) > 0.35).float()
                zn_b = compute_epipolar_zncc_v8(cr_aug, xv_tr_s1[ix], dr_tr_s1[ix], t_vs_tr[ix], xa_tr_s1[ix], normals_t, has_rgb=hr)
                hu_b, hpv_b = compute_nasal_visual_hull_v8(cr_aug, xv_tr_s1[ix], dr_tr_s1[ix], t_vs_tr[ix], has_rgb=hr, return_per_view=True)
                _, tip_ov, d_dor = rgb_net(cr_aug, hpv_b, zn_b, hu_b, hr)
                d_nose = torch.einsum("nr,brc->bnc", W_dors_nose_t, d_dor)
                l_nose = F.smooth_l1_loss(d_nose, t_res_nose[ix], beta=0.12)
                l_dor = F.smooth_l1_loss(d_dor, t_res_dors[ix], beta=0.12)
                l_tip = F.smooth_l1_loss(tip_ov, t_res_tip[ix], beta=0.5)
                loss = l_nose + 0.35 * l_dor + 0.05 * l_tip
                opt_r.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(rgb_net.parameters(), 1.0)
                opt_r.step()
        rgb_net.eval()

        # Fit ro_rgb on training-fold RgbMicroNetV8 predictions
        with torch.no_grad():
            hr1 = torch.ones(n_tr, device=DEVICE)
            zn_tr1 = compute_epipolar_zncc_v8(crops_tr_t, xv_tr_s1, dr_tr_s1, t_vs_tr, xa_tr_s1, normals_t, has_rgb=hr1)
            hu_tr1, hpv_tr1 = compute_nasal_visual_hull_v8(crops_tr_t, xv_tr_s1, dr_tr_s1, t_vs_tr, has_rgb=hr1, return_per_view=True)
            _, _, d_dor_tr = rgb_net(crops_tr_t, hpv_tr1, zn_tr1, hu_tr1, hr1)
            delta_tr_r = torch.zeros_like(t_xp_tr_lm)
            delta_tr_r[:, nose_idx_t, :] = torch.einsum("nr,brc->bnc", W_dors_nose_t, d_dor_tr)
            xp_tr_rgb, _, _ = local_jacobian_topology_guard(t_xp_tr_lm, delta_tr_r, faces_t, adj_t, 0.10, 12)
            assert_zero_flips(xp_tr_rgb, t_xp_tr_lm, faces_t, context=f"tr_rgb_r{rep_idx}_f{fold_idx}")
        ro_rgb = BarycentricAnthropometricReadout().fit(xp_tr_rgb.cpu().numpy(), b_tr_fold["ref_ratio"], template, faces_np)

        # Evaluate ALL candidates across all 5 evaluation environments
        for e in eval_envs:
            b_ev = te_envs[e]
            cr_ev_t = torch.from_numpy(b_ev["crops"]).to(DEVICE)
            ctx = f"r{rep_idx}_f{fold_idx}_{e}"

            # (a) LMOnly
            xp_lm, _, fl_lm, an_lm, xa_ev, xv_ev, dr_ev = infer_stage2_with_gate(
                enc, fus, ref_lm, gate_lm, b_ev, None, normals_t, alpha_t, faces_t, adj_t,
                use_zero_param_rgb=False, context=f"LMOnly_{ctx}",
            )
            oof_preds["LMOnly"][e][rep_idx, te_bi] = xp_lm
            oof_flips["LMOnly"][e][rep_idx, te_bi] = fl_lm
            oof_anull["LMOnly"][e][rep_idx, te_bi] = an_lm
            oof_bary["LMOnly"][e][rep_idx, te_bi] = np.abs(ro_lm.predict_ratios(xp_lm) / b_ev["ref_ratio"] - 1.0) * 100.0

            # (b) LM + ZNCC + VisualHull (has_rgb=1 and has_rgb=0 fallback)
            for m_key, hr_val in (("LM_ZNCC_Hull", 1.0), ("LM_ZNCC_Hull_Fallback", 0.0)):
                xp_z, _, fl_z, an_z, _, _, _ = infer_stage2_with_gate(
                    enc, fus, ref_zh, gate_zh, b_ev, cr_ev_t if hr_val > 0.5 else None,
                    normals_t, alpha_t, faces_t, adj_t, use_zero_param_rgb=True,
                    has_rgb_val=hr_val, context=f"{m_key}_{ctx}",
                )
                oof_preds[m_key][e][rep_idx, te_bi] = xp_z
                oof_flips[m_key][e][rep_idx, te_bi] = fl_z
                oof_anull[m_key][e][rep_idx, te_bi] = an_z
                oof_bary[m_key][e][rep_idx, te_bi] = np.abs(ro_zh.predict_ratios(xp_z) / b_ev["ref_ratio"] - 1.0) * 100.0

            # (c) LM + RgbMicroNetV8 (has_rgb=1 and has_rgb=0 fallback)
            t_xp_lm = torch.from_numpy(xp_lm.astype(np.float32)).to(DEVICE)
            t_vs_ev = torch.from_numpy(b_ev["vis"]).to(DEVICE)
            t_an_t = torch.from_numpy(an_lm.astype(np.float32)).to(DEVICE).view(-1, 1, 1)
            vis_view_m = (t_vs_ev.mean(dim=-1) > 0.05).float()
            with torch.no_grad():
                for m_key, hr_val, cr_in in (
                    ("LM_RgbMicroNetV8", 1.0, cr_ev_t),
                    ("LM_RgbMicroNetV8_Fallback", 0.0, None),
                ):
                    hr_t = torch.full((len(te_bi),), hr_val, device=DEVICE)
                    zn_e = compute_epipolar_zncc_v8(cr_in, xv_ev, dr_ev, t_vs_ev, xa_ev, normals_t, has_rgb=hr_t)
                    hu_e, hpv_e = compute_nasal_visual_hull_v8(cr_in, xv_ev, dr_ev, t_vs_ev, has_rgb=hr_t, return_per_view=True)
                    _, _, d_dor_e = rgb_net(cr_in, hpv_e, zn_e, hu_e, hr_t, vis_view_mask=vis_view_m)
                    delta_e = torch.zeros_like(t_xp_lm)
                    delta_e[:, nose_idx_t, :] = torch.einsum("nr,brc->bnc", W_dors_nose_t, d_dor_e) * t_an_t
                    xp_r_t, _, fl_r_t = local_jacobian_topology_guard(t_xp_lm, delta_e, faces_t, adj_t, 0.10, 12)
                    assert_zero_flips(xp_r_t, t_xp_lm, faces_t, context=f"{m_key}_{ctx}")
                    xp_r_np = xp_r_t.cpu().numpy()
                    oof_preds[m_key][e][rep_idx, te_bi] = xp_r_np
                    oof_flips[m_key][e][rep_idx, te_bi] = fl_r_t.cpu().numpy()
                    oof_anull[m_key][e][rep_idx, te_bi] = an_lm
                    oof_bary[m_key][e][rep_idx, te_bi] = np.abs(ro_rgb.predict_ratios(xp_r_np) / b_ev["ref_ratio"] - 1.0) * 100.0

        print(f"  [rep={rep_idx} fold={fold_idx}] lam*={lam_vr:.1f} elapsed={time.time() - ft0:.1f}s")

    # Aggregate 3x5 Nested CV results
    results = {}
    ps_avg = {m: {e: {} for e in eval_envs} for m in methods}
    for m in methods:
        results[m] = {}
        for e in eval_envs:
            rep_metrics, ps_w_reps, ps_n_reps = [], [], []
            for r in range(n_repeats):
                ev = evaluate(
                    oof_preds[m][e][r], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names,
                    np.ones(n_subj), oof_flips[m][e][r],
                )
                assert ev["totalTopologyFlips"] == 0
                ps = ev["_perSubject"]
                ps_w_reps.append(ps["whole"])
                ps_n_reps.append(ps["nose"])
                mc = {k: v for k, v in ev.items() if k != "_perSubject"}
                mc["baryRefMape"] = float(oof_bary[m][e][r].mean())
                mc["meanAlphaNull"] = float(oof_anull[m][e][r].mean())
                rep_metrics.append(mc)
            ps_avg[m][e]["whole"] = np.mean(np.asarray(ps_w_reps, dtype=np.float64), axis=0)
            ps_avg[m][e]["nose"] = np.mean(np.asarray(ps_n_reps, dtype=np.float64), axis=0)
            results[m][e] = _summarize_repeats(rep_metrics)

        print(f"\n=== Track 2 Summary [{m}] (3 repeats x 5 folds, mean ± std) ===")
        for e in eval_envs:
            s = results[m][e]
            print(
                f"  {e:16s}: whole={s['wholeRmseMm']['mean']:.3f}±{s['wholeRmseMm']['std']:.3f}mm "
                f"nose={s['noseRmseMm']['mean']:.3f}±{s['noseRmseMm']['std']:.3f}mm "
                f"tgt={s['targetRatioMapePercent']['mean']:.3f}% bary={s['baryRefMape']['mean']:.3f}% "
                f"tip={s['tipProjSlope']['mean']:.3f} aNull={s['meanAlphaNull']['mean']:.3f} flips={s['totalTopologyFlips']}"
            )

    # Paired bootstrap comparisons vs LMOnly
    paired_cmp = {}
    for m in ("LM_ZNCC_Hull", "LM_RgbMicroNetV8"):
        paired_cmp[m] = {}
        for e in eval_envs:
            paired_cmp[m][e] = {
                "whole": paired_boot(ps_avg[m][e]["whole"], ps_avg["LMOnly"][e]["whole"]),
                "nose": paired_boot(ps_avg[m][e]["nose"], ps_avg["LMOnly"][e]["nose"]),
            }

    # Verify exact has_rgb=0 fallback parity for RgbMicroNetV8 (must be 0.000 mm diff from LMOnly)
    fb_max_diff_mm = float(
        max(
            np.max(np.abs(oof_preds["LM_RgbMicroNetV8_Fallback"][e] - oof_preds["LMOnly"][e])) * 10.0
            for e in eval_envs
        )
    )

    # Explicit Deletion / Promotion Decisions (require statistically significant 95% CI < 0 on BOTH clean & Env-HarshLight, plus zero OOD degradation)
    def _no_ood_degradation(cand_key: str) -> tuple[bool, dict]:
        diffs = {}
        ok = True
        for e in ("Env-Selfie", "Env-Narrow2V", "Env-Canonical", "Env-HarshLight"):
            dw = results[cand_key][e]["wholeRmseMm"]["mean"] - results["LMOnly"][e]["wholeRmseMm"]["mean"]
            dn = results[cand_key][e]["noseRmseMm"]["mean"] - results["LMOnly"][e]["noseRmseMm"]["mean"]
            dr = results[cand_key][e]["targetRatioMapePercent"]["mean"] - results["LMOnly"][e]["targetRatioMapePercent"]["mean"]
            ci_w = paired_cmp[cand_key][e]["whole"]["ci95"]
            diffs[e] = {"deltaWholeMm": float(dw), "deltaNoseMm": float(dn), "deltaTgtRatioPct": float(dr)}
            if dw > 0.02 or dn > 0.02 or dr > 0.05 or ci_w[0] > 0.002:
                ok = False
        return ok, diffs

    def _sig_better(cand_key: str, env_key: str) -> bool:
        ci_w = paired_cmp[cand_key][env_key]["whole"]["ci95"]
        ci_n = paired_cmp[cand_key][env_key]["nose"]["ci95"]
        return (ci_w[1] < -0.005) or (ci_n[1] < -0.005)

    rgb_sig_clean = _sig_better("LM_RgbMicroNetV8", "clean")
    rgb_sig_harsh = _sig_better("LM_RgbMicroNetV8", "Env-HarshLight")
    rgb_ood_ok, rgb_ood_diffs = _no_ood_degradation("LM_RgbMicroNetV8")
    rgb_beats_both = rgb_sig_clean and rgb_sig_harsh and rgb_ood_ok
    delete_rgb_micronet = not rgb_beats_both

    zh_ood_ok, zh_ood_diffs = _no_ood_degradation("LM_ZNCC_Hull")
    zh_sig_clean = _sig_better("LM_ZNCC_Hull", "clean")
    zh_sig_harsh = _sig_better("LM_ZNCC_Hull", "Env-HarshLight")
    promote_zh_to_mesh = zh_sig_clean and zh_sig_harsh and zh_ood_ok

    # Audit zero-param ZNCC + VisualHull signal correlations & detached Ridge stability for Track 4
    tgt_m = anatomical_metrics_batch(torch.from_numpy(tr_b["target"].astype(np.float32))).numpy() * 10.0
    s1_m = anatomical_metrics_batch(torch.from_numpy(s1_cl_oof.astype(np.float32))).numpy() * 10.0
    tip_gt = tgt_m[:, 4]
    tip_err = tip_gt - s1_m[:, 4]
    cue_names = (
        "zncc_depth_mm",
        "zncc_peak_corr",
        "zncc_sharpness",
        "hull_tip_overhang",
        "hull_bridge_overhang",
        "hull_dorsal_profile_slope",
        "hull_conf",
    )
    cue_audit = {}
    for ci, cname in enumerate(cue_names):
        vc = zncc_hull_cl_oof[:, ci]
        vh = zncc_hull_hl_oof[:, ci]
        cue_audit[cname] = {
            "cleanMean": float(np.mean(vc)),
            "cleanStd": float(np.std(vc)),
            "pearsonTipProjClean": float(np.corrcoef(vc, tip_gt)[0, 1]) if np.std(vc) > 1e-8 else 0.0,
            "pearsonTipErrClean": float(np.corrcoef(vc, tip_err)[0, 1]) if np.std(vc) > 1e-8 else 0.0,
            "pearsonTipProjHarshLight": float(np.corrcoef(vh, tip_gt)[0, 1]) if np.std(vh) > 1e-8 else 0.0,
            "pearsonTipErrHarshLight": float(np.corrcoef(vh, tip_err)[0, 1]) if np.std(vh) > 1e-8 else 0.0,
            "cleanVsHarshLightR": float(np.corrcoef(vc, vh)[0, 1]) if (np.std(vc) > 1e-8 and np.std(vh) > 1e-8) else 0.0,
        }

    # Detached OOF tip_proj Ridge test (repeat 0 LMOnly mesh features vs + ZNCC/Hull cues)
    lm_oof_r0 = oof_preds["LMOnly"]["clean"][0]
    lm_m5 = anatomical_metrics_batch(torch.from_numpy(lm_oof_r0.astype(np.float32))).numpy() * 10.0
    folds_r0 = [f for f in folds if f[0] == 0]
    det_pred_lm = np.zeros(n_subj, dtype=np.float64)
    det_pred_rgb_cl = np.zeros(n_subj, dtype=np.float64)
    det_pred_rgb_hl = np.zeros(n_subj, dtype=np.float64)
    for _, _, _, tr_bi, te_bi in folds_r0:
        x_tr_b = lm_m5[tr_bi]
        mu0, sd0 = x_tr_b.mean(0), np.maximum(x_tr_b.std(0), 1e-4)
        xn0 = (x_tr_b - mu0) / sd0
        y0 = tip_gt[tr_bi] - tip_gt[tr_bi].mean()
        w0 = np.linalg.solve(xn0.T @ xn0 + 8.0 * np.eye(xn0.shape[1]), xn0.T @ y0)
        det_pred_lm[te_bi] = ((lm_m5[te_bi] - mu0) / sd0) @ w0 + tip_gt[tr_bi].mean()

        # Augment with zero-param ZNCC + VisualHull (5 cues: zncc_depth, zncc_peak, hull_tip, hull_bridge, hull_slope)
        sel = [0, 1, 3, 4, 5]
        x_tr_r = np.concatenate([lm_m5[tr_bi], zncc_hull_cl_oof[tr_bi][:, sel]], axis=1)
        mu1, sd1 = x_tr_r.mean(0), np.maximum(x_tr_r.std(0), 1e-4)
        xn1 = (x_tr_r - mu1) / sd1
        w1 = np.linalg.solve(xn1.T @ xn1 + 12.0 * np.eye(xn1.shape[1]), xn1.T @ y0)
        x_te_cl = np.concatenate([lm_m5[te_bi], zncc_hull_cl_oof[te_bi][:, sel]], axis=1)
        x_te_hl = np.concatenate([lm_m5[te_bi], zncc_hull_hl_oof[te_bi][:, sel]], axis=1)
        det_pred_rgb_cl[te_bi] = ((x_te_cl - mu1) / sd1) @ w1 + tip_gt[tr_bi].mean()
        det_pred_rgb_hl[te_bi] = ((x_te_hl - mu1) / sd1) @ w1 + tip_gt[tr_bi].mean()

    detached_audit = {
        "lmOnlyTipMaeMm": float(np.mean(np.abs(det_pred_lm - tip_gt))),
        "lmOnlyTipPearsonR": float(np.corrcoef(det_pred_lm, tip_gt)[0, 1]),
        "znccHullCleanTipMaeMm": float(np.mean(np.abs(det_pred_rgb_cl - tip_gt))),
        "znccHullCleanTipPearsonR": float(np.corrcoef(det_pred_rgb_cl, tip_gt)[0, 1]),
        "znccHullHarshLightTipMaeMm": float(np.mean(np.abs(det_pred_rgb_hl - tip_gt))),
        "znccHullHarshLightTipPearsonR": float(np.corrcoef(det_pred_rgb_hl, tip_gt)[0, 1]),
    }

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    total_flips = sum(results[m][e]["totalTopologyFlips"] for m in methods for e in eval_envs)

    decisions = {
        "RgbMicroNetV8Params": rgb_net_params,
        "RgbMicroNetV8Decision": "DELETE" if delete_rgb_micronet else "PROMOTE",
        "RgbMicroNetV8Reason": {
            "sigBeatsClean95CI": bool(rgb_sig_clean),
            "sigBeatsHarshLight95CI": bool(rgb_sig_harsh),
            "oodNonDegradation": bool(rgb_ood_ok),
            "oodDiffsVsLMOnly": rgb_ood_diffs,
        },
        "ZnccHullMeshHeadDecision": "PROMOTE" if promote_zh_to_mesh else "REJECT_FROM_3D_MESH_HEAD",
        "ZnccHullMeshHeadOodDiffs": zh_ood_diffs,
        "ZnccHullDetachedTrack4Decision": (
            "RETAIN_FOR_TRACK4_DETACHED_CALIBRATOR"
            if detached_audit["znccHullCleanTipMaeMm"] <= detached_audit["lmOnlyTipMaeMm"] + 0.02
            and detached_audit["znccHullHarshLightTipMaeMm"] <= detached_audit["lmOnlyTipMaeMm"] + 0.05
            else "DROP"
        ),
        "hasRgbZeroFallbackMaxDiffMm": fb_max_diff_mm,
        "totalFlipsAllEvaluations": int(total_flips),
        "peakVramMb": round(peak_vram_mb, 2),
        "zeroExternalLeakage": True,
    }

    report = {
        "track": "Track 2 (CGF-Net v8) — Controlled RGB vs. LM-Only & Epipolar ZNCC / Visual-Hull",
        "protocol": {
            "dataset": "RDF-232 (tr_* only; va_* and all external cohorts untouched)",
            "outerCV": "3 repeats x 5-fold StratifiedGroupKFold",
            "seeds": list(V8_CV_SEEDS),
            "environments": list(eval_envs),
            "rgbMicroNetParams": rgb_net_params,
        },
        "methods": results,
        "pairedBootstrapVsLMOnly": paired_cmp,
        "zeroParamCueAudit": cue_audit,
        "detachedTipCalibratorAudit": detached_audit,
        "decisions": decisions,
        "runtimeSeconds": round(float(time.time() - t0), 2),
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {report['runtimeSeconds']:.1f}s (peak VRAM {peak_vram_mb:.1f} MB, flips={total_flips})")
    print("Decisions:", json.dumps(decisions, indent=2))
    print("Detached Tip Audit:", json.dumps(detached_audit, indent=2))


if __name__ == "__main__":
    main()
