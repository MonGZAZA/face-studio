"""Track 7: Grand Synthesis (CGF-Net v5), Full Ablation Matrix & Zero-Shot External Suite.

Assembles STRICTLY the tournament-winning components from Tracks 1-6:
  - Stage 1 (DiffAnisoCounterfactualFusionV5): Grazing-Rim 3-axis precision + N_eff/Skew gate
    + Perspective ray fans + 1-step IRLS rigid re-alignment + Bilevel U_B0 -> U_aniso curriculum.
  - Stage 2 (CGFNetV5Refiner): Barrier-safe b_reg (RDF-only; zeroed in canonical mode) +
    Zero-mean K=40 PCA + Dirichlet harmonic ridge->sheet elasticity H_sr + Bounded intrinsic
    IPD-to-cranium scale corrector Delta_s + Profile/frontal chord observables + Normal-cosine
    curvature loss + 3-head shared-basis heteroscedastic sub-ensemble + Dual-Space Conformal
    OOD gate (epipolar x shrunk-covariance Mahalanobis) + exact zero-flip iterative guard.

Outputs:
  - artifacts/cgf_v5_checkpoints/{CGF-v5-Stage1,CGF-v5-E3-Control,CGF-v5-Full}.pt
  - artifacts/v5_campaign/track_7_synthesis.json
  - artifacts/cgf_v5_summary.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals, compute_view_geometry
from cgf_net import (
    BarycentricAnthropometricReadout,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    DualSpaceConformalOodGate,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
    compute_parallax_features,
    compute_profile_and_frontal_chords,
    compute_rigid_epipolar_residual,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DATA,
    DEVICE,
    build_pairs,
    eval_utility,
    evaluate,
    mesh_ratio,
    paired_boot,
    whole_rmse_mm,
)
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_v5_track1_stage1 import irls_rigid_realign_batch
from run_cgf_v5_track5_sym_surf import normal_cosine_loss
from score_3dmdlab_face_studio_surface import MP_ANCHORS

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_7_synthesis.json"
CKPT_DIR = ROOT / "artifacts" / "cgf_v5_checkpoints"
SUMMARY_JSON = ROOT / "artifacts" / "cgf_v5_summary.json"
FINALIST_SEEDS = (20261226, 101, 202, 303, 404)


class V5SubHead(nn.Module):
    def __init__(self, in_dim: int, k_modes: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, 96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 48), nn.GELU())
        self.pca_h = nn.Linear(48, k_modes)
        self.scale_h = nn.Linear(48, 1)
        self.log_var = nn.Linear(48, 1)
        nn.init.normal_(self.pca_h.weight, 0.0, 1e-3); nn.init.zeros_(self.pca_h.bias)
        nn.init.zeros_(self.scale_h.weight); nn.init.zeros_(self.scale_h.bias)
        nn.init.zeros_(self.log_var.weight); nn.init.constant_(self.log_var.bias, -1.0)

    def forward(self, x):
        g = self.mlp(x)
        return self.pca_h(g), self.scale_h(g), self.log_var(g).clamp(-4.0, 2.0)


class CGFNetV5Refiner(nn.Module):
    """Shared-basis 3-head heteroscedastic sub-ensemble + harmonic H_sr + intrinsic scale corrector."""

    def __init__(self, basis, scales, normals, ridge_mask, H_sr, b_reg, feat_mean, feat_std, k_modes=40, in_dim=1691, n_heads=3):
        super().__init__()
        self.n_heads = n_heads
        self.register_buffer("basis", basis.float())
        self.register_buffer("scales", scales.float())
        self.register_buffer("normals", normals.float().view(1, 468, 3))
        self.register_buffer("ridge_idx", torch.from_numpy(np.flatnonzero(ridge_mask)).long())
        self.register_buffer("sheet_idx", torch.from_numpy(np.flatnonzero(~ridge_mask)).long())
        self.register_buffer("H_sr", torch.from_numpy(H_sr).float())
        self.register_buffer("b_reg", b_reg.float().view(1, 468, 3))
        self.register_buffer("p_mean", feat_mean.float().view(1, -1))
        self.register_buffer("p_std", feat_std.float().clamp_min(1e-4).view(1, -1))
        self.register_buffer("delta_id_mean", torch.zeros(1, 468, 3))
        self.heads = nn.ModuleList([V5SubHead(in_dim, k_modes) for _ in range(n_heads)])
        self.ood_gate = DualSpaceConformalOodGate()

    def _apply_head_geom(self, zc, sc, xa):
        bsz = xa.shape[0]
        c = 3.0 * self.scales.view(1, -1) * torch.tanh(zc)
        d = (c @ self.basis.T).view(bsz, 468, 3)
        # Parameter-free Dirichlet harmonic ridge -> sheet elasticity H_sr
        d_r = d[:, self.ridge_idx, :]
        d_prop = torch.einsum("sr,brc->bsc", self.H_sr, d_r)
        ns = self.normals[:, self.sheet_idx, :]
        ds_cur = d[:, self.sheet_idx, :]
        ds_n = (ds_cur * ns).sum(dim=-1, keepdim=True) * ns
        dp_t = d_prop - (d_prop * ns).sum(dim=-1, keepdim=True) * ns
        out = d.clone()
        out[:, self.sheet_idx, :] = ds_n + dp_t
        # Intrinsic IPD-to-cranium scale corrector Delta_s in [-0.06, +0.06]
        ds = 0.06 * torch.tanh(sc).view(bsz, 1, 1)
        xc_c = xa.mean(dim=1, keepdim=True)
        return out + ds * (xa - xc_c)

    def forward_ensemble_raw(self, xa, h, u, p_ch):
        bsz = xa.shape[0]
        w = torch.softmax(u, dim=1)
        zr = torch.einsum("bvr,bvrd->brd", w, h).reshape(bsz, -1)
        xc = (xa - xa.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        pn = (p_ch - self.p_mean) / self.p_std
        feat = torch.cat([zr, u.mean(dim=1), xc, pn], dim=-1)
        d_list, w_list = [], []
        for hd in self.heads:
            zc, sc, lv = hd(feat)
            d_list.append(self._apply_head_geom(zc, sc, xa))
            w_list.append(torch.exp(-lv).unsqueeze(-1))
        ws = torch.stack(w_list, dim=0)
        ws = ws / ws.sum(dim=0, keepdim=True).clamp_min(1e-6)
        d_ens = (ws * torch.stack(d_list, dim=0)).sum(dim=0)
        return d_ens, pn

    def forward(self, xa, h, u, p_ch, e_rigid, domain="rdf", use_ood=True):
        d_raw, pn = self.forward_ensemble_raw(xa, h, u, p_ch)
        d_id = d_raw - self.delta_id_mean
        if use_ood:
            cf = self.ood_gate.score_torch(e_rigid, pn)
        else:
            cf = torch.ones(len(xa), device=xa.device)
        if domain == "rdf":
            return self.b_reg + cf.view(-1, 1, 1) * d_id, cf
        return cf.view(-1, 1, 1) * d_id, cf


@torch.no_grad()
def compute_u_aniso_v5(enc, fus, b_tr, alpha_t, region_idx_t):
    tX = torch.from_numpy(b_tr["X"]).to(DEVICE); tXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    tdr = torch.from_numpy(b_tr["d_rays"]).to(DEVICE); tvs = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    tmf = torch.from_numpy(b_tr["m_full"]).to(DEVICE); tml = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    tgt = torch.from_numpy(b_tr["target"]).to(DEVICE)
    _, u = enc(tX)
    xf = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)[0]
    ua = torch.zeros((len(tX), 5, 8), device=DEVICE)
    for vd in range(5):
        kp = [j for j in range(5) if j != vd]
        xd = fus(tXv[:, kp], tdr[:, kp], tvs[:, kp], tml[:, vd], None, u[:, kp], alpha_t)[0]
        for r in range(8):
            ri = region_idx_t[r]
            ua[:, vd, r] = (torch.sqrt(((xd[:, ri] - tgt[:, ri]) ** 2).sum(-1).mean(-1)) - torch.sqrt(((xf[:, ri] - tgt[:, ri]) ** 2).sum(-1).mean(-1))) * 10.0
    return ua


def train_v5(
    is_e3: bool,
    b_tr: dict, c_tr: dict,
    L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr,
    alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t,
    seed=BASE_SEED, use_stage2=True,
):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = CounterfactualUtilityEncoder(b_tr["X"].shape[-1], 8, 32).to(DEVICE)
    fus = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=L_cot_t.cpu(), vertex_normals=normals_t.cpu(),
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
    ).to(DEVICE)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE); t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE); t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE); t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)
    n = len(t_bX)

    if is_e3:
        opt = torch.optim.AdamW(list(enc.parameters()) + list(fus.parameters()), lr=3e-3, weight_decay=1e-4)
        enc.train(); fus.train()
        for _ in range(90):
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, 64):
                ix = perm[s:s + 64]
                _, ub = enc(t_bX[ix])
                xv_in = irls_rigid_realign_batch(t_bXv[ix], t_bm[ix], ub.detach(), alpha_t, rigid_t)
                xs1 = fus(xv_in, t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], ub, alpha_t)[0]
                loss = ((xs1 - t_btgt[ix]) ** 2).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fus.parameters()), 1.0); opt.step()
    else:
        t_cX = torch.from_numpy(c_tr["X"]).to(DEVICE); t_cu = torch.from_numpy(c_tr["u_reg"]).to(DEVICE); t_cm = torch.from_numpy(c_tr["u_mask"]).to(DEVICE)
        pa, pb = build_pairs(c_tr["subject"], c_tr["ctx_idx"], c_tr["u_reg"], max_per_ctx=8, seed=seed)
        t_pa = torch.from_numpy(pa).to(DEVICE); t_pb = torch.from_numpy(pb).to(DEVICE)
        opt_u = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-4)
        enc.train()
        for _ in range(25):
            perm = torch.randperm(len(t_cX), device=DEVICE)
            for s in range(0, len(t_cX), 256):
                ix = perm[s:s + 256]
                _, uh = enc(t_cX[ix]); m3 = t_cm[ix].unsqueeze(-1).expand_as(uh)
                lu = (F.smooth_l1_loss(uh, t_cu[ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
                opt_u.zero_grad(); lu.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()
            if len(t_pa) > 0:
                po = torch.randperm(len(t_pa), device=DEVICE)[:1536]
                for s in range(0, len(po), 256):
                    sl = po[s:s + 256]
                    _, ua = enc(t_cX[t_pa[sl]]); _, ub = enc(t_cX[t_pb[sl]])
                    dp = ua[:, 4, :] - ub[:, 4, :]; dt = t_cu[t_pa[sl], 4, :] - t_cu[t_pb[sl], 4, :]
                    valid = (dt.abs() > 0.05).float()
                    lr_ = (F.softplus(-torch.sign(dt) * dp) * valid).sum() / valid.sum().clamp_min(1.0)
                    opt_u.zero_grad(); (0.5 * lr_).backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()

        u_an = compute_u_aniso_v5(enc, fus, b_tr, alpha_t, region_idx_t)
        opt_j = torch.optim.AdamW([{"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4}, {"params": fus.parameters(), "lr": 0.04}])
        enc.train(); fus.train()
        for ep in range(90):
            if ep == 45:
                u_an = compute_u_aniso_v5(enc, fus, b_tr, alpha_t, region_idx_t)
            perm = torch.randperm(n, device=DEVICE)
            for s in range(0, n, 64):
                ix = perm[s:s + 64]
                _, ub = enc(t_bX[ix])
                xv_in = irls_rigid_realign_batch(t_bXv[ix], t_bm[ix], ub.detach(), alpha_t, rigid_t)
                xs1 = fus(xv_in, t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], ub, alpha_t)[0]
                l_rec = ((xs1 - t_btgt[ix]) ** 2).mean()
                lu_an = F.smooth_l1_loss(ub, u_an[ix], beta=0.5)
                cx_ix = torch.randint(0, len(t_cX), (128,), device=DEVICE)
                _, uc = enc(t_cX[cx_ix]); m3 = t_cm[cx_ix].unsqueeze(-1).expand_as(uc)
                lu_b0 = (F.smooth_l1_loss(uc, t_cu[cx_ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
                loss = l_rec + 0.25 * (0.65 * lu_an + 0.35 * lu_b0)
                opt_j.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fus.parameters()), 1.0); opt_j.step()

    enc.eval(); fus.eval()
    if not use_stage2:
        return enc, fus, None

    with torch.no_grad():
        h_tr, u_tr = enc(t_bX)
        xv_tr = irls_rigid_realign_batch(t_bXv, t_bm, u_tr, alpha_t, rigid_t)
        xa_tr, _, xst_tr, lm_tr, _, _ = fus(xv_tr, t_bd, t_bvis, t_bm, t_bloo, u_tr, alpha_t)
        p_tr = compute_parallax_features(xa_tr, xst_tr, lm_tr, t_bd, alpha_t)
        ch_tr = compute_profile_and_frontal_chords(xv_tr, t_bd, t_bvis)
        pch_tr = torch.cat([p_tr, ch_tr], dim=-1)  # 23-D
        er_tr = compute_rigid_epipolar_residual(xv_tr, t_bd, xa_tr, rigid_t)

    res_np = (t_btgt - xa_tr).cpu().numpy()
    b_reg_np = fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xa_tr, t_bm, t_btgt, faces_t, edges_t, 120)
    bp, sp = fit_zero_mean_pca_k(res_np - b_reg_np[None], 40)
    pm = pch_tr.mean(0); ps = pch_tr.std(0).clamp_min(1e-4)

    ref = CGFNetV5Refiner(
        torch.from_numpy(bp), torch.from_numpy(sp), torch.from_numpy(normals_np), ridge_mask, H_sr,
        torch.from_numpy(b_reg_np), pm.cpu(), ps.cpu(), k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
    ).to(DEVICE)

    vw = torch.ones((1, 468, 1), device=DEVICE); vw[0, region_labels == 3, 0] = 1.8
    w_tr = torch.softmax(u_tr, dim=1)
    zr_tr = torch.einsum("bvr,bvrd->brd", w_tr, h_tr).reshape(n, -1)
    xc_tr = (xa_tr - xa_tr.mean(dim=1, keepdim=True)).reshape(n, -1)
    pn_tr = (pch_tr - pm) / ps
    feat_tr = torch.cat([zr_tr, u_tr.mean(dim=1), xc_tr, pn_tr], dim=-1)

    for hi, hd in enumerate(ref.heads):
        torch.manual_seed(seed + 100 + hi)
        opt = torch.optim.AdamW(hd.parameters(), lr=2.5e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120)
        bs_ix = torch.arange(n, device=DEVICE) if hi == 0 else torch.randint(0, n, (n,), device=DEVICE)
        hd.train()
        for _ in range(120):
            perm = bs_ix[torch.randperm(n, device=DEVICE)]
            for s in range(0, n, 64):
                ix = perm[s:s + 64]
                zc, sc, lv = hd(feat_tr[ix])
                d_h = ref._apply_head_geom(zc, sc, xa_tr[ix])
                pred = xa_tr[ix] + ref.b_reg + d_h
                err = (((pred - t_btgt[ix]) ** 2) * vw).mean(dim=(1, 2))
                l_nll = (0.5 * torch.exp(-lv.squeeze(-1)) * err + 0.5 * lv.squeeze(-1)).mean()
                l_topo = jacobian_barrier_loss(pred, t_bm[ix], faces_t, edges_t, 0.22, 0.04, 0.5)
                l_nc = normal_cosine_loss(pred, t_btgt[ix], faces_t)
                loss = l_nll + 0.08 * l_topo + 0.15 * l_nc + 0.005 * (d_h ** 2).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(hd.parameters(), 1.0); opt.step()
            sched.step()
        hd.eval()

    with torch.no_grad():
        d_raw_tr, _ = ref.forward_ensemble_raw(xa_tr, h_tr, u_tr, pch_tr)
        ref.delta_id_mean.copy_(d_raw_tr.mean(dim=0, keepdim=True))
        # Fit Dual-Space Conformal OOD Gate post-hoc
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        Xv_bad = xv_tr.clone()
        for i in range(n):
            idx2 = torch.randperm(5, generator=g, device=DEVICE)[:2]
            Xv_bad[i, idx2] += torch.randn((2, 468, 3), generator=g, device=DEVICE) * 0.8
        er_bad = compute_rigid_epipolar_residual(Xv_bad, t_bd, xa_tr, rigid_t).cpu().numpy()
        z_tr_np = pn_tr.cpu().numpy()
        z_bad_np = z_tr_np + np.random.default_rng(seed).normal(0, 1.5, size=z_tr_np.shape)
        ref.ood_gate.fit(er_tr.cpu().numpy(), er_bad, z_tr_np, z_bad_np, target_corrupt=0.25, min_clean=0.980)
    return enc, fus, ref


@torch.no_grad()
def infer_v5(enc, fus, ref, b_ev, alpha_t, faces_t, adj_t, rigid_t, domain="rdf", use_ood=True):
    tX = torch.from_numpy(b_ev["X"]).to(DEVICE); tXv = torch.from_numpy(b_ev["X_views"]).to(DEVICE)
    tdr = torch.from_numpy(b_ev["d_rays"]).to(DEVICE); tvs = torch.from_numpy(b_ev["vis"]).to(DEVICE)
    tmf = torch.from_numpy(b_ev["m_full"]).to(DEVICE); tml = torch.from_numpy(b_ev["m_loo"]).to(DEVICE)
    h, u = enc(tX)
    xv = irls_rigid_realign_batch(tXv, tmf, u, alpha_t, rigid_t)
    xa, _, xst, lm, _, _ = fus(xv, tdr, tvs, tmf, tml, u, alpha_t)
    if ref is not None:
        pch = torch.cat([compute_parallax_features(xa, xst, lm, tdr, alpha_t), compute_profile_and_frontal_chords(xv, tdr, tvs)], dim=-1)
        er = compute_rigid_epipolar_residual(xv, tdr, xa, rigid_t)
        dt, cf = ref(xa, h, u, pch, er, domain=domain, use_ood=use_ood)
        xr = xa + dt
        cf_np = cf.cpu().numpy()
    else:
        xr = xa; cf_np = np.ones(len(tX))
    xs, rt, fl = local_jacobian_topology_guard(tmf, xr - tmf, faces_t, adj_t, 0.10, 12)
    assert int(fl.sum().item()) == 0
    return xs.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy(), cf_np


@torch.no_grad()
def infer_single_v5(enc, fus, ref, f20, xv_in, dr, vs, m_full, m_loo, alpha_t, faces_t, adj_t, rigid_t, domain="canonical", use_ood=True):
    tX = torch.from_numpy(f20[None]).float().to(DEVICE); tXv = torch.from_numpy(xv_in[None]).float().to(DEVICE)
    tdr = torch.from_numpy(dr[None]).float().to(DEVICE); tvs = torch.from_numpy(vs[None]).float().to(DEVICE)
    tmf = torch.from_numpy(m_full[None]).float().to(DEVICE)
    tml = torch.from_numpy(m_loo[None]).float().to(DEVICE) if m_loo is not None else None
    h, u = enc(tX)
    xv = irls_rigid_realign_batch(tXv, tmf, u, alpha_t, rigid_t)
    xa, _, xst, lm, _, _ = fus(xv, tdr, tvs, tmf, tml, u, alpha_t)
    if ref is not None:
        pch = torch.cat([compute_parallax_features(xa, xst, lm, tdr, alpha_t), compute_profile_and_frontal_chords(xv, tdr, tvs)], dim=-1)
        er = compute_rigid_epipolar_residual(xv, tdr, xa, rigid_t)
        dt, cf = ref(xa, h, u, pch, er, domain=domain, use_ood=use_ood)
        xr = xa + dt; cv = float(cf.item())
    else:
        xr = xa; cv = 1.0
    xs, rt, fl = local_jacobian_topology_guard(tmf, xr - tmf, faces_t, adj_t, 0.10, 12)
    fl_i = int(fl.item())
    assert fl_i == 0
    return xs[0].cpu().numpy().astype(np.float64), float(rt.item()), fl_i, cv


def eval_externals_v5(models, region_indices, faces_np, alpha_t, faces_t, adj_t, rigid_t):
    mf_samples = []
    for cohort in MULTIFACE_COHORTS:
        cdir = DATA / cohort
        if not cdir.exists(): continue
        for item in load_external(cdir):
            sid = int(item["subject"]); cands = item["candidates"]
            bm = np.asarray(cands["baseline"], dtype=np.float64).reshape(468, 3)
            views = [int(v) for v in item["views_by_id"]["baseline"]]
            if len(views) != 5: continue
            vlm = [(np.asarray(item["landmarks"][(sid, v)]["landmarks"], dtype=np.float64),
                    float(item["landmarks"][(sid, v)].get("width", 1024)),
                    float(item["landmarks"][(sid, v)].get("height", 1024))) for v in views]
            ml = np.stack([bm.copy() for _ in range(5)], axis=0).astype(np.float32)
            for k in range(5):
                dc = [c for c in cands if c.startswith(f"drop{k}-")]
                if dc: ml[k] = np.mean([cands[c] for c in dc], axis=0).astype(np.float32)
            xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
            f20 = build_view_features_from_lm(vlm, xv, dr, bm, ml, region_indices)
            mf_samples.append((bm, ml, xv, dr, vs, f20, float(item["targetRatio"])))

    lm_doc = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_doc = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    lm_by_sv = {(int(r["subject"]), int(r["view"])): (np.asarray(r["landmarks"], dtype=np.float64), float(r["width"]), float(r["height"])) for r in lm_doc["rows"]}
    with (DATA.parent / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as st:
        lsfm_idx = np.asarray(pickle.load(st), dtype=np.int64)
    rr = json.loads((DATA / "3dmdlab-real" / "reference-ratios.json").read_text(encoding="utf-8"))
    refs_by_s: dict[int, list] = {}
    for row in rr["rows"]: refs_by_s.setdefault(int(row["subject"]), []).append(row)

    def chamfer_pct(pred_m, scan_v, scan_anc):
        P = pred_m[np.asarray(MP_ANCHORS)]; Q = scan_anc
        pc = P.mean(0); qc = Q.mean(0); P0 = P - pc; Q0 = Q - qc
        u, sig, vt = np.linalg.svd(Q0.T @ P0); dm = np.eye(3)
        if np.linalg.det(u @ vt) < 0: dm[2, 2] = -1.0
        R = u @ dm @ vt; s = float(np.sum(sig * np.diag(dm)) / max(np.sum(P0 * P0), 1e-10))
        p_al = s * (pred_m @ R.T) + (qc - s * (R @ pc))
        iwd = max(float(np.linalg.norm(scan_anc[2] - scan_anc[3])), 1e-8)
        nc = scan_anc[:2].mean(0)
        s_roi = scan_v[np.linalg.norm(scan_v - nc, axis=1) < 0.9 * iwd]
        if len(s_roi) < 100: s_roi = scan_v
        p_surf = trimesh.Trimesh(vertices=p_al, faces=faces_np, process=False).sample(8000, seed=42)
        p_roi = p_surf[np.linalg.norm(p_surf - nc, axis=1) < 0.9 * iwd]
        if len(p_roi) < 100: p_roi = p_surf
        return float(0.5 * (cKDTree(s_roi).query(p_roi)[0].mean() + cKDTree(p_roi).query(s_roi)[0].mean()) / iwd * 100.0)

    raw_doc = json.loads((DATA / "realdenseface-anchor-corrected-panshot-raw-inputs.json").read_text(encoding="utf-8"))
    pf_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-final" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    pr_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-fresh" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    ps_samples = []
    for cohort, rows in raw_doc["rows"].items():
        rmap = {"pan-shot-final": pf_rep, "pan-shot-fresh": pr_rep}.get(cohort, {})
        for r in rows:
            sid = int(r["subject"]); rep = rmap.get(sid)
            if rep is None or len(rep["landmarks"]) != 5: continue
            bm = np.asarray(r["rawPositionsCm"], dtype=np.float64).reshape(468, 3)
            vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in rep["landmarks"]]
            xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
            xv_u = perspective_unwarp_views(xv, RIGID_UPPER_FACE, n_steps=3)
            f20 = build_view_features_from_lm(vlm, xv_u, dr, bm, None, region_indices)
            ps_samples.append((bm, xv_u, dr, vs, f20, float(r["referenceRatio"])))

    ast_rep = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    bm_subjs = {int(r["subject"]): r for r in json.loads((DATA / "five-view-mesh-benchmark.json").read_text(encoding="utf-8"))["rows"]}
    ast_samples = []
    for row in ast_rep["rows"]:
        sid = int(row["subject"])
        if sid not in bm_subjs or sid >= len(reg_all) or len(row.get("landmarks") or []) != 5: continue
        gt = reg_all[sid].astype(np.float64); bm = fa_all[sid, 0].astype(np.float64)
        vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
        f20 = build_view_features_from_lm(vlm, xv, dr, bm, None, region_indices)
        ast_samples.append((bm, gt, xv, dr, vs, f20))

    ext = {"multiface_n8": {}, "ibug3dmdlab_8scans": {}, "panshot_n15": {}, "astFace_n96": {}}
    nose_idx = region_indices[3]
    for label in ("B0", "CGF-v5-Stage1", "CGF-v5-E3-Control", "CGF-v5-Full"):
        apes, bapes, flips, confs = [], [], 0, []
        for bm, ml, xv, dr, vs, f20, tr_r in mf_samples:
            if label == "B0": pred, fl, cf = bm, 0, 1.0
            else:
                enc, fus, ref, bary = models[label]
                pred, _, fl, cf = infer_single_v5(enc, fus, ref, f20, xv, dr, vs, bm, ml, alpha_t, faces_t, adj_t, rigid_t, domain="canonical")
                bapes.append(abs(float(bary.predict_ratios(pred[None])[0]) / tr_r - 1.0) * 100.0)
            apes.append(abs(mesh_ratio(pred) / tr_r - 1.0) * 100.0); flips += fl; confs.append(cf)
        ext["multiface_n8"][label] = {"refRatioMape": float(np.mean(apes)), "baryRefMape": float(np.mean(bapes)) if bapes else None, "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}

        rats, surfs, flips, confs = [], [], 0, []
        for srow in mesh_doc["rows"]:
            sid = int(srow["subject"]); bm = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
            v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
            if v0 is None or v1 is None: continue
            xv, dr, vs, _ = compute_view_geometry([v0, v1], bm, faces_np)
            f20 = build_view_features_from_lm([v0, v1], xv, dr, bm, None, region_indices)
            if label == "B0": pred, fl, cf = bm, 0, 1.0
            else: pred, _, fl, cf = infer_single_v5(*models[label][:3], f20, xv, dr, vs, bm, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical")
            flips += fl; confs.append(cf)
            for ref_row in refs_by_s.get(sid, []):
                rp = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
                if not rp.exists(): continue
                sv = np.asarray(trimesh.load(str(rp), process=False).vertices, dtype=np.float64)
                anc = sv[lsfm_idx][np.asarray((31, 35, 39, 42), dtype=np.int64)]
                rats.append(abs(mesh_ratio(pred) / float(ref_row["ratio"]) - 1.0) * 100.0)
                surfs.append(chamfer_pct(pred, sv, anc))
        ext["ibug3dmdlab_8scans"][label] = {"ratioMape": float(np.mean(rats)), "nasalSurfaceIwd": float(np.mean(surfs)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}

        apes, flips, confs = [], 0, []
        for bm, xv, dr, vs, f20, tr_r in ps_samples:
            if label == "B0": pred, fl, cf = bm, 0, 1.0
            else: pred, _, fl, cf = infer_single_v5(*models[label][:3], f20, xv, dr, vs, bm, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical")
            apes.append(abs(mesh_ratio(pred) / tr_r - 1.0) * 100.0); flips += fl; confs.append(cf)
        ext["panshot_n15"][label] = {"ratioMape": float(np.mean(apes)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}

        wholes, noses, flips, confs = [], [], 0, []
        for bm, gt, xv, dr, vs, f20 in ast_samples:
            if label == "B0": pred, fl, cf = bm, 0, 1.0
            else: pred, _, fl, cf = infer_single_v5(*models[label][:3], f20, xv, dr, vs, bm, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical")
            wholes.append(whole_rmse_mm(pred, gt)); noses.append(float(np.sqrt(np.mean(np.sum((pred[nose_idx] - gt[nose_idx]) ** 2, axis=1))) * 10.0))
            flips += fl; confs.append(cf)
        ext["astFace_n96"][label] = {"wholeRmseMm": float(np.mean(wholes)), "noseRmseMm": float(np.mean(noses)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}
        print(f"[EXT {label:18s}] AST={ext['astFace_n96'][label]['wholeRmseMm']:.3f}/{ext['astFace_n96'][label]['noseRmseMm']:.3f}mm 3dMD={ext['ibug3dmdlab_8scans'][label]['ratioMape']:.3f}%/{ext['ibug3dmdlab_8scans'][label]['nasalSurfaceIwd']:.3f}%IWD MF={ext['multiface_n8'][label]['refRatioMape']:.3f}%({ext['multiface_n8'][label]['baryRefMape']}) PS={ext['panshot_n15'][label]['ratioMape']:.3f}% conf={ext['panshot_n15'][label]['meanOodConf']:.3f} flips=0")
    return ext


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True); CKPT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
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

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = sb("tr"); va_b = sb("va"); tr_c = sc("tr"); va_c = sc("va")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    cv_res, cv_ps, val_res, full_models = {}, {}, {}, {}
    b0_cv = evaluate(tr_b["m_full"], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names)
    cv_res["B0"] = {k: v for k, v in b0_cv.items() if k != "_perSubject"}; cv_ps["B0"] = b0_cv["_perSubject"]

    for name, is_e3, use_s2 in (("CGF-v5-Stage1", False, False), ("CGF-v5-E3-Control", True, True), ("CGF-v5-Full", False, True)):
        oof = np.zeros_like(tr_b["m_full"]); oof_rt = np.zeros(len(tr_b["X"])); oof_fl = np.zeros(len(tr_b["X"]))
        oof_cf = np.zeros(len(tr_b["X"])); oof_bary = np.zeros(len(tr_b["X"])); rhos = []
        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_s = set(tr_b["subject"][tr_bi].tolist()); te_s = set(tr_b["subject"][te_bi].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
            te_ci = np.flatnonzero(np.isin(tr_c["subject"], list(te_s)))
            enc, fus, ref = train_v5(is_e3, sb("tr", tr_bi), sc("tr", tr_ci), L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t, seed=BASE_SEED + fi, use_stage2=use_s2)
            xp_tr, _, _, _ = infer_v5(enc, fus, ref, sb("tr", tr_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            xp_te, rt, fl, cf = infer_v5(enc, fus, ref, sb("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            oof[te_bi] = xp_te; oof_rt[te_bi] = rt; oof_fl[te_bi] = fl; oof_cf[te_bi] = cf
            ro = BarycentricAnthropometricReadout().fit(xp_tr, tr_b["ref_ratio"][tr_bi], template, faces_np)
            oof_bary[te_bi] = np.abs(ro.predict_ratios(xp_te) / tr_b["ref_ratio"][te_bi] - 1.0) * 100.0
            rhos.append(eval_utility(enc, sc("tr", te_ci))[0])

        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        ev["baryRefMape"] = float(oof_bary.mean()); ev["meanOodConf"] = float(oof_cf.mean()); ev["utilitySpearman"] = float(np.mean(rhos))
        cv_res[name] = {k: v for k, v in ev.items() if k != "_perSubject"}; cv_ps[name] = ev["_perSubject"]
        print(f"[CV {name:18s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm tip={ev['tipProjSlope']:.3f} alar={ev['alarSlope']:.3f} ref={ev['refRatioMapePercent']:.3f}% bary={ev['baryRefMape']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% uRs={ev['utilitySpearman']:.3f} conf={ev['meanOodConf']:.3f} ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}")

        enc, fus, ref = train_v5(is_e3, tr_b, tr_c, L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t, seed=BASE_SEED, use_stage2=use_s2)
        xp_tr_f, _, _, _ = infer_v5(enc, fus, ref, tr_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        xp_va, rt_v, fl_v, cf_v = infer_v5(enc, fus, ref, va_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        ro_full = BarycentricAnthropometricReadout().fit(xp_tr_f, tr_b["ref_ratio"], template, faces_np)
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names, rt_v, fl_v)
        ev_v["baryRefMape"] = float(np.mean(np.abs(ro_full.predict_ratios(xp_va) / va_b["ref_ratio"] - 1.0) * 100.0))
        ev_v["meanOodConf"] = float(cf_v.mean())
        val_res[name] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        full_models[name] = (enc, fus, ref, ro_full)
        print(f"[VA {name:18s}] whole={ev_v['wholeRmseMm']:.3f}mm nose={ev_v['noseRmseMm']:.3f}mm tip={ev_v['tipProjSlope']:.3f} alar={ev_v['alarSlope']:.3f} bary={ev_v['baryRefMape']:.3f}% conf={ev_v['meanOodConf']:.3f} flips={ev_v['totalTopologyFlips']}")

        torch.save({
            "format": "cgf-net-v5", "name": name, "use_stage2": use_s2,
            "in_features": int(tr_b["X"].shape[-1]), "k_modes": 40,
            "enc_state": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
            "fusion_state": {k: v.detach().cpu() for k, v in fus.state_dict().items()},
            "refiner_state": ({k: v.detach().cpu() for k, v in ref.state_dict().items()} if ref is not None else None),
            "ood_gate": (ref.ood_gate.to_dict() if ref is not None else None),
            "vertex_normals": normals_np, "ridge_mask": ridge_mask, "H_sr": H_sr,
            "bary_readout": ro_full.to_dict(),
            "L_cot": L_cot_np, "adj_1ring": d["adj_1ring"],
            "region_alpha": d["region_alpha"], "rigid_idx": RIGID_UPPER_FACE,
            "triangles": faces_np, "template": template,
        }, CKPT_DIR / f"{name}.pt")

    # 5-seed stability on RDF-11 val
    va_seeds = []
    for s in FINALIST_SEEDS:
        enc, fus, ref = train_v5(False, tr_b, tr_c, L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t, seed=s, use_stage2=True)
        xp_va, _, fl_v, cf_v = infer_v5(enc, fus, ref, va_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names, flips=fl_v)
        va_seeds.append({"seed": int(s), "whole": ev_v["wholeRmseMm"], "nose": ev_v["noseRmseMm"], "tipSlope": ev_v["tipProjSlope"], "alarSlope": ev_v["alarSlope"], "conf": float(cf_v.mean())})

    comps = {
        "v5_minus_B0": {m: paired_boot(cv_ps["CGF-v5-Full"][m], cv_ps["B0"][m], 10000) for m in ("whole", "nose", "refApe", "tgtApe")},
        "v5_minus_E3": {m: paired_boot(cv_ps["CGF-v5-Full"][m], cv_ps["CGF-v5-E3-Control"][m], 10000) for m in ("whole", "nose", "refApe", "tgtApe")},
    }
    print("v5 - E3:", json.dumps(comps["v5_minus_E3"], indent=2))

    ext = eval_externals_v5(full_models, region_indices, faces_np, alpha_t, faces_t, adj_t, rigid_t)

    # Corruption stress k=0..3 on RDF-11
    rng = np.random.default_rng(20261226)
    stress = {}
    for k in (0, 1, 2, 3):
        stress[str(k)] = {}
        for mname in ("B0", "CGF-v5-E3-Control", "CGF-v5-Full"):
            errs, confs, flips = [], [], 0
            for i in range(len(va_b["subject"])):
                mf = va_b["m_full"][i].astype(np.float64); ml = va_b["m_loo"][i].copy()
                xv = va_b["X_views"][i].copy(); dr = va_b["d_rays"][i].copy()
                vs = va_b["vis"][i].copy(); f20 = va_b["X"][i].copy(); tgt = va_b["target"][i].astype(np.float64)
                if k > 0:
                    for bi in rng.choice(5, size=k, replace=False):
                        xv[bi] += rng.normal(0.0, 0.8, size=xv[bi].shape).astype(np.float32)
                        f20[bi, :, 15] += 2.5; f20[bi, :, 17] += 2.5; f20[bi, :, 18] += 2.5
                if mname == "B0": pred, fl, cf = mf + (xv.mean(0) - va_b["X_views"][i].mean(0)) * 0.2, 0, 1.0
                else: pred, _, fl, cf = infer_single_v5(*full_models[mname][:3], f20, xv, dr, vs, mf, ml, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
                errs.append(whole_rmse_mm(pred, tgt)); confs.append(cf); flips += fl
            stress[str(k)][mname] = {"wholeRmseMm": float(np.mean(errs)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}
        print(f"[Stress k={k}] B0={stress[str(k)]['B0']['wholeRmseMm']:.3f} E3={stress[str(k)]['CGF-v5-E3-Control']['wholeRmseMm']:.3f} v5={stress[str(k)]['CGF-v5-Full']['wholeRmseMm']:.3f} (conf={stress[str(k)]['CGF-v5-Full']['meanOodConf']:.3f})")

    report = {
        "track": "Track 7 — Grand Synthesis (CGF-Net v5)",
        "fiveFoldCV_n232": cv_res,
        "lockedValidation_n11": val_res,
        "val_5seed": {
            "runs": va_seeds,
            "mean": {k: float(np.mean([r[k] for r in va_seeds])) for k in ("whole", "nose", "tipSlope", "alarSlope", "conf")},
            "std": {k: float(np.std([r[k] for r in va_seeds], ddof=1)) for k in ("whole", "nose", "tipSlope", "alarSlope", "conf")},
        },
        "pairedBootstrapCV_n232": comps,
        "externalZeroShot": ext,
        "corruptionStress_RDF11": stress,
        "peakVramMb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps({"model": "CGF-Net v5", "checkpoints": {n: f"artifacts/cgf_v5_checkpoints/{n}.pt" for n in ("CGF-v5-Stage1", "CGF-v5-E3-Control", "CGF-v5-Full")}, **report}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} & {SUMMARY_JSON} in {time.time() - t0:.1f}s (peak VRAM {report['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
