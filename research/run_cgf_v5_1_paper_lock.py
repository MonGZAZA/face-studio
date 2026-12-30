"""CGF-Net v5.1 Paper-Lock Patch: Dual-Space OOD v5.1 + Quadratic Scale Gating
+ Localized 2-Ring Geodesic Newton Polish + Detached Clinical Slope Calibrator.

Strict invariants:
  - ZERO external leakage: all OOD thresholds, Mahalanobis covariances, scale gates,
    2-ring polish heads, and detached clinical calibrators fit strictly on RDF training folds.
  - Exact 0 triangle flips asserted on every mesh across all splits, seeds, cohorts, and stress.
  - Separate reporting of refRatio, detached baryRef, and mapped-468 tgtRatio MAPE.
  - Separate reporting of Mesh-Direct Slopes and Detached-Readout Slopes.

Outputs:
  - artifacts/cgf_v5_1_checkpoints/{CGF-v5.1-Stage1,CGF-v5.1-E3-Control,CGF-v5.1-Full}.pt
  - artifacts/v5_campaign/v5_1_paper_lock.json
  - artifacts/cgf_v5_1_summary.json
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
from scipy.stats import linregress
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals, compute_view_geometry
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_EYE_IN_L,
    LM_EYE_IN_R,
    LM_EYE_OUT_L,
    LM_EYE_OUT_R,
    LM_NASION,
    LM_SUBNASALE,
    LM_TIP,
    BarycentricAnthropometricReadout,
    ConformalOodGate,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    anatomical_metrics_batch,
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
    eval_utility,
    evaluate,
    mesh_ratio,
    paired_boot,
    whole_rmse_mm,
)
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_v5_grand_synthesis import V5SubHead, compute_u_aniso_v5
from run_cgf_v5_track1_stage1 import irls_rigid_realign_batch
from run_cgf_v5_track5_sym_surf import normal_cosine_loss
from score_3dmdlab_face_studio_surface import MP_ANCHORS

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "v5_1_paper_lock.json"
CKPT_DIR = ROOT / "artifacts" / "cgf_v5_1_checkpoints"
SUMMARY_JSON = ROOT / "artifacts" / "cgf_v5_1_summary.json"
FINALIST_SEEDS = (20261226, 101, 202, 303, 404)


def compute_inter_view_disp(X_views: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
    """Mean per-view Euclidean dispersion across all 468 vertices relative to x_ref [B]."""
    return torch.norm(X_views - x_ref.unsqueeze(1), dim=-1).mean(dim=(1, 2))


def build_2ring_mask(seed_verts: list[int], faces: np.ndarray, n_verts: int = 468) -> np.ndarray:
    """Return 2-ring geodesic vertex mask (bool) around seed_verts."""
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


def compute_m2_and_jacobian(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute [B, 2] = (alar_w, tip_proj) and exact analytical Jacobian [B, 2, 1404]."""
    bsz = x.shape[0]
    diff_a = x[:, LM_ALA_R] - x[:, LM_ALA_L]
    alar = diff_a.norm(dim=-1)
    ua = diff_a / alar.unsqueeze(-1).clamp_min(1e-6)

    v1 = x[:, LM_EYE_OUT_R] - x[:, LM_EYE_OUT_L]
    in_mid = 0.5 * (x[:, LM_EYE_IN_L] + x[:, LM_EYE_IN_R])
    out_mid = 0.5 * (x[:, LM_EYE_OUT_L] + x[:, LM_EYE_OUT_R])
    n = torch.cross(v1, in_mid - out_mid, dim=-1)
    n_hat = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    signed = ((x[:, LM_TIP] - in_mid) * n_hat).sum(dim=-1)
    tip = signed.abs()
    sgn = torch.where(signed >= 0, torch.ones_like(signed), -torch.ones_like(signed)).unsqueeze(-1)
    gt = sgn * n_hat

    J = torch.zeros((bsz, 2, 468, 3), device=x.device, dtype=x.dtype)
    J[:, 0, LM_ALA_R, :] = ua
    J[:, 0, LM_ALA_L, :] = -ua
    J[:, 1, LM_TIP, :] = gt
    return torch.stack([alar, tip], dim=-1), J.reshape(bsz, 2, 1404)


def localized_2ring_newton_polish(
    x_init: torch.Tensor,
    delta_m2: torch.Tensor,
    S_ala: torch.Tensor,
    S_tip: torch.Tensor,
    n_steps: int = 2,
) -> torch.Tensor:
    """Apply bounded delta_m2 [B, 2] strictly inside 2-ring neighborhoods of LM_ALA and LM_TIP."""
    x = x_init
    bsz = x.shape[0]
    m0, _ = compute_m2_and_jacobian(x_init)
    m_tgt = m0 + delta_m2
    for _ in range(n_steps):
        m_cur, J = compute_m2_and_jacobian(x)
        err = (m_tgt - m_cur).unsqueeze(-1)  # [B, 2, 1]
        Jv = J.view(bsz, 2, 468, 3)
        # Apply separate localized smoothers per measurement row
        s0 = torch.einsum("ij,bjc->bic", S_ala, Jv[:, 0]).reshape(bsz, 1, 1404)
        s1 = torch.einsum("ij,bjc->bic", S_tip, Jv[:, 1]).reshape(bsz, 1, 1404)
        SJt = torch.cat([s0, s1], dim=1).transpose(1, 2)  # [B, 1404, 2]
        JSJt = torch.bmm(J, SJt) + 1e-6 * torch.eye(2, device=x.device, dtype=x.dtype).unsqueeze(0)
        coeff = torch.linalg.solve(JSJt, err)  # [B, 2, 1]
        step = torch.bmm(SJt, coeff).squeeze(-1).view(bsz, 468, 3)
        x = x + step
    return x


class DualSpaceOodV51:
    """25-D Dual-Space Conformal OOD Gate calibrated strictly on RDF training folds (target_corrupt=0.12)."""

    def __init__(self):
        self.e_q95 = 0.2; self.e_iqr = 0.05; self.e_gamma = 0.0
        self.f_mu: np.ndarray | None = None
        self.f_prec: np.ndarray | None = None
        self.f_q95 = 3.0; self.f_iqr = 1.0; self.f_gamma = 0.0

    def fit(self, e_clean: np.ndarray, e_corrupt: np.ndarray, z_clean: np.ndarray, z_corrupt: np.ndarray,
            target_corrupt: float = 0.12, min_clean: float = 0.985):
        eg = ConformalOodGate().fit(e_clean, e_corrupt, target_corrupt_conf=target_corrupt, min_clean_conf=max(min_clean, 0.992))
        self.e_q95, self.e_iqr, self.e_gamma = eg.q95, eg.iqr, eg.gamma_ood
        self.f_mu = z_clean.mean(axis=0).astype(np.float64)
        zc = z_clean - self.f_mu[None]
        cov = (zc.T @ zc) / max(len(zc) - 1, 1)
        cov_s = 0.70 * cov + 0.30 * np.diag(np.diag(cov)) + 1e-3 * np.eye(cov.shape[0])
        self.f_prec = np.linalg.inv(cov_s)
        dc = np.sqrt(np.maximum(np.sum((zc @ self.f_prec) * zc, axis=1), 0.0))
        zk = z_corrupt - self.f_mu[None]
        dk = np.sqrt(np.maximum(np.sum((zk @ self.f_prec) * zk, axis=1), 0.0))
        fg = ConformalOodGate().fit(dc, dk, target_corrupt_conf=target_corrupt, min_clean_conf=max(min_clean, 0.992))
        self.f_q95, self.f_iqr, self.f_gamma = fg.q95, fg.iqr, fg.gamma_ood
        return self

    def score_torch(self, e_rigid: torch.Tensor, z25: torch.Tensor) -> torch.Tensor:
        ze = F.relu((e_rigid - self.e_q95) / (self.e_iqr + 1e-6))
        ce = torch.exp(-self.e_gamma * (ze ** 2)).clamp(0.05, 1.0)
        if self.f_mu is None or self.f_prec is None or self.f_gamma <= 0.0:
            return ce
        mu = torch.from_numpy(self.f_mu.astype(np.float32)).to(z25.device)
        prec = torch.from_numpy(self.f_prec.astype(np.float32)).to(z25.device)
        zf = z25 - mu.unsqueeze(0)
        df = torch.sqrt(((zf @ prec) * zf).sum(dim=-1).clamp_min(0.0))
        zd = F.relu((df - self.f_q95) / (self.f_iqr + 1e-6))
        cf = torch.exp(-self.f_gamma * (zd ** 2)).clamp(0.08, 1.0)
        return (ce * cf).clamp(0.05, 1.0)

    def to_dict(self) -> dict:
        return {
            "e_q95": self.e_q95, "e_iqr": self.e_iqr, "e_gamma": self.e_gamma,
            "f_mu": self.f_mu.tolist() if self.f_mu is not None else None,
            "f_prec": self.f_prec.tolist() if self.f_prec is not None else None,
            "f_q95": self.f_q95, "f_iqr": self.f_iqr, "f_gamma": self.f_gamma,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DualSpaceOodV51":
        g = cls()
        g.e_q95 = float(d["e_q95"]); g.e_iqr = float(d["e_iqr"]); g.e_gamma = float(d["e_gamma"])
        g.f_mu = np.asarray(d["f_mu"], dtype=np.float64) if d.get("f_mu") is not None else None
        g.f_prec = np.asarray(d["f_prec"], dtype=np.float64) if d.get("f_prec") is not None else None
        g.f_q95 = float(d["f_q95"]); g.f_iqr = float(d["f_iqr"]); g.f_gamma = float(d["f_gamma"])
        return g


class CGFNetV51Refiner(nn.Module):
    """Shared-basis 3-head ensemble with separated d_shape / d_scale (quadratic c_conf^2 scale gating),
    25-D Dual-Space Conformal OOD v5.1, and optional localized 2-ring geodesic Newton polish.
    """

    def __init__(self, basis, scales, normals, ridge_mask, H_sr, b_reg, feat_mean, feat_std, S_ala, S_tip, k_modes=40, in_dim=1691, n_heads=3):
        super().__init__()
        self.register_buffer("basis", basis.float())
        self.register_buffer("scales", scales.float())
        self.register_buffer("normals", normals.float().view(1, 468, 3))
        self.register_buffer("ridge_idx", torch.from_numpy(np.flatnonzero(ridge_mask)).long())
        self.register_buffer("sheet_idx", torch.from_numpy(np.flatnonzero(~ridge_mask)).long())
        self.register_buffer("H_sr", torch.from_numpy(H_sr).float())
        self.register_buffer("b_reg", b_reg.float().view(1, 468, 3))
        self.register_buffer("p_mean", feat_mean.float().view(1, -1))
        self.register_buffer("p_std", feat_std.float().clamp_min(1e-4).view(1, -1))
        self.register_buffer("delta_shape_mean", torch.zeros(1, 468, 3))
        self.register_buffer("delta_scale_mean", torch.tensor(0.0))
        self.register_buffer("S_ala", S_ala.float())
        self.register_buffer("S_tip", S_tip.float())
        # Linear ridge polish weights for delta_m2 = [alar_w, tip_proj] in cm
        self.register_buffer("polish_W", torch.zeros(5, 2))
        self.register_buffer("polish_b", torch.zeros(2))
        self.register_buffer("polish_mu", torch.zeros(5))
        self.register_buffer("polish_sd", torch.ones(5))
        self.heads = nn.ModuleList([V5SubHead(in_dim, k_modes) for _ in range(n_heads)])
        self.ood_gate = DualSpaceOodV51()

    def _apply_shape_geom(self, zc, xa):
        bsz = xa.shape[0]
        c = 3.0 * self.scales.view(1, -1) * torch.tanh(zc)
        d = (c @ self.basis.T).view(bsz, 468, 3)
        d_r = d[:, self.ridge_idx, :]
        d_prop = torch.einsum("sr,brc->bsc", self.H_sr, d_r)
        ns = self.normals[:, self.sheet_idx, :]
        ds_cur = d[:, self.sheet_idx, :]
        ds_n = (ds_cur * ns).sum(dim=-1, keepdim=True) * ns
        dp_t = d_prop - (d_prop * ns).sum(dim=-1, keepdim=True) * ns
        out = d.clone()
        out[:, self.sheet_idx, :] = ds_n + dp_t
        return out

    def forward_raw_parts(self, xa, h, u, p_ch):
        bsz = xa.shape[0]
        w = torch.softmax(u, dim=1)
        zr = torch.einsum("bvr,bvrd->brd", w, h).reshape(bsz, -1)
        xc = (xa - xa.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        pn = (p_ch - self.p_mean) / self.p_std
        feat = torch.cat([zr, u.mean(dim=1), xc, pn], dim=-1)
        d_list, s_list, w_list = [], [], []
        for hd in self.heads:
            zc, sc, lv = hd(feat)
            d_list.append(self._apply_shape_geom(zc, xa))
            s_list.append(0.06 * torch.tanh(sc).squeeze(-1))
            w_list.append(torch.exp(-lv).unsqueeze(-1))
        ws = torch.stack(w_list, dim=0)
        ws = ws / ws.sum(dim=0, keepdim=True).clamp_min(1e-6)
        d_shape = (ws * torch.stack(d_list, dim=0)).sum(dim=0)
        d_s = (ws.squeeze(-1).squeeze(-1) * torch.stack(s_list, dim=0)).sum(dim=0)
        return d_shape, d_s, pn

    def forward(self, xa, h, u, p_ch, e_rigid, inter_disp, domain="rdf", use_ood=True, alpha_deatt=0.0):
        d_shape_raw, ds_raw, pn = self.forward_raw_parts(xa, h, u, p_ch)
        d_shape = d_shape_raw - self.delta_shape_mean
        ds = ds_raw - self.delta_scale_mean
        xc_c = xa.mean(dim=1, keepdim=True)
        d_scale = ds.view(-1, 1, 1) * (xa - xc_c)

        z25 = torch.cat([pn, torch.log(e_rigid + 1e-4).unsqueeze(-1), torch.log(inter_disp + 1e-4).unsqueeze(-1)], dim=-1)
        cf = self.ood_gate.score_torch(e_rigid, z25) if use_ood else torch.ones(len(xa), device=xa.device)

        if domain == "rdf":
            x_out = xa + self.b_reg + cf.view(-1, 1, 1) * d_shape + (cf ** 2).view(-1, 1, 1) * d_scale
        else:
            x_out = xa + cf.view(-1, 1, 1) * d_shape + (cf ** 2).view(-1, 1, 1) * d_scale

        if alpha_deatt > 0.0:
            m2, _ = compute_m2_and_jacobian(x_out)
            # p_ch[:, 19]=prof_obs, p_ch[:, 20]=fr_alar_icd, p_ch[:, 13]=lmin_nose
            pf = torch.cat([m2, p_ch[:, 19:21], p_ch[:, 13:14]], dim=-1)
            pfn = (pf - self.polish_mu.unsqueeze(0)) / self.polish_sd.unsqueeze(0)
            dm2 = (pfn @ self.polish_W + self.polish_b.unsqueeze(0)).clamp(-0.22, 0.22)
            dm2_eff = dm2 * ((cf ** 2) * alpha_deatt).unsqueeze(-1)
            x_out = localized_2ring_newton_polish(x_out, dm2_eff, self.S_ala, self.S_tip, n_steps=2)
        return x_out, cf


class DetachedClinicalCalibrator:
    """Fold-disjoint detached ridge + RMA linear calibrator (0.000 mm surface penalty)."""

    def __init__(self, ridge: float = 10.0):
        self.ridge = ridge
        self.mu_x: np.ndarray | None = None
        self.sd_x: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.rma_s: np.ndarray | None = None
        self.rma_o: np.ndarray | None = None

    @staticmethod
    def _features(meshes: np.ndarray, chords: np.ndarray, bary: BarycentricAnthropometricReadout) -> np.ndarray:
        t = torch.from_numpy(meshes.astype(np.float32))
        m5 = anatomical_metrics_batch(t).numpy() * 10.0  # mm
        br = bary.predict_ratios(meshes)[:, None]
        return np.concatenate([m5, br, chords[:, :2].astype(np.float64)], axis=1)  # [N, 8]

    def fit(self, meshes_tr: np.ndarray, tgt_tr: np.ndarray, chords_tr: np.ndarray, bary: BarycentricAnthropometricReadout):
        X = self._features(meshes_tr, chords_tr, bary)
        mt = anatomical_metrics_batch(torch.from_numpy(tgt_tr.astype(np.float32))).numpy() * 10.0  # [N, 5] mm
        self.mu_x = X.mean(0); self.sd_x = np.maximum(X.std(0), 1e-4)
        Xn = (X - self.mu_x) / self.sd_x
        self.b = mt.mean(0)
        Y = mt - self.b
        self.W = np.linalg.solve(Xn.T @ Xn + self.ridge * np.eye(Xn.shape[1]), Xn.T @ Y)
        pred_lin = Xn @ self.W + self.b
        # Mild RMA de-attenuation factor (sqrt(var_y / var_pred))
        self.rma_s = np.clip(mt.std(0) / np.maximum(pred_lin.std(0), 1e-4), 1.0, 1.35)
        self.rma_o = self.b * (1.0 - self.rma_s)
        return self

    def predict(self, meshes: np.ndarray, chords: np.ndarray, bary: BarycentricAnthropometricReadout) -> np.ndarray:
        X = self._features(meshes, chords, bary)
        Xn = (X - self.mu_x) / self.sd_x
        pred = Xn @ self.W + self.b
        return pred * self.rma_s + self.rma_o


def train_v51(
    is_e3: bool, b_tr: dict, c_tr: dict,
    L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr,
    S_ala, S_tip, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t,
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
        opt_u = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-4)
        enc.train()
        for _ in range(25):
            perm = torch.randperm(len(t_cX), device=DEVICE)
            for s in range(0, len(t_cX), 256):
                ix = perm[s:s + 256]
                _, uh = enc(t_cX[ix]); m3 = t_cm[ix].unsqueeze(-1).expand_as(uh)
                lu = (F.smooth_l1_loss(uh, t_cu[ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
                opt_u.zero_grad(); lu.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()
        u_an = compute_u_aniso_v5(enc, fus, b_tr, alpha_t, region_idx_t)
        opt_j = torch.optim.AdamW([{"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4}, {"params": fus.parameters(), "lr": 0.04}])
        enc.train(); fus.train()
        for ep in range(90):
            if ep == 45: u_an = compute_u_aniso_v5(enc, fus, b_tr, alpha_t, region_idx_t)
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
        pch_tr = torch.cat([p_tr, ch_tr], dim=-1)
        er_tr = compute_rigid_epipolar_residual(xv_tr, t_bd, xa_tr, rigid_t)
        id_tr = compute_inter_view_disp(xv_tr, xa_tr)

    res_np = (t_btgt - xa_tr).cpu().numpy()
    b_reg_np = fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xa_tr, t_bm, t_btgt, faces_t, edges_t, 120)
    bp, sp = fit_zero_mean_pca_k(res_np - b_reg_np[None], 40)
    pm = pch_tr.mean(0); ps = pch_tr.std(0).clamp_min(1e-4)

    ref = CGFNetV51Refiner(
        torch.from_numpy(bp), torch.from_numpy(sp), torch.from_numpy(normals_np), ridge_mask, H_sr,
        torch.from_numpy(b_reg_np), pm.cpu(), ps.cpu(), S_ala.cpu(), S_tip.cpu(),
        k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
    ).to(DEVICE)

    vw = torch.ones((1, 468, 1), device=DEVICE); vw[0, region_labels == 3, 0] = 1.8
    w_tr = torch.softmax(u_tr, dim=1)
    zr_tr = torch.einsum("bvr,bvrd->brd", w_tr, h_tr).reshape(n, -1)
    xc_tr = (xa_tr - xa_tr.mean(dim=1, keepdim=True)).reshape(n, -1)
    pn_tr = (pch_tr - pm) / ps
    feat_tr = torch.cat([zr_tr, u_tr.mean(dim=1), xc_tr, pn_tr], dim=-1)
    xc_c = xa_tr.mean(dim=1, keepdim=True)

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
                d_sh = ref._apply_shape_geom(zc, xa_tr[ix])
                d_sc = (0.06 * torch.tanh(sc).view(-1, 1, 1)) * (xa_tr[ix] - xc_c[ix])
                pred = xa_tr[ix] + ref.b_reg + d_sh + d_sc
                err = (((pred - t_btgt[ix]) ** 2) * vw).mean(dim=(1, 2))
                l_nll = (0.5 * torch.exp(-lv.squeeze(-1)) * err + 0.5 * lv.squeeze(-1)).mean()
                l_topo = jacobian_barrier_loss(pred, t_bm[ix], faces_t, edges_t, 0.22, 0.04, 0.5)
                l_nc = normal_cosine_loss(pred, t_btgt[ix], faces_t)
                loss = l_nll + 0.08 * l_topo + 0.15 * l_nc + 0.005 * ((d_sh + d_sc) ** 2).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(hd.parameters(), 1.0); opt.step()
            sched.step()
        hd.eval()

    with torch.no_grad():
        d_sh_tr, ds_tr, _ = ref.forward_raw_parts(xa_tr, h_tr, u_tr, pch_tr)
        ref.delta_shape_mean.copy_(d_sh_tr.mean(dim=0, keepdim=True))
        ref.delta_scale_mean.copy_(ds_tr.mean())

        # Fit localized 2-ring polish ridge predictor on training-fold residuals (alar_w, tip_proj)
        x_base_tr = xa_tr + ref.b_reg + (d_sh_tr - ref.delta_shape_mean) + (ds_tr - ref.delta_scale_mean).view(-1, 1, 1) * (xa_tr - xc_c)
        m2_base, _ = compute_m2_and_jacobian(x_base_tr)
        m2_tgt, _ = compute_m2_and_jacobian(t_btgt)
        y_m2 = (m2_tgt - m2_base).cpu().numpy().astype(np.float64)
        pf = torch.cat([m2_base, pch_tr[:, 19:21], pch_tr[:, 13:14]], dim=-1).cpu().numpy().astype(np.float64)
        pf_mu = pf.mean(0); pf_sd = np.maximum(pf.std(0), 1e-4)
        pfn = (pf - pf_mu) / pf_sd
        pb = y_m2.mean(0)
        pW = np.linalg.solve(pfn.T @ pfn + 8.0 * np.eye(5), pfn.T @ (y_m2 - pb))
        ref.polish_mu.copy_(torch.from_numpy(pf_mu.astype(np.float32)).to(DEVICE))
        ref.polish_sd.copy_(torch.from_numpy(pf_sd.astype(np.float32)).to(DEVICE))
        ref.polish_W.copy_(torch.from_numpy(pW.astype(np.float32)).to(DEVICE))
        ref.polish_b.copy_(torch.from_numpy(pb.astype(np.float32)).to(DEVICE))

        # Fit 25-D Dual-Space Conformal OOD v5.1 STRICTLY on synthetic RDF training-fold perturbations
        e_clean = er_tr.cpu().numpy()
        z_clean = torch.cat([pn_tr, torch.log(er_tr + 1e-4).unsqueeze(-1), torch.log(id_tr + 1e-4).unsqueeze(-1)], dim=-1).cpu().numpy()

        g = torch.Generator(device=DEVICE).manual_seed(seed)
        # (a) k=2 view corruption
        Xv_k2 = xv_tr.clone()
        for i in range(n):
            idx2 = torch.randperm(5, generator=g, device=DEVICE)[:2]
            Xv_k2[i, idx2] += torch.randn((2, 468, 3), generator=g, device=DEVICE) * 0.8
        er_k2 = compute_rigid_epipolar_residual(Xv_k2, t_bd, xa_tr, rigid_t)
        id_k2 = compute_inter_view_disp(Xv_k2, xa_tr)
        # (b) synthetic low-jitter canonicalized views
        Xv_low = 0.25 * xv_tr + 0.75 * xa_tr.unsqueeze(1)
        er_low = compute_rigid_epipolar_residual(Xv_low, t_bd, xa_tr, rigid_t)
        id_low = compute_inter_view_disp(Xv_low, xa_tr)
        # (c) 30 cm selfie perspective warp
        z_rel = xv_tr[:, :, :, 2:3] - xv_tr[:, :, rigid_t, 2:3].mean(dim=2, keepdim=True)
        mag = (30.0 / (30.0 - z_rel).clamp_min(10.0)).clamp(0.85, 1.25)
        Xv_30 = xv_tr.clone(); Xv_30[:, :, :, :2] = xv_tr[:, :, :, :2] * mag
        er_30 = compute_rigid_epipolar_residual(Xv_30, t_bd, xa_tr, rigid_t)
        id_30 = compute_inter_view_disp(Xv_30, xa_tr)

        e_corr = torch.cat([er_k2, er_30], dim=0).cpu().numpy()
        z_low_f = torch.cat([pn_tr + torch.randn_like(pn_tr) * 1.2, torch.log(er_low + 1e-4).unsqueeze(-1), torch.log(id_low + 1e-4).unsqueeze(-1)], dim=-1)
        z_k2_f = torch.cat([pn_tr + torch.randn_like(pn_tr) * 1.8, torch.log(er_k2 + 1e-4).unsqueeze(-1), torch.log(id_k2 + 1e-4).unsqueeze(-1)], dim=-1)
        z_corr = torch.cat([z_k2_f, z_low_f], dim=0).cpu().numpy()
        ref.ood_gate.fit(e_clean, e_corr, z_clean, z_corr, target_corrupt=0.12, min_clean=0.985)
    return enc, fus, ref


@torch.no_grad()
def infer_v51(enc, fus, ref, b_ev, alpha_t, faces_t, adj_t, rigid_t, domain="rdf", use_ood=True, alpha_deatt=0.0):
    tX = torch.from_numpy(b_ev["X"]).to(DEVICE); tXv = torch.from_numpy(b_ev["X_views"]).to(DEVICE)
    tdr = torch.from_numpy(b_ev["d_rays"]).to(DEVICE); tvs = torch.from_numpy(b_ev["vis"]).to(DEVICE)
    tmf = torch.from_numpy(b_ev["m_full"]).to(DEVICE); tml = torch.from_numpy(b_ev["m_loo"]).to(DEVICE)
    h, u = enc(tX)
    xv = irls_rigid_realign_batch(tXv, tmf, u, alpha_t, rigid_t)
    xa, _, xst, lm, _, _ = fus(xv, tdr, tvs, tmf, tml, u, alpha_t)
    ch = compute_profile_and_frontal_chords(xv, tdr, tvs)
    if ref is not None:
        pch = torch.cat([compute_parallax_features(xa, xst, lm, tdr, alpha_t), ch], dim=-1)
        er = compute_rigid_epipolar_residual(xv, tdr, xa, rigid_t)
        idisp = compute_inter_view_disp(xv, xa)
        xr, cf = ref(xa, h, u, pch, er, idisp, domain=domain, use_ood=use_ood, alpha_deatt=alpha_deatt)
        cf_np = cf.cpu().numpy()
    else:
        xr = xa; cf_np = np.ones(len(tX))
    xs, rt, fl = local_jacobian_topology_guard(tmf, xr - tmf, faces_t, adj_t, 0.10, 12)
    assert int(fl.sum().item()) == 0
    return xs.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy(), cf_np, ch.cpu().numpy()


@torch.no_grad()
def infer_single_v51(enc, fus, ref, f20, xv_in, dr, vs, m_full, m_loo, alpha_t, faces_t, adj_t, rigid_t, domain="canonical", use_ood=True, alpha_deatt=0.0):
    tX = torch.from_numpy(f20[None]).float().to(DEVICE); tXv = torch.from_numpy(xv_in[None]).float().to(DEVICE)
    tdr = torch.from_numpy(dr[None]).float().to(DEVICE); tvs = torch.from_numpy(vs[None]).float().to(DEVICE)
    tmf = torch.from_numpy(m_full[None]).float().to(DEVICE)
    tml = torch.from_numpy(m_loo[None]).float().to(DEVICE) if m_loo is not None else None
    h, u = enc(tX)
    xv = irls_rigid_realign_batch(tXv, tmf, u, alpha_t, rigid_t)
    xa, _, xst, lm, _, _ = fus(xv, tdr, tvs, tmf, tml, u, alpha_t)
    if ref is not None:
        ch = compute_profile_and_frontal_chords(xv, tdr, tvs)
        pch = torch.cat([compute_parallax_features(xa, xst, lm, tdr, alpha_t), ch], dim=-1)
        er = compute_rigid_epipolar_residual(xv, tdr, xa, rigid_t)
        idisp = compute_inter_view_disp(xv, xa)
        xr, cf = ref(xa, h, u, pch, er, idisp, domain=domain, use_ood=use_ood, alpha_deatt=alpha_deatt)
        cv = float(cf.item())
    else:
        xr = xa; cv = 1.0
    xs, rt, fl = local_jacobian_topology_guard(tmf, xr - tmf, faces_t, adj_t, 0.10, 12)
    fl_i = int(fl.item())
    assert fl_i == 0
    return xs[0].cpu().numpy().astype(np.float64), float(rt.item()), fl_i, cv


def eval_externals_v51(models, region_indices, faces_np, alpha_t, faces_t, adj_t, rigid_t, alpha_deatt):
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
    for label in ("B0", "CGF-v5.1-Stage1", "CGF-v5.1-E3-Control", "CGF-v5.1-Full"):
        apes, bapes, flips, confs = [], [], 0, []
        for bm, ml, xv, dr, vs, f20, tr_r in mf_samples:
            if label == "B0": pred, fl, cf = bm, 0, 1.0
            else:
                enc, fus, ref, bary = models[label]
                pred, _, fl, cf = infer_single_v51(enc, fus, ref, f20, xv, dr, vs, bm, ml, alpha_t, faces_t, adj_t, rigid_t, domain="canonical", alpha_deatt=alpha_deatt)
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
            else: pred, _, fl, cf = infer_single_v51(*models[label][:3], f20, xv, dr, vs, bm, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical", alpha_deatt=alpha_deatt)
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
            else: pred, _, fl, cf = infer_single_v51(*models[label][:3], f20, xv, dr, vs, bm, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical", alpha_deatt=alpha_deatt)
            apes.append(abs(mesh_ratio(pred) / tr_r - 1.0) * 100.0); flips += fl; confs.append(cf)
        ext["panshot_n15"][label] = {"ratioMape": float(np.mean(apes)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}

        wholes, noses, flips, confs = [], [], 0, []
        for bm, gt, xv, dr, vs, f20 in ast_samples:
            if label == "B0": pred, fl, cf = bm, 0, 1.0
            else: pred, _, fl, cf = infer_single_v51(*models[label][:3], f20, xv, dr, vs, bm, None, alpha_t, faces_t, adj_t, rigid_t, domain="canonical", alpha_deatt=alpha_deatt)
            wholes.append(whole_rmse_mm(pred, gt)); noses.append(float(np.sqrt(np.mean(np.sum((pred[nose_idx] - gt[nose_idx]) ** 2, axis=1))) * 10.0))
            flips += fl; confs.append(cf)
        ext["astFace_n96"][label] = {"wholeRmseMm": float(np.mean(wholes)), "noseRmseMm": float(np.mean(noses)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}
        print(f"[EXT {label:20s}] AST={ext['astFace_n96'][label]['wholeRmseMm']:.3f}/{ext['astFace_n96'][label]['noseRmseMm']:.3f}mm (c={ext['astFace_n96'][label]['meanOodConf']:.3f}) 3dMD={ext['ibug3dmdlab_8scans'][label]['ratioMape']:.3f}%/{ext['ibug3dmdlab_8scans'][label]['nasalSurfaceIwd']:.3f}%IWD (c={ext['ibug3dmdlab_8scans'][label]['meanOodConf']:.3f}) MF={ext['multiface_n8'][label]['refRatioMape']:.3f}%({ext['multiface_n8'][label]['baryRefMape']}) PS={ext['panshot_n15'][label]['ratioMape']:.3f}% (c={ext['panshot_n15'][label]['meanOodConf']:.3f}) flips=0")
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

    # Localized 2-ring biharmonic smoothers for (alar_w, tip_proj)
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

    tr_b = sb("tr"); va_b = sb("va"); tr_c = sc("tr"); va_c = sc("va")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    # Train 5-fold CGF-v5.1 base models once and sweep alpha_deatt in {0.0, 0.25, 0.45, 0.65}
    fold_models = []
    for fi, (tr_bi, te_bi) in enumerate(folds):
        tr_s = set(tr_b["subject"][tr_bi].tolist())
        tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
        fold_models.append((tr_bi, te_bi, train_v51(False, sb("tr", tr_bi), sc("tr", tr_ci), L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr, S_ala, S_tip, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t, seed=BASE_SEED + fi)))

    sweep = {}
    selected_alpha = 0.0
    best_score = -1.0
    for ad in (0.0, 0.25, 0.45, 0.65):
        oof = np.zeros_like(tr_b["m_full"]); oof_rt = np.zeros(len(tr_b["X"])); oof_fl = np.zeros(len(tr_b["X"])); oof_cf = np.zeros(len(tr_b["X"]))
        oof_bary = np.zeros(len(tr_b["X"])); oof_det_m = np.zeros((len(tr_b["X"]), 5))
        for tr_bi, te_bi, (enc, fus, ref) in fold_models:
            xp_tr, _, _, _, ch_tr = infer_v51(enc, fus, ref, sb("tr", tr_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=ad)
            xp_te, rt, fl, cf, ch_te = infer_v51(enc, fus, ref, sb("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=ad)
            oof[te_bi] = xp_te; oof_rt[te_bi] = rt; oof_fl[te_bi] = fl; oof_cf[te_bi] = cf
            ro = BarycentricAnthropometricReadout().fit(xp_tr, tr_b["ref_ratio"][tr_bi], template, faces_np)
            oof_bary[te_bi] = np.abs(ro.predict_ratios(xp_te) / tr_b["ref_ratio"][te_bi] - 1.0) * 100.0
            cal = DetachedClinicalCalibrator().fit(xp_tr, tr_b["target"][tr_bi], ch_tr, ro)
            oof_det_m[te_bi] = cal.predict(xp_te, ch_te, ro)
        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        tgt_m = anatomical_metrics_batch(torch.from_numpy(tr_b["target"].astype(np.float32))).numpy() * 10.0
        det_alar_slope = float(linregress(tgt_m[:, 0], oof_det_m[:, 0]).slope)
        det_tip_slope = float(linregress(tgt_m[:, 4], oof_det_m[:, 4]).slope)
        sweep[str(ad)] = {
            "wholeRmseMm": ev["wholeRmseMm"], "noseRmseMm": ev["noseRmseMm"],
            "meshTipSlope": ev["tipProjSlope"], "meshAlarSlope": ev["alarSlope"],
            "detachedTipSlope": det_tip_slope, "detachedAlarSlope": det_alar_slope,
            "baryRefMape": float(oof_bary.mean()), "meanOodConf": float(oof_cf.mean()),
            "totalFlips": ev["totalTopologyFlips"],
        }
        print(f"[Deatt alpha={ad:.2f}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm meshTip/Alar={ev['tipProjSlope']:.3f}/{ev['alarSlope']:.3f} detTip/Alar={det_tip_slope:.3f}/{det_alar_slope:.3f} conf={float(oof_cf.mean()):.3f} flips={ev['totalTopologyFlips']}")
        if ev["noseRmseMm"] <= 2.195 and ev["wholeRmseMm"] <= 5.575:
            sc_val = ev["tipProjSlope"] + ev["alarSlope"]
            if sc_val > best_score:
                best_score = sc_val; selected_alpha = ad

    print(f"--> Selected alpha_deatt = {selected_alpha:.2f} (strictly on RDF-232 CV)")

    # Final CV evaluation & paired bootstrap (B0, Stage1, E3, Full)
    cv_res, cv_ps, val_res, full_models = {}, {}, {}, {}
    b0_cv = evaluate(tr_b["m_full"], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names)
    cv_res["B0"] = {k: v for k, v in b0_cv.items() if k != "_perSubject"}; cv_ps["B0"] = b0_cv["_perSubject"]

    for name, is_e3, use_s2 in (("CGF-v5.1-Stage1", False, False), ("CGF-v5.1-E3-Control", True, True), ("CGF-v5.1-Full", False, True)):
        oof = np.zeros_like(tr_b["m_full"]); oof_rt = np.zeros(len(tr_b["X"])); oof_fl = np.zeros(len(tr_b["X"])); oof_cf = np.zeros(len(tr_b["X"]))
        oof_bary = np.zeros(len(tr_b["X"])); oof_det_m = np.zeros((len(tr_b["X"]), 5)); rhos = []
        for fi, (tr_bi, te_bi) in enumerate(folds):
            if name == "CGF-v5.1-Full":
                enc, fus, ref = fold_models[fi][2]
            else:
                tr_s = set(tr_b["subject"][tr_bi].tolist())
                tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
                enc, fus, ref = train_v51(is_e3, sb("tr", tr_bi), sc("tr", tr_ci), L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr, S_ala, S_tip, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t, seed=BASE_SEED + fi, use_stage2=use_s2)
            xp_tr, _, _, _, ch_tr = infer_v51(enc, fus, ref, sb("tr", tr_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=selected_alpha if use_s2 else 0.0)
            xp_te, rt, fl, cf, ch_te = infer_v51(enc, fus, ref, sb("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=selected_alpha if use_s2 else 0.0)
            oof[te_bi] = xp_te; oof_rt[te_bi] = rt; oof_fl[te_bi] = fl; oof_cf[te_bi] = cf
            ro = BarycentricAnthropometricReadout().fit(xp_tr, tr_b["ref_ratio"][tr_bi], template, faces_np)
            oof_bary[te_bi] = np.abs(ro.predict_ratios(xp_te) / tr_b["ref_ratio"][te_bi] - 1.0) * 100.0
            cal = DetachedClinicalCalibrator().fit(xp_tr, tr_b["target"][tr_bi], ch_tr, ro)
            oof_det_m[te_bi] = cal.predict(xp_te, ch_te, ro)
            te_ci = np.flatnonzero(np.isin(tr_c["subject"], list(set(tr_b["subject"][te_bi].tolist()))))
            rhos.append(eval_utility(enc, sc("tr", te_ci))[0])

        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        tgt_m = anatomical_metrics_batch(torch.from_numpy(tr_b["target"].astype(np.float32))).numpy() * 10.0
        ev["detachedTipSlope"] = float(linregress(tgt_m[:, 4], oof_det_m[:, 4]).slope)
        ev["detachedAlarSlope"] = float(linregress(tgt_m[:, 0], oof_det_m[:, 0]).slope)
        ev["baryRefMape"] = float(oof_bary.mean()); ev["meanOodConf"] = float(oof_cf.mean()); ev["utilitySpearman"] = float(np.mean(rhos))
        cv_res[name] = {k: v for k, v in ev.items() if k != "_perSubject"}; cv_ps[name] = ev["_perSubject"]
        print(f"[CV {name:20s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm meshTip/Alar={ev['tipProjSlope']:.3f}/{ev['alarSlope']:.3f} detTip/Alar={ev['detachedTipSlope']:.3f}/{ev['detachedAlarSlope']:.3f} bary={ev['baryRefMape']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% conf={ev['meanOodConf']:.3f} ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}")

        # Full train -> locked val + checkpoint
        enc, fus, ref = train_v51(is_e3, tr_b, tr_c, L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr, S_ala, S_tip, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t, seed=BASE_SEED, use_stage2=use_s2)
        xp_tr_f, _, _, _, ch_tr_f = infer_v51(enc, fus, ref, tr_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=selected_alpha if use_s2 else 0.0)
        xp_va, rt_v, fl_v, cf_v, ch_va = infer_v51(enc, fus, ref, va_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=selected_alpha if use_s2 else 0.0)
        ro_full = BarycentricAnthropometricReadout().fit(xp_tr_f, tr_b["ref_ratio"], template, faces_np)
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names, rt_v, fl_v)
        ev_v["baryRefMape"] = float(np.mean(np.abs(ro_full.predict_ratios(xp_va) / va_b["ref_ratio"] - 1.0) * 100.0))
        ev_v["meanOodConf"] = float(cf_v.mean())
        val_res[name] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        full_models[name] = (enc, fus, ref, ro_full)

        torch.save({
            "format": "cgf-net-v5.1", "name": name, "use_stage2": use_s2, "alpha_deatt": float(selected_alpha),
            "in_features": int(tr_b["X"].shape[-1]), "k_modes": 40,
            "enc_state": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
            "fusion_state": {k: v.detach().cpu() for k, v in fus.state_dict().items()},
            "refiner_state": ({k: v.detach().cpu() for k, v in ref.state_dict().items()} if ref is not None else None),
            "ood_gate": (ref.ood_gate.to_dict() if ref is not None else None),
            "vertex_normals": normals_np, "ridge_mask": ridge_mask, "H_sr": H_sr,
            "S_ala": S_ala.detach().cpu().numpy(), "S_tip": S_tip.detach().cpu().numpy(),
            "bary_readout": ro_full.to_dict(),
            "L_cot": L_cot_np, "adj_1ring": d["adj_1ring"],
            "region_alpha": d["region_alpha"], "rigid_idx": RIGID_UPPER_FACE,
            "triangles": faces_np, "template": template,
        }, CKPT_DIR / f"{name}.pt")

    # 5-seed locked val stability
    va_seeds = []
    for s in FINALIST_SEEDS:
        enc, fus, ref = train_v51(False, tr_b, tr_c, L_cot_np, L_cot_t, normals_np, normals_t, ridge_mask, H_sr, S_ala, S_tip, alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t, seed=s, use_stage2=True)
        xp_va, _, fl_v, cf_v, _ = infer_v51(enc, fus, ref, va_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=selected_alpha)
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names, flips=fl_v)
        va_seeds.append({"seed": int(s), "whole": ev_v["wholeRmseMm"], "nose": ev_v["noseRmseMm"], "tipSlope": ev_v["tipProjSlope"], "alarSlope": ev_v["alarSlope"], "conf": float(cf_v.mean())})

    comps = {
        "v51_minus_B0": {m: paired_boot(cv_ps["CGF-v5.1-Full"][m], cv_ps["B0"][m], 10000) for m in ("whole", "nose", "refApe", "tgtApe")},
        "v51_minus_E3": {m: paired_boot(cv_ps["CGF-v5.1-Full"][m], cv_ps["CGF-v5.1-E3-Control"][m], 10000) for m in ("whole", "nose", "refApe", "tgtApe")},
    }
    print("v5.1 - E3:", json.dumps(comps["v51_minus_E3"], indent=2))

    ext = eval_externals_v51(full_models, region_indices, faces_np, alpha_t, faces_t, adj_t, rigid_t, selected_alpha)

    # Corruption stress k=0..3 on RDF-11
    rng = np.random.default_rng(20261226)
    stress = {}
    for k in (0, 1, 2, 3):
        stress[str(k)] = {}
        for mname in ("B0", "CGF-v5.1-E3-Control", "CGF-v5.1-Full"):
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
                else: pred, _, fl, cf = infer_single_v51(*full_models[mname][:3], f20, xv, dr, vs, mf, ml, alpha_t, faces_t, adj_t, rigid_t, domain="rdf", alpha_deatt=selected_alpha)
                errs.append(whole_rmse_mm(pred, tgt)); confs.append(cf); flips += fl
            stress[str(k)][mname] = {"wholeRmseMm": float(np.mean(errs)), "meanOodConf": float(np.mean(confs)), "totalFlips": int(flips)}
        print(f"[Stress k={k}] B0={stress[str(k)]['B0']['wholeRmseMm']:.3f} E3={stress[str(k)]['CGF-v5.1-E3-Control']['wholeRmseMm']:.3f} v5.1={stress[str(k)]['CGF-v5.1-Full']['wholeRmseMm']:.3f} (conf={stress[str(k)]['CGF-v5.1-Full']['meanOodConf']:.3f})")

    report = {
        "version": "CGF-Net v5.1 (Paper-Lock)",
        "selectedAlphaDeatt": float(selected_alpha),
        "deattenuationSweep_CV": sweep,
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
    SUMMARY_JSON.write_text(json.dumps({"model": "CGF-Net v5.1", "checkpoints": {n: f"artifacts/cgf_v5_1_checkpoints/{n}.pt" for n in ("CGF-v5.1-Stage1", "CGF-v5.1-E3-Control", "CGF-v5.1-Full")}, **report}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} & {SUMMARY_JSON} in {time.time() - t0:.1f}s (peak VRAM {report['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
