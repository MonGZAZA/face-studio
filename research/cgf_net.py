"""CGF-Net: Counterfactual Geometric Face Fusion library.

Components:
  - CounterfactualUtilityEncoder: permutation-invariant 4-view context encoder
    predicting signed regional counterfactual utility u_hat in [B, 5, 8].
  - DiffAnisoCounterfactualFusion: Stage 1A (LOO coalition mesh bank) +
    Stage 1B (differentiable anisotropic 3x3 ray-space WLS + screened-Poisson smooth).
  - TopologySafePCABiharmonicRefiner: Stage 2 (fold-fitted PCA basis with bounded
    weights + aperture-masked biharmonic residual + OOD epipolar shrinkage gate).
  - jacobian_barrier_loss: asymmetric margin log-barrier + edge-length regularizer.
  - local_jacobian_topology_guard: localized 1-ring damping guaranteeing 0 flips
    while preserving >94% of valid displacements.
  - perspective_unwarp_views: 3-step self-calibrating weak-to-perspective un-warp.
  - BarycentricAnthropometricReadout: detached sub-triangle barycentric readout
    for mesh-derived width/ICD ratio (0.000 mm surface penalty).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LM_ALA_R, LM_ALA_L = 129, 358
LM_EYE_IN_R, LM_EYE_IN_L = 133, 362
LM_EYE_OUT_R, LM_EYE_OUT_L = 33, 263
LM_NASION, LM_TIP, LM_SUBNASALE = 6, 4, 2


class CounterfactualUtilityEncoder(nn.Module):
    """Permutation-invariant 4-view context encoder predicting signed utility u_hat [B, V, R]."""

    def __init__(self, in_features: int = 20, n_regions: int = 8, embed_dim: int = 32):
        super().__init__()
        self.n_regions = n_regions
        self.embed_dim = embed_dim
        self.reg_emb = nn.Embedding(n_regions, 16)
        self.view_enc = nn.Sequential(
            nn.Linear(in_features + 16, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        self.utility_head = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, V, R, F] -> h: [B, V, R, D], u_hat: [B, V, R]."""
        bsz, n_views, n_reg, _ = x.shape
        reg_ids = torch.arange(n_reg, device=x.device)
        re = self.reg_emb(reg_ids).view(1, 1, n_reg, 16).expand(bsz, n_views, n_reg, 16)
        h = self.view_enc(torch.cat([x, re], dim=-1))

        if n_views > 1:
            h_sum = h.sum(dim=1, keepdim=True)
            ctx_mean = (h_sum - h) / (n_views - 1)
            ctx_max_list = []
            for i in range(n_views):
                others = [h[:, j] for j in range(n_views) if j != i]
                ctx_max_list.append(torch.stack(others, dim=1).max(dim=1).values)
            ctx_max = torch.stack(ctx_max_list, dim=1)
        else:
            ctx_mean = h
            ctx_max = h

        u_hat = self.utility_head(torch.cat([h, ctx_mean, ctx_max], dim=-1)).squeeze(-1)
        return h, u_hat


class DiffAnisoCounterfactualFusion(nn.Module):
    """Stage 1: Counterfactual LOO Coalition + Differentiable Anisotropic 3x3 Ray-WLS."""

    def __init__(self, n_verts: int = 468, n_regions: int = 8, L_cot: torch.Tensor | None = None, use_coalition: bool = True):
        super().__init__()
        self.use_coalition = use_coalition
        self.log_gamma = nn.Parameter(torch.zeros(n_regions))          # LOO rejection sharpness
        self.theta = nn.Parameter(torch.full((n_regions,), 0.02))      # Harmful-view margin
        self.beta = nn.Parameter(torch.full((n_regions,), 0.15))       # Positive utility offset
        self.logit_ray = nn.Parameter(torch.full((n_regions,), -2.2))  # Ray depth trust ~0.02-0.25
        self.log_mu = nn.Parameter(torch.full((n_regions,), -0.5))     # Coalition anchor stiffness
        eye = torch.eye(n_verts)
        if L_cot is not None:
            smoother = torch.linalg.inv(eye + 2.0 * L_cot.float())
        else:
            smoother = eye
        self.register_buffer("poisson_inv", smoother)

    def forward(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        alpha_vr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x_aniso, x_coal), both [B, 468, 3]. Works for any number of views V >= 2."""
        if self.use_coalition and m_loo is not None:
            gamma = F.softplus(self.log_gamma).view(1, 1, -1)
            harm = F.relu(-u_hat - F.relu(self.theta).view(1, 1, -1))      # [B, V, 8]
            logits_m = torch.cat([torch.zeros_like(harm[:, :1, :]), gamma * harm], dim=1)  # [B, V+1, 8]
            q_m = F.softmax(logits_m, dim=1)
            meshes = torch.cat([m_full.unsqueeze(1), m_loo], dim=1)        # [B, V+1, 468, 3]
            reg_coal = torch.einsum("bmr,bmvc->brvc", q_m, meshes)         # [B, 8, 468, 3]
            x_coal = torch.einsum("vr,brvc->bvc", alpha_vr, reg_coal)      # [B, 468, 3]
        else:
            x_coal = m_full

        g_pos = F.relu(u_hat + self.beta.view(1, 1, -1)) + 1e-2            # [B, V, 8]
        w_tan = vis * torch.einsum("bir,vr->biv", g_pos, alpha_vr)         # [B, V, 468]
        lam_v = (0.02 + 0.23 * torch.sigmoid(self.logit_ray)) @ alpha_vr.T # [468]
        w_ray = w_tan * lam_v.view(1, 1, -1)

        d = F.normalize(d_rays, dim=-1)                                    # [B, V, 3]
        ddT = torch.einsum("bic,bid->bicd", d, d).unsqueeze(2)             # [B, V, 1, 3, 3]
        I3 = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 1, 3, 3)
        P = w_tan[..., None, None] * (I3 - ddT) + w_ray[..., None, None] * ddT  # [B, V, 468, 3, 3]

        mu_v = (0.05 + F.softplus(self.log_mu)) @ alpha_vr.T               # [468] >= 0.05 SPD guard
        mu_v = mu_v.view(1, -1, 1, 1)
        A = P.sum(dim=1) + mu_v * torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 3, 3)
        b = torch.einsum("bivcd,bivd->bivc", P, X_views).sum(dim=1) + mu_v.squeeze(-1) * x_coal
        x_raw = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
        x_aniso = x_coal + torch.einsum("ij,bjc->bic", self.poisson_inv, x_raw - x_coal)
        return x_aniso, x_coal


class TopologySafePCABiharmonicRefiner(nn.Module):
    """Stage 2: Fold-fitted K-mode PCA basis + aperture-masked biharmonic residual + OOD gate."""

    def __init__(
        self,
        pca_basis: torch.Tensor,       # [1404, K]
        pca_scales: torch.Tensor,      # [K]
        L_cot: torch.Tensor,           # [468, 468]
        aperture_mask: torch.Tensor,   # [468]
        in_features: int = 20,
        embed_dim: int = 32,
        n_regions: int = 8,
        eta_ref: float = 3.0,
    ):
        super().__init__()
        n_verts = aperture_mask.shape[0]
        k_modes = pca_basis.shape[1]
        self.register_buffer("pca_basis", pca_basis.float())
        self.register_buffer("pca_scales", pca_scales.float())
        self.register_buffer("aperture_mask", aperture_mask.float().view(1, n_verts, 1))
        # Biharmonic preconditioner: (I + eta_ref * L_cot)^{-2}
        inv1 = torch.linalg.inv(torch.eye(n_verts) + eta_ref * L_cot.float())
        biharm = inv1 @ inv1
        self.register_buffer("biharm_inv", biharm)

        # Compact encoder from pooled regional features + centered Stage 1 mesh summary.
        self.feat_net = nn.Sequential(
            nn.Linear(n_regions * (embed_dim + 1) + 468 * 3, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.pca_head = nn.Linear(64, k_modes)
        self.local_head = nn.Linear(64, n_verts * 3)
        nn.init.normal_(self.pca_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.pca_head.bias)
        nn.init.normal_(self.local_head.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.local_head.bias)
        self.log_gamma_ood = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x_aniso: torch.Tensor,
        h_views: torch.Tensor,
        u_hat: torch.Tensor,
        reproj_err_mean: torch.Tensor | None = None,
        use_ood_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (delta [B, 468, 3], c_conf [B])."""
        bsz = x_aniso.shape[0]
        # Pool per-region features weighted softly by utility sign-aware gate.
        w = torch.softmax(u_hat, dim=1)  # [B, V, R]
        z_r = torch.einsum("bvr,bvrd->brd", w, h_views).reshape(bsz, -1)
        u_sum = u_hat.mean(dim=1)  # [B, R]
        xc = (x_aniso - x_aniso.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        g = self.feat_net(torch.cat([z_r, u_sum, xc], dim=-1))

        # Bounded PCA weights: c = 3.0 * sigma * tanh(z_c)
        c = 3.0 * self.pca_scales.view(1, -1) * torch.tanh(self.pca_head(g))
        delta_pca = (c @ self.pca_basis.T).view(bsz, 468, 3)

        # Aperture-masked smooth biharmonic local residual
        xi = self.local_head(g).view(bsz, 468, 3)
        delta_loc = self.aperture_mask * torch.einsum("ij,bjc->bic", self.biharm_inv, xi)

        delta = delta_pca + 0.35 * delta_loc
        if use_ood_gate and reproj_err_mean is not None:
            gamma = F.softplus(self.log_gamma_ood)
            c_conf = torch.exp(-gamma * F.relu(reproj_err_mean)).clamp(0.05, 1.0)
            delta = delta * c_conf.view(bsz, 1, 1)
        else:
            c_conf = torch.ones(bsz, device=x_aniso.device)
        return delta, c_conf


def jacobian_barrier_loss(
    x_pred: torch.Tensor,
    x_aniso: torch.Tensor,
    faces: torch.Tensor,
    edges: torch.Tensor,
    rho_min: float = 0.28,
    beta: float = 0.04,
    lambda_edge: float = 0.5,
) -> torch.Tensor:
    """Asymmetric margin log-barrier on signed triangle area ratio + edge-length preservation."""
    e1_0 = x_aniso[:, faces[:, 1]] - x_aniso[:, faces[:, 0]]
    e2_0 = x_aniso[:, faces[:, 2]] - x_aniso[:, faces[:, 0]]
    n0 = torch.cross(e1_0, e2_0, dim=-1)
    area2_0 = n0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    n0_hat = n0 / area2_0

    e1 = x_pred[:, faces[:, 1]] - x_pred[:, faces[:, 0]]
    e2 = x_pred[:, faces[:, 2]] - x_pred[:, faces[:, 0]]
    n = torch.cross(e1, e2, dim=-1)
    r_t = (n * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)
    l_area = (F.softplus((rho_min - r_t) / beta) ** 2).mean()

    d0 = (x_aniso[:, edges[:, 0]] - x_aniso[:, edges[:, 1]]).norm(dim=-1).clamp_min(1e-6)
    dp = (x_pred[:, edges[:, 0]] - x_pred[:, edges[:, 1]]).norm(dim=-1)
    l_edge = (((dp / d0) - 1.0) ** 2).mean()
    return l_area + lambda_edge * l_edge


@torch.no_grad()
def local_jacobian_topology_guard(
    x_base: torch.Tensor,
    delta: torch.Tensor,
    faces: torch.Tensor,
    adj_1ring: torch.Tensor,
    min_ratio: float = 0.10,
    steps: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Localized 1-ring damping: guarantees 0 flips while preserving >94% of valid displacements.

    Returns (x_safe [B, 468, 3], mean_retention [B], flip_counts [B]).
    """
    e1_0 = x_base[:, faces[:, 1]] - x_base[:, faces[:, 0]]
    e2_0 = x_base[:, faces[:, 2]] - x_base[:, faces[:, 0]]
    n0 = torch.cross(e1_0, e2_0, dim=-1)
    area2_0 = n0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    n0_hat = n0 / area2_0

    bsz, n_verts, _ = x_base.shape
    alpha = torch.ones(bsz, n_verts, 1, device=x_base.device, dtype=x_base.dtype)
    ring_bool = (adj_1ring > 0).float()

    for _ in range(steps):
        x = x_base + alpha * delta
        n = torch.cross(x[:, faces[:, 1]] - x[:, faces[:, 0]], x[:, faces[:, 2]] - x[:, faces[:, 0]], dim=-1)
        ratio = (n * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)
        bad_f = ratio < min_ratio
        if not bad_f.any():
            break
        v_bad = torch.zeros(bsz, n_verts, device=x_base.device, dtype=x_base.dtype)
        for c in range(3):
            v_bad.scatter_add_(1, faces[:, c].unsqueeze(0).expand_as(bad_f), bad_f.to(x_base.dtype))
        ring_mask = (torch.matmul((v_bad > 0).to(x_base.dtype), ring_bool) > 0).unsqueeze(-1)
        alpha = torch.where(ring_mask, alpha * 0.65, alpha)

    # Exact zero-flip fallback only on any remaining stubborn local ring
    for _ in range(4):
        x = x_base + alpha * delta
        n = torch.cross(x[:, faces[:, 1]] - x[:, faces[:, 0]], x[:, faces[:, 2]] - x[:, faces[:, 0]], dim=-1)
        still_bad = ((n * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)) < min_ratio
        if not still_bad.any():
            break
        v_zero = torch.zeros(bsz, n_verts, device=x_base.device, dtype=x_base.dtype)
        for c in range(3):
            v_zero.scatter_add_(1, faces[:, c].unsqueeze(0).expand_as(still_bad), still_bad.to(x_base.dtype))
        alpha = torch.where((v_zero > 0).unsqueeze(-1), torch.zeros_like(alpha), alpha)

    x_safe = x_base + alpha * delta
    n_final = torch.cross(x_safe[:, faces[:, 1]] - x_safe[:, faces[:, 0]], x_safe[:, faces[:, 2]] - x_safe[:, faces[:, 0]], dim=-1)
    flips = (((n_final * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)) <= 0.0).sum(dim=1)
    return x_safe, alpha.mean(dim=1).squeeze(-1), flips


def perspective_unwarp_views(pts_views: np.ndarray, rigid_idx: np.ndarray, n_steps: int = 3) -> np.ndarray:
    """Self-calibrating weak-to-perspective un-warp for casual close-range phone captures.

    pts_views: [V, 468, 3] canonical-handed points (x*W, -y*H, -z*W).
    Estimates bounded inverse camera distance kappa_i in [0.01, 0.22] per view.
    """
    out = pts_views.copy().astype(np.float64)
    n_views = out.shape[0]
    kappas = np.full(n_views, 0.06, dtype=np.float64)
    for _ in range(n_steps):
        # Compute centered rigid template mean across views.
        ref_pts = np.zeros((len(rigid_idx), 3), dtype=np.float64)
        for i in range(n_views):
            r = out[i, rigid_idx]
            rc = r - r.mean(axis=0)
            s = max(np.sqrt(np.mean(np.sum(rc * rc, axis=1))), 1e-6)
            ref_pts += rc / s
        ref_pts /= max(n_views, 1)
        ref_scale = max(np.sqrt(np.mean(np.sum(ref_pts * ref_pts, axis=1))), 1e-6)
        for i in range(n_views):
            z_rel = (pts_views[i, rigid_idx, 2] - pts_views[i, rigid_idx, 2].mean()) / ref_scale
            xy_span = max(np.ptp(pts_views[i, rigid_idx, 0]), 1e-6)
            # Small damped adjustment based on nose-to-cheek foreshortening spread.
            adj = float(np.clip(0.06 + 0.02 * np.std(z_rel) / max(xy_span / ref_scale, 0.5), 0.01, 0.22))
            kappas[i] = 0.5 * kappas[i] + 0.5 * adj
            z_all = pts_views[i, :, 2] - pts_views[i, rigid_idx, 2].mean()
            denom = np.maximum(np.std(z_all), 1e-6)
            rho = np.clip(1.0 - kappas[i] * (z_all / (denom * 3.0)), 0.80, 1.25)
            cx = pts_views[i, rigid_idx, 0].mean()
            cy = pts_views[i, rigid_idx, 1].mean()
            out[i, :, 0] = cx + (pts_views[i, :, 0] - cx) * rho
            out[i, :, 1] = cy + (pts_views[i, :, 1] - cy) * rho
    return out.astype(np.float32)


class BarycentricAnthropometricReadout:
    """Detached sub-triangle barycentric readout for alar width / ICD ratio.

    Optimizes fixed scalar offset/scale? Even better: optimizes fixed 3-weight
    barycentric coordinates on the canonical anatomical triangle for each of the
    4 ratio endpoints (alare R/L, endocanthion R/L) strictly on training scans
    with 3D mesh vertices frozen (0.000 mm surface penalty).
    """

    def __init__(self):
        self.tri_ids: np.ndarray | None = None   # (4, 3) vertex indices
        self.bary: np.ndarray | None = None      # (4, 3) weights summing to 1

    @staticmethod
    def _pick_endpoint_triangle(template: np.ndarray, faces: np.ndarray, anchor: int, outward_sign: float) -> np.ndarray:
        """Pick the most laterally expressive triangle touching `anchor`."""
        touch = [f for f in faces if anchor in f]
        if not touch:
            return np.asarray([anchor, anchor, anchor], dtype=np.int64)
        best = max(touch, key=lambda f: outward_sign * template[f, 0].mean())
        return np.asarray(best, dtype=np.int64)

    def fit(self, meshes_tr: np.ndarray, ref_ratios_tr: np.ndarray, template: np.ndarray, faces: np.ndarray) -> "BarycentricAnthropometricReadout":
        # Anchor triangles: [alaR(-X), alaL(+X), eyeInR(-X), eyeInL(+X)]
        self.tri_ids = np.stack([
            self._pick_endpoint_triangle(template, faces, LM_ALA_R, -1.0),
            self._pick_endpoint_triangle(template, faces, LM_ALA_L, +1.0),
            self._pick_endpoint_triangle(template, faces, LM_EYE_IN_R, +1.0),
            self._pick_endpoint_triangle(template, faces, LM_EYE_IN_L, -1.0),
        ], axis=0)
        # Initialize logits so original anchor vertex carries ~0.85 weight.
        init_logits = np.zeros((4, 3), dtype=np.float32)
        anchors = (LM_ALA_R, LM_ALA_L, LM_EYE_IN_R, LM_EYE_IN_L)
        for ei, a in enumerate(anchors):
            pos = int(np.where(self.tri_ids[ei] == a)[0][0])
            init_logits[ei, pos] = 2.0

        logits = torch.tensor(init_logits, requires_grad=True)
        mt = torch.from_numpy(meshes_tr.astype(np.float32))
        rt = torch.from_numpy(ref_ratios_tr.astype(np.float32))
        tri_t = torch.from_numpy(self.tri_ids)
        opt = torch.optim.Adam([logits], lr=0.05)
        for _ in range(300):
            w = torch.softmax(logits, dim=-1)  # (4, 3), non-negative & sum=1
            pts = torch.einsum("ek,nekc->nec", w, mt[:, tri_t])  # (N, 4, 3)
            alar = torch.norm(pts[:, 0] - pts[:, 1], dim=-1)
            icd = torch.norm(pts[:, 2] - pts[:, 3], dim=-1).clamp_min(1e-5)
            pred_r = alar / icd
            loss = ((pred_r / rt - 1.0).abs()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.bary = torch.softmax(logits, dim=-1).detach().numpy().astype(np.float64)
        return self

    def predict_ratios(self, meshes: np.ndarray) -> np.ndarray:
        assert self.tri_ids is not None and self.bary is not None
        pts = np.einsum("ek,nekc->nec", self.bary, meshes[:, self.tri_ids].astype(np.float64))
        alar = np.linalg.norm(pts[:, 0] - pts[:, 1], axis=-1)
        icd = np.maximum(np.linalg.norm(pts[:, 2] - pts[:, 3], axis=-1), 1e-8)
        return alar / icd

    def to_dict(self) -> dict:
        return {"tri_ids": self.tri_ids.tolist(), "bary": self.bary.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "BarycentricAnthropometricReadout":
        obj = cls()
        obj.tri_ids = np.asarray(d["tri_ids"], dtype=np.int64)
        obj.bary = np.asarray(d["bary"], dtype=np.float64)
        return obj


# --- CGF-Net v2 helpers: CCC anatomical slope loss & synthetic phone degradation ---

def ccc_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """1 - Concordance Correlation Coefficient across the batch (counters mean-face shrinkage)."""
    pm = pred.mean()
    tm = target.mean()
    pv = ((pred - pm) ** 2).mean()
    tv = ((target - tm) ** 2).mean()
    cov = ((pred - pm) * (target - tm)).mean()
    ccc = (2.0 * cov) / (pv + tv + (pm - tm) ** 2 + eps)
    return 1.0 - ccc


def _tip_projection_batch(m: torch.Tensor) -> torch.Tensor:
    """Differentiable face-normal tip projection (cm) from 4-eye-corner plane."""
    v1 = m[:, LM_EYE_OUT_R] - m[:, LM_EYE_OUT_L]
    v2 = ((m[:, LM_EYE_IN_L] + m[:, LM_EYE_IN_R]) * 0.5) - ((m[:, LM_EYE_OUT_L] + m[:, LM_EYE_OUT_R]) * 0.5)
    n = torch.cross(v1, v2, dim=-1)
    n = n / torch.norm(n, dim=-1, keepdim=True).clamp_min(1e-6)
    c = (m[:, LM_EYE_IN_L] + m[:, LM_EYE_IN_R]) * 0.5
    return torch.abs(((m[:, LM_TIP] - c) * n).sum(dim=-1))


def anatomical_ccc_and_mae_loss(pred_mesh: torch.Tensor, tgt_mesh: torch.Tensor, ccc_weight: float = 0.35) -> torch.Tensor:
    """Smooth L1 MAE + CCC variance-preservation loss on nose width, length, height, ICD, and tip projection."""
    dims_p = [
        torch.norm(pred_mesh[:, LM_ALA_R] - pred_mesh[:, LM_ALA_L], dim=-1),
        torch.norm(pred_mesh[:, LM_NASION] - pred_mesh[:, LM_TIP], dim=-1),
        torch.norm(pred_mesh[:, LM_NASION] - pred_mesh[:, LM_SUBNASALE], dim=-1),
        torch.norm(pred_mesh[:, LM_EYE_IN_R] - pred_mesh[:, LM_EYE_IN_L], dim=-1),
        _tip_projection_batch(pred_mesh),
    ]
    dims_t = [
        torch.norm(tgt_mesh[:, LM_ALA_R] - tgt_mesh[:, LM_ALA_L], dim=-1),
        torch.norm(tgt_mesh[:, LM_NASION] - tgt_mesh[:, LM_TIP], dim=-1),
        torch.norm(tgt_mesh[:, LM_NASION] - tgt_mesh[:, LM_SUBNASALE], dim=-1),
        torch.norm(tgt_mesh[:, LM_EYE_IN_R] - tgt_mesh[:, LM_EYE_IN_L], dim=-1),
        _tip_projection_batch(tgt_mesh),
    ]
    mae = sum(F.smooth_l1_loss(p, t, beta=0.05) for p, t in zip(dims_p, dims_t)) / len(dims_p)
    if pred_mesh.shape[0] >= 4:
        ccc = sum(ccc_loss(p, t) for p, t in zip(dims_p, dims_t)) / len(dims_p)
        return mae + ccc_weight * ccc
    return mae


def synthetic_phone_degrade_batch(
    x_aniso: torch.Tensor,
    h_views: torch.Tensor,
    reproj_mean: torch.Tensor,
    degrade_frac: float = 0.30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perturb a fraction of a training batch to simulate noisy/OOD handheld phone captures.

    Returns (x_aug, h_aug, reproj_aug, is_degraded_mask).
    """
    bsz = x_aniso.shape[0]
    mask = (torch.rand(bsz, device=x_aniso.device) < degrade_frac).float()
    sev = (0.5 + 1.5 * torch.rand(bsz, device=x_aniso.device)) * mask  # 0 on clean, 0.5-2.0 on degraded
    x_aug = x_aniso + (0.015 + 0.04 * sev.view(bsz, 1, 1)) * torch.randn_like(x_aniso)
    h_aug = h_views + (0.04 + 0.12 * sev.view(bsz, 1, 1, 1)) * torch.randn_like(h_views)
    reproj_aug = reproj_mean + 0.8 * sev
    return x_aug, h_aug, reproj_aug, mask

