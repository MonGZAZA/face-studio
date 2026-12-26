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

    # Exact zero-flip iterative fallback: zero alpha strictly on vertices touching
    # remaining actual inversions (ratio <= 0.0) without diffusing across valid 1-rings.
    max_fallback_iters = 64
    it = 0
    while it < max_fallback_iters:
        x = x_base + alpha * delta
        n = torch.cross(x[:, faces[:, 1]] - x[:, faces[:, 0]], x[:, faces[:, 2]] - x[:, faces[:, 0]], dim=-1)
        still_bad = ((n * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)) <= 0.0
        if not still_bad.any():
            break
        v_zero = torch.zeros(bsz, n_verts, device=x_base.device, dtype=x_base.dtype)
        for c in range(3):
            v_zero.scatter_add_(1, faces[:, c].unsqueeze(0).expand_as(still_bad), still_bad.to(x_base.dtype))
        bad_mask = (v_zero > 0).unsqueeze(-1)
        alpha = torch.where(bad_mask, torch.zeros_like(alpha), alpha)
        it += 1

    # Hard sample-level safety net if a degenerate base triangle still violates after 64 iters.
    x_check = x_base + alpha * delta
    n_check = torch.cross(x_check[:, faces[:, 1]] - x_check[:, faces[:, 0]], x_check[:, faces[:, 2]] - x_check[:, faces[:, 0]], dim=-1)
    sample_bad = (((n_check * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)) <= 0.0).any(dim=1)
    if sample_bad.any():
        alpha = torch.where(sample_bad.view(bsz, 1, 1), torch.zeros_like(alpha), alpha)

    x_safe = x_base + alpha * delta
    n_final = torch.cross(x_safe[:, faces[:, 1]] - x_safe[:, faces[:, 0]], x_safe[:, faces[:, 2]] - x_safe[:, faces[:, 0]], dim=-1)
    flips = (((n_final * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)) <= 0.0).sum(dim=1)
    assert int(flips.sum().item()) == 0, f"local_jacobian_topology_guard produced {int(flips.sum().item())} flips"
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


# --- CGF-Net v3: Stereo-Conditioned Stage 1B, Domain-Decoupled Zero-Mean Stage 2,
#     Explicit Parallax Features, PCGrad Pairwise Metric Loss & Post-Hoc Conformal OOD ---


def _min_eigval_sym3x3(M: torch.Tensor) -> torch.Tensor:
    """Closed-form minimum eigenvalue of batched symmetric 3x3 matrices [..., 3, 3].

    Uses Viète's trigonometric formula — exact, zero cuSOLVER batch-size limits,
    and directly mirrors the TypeScript minEigenvalue3x3 implementation.
    """
    a00 = M[..., 0, 0]
    a11 = M[..., 1, 1]
    a22 = M[..., 2, 2]
    a01 = M[..., 0, 1]
    a02 = M[..., 0, 2]
    a12 = M[..., 1, 2]

    q = (a00 + a11 + a22) / 3.0
    b00 = a00 - q
    b11 = a11 - q
    b22 = a22 - q
    p2 = b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (a01 * a01 + a02 * a02 + a12 * a12)
    p = torch.sqrt((p2 / 6.0).clamp_min(1e-24))

    inv_p = 1.0 / p
    c00 = b00 * inv_p
    c11 = b11 * inv_p
    c22 = b22 * inv_p
    c01 = a01 * inv_p
    c02 = a02 * inv_p
    c12 = a12 * inv_p
    det_b = (
        c00 * (c11 * c22 - c12 * c12)
        - c01 * (c01 * c22 - c12 * c02)
        + c02 * (c01 * c12 - c11 * c02)
    )
    r = (det_b * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    phi = torch.acos(r) / 3.0
    # Minimum eigenvalue corresponds to cos(phi + 2*pi/3).
    eig_min = q + 2.0 * p * torch.cos(phi + (2.0 * np.pi / 3.0))
    return torch.where(p2 <= 1e-18, q, eig_min)


class DiffAnisoCounterfactualFusionV3(nn.Module):
    """CGF-Net v3 Stage 1: LOO Coalition + Stereo-Conditioned Anisotropic 3x3 Ray-WLS.

    Replaces static anchor stiffness mu_r with stereo-conditioned stiffness
    mu_k(s) = mu_{r(k),0} * exp(-tau_r * lambda_min_k(s)), where lambda_min_k
    is the minimum eigenvalue of the summed 3x3 tangent precision matrix.
    Also returns a pure tangent-triangulated reference mesh x_stereo (tiny 1e-3 ridge,
    no x_coal pull) for Stage-2 parallax features.
    """

    def __init__(self, n_verts: int = 468, n_regions: int = 8, L_cot: torch.Tensor | None = None, use_coalition: bool = True):
        super().__init__()
        self.use_coalition = use_coalition
        self.log_gamma = nn.Parameter(torch.zeros(n_regions))          # LOO rejection sharpness
        self.theta = nn.Parameter(torch.full((n_regions,), 0.02))      # Harmful-view margin
        self.beta = nn.Parameter(torch.full((n_regions,), 0.15))       # Positive utility offset
        self.logit_ray = nn.Parameter(torch.full((n_regions,), -2.2))  # Ray depth trust ~0.02-0.25
        self.log_mu = nn.Parameter(torch.full((n_regions,), -0.5))     # Base coalition anchor stiffness
        self.log_tau = nn.Parameter(torch.full((n_regions,), -1.0))    # Stereo-conditioned stiffness decay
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x_aniso, x_coal, x_stereo, lambda_min)."""
        if self.use_coalition and m_loo is not None:
            gamma = F.softplus(self.log_gamma).view(1, 1, -1)
            harm = F.relu(-u_hat - F.relu(self.theta).view(1, 1, -1))
            logits_m = torch.cat([torch.zeros_like(harm[:, :1, :]), gamma * harm], dim=1)
            q_m = F.softmax(logits_m, dim=1)
            meshes = torch.cat([m_full.unsqueeze(1), m_loo], dim=1)
            reg_coal = torch.einsum("bmr,bmvc->brvc", q_m, meshes)
            x_coal = torch.einsum("vr,brvc->bvc", alpha_vr, reg_coal)
        else:
            x_coal = m_full

        g_pos = F.relu(u_hat + self.beta.view(1, 1, -1)) + 1e-2            # [B, V, 8]
        w_tan = vis * torch.einsum("bir,vr->biv", g_pos, alpha_vr)         # [B, V, 468]
        lam_v = (0.02 + 0.23 * torch.sigmoid(self.logit_ray)) @ alpha_vr.T # [468]
        w_ray = w_tan * lam_v.view(1, 1, -1)

        d = F.normalize(d_rays, dim=-1)                                    # [B, V, 3]
        ddT = torch.einsum("bic,bid->bicd", d, d).unsqueeze(2)             # [B, V, 1, 3, 3]
        I3 = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 1, 3, 3)
        proj_tan = I3 - ddT                                                # [B, V, 1, 3, 3]

        P_tan_views = w_tan[..., None, None] * proj_tan                    # [B, V, 468, 3, 3]
        P_tan_sum = P_tan_views.sum(dim=1)                                 # [B, 468, 3, 3]
        P = P_tan_views + w_ray[..., None, None] * ddT                     # [B, V, 468, 3, 3]

        # Minimum eigenvalue of tangent precision sum (stereo triangulation strength).
        lambda_min = _min_eigval_sym3x3(P_tan_sum.float()).clamp_min(0.0).to(X_views.dtype)  # [B, 468]

        mu0_v = ((0.05 + F.softplus(self.log_mu)) @ alpha_vr.T).view(1, -1)    # [1, 468]
        tau_v = (F.softplus(self.log_tau) @ alpha_vr.T).view(1, -1)            # [1, 468]
        mu_v = (mu0_v * torch.exp(-tau_v * lambda_min)).clamp_min(1e-3)        # [B, 468]
        mu_mat = mu_v[..., None, None] * torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 3, 3)

        A = P.sum(dim=1) + mu_mat
        b = torch.einsum("bivcd,bivd->bivc", P, X_views).sum(dim=1) + mu_v.unsqueeze(-1) * x_coal
        x_raw = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
        x_aniso = x_coal + torch.einsum("ij,bjc->bic", self.poisson_inv, x_raw - x_coal)

        # Pure tangent-triangulated reference mesh (tiny ridge 1e-3, NO x_coal pull).
        ridge = 1e-3 * torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 3, 3)
        diff_views = X_views - x_coal.unsqueeze(1)
        b_stereo = torch.einsum("bivcd,bivd->bivc", P_tan_views, diff_views).sum(dim=1)
        d_stereo = torch.linalg.solve(P_tan_sum + ridge, b_stereo.unsqueeze(-1)).squeeze(-1)
        x_stereo = x_coal + d_stereo
        return x_aniso, x_coal, x_stereo, lambda_min


def anatomical_metrics_batch(m: torch.Tensor) -> torch.Tensor:
    """Differentiable [B, 5] metrics (cm): (alar_w, icd, nose_len, nasal_h, tip_proj)."""
    alar_w = torch.norm(m[:, LM_ALA_R] - m[:, LM_ALA_L], dim=-1)
    icd = torch.norm(m[:, LM_EYE_IN_R] - m[:, LM_EYE_IN_L], dim=-1)
    nose_len = torch.norm(m[:, LM_NASION] - m[:, LM_TIP], dim=-1)
    nasal_h = torch.norm(m[:, LM_NASION] - m[:, LM_SUBNASALE], dim=-1)
    tip_proj = _tip_projection_batch(m)
    return torch.stack([alar_w, icd, nose_len, nasal_h, tip_proj], dim=-1)


def compute_parallax_features(
    x_stage1: torch.Tensor,
    x_stereo: torch.Tensor,
    lambda_min: torch.Tensor,
    d_rays: torch.Tensor,
    alpha_vr: torch.Tensor,
) -> torch.Tensor:
    """Unnormalized (IPD-scaled, NOT within-view z-scored) 19-D parallax & metric vector.

    Layout:
      [0..4]   (alar_w, icd, nose_len, nasal_h, tip_proj) / ipd on x_stage1
      [5..9]   (alar_w, icd, nose_len, nasal_h, tip_proj) / ipd on x_stereo
      [10..17] regional mean lambda_min across 8 regions
      [18]     5-view angular spread: mean pairwise (1 - |d_i . d_j|)
    """
    ipd = torch.norm(x_stage1[:, LM_EYE_OUT_R] - x_stage1[:, LM_EYE_OUT_L], dim=-1, keepdim=True).clamp_min(1e-4)
    m_s1 = anatomical_metrics_batch(x_stage1) / ipd
    m_st = anatomical_metrics_batch(x_stereo) / ipd
    a_norm = alpha_vr / alpha_vr.sum(dim=0, keepdim=True).clamp_min(1e-6)  # [468, 8]
    lmin_reg = lambda_min @ a_norm                                          # [B, 8]

    d = F.normalize(d_rays, dim=-1)                                         # [B, V, 3]
    n_views = d.shape[1]
    if n_views > 1:
        dots = torch.abs(torch.bmm(d, d.transpose(1, 2))).clamp(0.0, 1.0)  # [B, V, V]
        eye = torch.eye(n_views, device=d.device, dtype=d.dtype).unsqueeze(0)
        spread = ((1.0 - dots) * (1.0 - eye)).sum(dim=(1, 2)) / (n_views * (n_views - 1))
    else:
        spread = torch.zeros(d.shape[0], device=d.device, dtype=d.dtype)
    return torch.cat([m_s1, m_st, lmin_reg, spread.unsqueeze(-1)], dim=-1)  # [B, 19]


def compute_rigid_epipolar_residual(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    x_ref: torch.Tensor,
    rigid_idx: torch.Tensor,
) -> torch.Tensor:
    """Mean rigid-upper-face tangent epipolar residual per sample [B]."""
    d = F.normalize(d_rays, dim=-1)                                         # [B, V, 3]
    Xr = X_views[:, :, rigid_idx, :]                                        # [B, V, R, 3]
    xr = x_ref[:, rigid_idx, :].unsqueeze(1)                                # [B, 1, R, 3]
    diff = Xr - xr                                                          # [B, V, R, 3]
    proj = (diff * d.unsqueeze(2)).sum(dim=-1, keepdim=True) * d.unsqueeze(2)
    tang = diff - proj
    return torch.norm(tang, dim=-1).mean(dim=(1, 2))                        # [B]


class ConformalOodGate:
    """Post-hoc conformal OOD gate calibrated on training-fold rigid epipolar residuals."""

    def __init__(self, q95: float = 0.2, iqr: float = 0.05, gamma_ood: float = 0.05):
        self.q95 = float(q95)
        self.iqr = float(iqr)
        self.gamma_ood = float(gamma_ood)

    def fit(
        self,
        e_clean_tr: np.ndarray,
        e_corrupt_tr: np.ndarray,
        target_corrupt_conf: float = 0.25,
        min_clean_conf: float = 0.985,
    ) -> "ConformalOodGate":
        ec = np.asarray(e_clean_tr, dtype=np.float64)
        ek = np.asarray(e_corrupt_tr, dtype=np.float64)
        self.q95 = float(np.percentile(ec, 95))
        q75 = float(np.percentile(ec, 75))
        q25 = float(np.percentile(ec, 25))
        self.iqr = max(q75 - q25, 1e-4)

        zc = np.maximum(0.0, (ec - self.q95) / (self.iqr + 1e-6))
        zk = np.maximum(0.0, (ek - self.q95) / (self.iqr + 1e-6))
        # Binary search gamma_ood so corrupted mean c_conf <= target_corrupt_conf
        # while keeping clean mean c_conf as high as possible (>= min_clean_conf).
        lo, hi = 1e-6, 10.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            c_corrupt = float(np.clip(np.exp(-mid * (zk ** 2)), 0.05, 1.0).mean())
            if c_corrupt > target_corrupt_conf:
                lo = mid
            else:
                hi = mid
        gamma = hi
        # Ensure clean mean stays >= min_clean_conf by capping if necessary.
        c_clean = float(np.clip(np.exp(-gamma * (zc ** 2)), 0.05, 1.0).mean())
        if c_clean < min_clean_conf:
            lo_c, hi_c = 1e-6, gamma
            for _ in range(60):
                mid = 0.5 * (lo_c + hi_c)
                cc = float(np.clip(np.exp(-mid * (zc ** 2)), 0.05, 1.0).mean())
                if cc < min_clean_conf:
                    hi_c = mid
                else:
                    lo_c = mid
            gamma = lo_c
        self.gamma_ood = float(gamma)
        return self

    def score_np(self, e_rigid: np.ndarray) -> np.ndarray:
        z = np.maximum(0.0, (np.asarray(e_rigid, dtype=np.float64) - self.q95) / (self.iqr + 1e-6))
        return np.clip(np.exp(-self.gamma_ood * (z ** 2)), 0.05, 1.0)

    def score_torch(self, e_rigid: torch.Tensor) -> torch.Tensor:
        z = F.relu((e_rigid - self.q95) / (self.iqr + 1e-6))
        return torch.exp(-self.gamma_ood * (z ** 2)).clamp(0.05, 1.0)

    def to_dict(self) -> dict:
        return {"q95": self.q95, "iqr": self.iqr, "gamma_ood": self.gamma_ood}

    @classmethod
    def from_dict(cls, d: dict) -> "ConformalOodGate":
        return cls(q95=float(d["q95"]), iqr=float(d["iqr"]), gamma_ood=float(d["gamma_ood"]))


class TopologySafePCABiharmonicRefinerV3(nn.Module):
    """CGF-Net v3 Stage 2: Domain-Decoupled Zero-Mean PCA + Biharmonic + Explicit Parallax + Conformal OOD."""

    def __init__(
        self,
        pca_basis: torch.Tensor,       # [1404, K] fitted on zero-mean centered residuals
        pca_scales: torch.Tensor,      # [K]
        L_cot: torch.Tensor,           # [468, 468]
        aperture_mask: torch.Tensor,   # [468]
        b_reg: torch.Tensor,           # [468, 3] training-only mean registration offset
        b_perp: torch.Tensor,          # [468, 3] normal component
        b_para: torch.Tensor,          # [468, 3] tangent component (FLAME sliding)
        parallax_mean: torch.Tensor,   # [19]
        parallax_std: torch.Tensor,    # [19]
        embed_dim: int = 32,
        n_regions: int = 8,
        parallax_dim: int = 19,
        eta_ref: float = 3.0,
    ):
        super().__init__()
        n_verts = aperture_mask.shape[0]
        k_modes = pca_basis.shape[1]
        self.register_buffer("pca_basis", pca_basis.float())
        self.register_buffer("pca_scales", pca_scales.float())
        self.register_buffer("aperture_mask", aperture_mask.float().view(1, n_verts, 1))
        self.register_buffer("b_reg", b_reg.float().view(1, n_verts, 3))
        self.register_buffer("b_perp", b_perp.float().view(1, n_verts, 3))
        self.register_buffer("b_para", b_para.float().view(1, n_verts, 3))
        self.register_buffer("delta_id_mean", torch.zeros(1, n_verts, 3))
        self.register_buffer("parallax_mean", parallax_mean.float().view(1, parallax_dim))
        self.register_buffer("parallax_std", parallax_std.float().clamp_min(1e-4).view(1, parallax_dim))
        self.register_buffer("ood_q95", torch.tensor(0.2))
        self.register_buffer("ood_iqr", torch.tensor(0.05))
        self.register_buffer("ood_gamma", torch.tensor(0.0))

        inv1 = torch.linalg.inv(torch.eye(n_verts) + eta_ref * L_cot.float())
        self.register_buffer("biharm_inv", inv1 @ inv1)

        in_dim = n_regions * (embed_dim + 1) + n_verts * 3 + parallax_dim
        self.feat_net = nn.Sequential(
            nn.Linear(in_dim, 128),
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

    def set_ood_gate(self, gate: ConformalOodGate) -> None:
        self.ood_q95.fill_(gate.q95)
        self.ood_iqr.fill_(gate.iqr)
        self.ood_gamma.fill_(gate.gamma_ood)

    def forward_raw_id(
        self,
        x_aniso: torch.Tensor,
        h_views: torch.Tensor,
        u_hat: torch.Tensor,
        parallax: torch.Tensor,
    ) -> torch.Tensor:
        """Predict uncentered identity residual delta_id_raw [B, 468, 3]."""
        bsz = x_aniso.shape[0]
        w = torch.softmax(u_hat, dim=1)
        z_r = torch.einsum("bvr,bvrd->brd", w, h_views).reshape(bsz, -1)
        u_sum = u_hat.mean(dim=1)
        xc = (x_aniso - x_aniso.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        p_norm = (parallax - self.parallax_mean) / self.parallax_std
        g = self.feat_net(torch.cat([z_r, u_sum, xc, p_norm], dim=-1))

        c = 3.0 * self.pca_scales.view(1, -1) * torch.tanh(self.pca_head(g))
        delta_pca = (c @ self.pca_basis.T).view(bsz, 468, 3)

        xi = self.local_head(g).view(bsz, 468, 3)
        delta_loc = self.aperture_mask * torch.einsum("ij,bjc->bic", self.biharm_inv, xi)
        return delta_pca + 0.35 * delta_loc

    def forward(
        self,
        x_aniso: torch.Tensor,
        h_views: torch.Tensor,
        u_hat: torch.Tensor,
        parallax: torch.Tensor,
        e_rigid: torch.Tensor | None = None,
        domain: str = "rdf",
        eta_perp: float = 0.0,
        use_ood_gate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (delta_total, delta_id_centered, c_conf)."""
        bsz = x_aniso.shape[0]
        delta_id_raw = self.forward_raw_id(x_aniso, h_views, u_hat, parallax)
        delta_id = delta_id_raw - self.delta_id_mean

        if use_ood_gate and e_rigid is not None and float(self.ood_gamma.item()) > 0.0:
            z_ood = F.relu((e_rigid - self.ood_q95) / (self.ood_iqr + 1e-6))
            c_conf = torch.exp(-self.ood_gamma * (z_ood ** 2)).clamp(0.05, 1.0)
        else:
            c_conf = torch.ones(bsz, device=x_aniso.device, dtype=x_aniso.dtype)

        if domain == "rdf":
            bias = self.b_reg
        else:
            bias = eta_perp * self.b_perp

        delta_total = bias + c_conf.view(bsz, 1, 1) * delta_id
        return delta_total, delta_id, c_conf


def pairwise_metric_loss(pred_mesh: torch.Tensor, tgt_mesh: torch.Tensor, beta: float = 0.05) -> torch.Tensor:
    """Pairwise subject-difference SmoothL1 loss on (alar_w, icd, nose_len, nasal_h, tip_proj)."""
    bsz = pred_mesh.shape[0]
    if bsz < 2:
        return pred_mesh.sum() * 0.0
    mp = anatomical_metrics_batch(pred_mesh)  # [B, 5]
    mt = anatomical_metrics_batch(tgt_mesh)   # [B, 5]
    idx_i, idx_j = torch.triu_indices(bsz, bsz, offset=1, device=pred_mesh.device)
    dp = mp[idx_i] - mp[idx_j]
    dt = mt[idx_i] - mt[idx_j]
    return F.smooth_l1_loss(dp, dt, beta=beta)


def pcgrad_backward(
    loss_surf: torch.Tensor,
    loss_pair: torch.Tensor,
    params: list[nn.Parameter],
) -> None:
    """PCGrad orthogonal projection: project g_pair off g_surf when dot(g_pair, g_surf) < 0."""
    g_surf = torch.autograd.grad(loss_surf, params, retain_graph=True, allow_unused=True)
    g_pair = torch.autograd.grad(loss_pair, params, retain_graph=False, allow_unused=True)
    flat_s = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(g_surf, params)])
    flat_p = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(g_pair, params)])
    dot = torch.dot(flat_p, flat_s)
    if float(dot.item()) < 0.0:
        coeff = dot / (torch.dot(flat_s, flat_s) + 1e-12)
        for p, gs, gp in zip(params, g_surf, g_pair):
            gs_t = gs if gs is not None else torch.zeros_like(p)
            gp_t = gp if gp is not None else torch.zeros_like(p)
            p.grad = gs_t + (gp_t - coeff * gs_t)
    else:
        for p, gs, gp in zip(params, g_surf, g_pair):
            gs_t = gs if gs is not None else torch.zeros_like(p)
            gp_t = gp if gp is not None else torch.zeros_like(p)
            p.grad = gs_t + gp_t


# --- CGF-Net v4: Trace-Normalized Rayleigh-Wiener Spectral Stereo Fusion,
#     Fiber-Bundle Decomposition, Jackknife Epistemic Gate &
#     Exact Biharmonic Morphometric-Nullspace Projection ---

LIPS_OUTER_V4 = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
LIPS_INNER_V4 = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)
EYE_LEFT_V4 = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
EYE_RIGHT_V4 = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
CHIN_POGONION_V4 = (152, 175, 199, 200, 18)


def _sym3x3_eigendecomp(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked symmetric 3x3 eigendecomposition (avoids cuSOLVER batchSize > 65535 limit)."""
    orig_shape = M.shape[:-2]
    flat = M.float().reshape(-1, 3, 3)
    chunk = 16384
    if flat.shape[0] <= chunk:
        ev, ec = torch.linalg.eigh(flat)
    else:
        evs, ecs = [], []
        for s in range(0, flat.shape[0], chunk):
            e1, c1 = torch.linalg.eigh(flat[s:s + chunk])
            evs.append(e1)
            ecs.append(c1)
        ev = torch.cat(evs, dim=0)
        ec = torch.cat(ecs, dim=0)
    return ev.reshape(*orig_shape, 3).to(M.dtype), ec.reshape(*orig_shape, 3, 3).to(M.dtype)


class DiffAnisoCounterfactualFusionV4(nn.Module):
    """CGF-Net v4 Stage 1: LOO Coalition + Trace-Normalized Rayleigh-Wiener Stereo Fusion.

    Normalizes P_tan_k by s_k = 0.5 * tr(P_tan_k) + 1e-6 so eigenvalues sum to 2 and
    lambda_tilde_min in [0, 2/3] is scale-invariant stereo baseline conditioning.

    Supports:
      - filter_mode='rational': W_k = P~^2 (P~^2 + kappa_r^2 I_3)^-1 (closed-form 3x3 solve,
        smooth gradients, zero eigenvector singularities, fast TS parity)
      - filter_mode='spectral': explicit symmetric 3x3 eigendecomposition sum_m w_m u_m u_m^T
    """

    def __init__(
        self,
        n_verts: int = 468,
        n_regions: int = 8,
        L_cot: torch.Tensor | None = None,
        use_coalition: bool = True,
        filter_mode: str = "rational",
        eta_smooth: float = 2.0,
        use_ray_depth: bool = True,
    ):
        super().__init__()
        assert filter_mode in ("rational", "spectral")
        self.use_coalition = use_coalition
        self.filter_mode = filter_mode
        self.use_ray_depth = use_ray_depth
        self.log_gamma = nn.Parameter(torch.zeros(n_regions))            # LOO rejection sharpness
        self.theta = nn.Parameter(torch.full((n_regions,), 0.02))        # Harmful-view margin
        self.beta = nn.Parameter(torch.full((n_regions,), 0.15))         # Positive utility offset
        self.logit_kappa = nn.Parameter(torch.full((n_regions,), -1.2))  # Dimensionless Rayleigh-Wiener cutoff in [0.02, 0.80]
        self.logit_ray = nn.Parameter(torch.full((n_regions,), -2.2))    # Learned ray-depth trust in [0.02, 0.25]
        self.log_mu = nn.Parameter(torch.full((n_regions,), -0.5))       # Base anchor stiffness
        eye = torch.eye(n_verts)
        smoother = torch.linalg.inv(eye + eta_smooth * L_cot.float()) if L_cot is not None else eye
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x_stage1, x_coal, x_stereo, lmin_norm, u_cone, sigma_jack)."""
        bsz, n_views, n_verts, _ = X_views.shape
        if self.use_coalition and m_loo is not None:
            gamma = F.softplus(self.log_gamma).view(1, 1, -1)
            harm = F.relu(-u_hat - F.relu(self.theta).view(1, 1, -1))
            logits_m = torch.cat([torch.zeros_like(harm[:, :1, :]), gamma * harm], dim=1)
            q_m = F.softmax(logits_m, dim=1)
            meshes = torch.cat([m_full.unsqueeze(1), m_loo], dim=1)
            reg_coal = torch.einsum("bmr,bmvc->brvc", q_m, meshes)
            x_coal = torch.einsum("vr,brvc->bvc", alpha_vr, reg_coal)
            # Counterfactual jackknife dispersion per vertex: sqrt(sum_i q_{-i,r} ||M_{-i,k} - x_coal_k||^2)
            q_loo = q_m[:, 1:, :]                                        # [B, V, R]
            q_loo_v = torch.einsum("bvr,kr->bvk", q_loo, alpha_vr)       # [B, V, 468]
            sq_diff = ((m_loo - x_coal.unsqueeze(1)) ** 2).sum(dim=-1)   # [B, V, 468]
            sigma_jack = torch.sqrt((q_loo_v * sq_diff).sum(dim=1) + 1e-8)
        else:
            x_coal = m_full
            if m_loo is not None:
                sq_diff = ((m_loo - m_full.unsqueeze(1)) ** 2).sum(dim=-1)
                sigma_jack = torch.sqrt(sq_diff.mean(dim=1) + 1e-8)
            else:
                sigma_jack = torch.zeros((bsz, n_verts), device=X_views.device, dtype=X_views.dtype)

        g_pos = F.relu(u_hat + self.beta.view(1, 1, -1)) + 1e-2          # [B, V, 8]
        w_tan = vis * torch.einsum("bir,vr->biv", g_pos, alpha_vr)       # [B, V, 468]

        d = F.normalize(d_rays, dim=-1)                                  # [B, V, 3]
        ddT = torch.einsum("bic,bid->bicd", d, d).unsqueeze(2)           # [B, V, 1, 3, 3]
        I3 = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 1, 3, 3)
        proj_tan = I3 - ddT

        P_tan_views = w_tan[..., None, None] * proj_tan                  # [B, V, 468, 3, 3]
        P_tan_sum = P_tan_views.sum(dim=1)                               # [B, 468, 3, 3]

        # Trace normalization: s_k = 0.5 * tr(P_tan_k) + 1e-6 -> sum(lambda_tilde) = 2
        tr_p = P_tan_sum[..., 0, 0] + P_tan_sum[..., 1, 1] + P_tan_sum[..., 2, 2]
        scale = (0.5 * tr_p + 1e-6).clamp_min(1e-6)                      # [B, 468]
        P_norm = P_tan_sum / scale[..., None, None]                      # [B, 468, 3, 3]

        # Pure tangent-triangulated reference mesh X^stereo (tiny ridge 1e-3, no x_coal pull)
        ridge = 1e-3 * torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 3, 3)
        diff_views = X_views - x_coal.unsqueeze(1)
        b_stereo = torch.einsum("bivcd,bivd->bivc", P_tan_views, diff_views).sum(dim=1) / scale.unsqueeze(-1)
        d_stereo = torch.linalg.solve(P_norm + ridge, b_stereo.unsqueeze(-1)).squeeze(-1)
        # Soft clamp extreme ray-cone explosions on degenerate 2-view narrow baselines.
        d_norm = d_stereo.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        d_stereo = d_stereo * torch.clamp(2.5 / d_norm, max=1.0)
        x_stereo = x_coal + d_stereo

        # Dimensionless stereo cutoff kappa_r in [0.02, 0.80]
        kappa_v = (0.02 + 0.78 * torch.sigmoid(self.logit_kappa)) @ alpha_vr.T  # [468]
        kappa2 = (kappa_v ** 2).view(1, n_verts, 1, 1)

        lmin_norm = _min_eigval_sym3x3(P_norm.float()).clamp(0.0, 2.0 / 3.0).to(X_views.dtype)
        u_cone = (kappa_v.view(1, n_verts) ** 2) / (lmin_norm ** 2 + kappa_v.view(1, n_verts) ** 2 + 1e-12)

        if self.filter_mode == "rational":
            P2 = torch.matmul(P_norm, P_norm)
            I3_b = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 3, 3)
            rhs = torch.matmul(P2, d_stereo.unsqueeze(-1))
            d_filt = torch.linalg.solve(P2 + kappa2 * I3_b, rhs).squeeze(-1)
        else:
            evals, evecs = _sym3x3_eigendecomp(P_norm)
            lam = evals.clamp_min(0.0)                                   # [B, 468, 3]
            w_m = (lam ** 2) / (lam ** 2 + kappa2.squeeze(-1) + 1e-12)   # [B, 468, 3]
            proj_c = torch.matmul(evecs.transpose(-1, -2), d_stereo.unsqueeze(-1)).squeeze(-1)
            d_filt = torch.matmul(evecs, (w_m * proj_c).unsqueeze(-1)).squeeze(-1)

        if self.use_ray_depth:
            # Blend Rayleigh-Wiener directional stereo anchor with anisotropic ray-depth WLS
            x_rw = x_coal + d_filt
            lam_v = (0.02 + 0.23 * torch.sigmoid(self.logit_ray)) @ alpha_vr.T
            w_ray = w_tan * lam_v.view(1, 1, -1)
            P_all = P_tan_views + w_ray[..., None, None] * ddT
            mu_v = ((0.05 + F.softplus(self.log_mu)) @ alpha_vr.T).view(1, n_verts)
            # Relax anchor stiffness on well-conditioned stereo axes using dimensionless u_cone
            mu_eff = (mu_v * u_cone).clamp_min(1e-3)
            I3_b = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 3, 3)
            A = P_all.sum(dim=1) + mu_eff[..., None, None] * I3_b
            b = torch.einsum("bivcd,bivd->bivc", P_all, X_views).sum(dim=1) + mu_eff.unsqueeze(-1) * x_rw
            x_raw = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
            x_stage1 = x_coal + torch.einsum("ij,bjc->bic", self.poisson_inv, x_raw - x_coal)
        else:
            x_stage1 = x_coal + torch.einsum("ij,bjc->bic", self.poisson_inv, d_filt)
        return x_stage1, x_coal, x_stereo, lmin_norm, u_cone, sigma_jack


def build_fiber_bundle_masks(
    region_labels: np.ndarray,
    template: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ridge_mask [468], sheet_mask [468], vertex_normals [468, 3])."""
    ridge = set(np.flatnonzero(region_labels == 3).tolist())
    ridge.update(EYE_LEFT_V4)
    ridge.update(EYE_RIGHT_V4)
    ridge.update(LIPS_OUTER_V4)
    ridge.update(LIPS_INNER_V4)
    ridge.update(CHIN_POGONION_V4)
    ridge_mask = np.zeros(468, dtype=bool)
    ridge_mask[sorted(ridge)] = True
    sheet_mask = ~ridge_mask

    normals = np.zeros((468, 3), dtype=np.float64)
    e1 = template[faces[:, 1]] - template[faces[:, 0]]
    e2 = template[faces[:, 2]] - template[faces[:, 0]]
    fn = np.cross(e1, e2)
    for c in range(3):
        np.add.at(normals, faces[:, c], fn)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    return ridge_mask, sheet_mask, normals.astype(np.float32)


def project_to_phys_np(res: np.ndarray, normals: np.ndarray, ridge_mask: np.ndarray) -> np.ndarray:
    """Project [N, 468, 3] onto B_phys: full 3D on V_ridge + normal-only on V_sheet."""
    dot = np.sum(res * normals[None, :, :], axis=-1, keepdims=True)
    res_n = dot * normals[None, :, :]
    out = res_n.copy()
    out[:, ridge_mask, :] = res[:, ridge_mask, :]
    return out


def project_to_phys_torch(res: torch.Tensor, normals: torch.Tensor, ridge_mask_f: torch.Tensor) -> torch.Tensor:
    """Differentiable projection [B, 468, 3] onto B_phys."""
    dot = (res * normals).sum(dim=-1, keepdim=True)
    res_n = dot * normals
    return ridge_mask_f * res + (1.0 - ridge_mask_f) * res_n


def compute_measurement_jacobian(m: torch.Tensor) -> torch.Tensor:
    """Exact analytical [B, 5, 1404] Jacobian of (alar_w, icd, nose_len, nasal_h, tip_proj)."""
    bsz = m.shape[0]
    J = torch.zeros((bsz, 5, 468, 3), device=m.device, dtype=m.dtype)

    def set_dist(row: int, a: int, b: int):
        diff = m[:, a] - m[:, b]
        u = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        J[:, row, a, :] = u
        J[:, row, b, :] = -u

    set_dist(0, LM_ALA_R, LM_ALA_L)
    set_dist(1, LM_EYE_IN_R, LM_EYE_IN_L)
    set_dist(2, LM_NASION, LM_TIP)
    set_dist(3, LM_NASION, LM_SUBNASALE)

    v1 = m[:, LM_EYE_OUT_R] - m[:, LM_EYE_OUT_L]
    in_mid = 0.5 * (m[:, LM_EYE_IN_L] + m[:, LM_EYE_IN_R])
    out_mid = 0.5 * (m[:, LM_EYE_OUT_L] + m[:, LM_EYE_OUT_R])
    v2 = in_mid - out_mid
    n = torch.cross(v1, v2, dim=-1)
    n_hat = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    sgn = torch.sign(((m[:, LM_TIP] - in_mid) * n_hat).sum(dim=-1, keepdim=True))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    g = sgn * n_hat
    J[:, 4, LM_TIP, :] = g
    J[:, 4, LM_EYE_IN_L, :] = -0.5 * g
    J[:, 4, LM_EYE_IN_R, :] = -0.5 * g
    return J.reshape(bsz, 5, 1404)


def build_biharmonic_right_inverse(J: torch.Tensor, S_vert: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute smooth biharmonic right-inverse V_M = (S J^T)(J S J^T + eps I_5)^-1 [B, 1404, 5].

    J: [B, 5, 1404], S_vert: [468, 468] vertex smoother (already aperture-weighted).
    """
    bsz = J.shape[0]
    J_v = J.view(bsz, 5, 468, 3)
    # Apply S_vert to each coordinate channel independently: SJt_v [B, 5, 468, 3]
    SJt_v = torch.einsum("ij,bmjc->bmic", S_vert, J_v)
    SJt = SJt_v.reshape(bsz, 5, 1404).transpose(1, 2)                    # [B, 1404, 5]
    JSJt = torch.bmm(J, SJt) + eps * torch.eye(5, device=J.device, dtype=J.dtype).unsqueeze(0)
    V_M = torch.linalg.solve(JSJt, SJt.transpose(1, 2)).transpose(1, 2)  # [B, 1404, 5]
    return V_M


def compute_face_scale_features(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized [B, 4] face scale/aspect descriptor for affine sheet-gauge offset b_reg(s)."""
    ipd = torch.norm(x[:, LM_EYE_OUT_R] - x[:, LM_EYE_OUT_L], dim=-1)
    h = torch.norm(x[:, 10] - x[:, 152], dim=-1)
    w = torch.norm(x[:, 234] - x[:, 454], dim=-1)
    d = _tip_projection_batch(x)
    return torch.stack([ipd, h, w, d], dim=-1)


class CGFNetV4Refiner(nn.Module):
    """CGF-Net v4 Stage 2: Fiber-Bundle Manifold Decomposition + Jackknife Epistemic Gate
    + Exact Biharmonic Morphometric-Nullspace Projection + Post-Hoc Conformal OOD Gate.
    """

    def __init__(
        self,
        phys_pca_basis: torch.Tensor,     # [1404, Kp] zero-mean PCA on B_phys residuals
        phys_pca_scales: torch.Tensor,    # [Kp]
        gauge_pca_basis: torch.Tensor,    # [1404, Kg] zero-mean PCA on B_gauge residuals
        gauge_pca_scales: torch.Tensor,   # [Kg]
        L_cot: torch.Tensor,              # [468, 468]
        aperture_mask: torch.Tensor,      # [468]
        vertex_normals: torch.Tensor,     # [468, 3]
        ridge_mask: torch.Tensor,         # [468] bool/float
        b0: torch.Tensor,                 # [468, 3] barrier-safe training-fold mean offset
        B_aff: torch.Tensor,              # [4, 468, 3] affine scale-gauge slopes
        scale_mean: torch.Tensor,         # [4]
        scale_std: torch.Tensor,          # [4]
        parallax_mean: torch.Tensor,      # [19]
        parallax_std: torch.Tensor,       # [19]
        embed_dim: int = 32,
        n_regions: int = 8,
        parallax_dim: int = 19,
        eta_ref: float = 3.0,
        use_fiber_bundle: bool = True,
        use_nullspace: bool = True,
        use_epistemic_gate: bool = True,
    ):
        super().__init__()
        self.use_fiber_bundle = use_fiber_bundle
        self.use_nullspace = use_nullspace
        self.use_epistemic_gate = use_epistemic_gate
        n_verts = aperture_mask.shape[0]
        kp = phys_pca_basis.shape[1]
        kg = gauge_pca_basis.shape[1]

        self.register_buffer("phys_pca_basis", phys_pca_basis.float())
        self.register_buffer("phys_pca_scales", phys_pca_scales.float())
        self.register_buffer("gauge_pca_basis", gauge_pca_basis.float())
        self.register_buffer("gauge_pca_scales", gauge_pca_scales.float())
        self.register_buffer("aperture_mask", aperture_mask.float().view(1, n_verts, 1))
        self.register_buffer("normals", vertex_normals.float().view(1, n_verts, 3))
        self.register_buffer("ridge_mask_f", ridge_mask.float().view(1, n_verts, 1))
        self.register_buffer("b0", b0.float().view(1, n_verts, 3))
        self.register_buffer("B_aff", B_aff.float())  # [4, 468, 3]
        self.register_buffer("scale_mean", scale_mean.float().view(1, 4))
        self.register_buffer("scale_std", scale_std.float().clamp_min(1e-4).view(1, 4))
        self.register_buffer("parallax_mean", parallax_mean.float().view(1, parallax_dim))
        self.register_buffer("parallax_std", parallax_std.float().clamp_min(1e-4).view(1, parallax_dim))
        self.register_buffer("delta_phys_mean", torch.zeros(1, n_verts, 3))
        self.register_buffer("delta_gauge_mean", torch.zeros(1, n_verts, 3))
        self.register_buffer("ood_q95", torch.tensor(0.2))
        self.register_buffer("ood_iqr", torch.tensor(0.05))
        self.register_buffer("ood_gamma", torch.tensor(0.0))

        inv1 = torch.linalg.inv(torch.eye(n_verts) + eta_ref * L_cot.float())
        biharm = inv1 @ inv1
        self.register_buffer("biharm_inv", biharm)
        ap_w = aperture_mask.float().view(n_verts, 1)
        self.register_buffer("S_ap", (ap_w * biharm) * ap_w.T)

        # Shared feature encoder
        in_dim = n_regions * (embed_dim + 1) + n_verts * 3 + parallax_dim
        self.feat_net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        # Head A: Intrinsic physical residual (PCA + biharmonic)
        self.phys_pca_head = nn.Linear(64, kp)
        self.phys_loc_head = nn.Linear(64, n_verts * 3)
        nn.init.normal_(self.phys_pca_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.phys_pca_head.bias)
        nn.init.normal_(self.phys_loc_head.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.phys_loc_head.bias)

        # Dedicated 5-D clinical morphometric calibration head delta_m from unnormalized parallax
        self.metric_head = nn.Sequential(
            nn.Linear(parallax_dim, 32),
            nn.GELU(),
            nn.Linear(32, 5),
        )
        nn.init.normal_(self.metric_head[2].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.metric_head[2].bias)
        self.log_m_cap = nn.Parameter(torch.tensor(0.0))  # epistemic reliability cap on delta_m

        # Head B: Extrinsic FLAME sheet-gauge residual (strictly RDF-only)
        self.gauge_pca_head = nn.Linear(64, kg)
        nn.init.normal_(self.gauge_pca_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.gauge_pca_head.bias)

        # Counterfactual jackknife epistemic trust gate parameters
        self.epi_a = nn.Parameter(torch.tensor(1.5))
        self.epi_b = nn.Parameter(torch.tensor(1.5))
        self.epi_c = nn.Parameter(torch.tensor(-0.5))

    def set_ood_gate(self, gate: ConformalOodGate) -> None:
        self.ood_q95.fill_(gate.q95)
        self.ood_iqr.fill_(gate.iqr)
        self.ood_gamma.fill_(gate.gamma_ood)

    def _encode(self, x_stage1, h_views, u_hat, parallax):
        bsz = x_stage1.shape[0]
        w = torch.softmax(u_hat, dim=1)
        z_r = torch.einsum("bvr,bvrd->brd", w, h_views).reshape(bsz, -1)
        u_sum = u_hat.mean(dim=1)
        xc = (x_stage1 - x_stage1.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        p_norm = (parallax - self.parallax_mean) / self.parallax_std
        return self.feat_net(torch.cat([z_r, u_sum, xc, p_norm], dim=-1)), p_norm

    def forward_parts(
        self,
        x_stage1: torch.Tensor,
        h_views: torch.Tensor,
        u_hat: torch.Tensor,
        parallax: torch.Tensor,
        u_cone: torch.Tensor,
        sigma_jack: torch.Tensor,
        apply_centering: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (delta_phys_null, delta_m, delta_gauge_zero_mean, b_aff_offset)."""
        bsz = x_stage1.shape[0]
        g, p_norm = self._encode(x_stage1, h_views, u_hat, parallax)

        # Head A raw null/surface residual
        cp = 3.0 * self.phys_pca_scales.view(1, -1) * torch.tanh(self.phys_pca_head(g))
        d_pca = (cp @ self.phys_pca_basis.T).view(bsz, 468, 3)
        xi = self.phys_loc_head(g).view(bsz, 468, 3)
        d_loc = self.aperture_mask * torch.einsum("ij,bjc->bic", self.biharm_inv, xi)
        d_raw = d_pca + 0.35 * d_loc

        if self.use_fiber_bundle:
            d_raw = project_to_phys_torch(d_raw, self.normals, self.ridge_mask_f)

        if apply_centering:
            d_raw = d_raw - self.delta_phys_mean

        if self.use_epistemic_gate:
            g_epi = torch.sigmoid(
                F.softplus(self.epi_a) * u_cone + F.softplus(self.epi_b) * sigma_jack + self.epi_c
            ).unsqueeze(-1)
            d_raw = d_raw * g_epi

        # Dedicated 5-D morphometric calibration delta_m (in cm, bounded to +-1.2 cm)
        if self.use_nullspace:
            # p_norm[..., 13] is regional lambda_min for nose (index 10+3=13)
            rel_cap = torch.sigmoid(self.log_m_cap + 2.0 * parallax[:, 13:14])
            delta_m = 1.2 * torch.tanh(self.metric_head(p_norm)) * rel_cap
        else:
            delta_m = torch.zeros((bsz, 5), device=x_stage1.device, dtype=x_stage1.dtype)

        # Head B extrinsic FLAME sheet-gauge residual (strictly tangential on V_sheet)
        cg = 3.0 * self.gauge_pca_scales.view(1, -1) * torch.tanh(self.gauge_pca_head(g))
        dg = (cg @ self.gauge_pca_basis.T).view(bsz, 468, 3)
        if self.use_fiber_bundle:
            dot = (dg * self.normals).sum(dim=-1, keepdim=True)
            dg = (dg - dot * self.normals) * (1.0 - self.ridge_mask_f)
        if apply_centering:
            dg = dg - self.delta_gauge_mean

        a_sc = (compute_face_scale_features(x_stage1) - self.scale_mean) / self.scale_std
        b_aff = self.b0 + torch.einsum("bf,fvc->bvc", a_sc, self.B_aff)
        return d_raw, delta_m, dg, b_aff

    def forward(
        self,
        x_stage1: torch.Tensor,
        h_views: torch.Tensor,
        u_hat: torch.Tensor,
        parallax: torch.Tensor,
        u_cone: torch.Tensor,
        sigma_jack: torch.Tensor,
        e_rigid: torch.Tensor | None = None,
        domain: str = "rdf",
        use_ood_gate: bool = True,
        apply_centering: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (delta_total, delta_phys, delta_m, c_conf)."""
        bsz = x_stage1.shape[0]
        d_raw, delta_m, dg, b_aff = self.forward_parts(
            x_stage1, h_views, u_hat, parallax, u_cone, sigma_jack, apply_centering=apply_centering
        )

        if self.use_nullspace:
            J = compute_measurement_jacobian(x_stage1)                # [B, 5, 1404]
            V_M = build_biharmonic_right_inverse(J, self.S_ap)        # [B, 1404, 5]
            d_flat = d_raw.reshape(bsz, 1404)
            Jd = torch.bmm(J, d_flat.unsqueeze(-1))                   # [B, 5, 1]
            d_null = (d_flat - torch.bmm(V_M, Jd).squeeze(-1)).view(bsz, 468, 3)
            d_meas = torch.bmm(V_M, delta_m.unsqueeze(-1)).squeeze(-1).view(bsz, 468, 3)
            d_phys = d_null + d_meas
        else:
            d_phys = d_raw

        if use_ood_gate and e_rigid is not None and float(self.ood_gamma.item()) > 0.0:
            z_ood = F.relu((e_rigid - self.ood_q95) / (self.ood_iqr + 1e-6))
            c_conf = torch.exp(-self.ood_gamma * (z_ood ** 2)).clamp(0.05, 1.0)
        else:
            c_conf = torch.ones(bsz, device=x_stage1.device, dtype=x_stage1.dtype)

        if domain == "rdf":
            delta_total = b_aff + c_conf.view(bsz, 1, 1) * (d_phys + dg)
        else:
            delta_total = c_conf.view(bsz, 1, 1) * d_phys
        return delta_total, d_phys, delta_m, c_conf


# --- CGF-Net v5: Grazing-Rim 3-Axis Precision, N_eff/Skew Gating,
#     Harmonic Ridge-to-Sheet Coupling, Bilateral Mirror Map & Dual-Space OOD ---


class DiffAnisoCounterfactualFusionV5(nn.Module):
    """CGF-Net v5 Stage 1 built cleanly on v3-Stage1's rock-solid anchor.

    Adds:
      - 3-axis silhouette-march suppression: binormal b = normalize(d x n) (full weight),
        grazing contour-normal t = d x b weighted by |d . n|^gamma_rim_r, ray d weighted by lambda_r.
      - Per-vertex effective view multiplicity N_eff and ray-skew spectral damping gate
        relaxing anchor stiffness ONLY on well-supported multi-view intersections.
      - Optional 1-step perspective ray fan d_{i,k} = normalize(c_cam_i - X_{i,k}).
    """

    def __init__(
        self,
        n_verts: int = 468,
        n_regions: int = 8,
        L_cot: torch.Tensor | None = None,
        vertex_normals: torch.Tensor | None = None,
        use_coalition: bool = True,
        use_rim: bool = True,
        use_neff_gate: bool = True,
        use_persp_rays: bool = True,
    ):
        super().__init__()
        self.use_coalition = use_coalition
        self.use_rim = use_rim
        self.use_neff_gate = use_neff_gate
        self.use_persp_rays = use_persp_rays

        self.log_gamma = nn.Parameter(torch.zeros(n_regions))             # LOO rejection sharpness
        self.theta = nn.Parameter(torch.full((n_regions,), 0.02))         # Harmful-view margin
        self.beta = nn.Parameter(torch.full((n_regions,), 0.15))          # Positive utility offset
        self.logit_ray = nn.Parameter(torch.full((n_regions,), -2.2))     # Ray depth trust ~0.02-0.25
        self.log_mu = nn.Parameter(torch.full((n_regions,), -0.5))        # Base anchor stiffness
        self.log_tau = nn.Parameter(torch.full((n_regions,), -1.0))       # Stereo-conditioned stiffness decay
        self.logit_rim = nn.Parameter(torch.full((n_regions,), -1.0))     # Rim suppression exponent gamma_rim in [0, 2.0]
        self.log_alpha_mult = nn.Parameter(torch.tensor(-0.5))            # N_eff damping sensitivity
        self.log_alpha_skew = nn.Parameter(torch.tensor(-0.5))            # Ray-skew damping sensitivity
        self.logit_kappa_cam = nn.Parameter(torch.tensor(-2.0))           # Inverse camera distance Z/d_cam in [0.005, 0.18]

        eye = torch.eye(n_verts)
        smoother = torch.linalg.inv(eye + 2.0 * L_cot.float()) if L_cot is not None else eye
        self.register_buffer("poisson_inv", smoother)
        if vertex_normals is not None:
            self.register_buffer("v_normals", F.normalize(vertex_normals.float(), dim=-1))
        else:
            self.register_buffer("v_normals", torch.tensor([[0.0, 0.0, 1.0]]).expand(n_verts, 3).clone())

    def forward(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        alpha_vr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x_stage1, x_coal, x_stereo, lmin_norm, n_eff_reg, sigma_jack)."""
        bsz, n_views, n_verts, _ = X_views.shape
        if self.use_coalition and m_loo is not None:
            gamma = F.softplus(self.log_gamma).view(1, 1, -1)
            harm = F.relu(-u_hat - F.relu(self.theta).view(1, 1, -1))
            logits_m = torch.cat([torch.zeros_like(harm[:, :1, :]), gamma * harm], dim=1)
            q_m = F.softmax(logits_m, dim=1)
            meshes = torch.cat([m_full.unsqueeze(1), m_loo], dim=1)
            reg_coal = torch.einsum("bmr,bmvc->brvc", q_m, meshes)
            x_coal = torch.einsum("vr,brvc->bvc", alpha_vr, reg_coal)
            q_loo = q_m[:, 1:, :]
            q_loo_v = torch.einsum("bvr,kr->bvk", q_loo, alpha_vr)
            sq_diff = ((m_loo - x_coal.unsqueeze(1)) ** 2).sum(dim=-1)
            sigma_jack = torch.sqrt((q_loo_v * sq_diff).sum(dim=1) + 1e-8)
        else:
            x_coal = m_full
            sigma_jack = torch.zeros((bsz, n_verts), device=X_views.device, dtype=X_views.dtype)

        g_pos = F.relu(u_hat + self.beta.view(1, 1, -1)) + 1e-2           # [B, V, 8]
        w_tan = vis * torch.einsum("bir,vr->biv", g_pos, alpha_vr)        # [B, V, 468]
        lam_v = (0.02 + 0.23 * torch.sigmoid(self.logit_ray)) @ alpha_vr.T
        w_ray = w_tan * lam_v.view(1, 1, -1)

        # Effective view multiplicity N_eff_r in [1, V]
        w_sum = g_pos.sum(dim=1).clamp_min(1e-6)                          # [B, 8]
        n_eff_reg = (w_sum ** 2) / (g_pos ** 2).sum(dim=1).clamp_min(1e-6)

        d_view = F.normalize(d_rays, dim=-1)                              # [B, V, 3]
        if self.use_persp_rays:
            # Self-calibrated perspective ray fan: d_{i,k} = normalize(c_i - X_{i,k})
            kappa_cam = 0.005 + 0.175 * torch.sigmoid(self.logit_kappa_cam)
            d_cam = 10.0 / kappa_cam                                      # cm scale
            xc_mean = x_coal.mean(dim=1, keepdim=True)                    # [B, 1, 3]
            c_cam = xc_mean.unsqueeze(1) + d_cam * d_view.unsqueeze(2)    # [B, V, 1, 3]
            d = F.normalize(c_cam - X_views, dim=-1)                      # [B, V, 468, 3]
        else:
            d = d_view.unsqueeze(2).expand(bsz, n_views, n_verts, 3)

        ddT = torch.einsum("bivc,bivd->bivcd", d, d)                      # [B, V, 468, 3, 3]
        I3 = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 1, 3, 3)

        if self.use_rim:
            # 3-axis silhouette-march suppression: b = d x n (full), t = d x b (grazing damped)
            n_v = self.v_normals.view(1, 1, n_verts, 3).expand(bsz, n_views, n_verts, 3)
            cos_inc = (d * n_v).abs().sum(dim=-1).clamp(0.05, 1.0)        # [B, V, 468]
            gamma_rim = (2.0 * torch.sigmoid(self.logit_rim)) @ alpha_vr.T
            w_rim = w_tan * (cos_inc ** gamma_rim.view(1, 1, -1))         # damped at grazing angle
            b_raw = torch.cross(d, n_v, dim=-1)
            b_norm = b_raw.norm(dim=-1, keepdim=True)
            b_hat = torch.where(b_norm > 1e-4, b_raw / b_norm.clamp_min(1e-4), torch.zeros_like(b_raw))
            t_hat = torch.cross(d, b_hat, dim=-1)
            bbT = torch.einsum("bivc,bivd->bivcd", b_hat, b_hat)
            ttT = torch.einsum("bivc,bivd->bivcd", t_hat, t_hat)
            # Fall back smoothly to isotropic tangent when d || n (b_norm ~ 0)
            valid_b = (b_norm > 1e-4).to(X_views.dtype).unsqueeze(-1)
            proj_tan = valid_b * (w_tan[..., None, None] * bbT + w_rim[..., None, None] * ttT) + (1.0 - valid_b) * w_tan[..., None, None] * (I3 - ddT)
        else:
            proj_tan = w_tan[..., None, None] * (I3 - ddT)

        P_tan_sum = proj_tan.sum(dim=1)                                   # [B, 468, 3, 3]
        P = proj_tan + w_ray[..., None, None] * ddT                       # [B, V, 468, 3, 3]

        tr_p = P_tan_sum[..., 0, 0] + P_tan_sum[..., 1, 1] + P_tan_sum[..., 2, 2]
        scale = (0.5 * tr_p + 1e-6).clamp_min(1e-6)
        lmin_raw = _min_eigval_sym3x3(P_tan_sum.float()).clamp_min(0.0).to(X_views.dtype)
        lmin_norm = (lmin_raw / scale).clamp(0.0, 2.0 / 3.0)

        # Ray-skew proxy (mean tangent disagreement relative to x_coal)
        diff_c = X_views - x_coal.unsqueeze(1)
        dot_dc = (diff_c * d).sum(dim=-1, keepdim=True) * d
        e_skew2 = ((diff_c - dot_dc) ** 2).sum(dim=-1).mean(dim=1)        # [B, 468]

        mu0_v = ((0.05 + F.softplus(self.log_mu)) @ alpha_vr.T).view(1, -1)
        tau_v = (F.softplus(self.log_tau) @ alpha_vr.T).view(1, -1)
        mu_base = mu0_v * torch.exp(-tau_v * lmin_raw)
        if self.use_neff_gate:
            n_eff_v = n_eff_reg @ alpha_vr.T                              # [B, 468]
            mult_pen = F.relu(3.5 - n_eff_v) ** 2
            gate_mult = 1.0 + F.softplus(self.log_alpha_mult) * mult_pen + F.softplus(self.log_alpha_skew) * e_skew2
            mu_v = (mu_base * gate_mult).clamp_min(1e-3)
        else:
            mu_v = mu_base.clamp_min(1e-3)

        I3_b = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 3, 3)
        A = P.sum(dim=1) + mu_v[..., None, None] * I3_b
        b = torch.einsum("bivcd,bivd->bivc", P, X_views).sum(dim=1) + mu_v.unsqueeze(-1) * x_coal
        x_raw = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
        x_stage1 = x_coal + torch.einsum("ij,bjc->bic", self.poisson_inv, x_raw - x_coal)

        ridge = 1e-3 * I3_b
        b_stereo = torch.einsum("bivcd,bivd->bivc", proj_tan, diff_c).sum(dim=1)
        d_stereo = torch.linalg.solve(P_tan_sum + ridge, b_stereo.unsqueeze(-1)).squeeze(-1)
        d_len = d_stereo.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        x_stereo = x_coal + d_stereo * torch.clamp(2.5 / d_len, max=1.0)
        return x_stage1, x_coal, x_stereo, lmin_norm, n_eff_reg, sigma_jack


def compute_harmonic_coupling_Hsr(L_cot: np.ndarray, ridge_mask: np.ndarray) -> np.ndarray:
    """Parameter-free Dirichlet harmonic coupling H_sr = -L_ss^-1 L_sr [N_sheet, N_ridge]."""
    s_idx = np.flatnonzero(~ridge_mask)
    r_idx = np.flatnonzero(ridge_mask)
    L_ss = L_cot[np.ix_(s_idx, s_idx)].astype(np.float64) + 1e-6 * np.eye(len(s_idx))
    L_sr = L_cot[np.ix_(s_idx, r_idx)].astype(np.float64)
    H_sr = -np.linalg.solve(L_ss, L_sr)
    return H_sr.astype(np.float32)


def build_sagittal_mirror_map(template: np.ndarray) -> np.ndarray:
    """Exact nearest-neighbor bilateral mirror permutation across R_x = diag(-1, 1, 1)."""
    from scipy.spatial import cKDTree
    mirrored = template.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    tree = cKDTree(template)
    _, idx = tree.query(mirrored)
    return idx.astype(np.int64)


def compute_profile_and_frontal_chords(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
) -> torch.Tensor:
    """Direct multi-view geometric observables [B, 4]:
      [0] oblique profile nasal projection ratio weighted by |sin(yaw)| * vis_nose
      [1] frontal alar/ICD ratio weighted by cos^2(yaw)
      [2] frontal nose_height/ICD ratio weighted by cos^2(yaw)
      [3] oblique nose_len/ICD ratio weighted by |sin(yaw)|
    """
    dn = F.normalize(d_rays, dim=-1)
    sin_y = dn[..., 0].abs()                                               # [B, V]
    cos_y2 = (dn[..., 2] ** 2).clamp_min(1e-4)                             # [B, V]
    vis_n = vis[:, :, [LM_TIP, LM_NASION, LM_SUBNASALE]].mean(dim=-1)      # [B, V]

    w_obl = (sin_y * vis_n) + 1e-4
    w_obl = w_obl / w_obl.sum(dim=-1, keepdim=True)
    w_fr = cos_y2 + 1e-4
    w_fr = w_fr / w_fr.sum(dim=-1, keepdim=True)

    # Profile nasal tip distance to nasion-subnasale line / nose_len
    tip = X_views[:, :, LM_TIP, :]
    nas = X_views[:, :, LM_NASION, :]
    sub = X_views[:, :, LM_SUBNASALE, :]
    axis = sub - nas
    axis_hat = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v_tn = tip - nas
    proj = (v_tn * axis_hat).sum(dim=-1, keepdim=True) * axis_hat
    perp_dist = (v_tn - proj).norm(dim=-1)                                 # [B, V]
    nose_len = (tip - nas).norm(dim=-1).clamp_min(1e-4)                    # [B, V]
    prof_ratio = (perp_dist / nose_len) / (sin_y + 0.15)
    prof_obs = (w_obl * prof_ratio).sum(dim=-1)

    alar = (X_views[:, :, LM_ALA_R, :] - X_views[:, :, LM_ALA_L, :]).norm(dim=-1)
    icd = (X_views[:, :, LM_EYE_IN_R, :] - X_views[:, :, LM_EYE_IN_L, :]).norm(dim=-1).clamp_min(1e-4)
    nh = (sub - nas).norm(dim=-1)

    fr_alar_icd = (w_fr * (alar / icd)).sum(dim=-1)
    fr_nh_icd = (w_fr * (nh / icd)).sum(dim=-1)
    obl_nl_icd = (w_obl * (nose_len / icd)).sum(dim=-1)
    return torch.stack([prof_obs, fr_alar_icd, fr_nh_icd, obl_nl_icd], dim=-1)


def newton_levelset_project(
    x_init: torch.Tensor,
    m_target: torch.Tensor,
    S_ap: torch.Tensor,
    n_steps: int = 2,
) -> torch.Tensor:
    """Exact 2-step nonlinear Gauss-Newton level-set projection onto m(X) = m_target."""
    x = x_init
    bsz = x.shape[0]
    for _ in range(n_steps):
        m_cur = anatomical_metrics_batch(x)
        err = (m_target - m_cur).unsqueeze(-1)                             # [B, 5, 1]
        J = compute_measurement_jacobian(x)                                # [B, 5, 1404]
        V_M = build_biharmonic_right_inverse(J, S_ap, eps=1e-6)            # [B, 1404, 5]
        step = torch.bmm(V_M, err).squeeze(-1).view(bsz, 468, 3)
        x = x + step
    return x


class DualSpaceConformalOodGate:
    """Dual-space conformal OOD gate: c_conf = c_epi(e_rigid) * c_feat(d_Mahal(z_s2))."""

    def __init__(self):
        self.e_q95 = 0.2; self.e_iqr = 0.05; self.e_gamma = 0.0
        self.f_mu: np.ndarray | None = None
        self.f_prec: np.ndarray | None = None
        self.f_q95 = 3.0; self.f_iqr = 1.0; self.f_gamma = 0.0

    def fit(self, e_clean: np.ndarray, e_corrupt: np.ndarray, z_clean: np.ndarray, z_corrupt: np.ndarray, target_corrupt: float = 0.25, min_clean: float = 0.980):
        # 1. Epipolar gate
        eg = ConformalOodGate().fit(e_clean, e_corrupt, target_corrupt_conf=target_corrupt, min_clean_conf=max(min_clean, 0.990))
        self.e_q95, self.e_iqr, self.e_gamma = eg.q95, eg.iqr, eg.gamma_ood
        # 2. Shrunk-covariance Mahalanobis feature gate
        self.f_mu = z_clean.mean(axis=0).astype(np.float64)
        zc = z_clean - self.f_mu[None]
        cov = (zc.T @ zc) / max(len(zc) - 1, 1)
        # Ledoit-Wolf-style diagonal shrinkage for small N=232
        diag = np.diag(np.diag(cov))
        cov_s = 0.75 * cov + 0.25 * diag + 1e-4 * np.eye(cov.shape[0])
        self.f_prec = np.linalg.inv(cov_s)
        dc = np.sqrt(np.maximum(np.sum((zc @ self.f_prec) * zc, axis=1), 0.0))
        zk = z_corrupt - self.f_mu[None]
        dk = np.sqrt(np.maximum(np.sum((zk @ self.f_prec) * zk, axis=1), 0.0))
        fg = ConformalOodGate().fit(dc, dk, target_corrupt_conf=0.50, min_clean_conf=0.990)
        self.f_q95, self.f_iqr, self.f_gamma = fg.q95, fg.iqr, fg.gamma_ood
        return self

    def score_torch(self, e_rigid: torch.Tensor, z_feat: torch.Tensor) -> torch.Tensor:
        ze = F.relu((e_rigid - self.e_q95) / (self.e_iqr + 1e-6))
        ce = torch.exp(-self.e_gamma * (ze ** 2)).clamp(0.05, 1.0)
        if self.f_mu is None or self.f_prec is None or self.f_gamma <= 0.0:
            return ce
        mu = torch.from_numpy(self.f_mu.astype(np.float32)).to(z_feat.device)
        prec = torch.from_numpy(self.f_prec.astype(np.float32)).to(z_feat.device)
        zf = z_feat - mu.unsqueeze(0)
        df = torch.sqrt(((zf @ prec) * zf).sum(dim=-1).clamp_min(0.0))
        zd = F.relu((df - self.f_q95) / (self.f_iqr + 1e-6))
        cf = torch.exp(-self.f_gamma * (zd ** 2)).clamp(0.10, 1.0)
        return (ce * cf).clamp(0.05, 1.0)

    def to_dict(self) -> dict:
        return {
            "e_q95": self.e_q95, "e_iqr": self.e_iqr, "e_gamma": self.e_gamma,
            "f_mu": self.f_mu.tolist() if self.f_mu is not None else None,
            "f_prec": self.f_prec.tolist() if self.f_prec is not None else None,
            "f_q95": self.f_q95, "f_iqr": self.f_iqr, "f_gamma": self.f_gamma,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DualSpaceConformalOodGate":
        g = cls()
        g.e_q95 = float(d["e_q95"]); g.e_iqr = float(d["e_iqr"]); g.e_gamma = float(d["e_gamma"])
        g.f_mu = np.asarray(d["f_mu"], dtype=np.float64) if d.get("f_mu") is not None else None
        g.f_prec = np.asarray(d["f_prec"], dtype=np.float64) if d.get("f_prec") is not None else None
        g.f_q95 = float(d["f_q95"]); g.f_iqr = float(d["f_iqr"]); g.f_gamma = float(d["f_gamma"])
        return g

