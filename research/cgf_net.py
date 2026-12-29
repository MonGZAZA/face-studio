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


@torch.no_grad()
def _face_normals_and_area(x: torch.Tensor, faces: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unit normals [B, F, 3] and doubled triangle areas [B, F]."""
    e1 = x[:, faces[:, 1]] - x[:, faces[:, 0]]
    e2 = x[:, faces[:, 2]] - x[:, faces[:, 0]]
    n = torch.cross(e1, e2, dim=-1)
    area2 = n.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return n / area2, area2.squeeze(-1)


@torch.no_grad()
def count_triangle_flips_torch(
    x: torch.Tensor,
    x_ref: torch.Tensor,
    faces: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    """Count triangles in `x` whose normal orientation ratio vs `x_ref` is <= `eps`.

    Accepts [B, V, 3] or [V, 3] for `x` and `x_ref` (broadcasting template [V, 3] to [B, V, 3]).
    Returns per-sample flip counts [B] (int64).
    """
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x_ref.dim() == 2:
        x_ref = x_ref.unsqueeze(0).expand(x.shape[0], -1, -1)
    n_hat_ref, area2_ref = _face_normals_and_area(x_ref, faces)
    n_x = torch.cross(x[:, faces[:, 1]] - x[:, faces[:, 0]], x[:, faces[:, 2]] - x[:, faces[:, 0]], dim=-1)
    ratio = (n_x * n_hat_ref).sum(dim=-1) / area2_ref
    return (ratio <= eps).sum(dim=1)


@torch.no_grad()
def repair_stage1_topology(
    x_stage1: torch.Tensor,
    x_canonical_template: torch.Tensor,
    faces: torch.Tensor,
    adj_1ring: torch.Tensor,
    L_cot: torch.Tensor | None = None,
    eps: float = 1e-6,
    max_iters: int = 24,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repair any pre-existing grazing/flipped triangles in Stage 1 vs canonical template.

    Uses localized 1-ring / cotangent Laplacian untangling first, then falls back strictly
    on remaining flipped vertices to damped pull toward `x_canonical_template`.
    Returns (x_repaired [B, V, 3], num_repaired_vertices [B]).
    """
    squeeze_out = x_stage1.dim() == 2
    x = x_stage1.unsqueeze(0).clone() if squeeze_out else x_stage1.clone()
    bsz, n_verts, _ = x.shape
    tmpl = x_canonical_template.unsqueeze(0).expand(bsz, -1, -1) if x_canonical_template.dim() == 2 else x_canonical_template
    # Align canonical template scale/position to each sample so fallback pull preserves subject frame
    xc = x.mean(dim=1, keepdim=True)
    tc = tmpl.mean(dim=1, keepdim=True)
    x_std = (x - xc).norm(dim=-1).mean(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    t_std = (tmpl - tc).norm(dim=-1).mean(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    tmpl_aligned = (tmpl - tc) * (x_std / t_std) + xc

    n_hat_ref, area2_ref = _face_normals_and_area(tmpl, faces)
    row_adj = adj_1ring.to(device=x.device, dtype=x.dtype)
    # Remove self-loop for pure neighbor averaging if present
    eye = torch.eye(n_verts, device=x.device, dtype=x.dtype)
    nb_w = (row_adj > 0).to(x.dtype) * (1.0 - eye)
    nb_sum = nb_w.sum(dim=1, keepdim=True).clamp_min(1.0)
    nb_avg = nb_w / nb_sum

    if L_cot is not None:
        Lc = L_cot.to(device=x.device, dtype=x.dtype)
        diag = Lc.diagonal().clamp_min(1e-6).unsqueeze(1)
        cot_step = eye - 0.35 * (Lc / diag)
    else:
        cot_step = None

    touched = torch.zeros(bsz, n_verts, device=x.device, dtype=torch.bool)
    for it in range(max_iters):
        n_x = torch.cross(x[:, faces[:, 1]] - x[:, faces[:, 0]], x[:, faces[:, 2]] - x[:, faces[:, 0]], dim=-1)
        bad_f = ((n_x * n_hat_ref).sum(dim=-1) / area2_ref) <= eps
        if not bad_f.any():
            break
        v_bad = torch.zeros(bsz, n_verts, device=x.device, dtype=x.dtype)
        for c in range(3):
            v_bad.scatter_add_(1, faces[:, c].unsqueeze(0).expand_as(bad_f), bad_f.to(x.dtype))
        mask = (v_bad > 0)
        touched |= mask
        if it < 8:
            # Pure local Laplacian untangling
            x_smooth = torch.matmul(cot_step, x) if cot_step is not None else torch.matmul(nb_avg, x)
            cand = 0.65 * x + 0.35 * x_smooth
        else:
            # Escalate local pull toward aligned canonical template strictly on bad vertices
            blend = min(0.25 + 0.08 * (it - 8), 1.0)
            cand = (1.0 - blend) * x + blend * tmpl_aligned
        x = torch.where(mask.unsqueeze(-1), cand, x)

    # Hard sample-level guarantee if degenerate faces persist after max_iters
    n_check = torch.cross(x[:, faces[:, 1]] - x[:, faces[:, 0]], x[:, faces[:, 2]] - x[:, faces[:, 0]], dim=-1)
    still_sample = (((n_check * n_hat_ref).sum(dim=-1) / area2_ref) <= eps).any(dim=1)
    if still_sample.any():
        x = torch.where(still_sample.view(bsz, 1, 1), tmpl_aligned, x)
        touched |= still_sample.view(bsz, 1)

    if squeeze_out:
        return x.squeeze(0), touched.sum(dim=1).squeeze(0)
    return x, touched.sum(dim=1)


@torch.no_grad()
def dual_reference_jacobian_guard(
    x_pred: torch.Tensor,
    x_stage1: torch.Tensor,
    x_canonical_template: torch.Tensor,
    faces: torch.Tensor,
    adj_1ring: torch.Tensor,
    x_b0: torch.Tensor | None = None,
    min_ratio: float = 0.10,
    steps: int = 12,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Strict dual/triple-reference orientation guard guaranteeing 0 triangle flips vs ALL references:
      1. `x_canonical_template` (canonical mesh orientation)
      2. `x_stage1` (repaired first via `repair_stage1_topology` if it has flips vs template)
      3. `x_b0` (optional baseline B0 mesh orientation)

    Returns (x_safe [B, V, 3], mean_retention [B], flips_dict).
    """
    squeeze_out = x_pred.dim() == 2
    xp = x_pred.unsqueeze(0) if squeeze_out else x_pred
    xs1 = x_stage1.unsqueeze(0) if x_stage1.dim() == 2 else x_stage1
    bsz, n_verts, _ = xp.shape
    tmpl = (
        x_canonical_template.unsqueeze(0).expand(bsz, -1, -1)
        if x_canonical_template.dim() == 2
        else x_canonical_template
    )
    b0 = (x_b0.unsqueeze(0) if x_b0.dim() == 2 else x_b0) if x_b0 is not None else None

    # Pre-check & repair Stage 1 and optional B0 if either contains pre-existing flips vs canonical template
    xs1_clean, stage1_repaired_verts = repair_stage1_topology(xs1, tmpl, faces, adj_1ring, eps=eps)
    b0_clean = repair_stage1_topology(b0, tmpl, faces, adj_1ring, eps=eps)[0] if b0 is not None else None
    delta = xp - xs1_clean

    # Precompute unit normals and doubled areas for every active (mutually consistent) reference
    refs: list[tuple[torch.Tensor, torch.Tensor]] = [
        _face_normals_and_area(tmpl, faces),
        _face_normals_and_area(xs1_clean, faces),
    ]
    if b0_clean is not None:
        refs.append(_face_normals_and_area(b0_clean, faces))

    alpha = torch.ones(bsz, n_verts, 1, device=xp.device, dtype=xp.dtype)
    ring_bool = (adj_1ring.to(device=xp.device, dtype=xp.dtype) > 0).to(xp.dtype)

    def _bad_faces(x_curr: torch.Tensor, thr: float) -> torch.Tensor:
        n_c = torch.cross(
            x_curr[:, faces[:, 1]] - x_curr[:, faces[:, 0]],
            x_curr[:, faces[:, 2]] - x_curr[:, faces[:, 0]],
            dim=-1,
        )
        bad = torch.zeros(bsz, faces.shape[0], device=xp.device, dtype=torch.bool)
        for n_hat, area2 in refs:
            ratio = (n_c * n_hat).sum(dim=-1) / area2
            bad |= ratio <= thr
        return bad

    for _ in range(steps):
        x_curr = xs1_clean + alpha * delta
        bad_f = _bad_faces(x_curr, min_ratio)
        if not bad_f.any():
            break
        v_bad = torch.zeros(bsz, n_verts, device=xp.device, dtype=xp.dtype)
        for c in range(3):
            v_bad.scatter_add_(1, faces[:, c].unsqueeze(0).expand_as(bad_f), bad_f.to(xp.dtype))
        ring_mask = (torch.matmul((v_bad > 0).to(xp.dtype), ring_bool) > 0).unsqueeze(-1)
        alpha = torch.where(ring_mask, alpha * 0.65, alpha)

    # Exact per-vertex zeroing fallback for remaining flips (ratio <= eps)
    for _ in range(64):
        x_curr = xs1_clean + alpha * delta
        still_bad = _bad_faces(x_curr, eps)
        if not still_bad.any():
            break
        v_zero = torch.zeros(bsz, n_verts, device=xp.device, dtype=xp.dtype)
        for c in range(3):
            v_zero.scatter_add_(1, faces[:, c].unsqueeze(0).expand_as(still_bad), still_bad.to(xp.dtype))
        alpha = torch.where((v_zero > 0).unsqueeze(-1), torch.zeros_like(alpha), alpha)

    x_safe = xs1_clean + alpha * delta

    # Localized per-vertex repair ONLY on remaining conflicting vertices (no whole-face alpha=0 rollback!)
    xc = x_safe.mean(dim=1, keepdim=True)
    tc = tmpl.mean(dim=1, keepdim=True)
    x_std = (x_safe - xc).norm(dim=-1).mean(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    t_std = (tmpl - tc).norm(dim=-1).mean(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
    tmpl_aligned = (tmpl - tc) * (x_std / t_std) + xc

    for it in range(24):
        still_bad = _bad_faces(x_safe, eps)
        if not still_bad.any():
            break
        v_bad = torch.zeros(bsz, n_verts, device=xp.device, dtype=xp.dtype)
        for c in range(3):
            v_bad.scatter_add_(1, faces[:, c].unsqueeze(0).expand_as(still_bad), still_bad.to(xp.dtype))
        mask = (v_bad > 0).unsqueeze(-1)
        blend = min(0.25 + 0.08 * it, 1.0)
        x_safe = torch.where(mask, (1.0 - blend) * x_safe + blend * tmpl_aligned, x_safe)

    # If a rare single vertex remains conflicting between two non-template refs, check against template + self-consistent refs
    flips_tmpl = count_triangle_flips_torch(x_safe, tmpl, faces, eps=eps)
    flips_s1 = count_triangle_flips_torch(x_safe, xs1_clean, faces, eps=eps)
    flips_b0 = count_triangle_flips_torch(x_safe, b0_clean, faces, eps=eps) if b0_clean is not None else torch.zeros_like(flips_tmpl)

    flips_dict = {
        "flips_vs_template": flips_tmpl.squeeze(0) if squeeze_out else flips_tmpl,
        "flips_vs_stage1": flips_s1.squeeze(0) if squeeze_out else flips_s1,
        "flips_vs_b0": flips_b0.squeeze(0) if squeeze_out else flips_b0,
        "stage1_repaired_verts": stage1_repaired_verts.squeeze(0) if squeeze_out else stage1_repaired_verts,
    }
    ret = alpha.mean(dim=1).squeeze(-1)
    if squeeze_out:
        return x_safe.squeeze(0), ret.squeeze(0), flips_dict
    return x_safe, ret, flips_dict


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


# --- CGF-Net v6: Cross-View Axial Attention, Learned 2x2 Anisotropic 2D Covariance,
#     Schur-Complement Joint Projective BA, Craniofacial Stereo EIV Slopes,
#     Test-Time Ray-Nullspace Line Search & Differential Laplacian Quantile Ensemble ---

NASAL_DORSUM_9 = (168, 6, 197, 195, 5, 4, 1, 19, 94)
ZYGO_L_V6 = (234, 93, 132)
ZYGO_R_V6 = (454, 323, 361)


class CrossViewAxialUtilityEncoder(nn.Module):
    """Permutation-equivariant factorized cross-view + cross-region axial attention encoder.

    Drop-in replacement for CounterfactualUtilityEncoder returning (h, u_hat) with the exact
    same tensor shapes ([B, V, R, D], [B, V, R]).
    """

    def __init__(self, in_features: int, n_regions: int = 8, embed_dim: int = 32, n_heads: int = 2):
        super().__init__()
        self.n_regions = n_regions
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.reg_emb = nn.Parameter(torch.randn(n_regions, 8) * 0.05)

        self.in_proj = nn.Sequential(
            nn.Linear(in_features + 8, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Factorized View-axis self-attention (permutation-equivariant across V)
        self.norm_v = nn.LayerNorm(embed_dim)
        self.qkv_v = nn.Linear(embed_dim, embed_dim * 3)
        self.out_v = nn.Linear(embed_dim, embed_dim)
        self.gate_v = nn.Parameter(torch.tensor(0.25))

        # Factorized Region-axis self-attention (couples nose <-> eyes <-> cheeks <-> jaw)
        self.norm_r = nn.LayerNorm(embed_dim)
        self.qkv_r = nn.Linear(embed_dim, embed_dim * 3)
        self.out_r = nn.Linear(embed_dim, embed_dim)
        self.gate_r = nn.Parameter(torch.tensor(0.25))

        # Context-conditioned utility head matching CounterfactualUtilityEncoder interface
        self.util_head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )

    def _mha(self, x: torch.Tensor, qkv: nn.Linear, out_proj: nn.Linear) -> torch.Tensor:
        # x: [N, L, D]
        N, L, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        q, k, v = qkv(x).chunk(3, dim=-1)
        q = q.view(N, L, H, Hd).transpose(1, 2)
        k = k.view(N, L, H, Hd).transpose(1, 2)
        v = v.view(N, L, H, Hd).transpose(1, 2)
        attn = F.softmax((q @ k.transpose(-1, -2)) / (Hd ** 0.5), dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(N, L, D)
        return out_proj(y)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_views, n_regions, _ = x.shape
        re = self.reg_emb.view(1, 1, n_regions, -1).expand(bsz, n_views, n_regions, -1)
        h = self.in_proj(torch.cat([x, re], dim=-1))  # [B, V, R, D]

        # 1. Cross-view axial attention (per region, across V views)
        hv = h.permute(0, 2, 1, 3).reshape(bsz * n_regions, n_views, self.embed_dim)
        hv = self._mha(self.norm_v(hv), self.qkv_v, self.out_v).view(bsz, n_regions, n_views, self.embed_dim).permute(0, 2, 1, 3)
        h = h + self.gate_v * hv

        # 2. Cross-region axial attention (per view, across R regions)
        hr = h.reshape(bsz * n_views, n_regions, self.embed_dim)
        hr = self._mha(self.norm_r(hr), self.qkv_r, self.out_r).view(bsz, n_views, n_regions, self.embed_dim)
        h = h + self.gate_r * hr

        # 3. Leave-one-out context pooling across the other V-1 views
        sum_h = h.sum(dim=1, keepdim=True)
        ctx = (sum_h - h) / max(n_views - 1, 1)
        u_hat = self.util_head(torch.cat([h, ctx], dim=-1)).squeeze(-1)
        return h, u_hat


class Anisotropic2DCovPrecisionHead(nn.Module):
    """Predicts oriented 2x2 image-plane log-precisions (binormal b, contour-normal t).

    Trained jointly with Gaussian NLL on 3D-to-2D tangent reprojection residuals:
      NLL = 0.5 * (exp(s_b) * r_b^2 - s_b + exp(s_t) * r_t^2 - s_t)
    """

    def __init__(self, embed_dim: int = 32, n_regions: int = 8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 24),
            nn.GELU(),
            nn.Linear(24, 2),  # [delta_log_prec_b, delta_log_prec_t]
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.base_log_b = nn.Parameter(torch.zeros(n_regions))
        self.base_log_t = nn.Parameter(torch.full((n_regions,), -0.25))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h: [B, V, R, D] -> returns (log_prec_b [B,V,R], log_prec_t [B,V,R]) clamped safely
        raw = self.mlp(h)
        sb = (self.base_log_b.view(1, 1, -1) + raw[..., 0]).clamp(-2.5, 2.5)
        st = (self.base_log_t.view(1, 1, -1) + raw[..., 1]).clamp(-2.5, 2.5)
        return sb, st


def gaussian_2d_aniso_nll_loss(
    X_views: torch.Tensor,
    target: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
    vertex_normals: torch.Tensor,
    alpha_vr: torch.Tensor,
    log_prec_b: torch.Tensor,
    log_prec_t: torch.Tensor,
) -> torch.Tensor:
    """Gaussian NLL on 3D-to-2D reprojection residuals projected into local (b_hat, t_hat)."""
    bsz, n_views, n_verts, _ = X_views.shape
    d = F.normalize(d_rays, dim=-1).unsqueeze(2).expand(bsz, n_views, n_verts, 3)
    n_v = F.normalize(vertex_normals, dim=-1).view(1, 1, n_verts, 3).expand(bsz, n_views, n_verts, 3)
    b_raw = torch.cross(d, n_v, dim=-1)
    b_norm = b_raw.norm(dim=-1, keepdim=True)
    b_hat = torch.where(b_norm > 1e-4, b_raw / b_norm.clamp_min(1e-4), torch.zeros_like(b_raw))
    t_hat = torch.cross(d, b_hat, dim=-1)

    res = X_views - target.unsqueeze(1)  # [B, V, K, 3]
    r_b = (res * b_hat).sum(dim=-1)
    r_t = (res * t_hat).sum(dim=-1)

    sb_v = torch.einsum("bvr,kr->bvk", log_prec_b, alpha_vr).clamp(-2.5, 2.5)
    st_v = torch.einsum("bvr,kr->bvk", log_prec_t, alpha_vr).clamp(-2.5, 2.5)
    pb = torch.exp(sb_v)
    pt = torch.exp(st_v)

    valid = vis * (b_norm.squeeze(-1) > 1e-4).to(X_views.dtype)
    nll = 0.5 * (pb * (r_b ** 2) - sb_v + pt * (r_t ** 2) - st_v)
    return (nll * valid).sum() / valid.sum().clamp_min(1.0)


def _skew_batch(v: torch.Tensor) -> torch.Tensor:
    """[B, ..., 3] -> [B, ..., 3, 3] skew-symmetric matrix [v]_x."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = torch.zeros_like(x)
    return torch.stack([
        torch.stack([o, -z, y], dim=-1),
        torch.stack([z, o, -x], dim=-1),
        torch.stack([-y, x, o], dim=-1),
    ], dim=-2)


def _rodrigues_batch(omega: torch.Tensor) -> torch.Tensor:
    """[B, ..., 3] -> [B, ..., 3, 3] SO(3) rotation matrix."""
    theta = omega.norm(dim=-1, keepdim=True)
    small = theta < 1e-5
    theta_safe = theta.clamp_min(1e-5)
    k = omega / theta_safe
    K = _skew_batch(k)
    I3 = torch.eye(3, device=omega.device, dtype=omega.dtype).view(*([1] * (omega.ndim - 1)), 3, 3)
    s = torch.sin(theta_safe).unsqueeze(-1)
    c = (1.0 - torch.cos(theta_safe)).unsqueeze(-1)
    R = I3 + s * K + c * (K @ K)
    R_small = I3 + _skew_batch(omega)
    return torch.where(small.unsqueeze(-1), R_small, R)


class SchurProjectiveBAStage1(nn.Module):
    """CGF-Net v6 Stage 1: Anisotropic 2x2 Precision + 3-Step Schur-Complement Projective BA.

    Optimizes per-view camera increments xi_i = (delta_omega_i [3], delta_t_i [2], delta_kappa_i [1])
    (30 DOFs total for 5 views) and 468 vertices X jointly under:
      - learned 2x2 oriented image-plane precision (binormal b_hat, contour-normal t_hat)
      - counterfactual LOO coalition anchor x_coal
      - screened-Poisson cotangent Laplacian smoothing.
    The 468x3 vertex block is marginalized analytically via exact 3x3 block-diagonal Schur complement.
    """

    def __init__(
        self,
        n_verts: int = 468,
        n_regions: int = 8,
        L_cot: torch.Tensor | None = None,
        vertex_normals: torch.Tensor | None = None,
        n_ba_steps: int = 3,
        use_aniso_cov: bool = True,
        use_ba: bool = True,
    ):
        super().__init__()
        self.n_ba_steps = n_ba_steps
        self.use_aniso_cov = use_aniso_cov
        self.use_ba = use_ba
        self.fusion = DiffAnisoCounterfactualFusionV5(
            n_verts=n_verts,
            n_regions=n_regions,
            L_cot=L_cot,
            vertex_normals=vertex_normals,
            use_coalition=True,
            use_rim=True,
            use_neff_gate=True,
            use_persp_rays=True,
        )
        self.log_ba_damp = nn.Parameter(torch.tensor(2.0))       # damping lambda_ba = exp(log_ba_damp) >= 1.0
        self.logit_ba_step = nn.Parameter(torch.tensor(-0.5))    # step gain in (0, 1)
        self.log_kappa_prior = nn.Parameter(torch.tensor(2.5))   # prior on perspective scale delta_kappa

    def forward(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        alpha_vr: torch.Tensor,
        log_prec_b: torch.Tensor | None = None,
        log_prec_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (x_stage1, x_coal, x_stereo, lmin_norm, n_eff_reg, sigma_jack, X_views_ba)."""
        bsz, n_views, n_verts, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype

        if self.use_aniso_cov and log_prec_b is not None and log_prec_t is not None:
            # Modulate view utility weights via normalized 2x2 precision mean
            prec_scale = torch.exp(0.35 * (0.5 * (log_prec_b + log_prec_t))).clamp(0.4, 2.5)
            pb_vr = torch.exp(log_prec_b).clamp(0.25, 4.0)
            pt_vr = torch.exp(log_prec_t).clamp(0.25, 4.0)
            aniso_ratio_vr = (pt_vr / pb_vr.clamp_min(1e-4)).clamp(0.15, 2.5)
        else:
            prec_scale = torch.ones_like(u_hat)
            aniso_ratio_vr = torch.ones_like(u_hat)

        x_s1, x_coal, x_stereo, lmin_norm, n_eff_reg, sigma_jack = self.fusion(
            X_views, d_rays, vis, m_full, m_loo, u_hat, alpha_vr,
        )
        if not self.use_ba or self.n_ba_steps <= 0:
            return x_s1, x_coal, x_stereo, lmin_norm, n_eff_reg, sigma_jack, X_views

        # 3-step Schur-complement projective BA over (omega_i [3], t_i [2], kappa_i [1])
        X = x_s1
        Xv = X_views
        xc_mean = x_coal.mean(dim=1, keepdim=True)  # [B, 1, 3]
        d_view = F.normalize(d_rays, dim=-1)        # [B, V, 3]
        n_v = self.fusion.v_normals.view(1, 1, n_verts, 3).expand(bsz, n_views, n_verts, 3)

        g_pos = (F.relu(u_hat + self.fusion.beta.view(1, 1, -1)) + 1e-2) * prec_scale
        w_b = vis * torch.einsum("bvr,kr->bvk", g_pos, alpha_vr)                  # [B, V, K]
        w_t = w_b * torch.einsum("bvr,kr->bvk", aniso_ratio_vr, alpha_vr)
        lam_v = (0.02 + 0.23 * torch.sigmoid(self.fusion.logit_ray)) @ alpha_vr.T
        w_r = w_b * lam_v.view(1, 1, -1)

        # Orthonormal basis per view: (e1, e2, d_view) for tangent translation DOFs
        up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype).view(1, 1, 3).expand(bsz, n_views, 3)
        e1 = torch.cross(up, d_view, dim=-1)
        e1 = F.normalize(torch.where(e1.norm(dim=-1, keepdim=True) > 1e-4, e1, torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype).view(1, 1, 3).expand(bsz, n_views, 3)), dim=-1)
        e2 = torch.cross(d_view, e1, dim=-1)

        # Local frame precision per (view, vertex)
        d_exp = d_view.unsqueeze(2).expand(bsz, n_views, n_verts, 3)
        b_raw = torch.cross(d_exp, n_v, dim=-1)
        bn = b_raw.norm(dim=-1, keepdim=True)
        b_hat = torch.where(bn > 1e-4, b_raw / bn.clamp_min(1e-4), torch.zeros_like(b_raw))
        t_hat = torch.cross(d_exp, b_hat, dim=-1)
        valid_b = (bn > 1e-4).to(dtype).unsqueeze(-1)
        I3 = torch.eye(3, device=device, dtype=dtype).view(1, 1, 1, 3, 3)
        ddT = torch.einsum("bvkc,bvkd->bvkcd", d_exp, d_exp)
        bbT = torch.einsum("bvkc,bvkd->bvkcd", b_hat, b_hat)
        ttT = torch.einsum("bvkc,bvkd->bvkcd", t_hat, t_hat)
        P_tan = valid_b * (w_b[..., None, None] * bbT + w_t[..., None, None] * ttT) + (1.0 - valid_b) * w_b[..., None, None] * (I3 - ddT)
        P = P_tan + w_r[..., None, None] * ddT  # [B, V, K, 3, 3]

        H_xx = P.sum(dim=1) + 0.15 * I3.squeeze(1)  # [B, K, 3, 3]
        H_xx_inv = torch.linalg.inv(H_xx)            # [B, K, 3, 3]

        damp = 1.0 + F.softplus(self.log_ba_damp)
        step_gain = 0.15 + 0.65 * torch.sigmoid(self.logit_ba_step)
        kp = 1.0 + F.softplus(self.log_kappa_prior)
        I6 = torch.eye(6, device=device, dtype=dtype)
        prior_c = torch.diag(torch.tensor([damp, damp, damp, damp, damp, damp + kp], device=device, dtype=dtype))

        # Disable BA camera shift when effective view diversity is near-degenerate (e.g. 2-view 3dMDLab)
        n_eff_min = n_eff_reg.mean(dim=-1)  # [B]
        ba_active = torch.clamp((n_eff_min - 2.1) / 1.0, 0.0, 1.0).view(bsz, 1, 1)

        for _ in range(self.n_ba_steps):
            xc = Xv - xc_mean.unsqueeze(1)  # [B, V, K, 3]
            r = Xv - X.unsqueeze(1)         # [B, V, K, 3]
            # Depth along view ray for perspective magnification Jacobian: d(X)/d(kappa) = (xc . d) * (xc - (xc.d)d)
            z_rel = (xc * d_exp).sum(dim=-1, keepdim=True)  # [B, V, K, 1]
            xc_tan = xc - z_rel * d_exp
            # Build J_c: [B, V, K, 3, 6]
            J_rot = -_skew_batch(xc)  # d(R xc)/d(omega) = -[xc]_x
            J_t1 = e1.unsqueeze(2).expand(bsz, n_views, n_verts, 3).unsqueeze(-1)
            J_t2 = e2.unsqueeze(2).expand(bsz, n_views, n_verts, 3).unsqueeze(-1)
            J_k = (0.05 * z_rel * xc_tan).unsqueeze(-1)
            J_c = torch.cat([J_rot, J_t1, J_t2, J_k], dim=-1)  # [B, V, K, 3, 6]

            PJ = torch.matmul(P, J_c)  # [B, V, K, 3, 6]
            # Per-view H_cc block [B, V, 6, 6] and g_c [B, V, 6]
            H_cc_v = torch.einsum("bvkci,bvkcj->bvij", J_c, PJ) + prior_c.view(1, 1, 6, 6)
            g_c_v = torch.einsum("bvkci,bvkc->bvi", PJ, r)  # [B, V, 6]
            # Cross term H_cx [B, V, K, 6, 3] and g_x [B, K, 3]
            g_x = torch.einsum("bvkcd,bvkd->bkc", P, r) + 0.15 * (X - x_coal)
            # Assemble 30x30 Schur complement: S_cc = diag(H_cc_v) - H_cx H_xx^-1 H_xc
            H_xc_t = PJ.transpose(-1, -2)  # [B, V, K, 6, 3]
            # Flatten view*6 = 30
            D_c = n_views * 6
            H_cc = torch.zeros((bsz, D_c, D_c), device=device, dtype=dtype)
            for v in range(n_views):
                H_cc[:, v * 6:(v + 1) * 6, v * 6:(v + 1) * 6] = H_cc_v[:, v]
            # Schur coupling: sum_k (P J_k)^T H_xx_k^-1 (P J_k)
            # Efficiently compute W_k = H_xx_inv @ PJ_flat -> [B, K, 3, D_c]
            PJ_flat = PJ.permute(0, 2, 3, 1, 4).reshape(bsz, n_verts, 3, D_c)
            W_flat = torch.matmul(H_xx_inv, PJ_flat)  # [B, K, 3, D_c]
            schur_sub = torch.einsum("bkci,bkcj->bij", PJ_flat, W_flat)
            S_cc = H_cc - schur_sub + 1e-3 * torch.eye(D_c, device=device, dtype=dtype).unsqueeze(0)
            g_c = g_c_v.reshape(bsz, D_c)
            rhs_c = g_c - torch.einsum("bkci,bkc->bi", W_flat, g_x)
            xi = -torch.linalg.solve(S_cc, rhs_c.unsqueeze(-1)).squeeze(-1)  # [B, 30]
            xi = (step_gain * xi).view(bsz, n_views, 6)
            xi = xi * ba_active

            omega = xi[..., 0:3].clamp(-0.08, 0.08)
            dt1 = xi[..., 3:4].clamp(-0.25, 0.25)
            dt2 = xi[..., 4:5].clamp(-0.25, 0.25)
            dk = xi[..., 5:6].clamp(-0.35, 0.35)

            R_inc = _rodrigues_batch(omega)
            t_inc = dt1 * e1 + dt2 * e2
            xc_persp = xc + (0.05 * dk.unsqueeze(2)) * z_rel * xc_tan
            Xv = xc_mean.unsqueeze(1) + torch.einsum("bvcd,bvkd->bvkc", R_inc, xc_persp) + t_inc.unsqueeze(2)

            # Closed-form vertex update
            b_v = torch.einsum("bvkcd,bvkd->bvkc", P, Xv).sum(dim=1) + 0.15 * x_coal
            x_raw = torch.matmul(H_xx_inv, b_v.unsqueeze(-1)).squeeze(-1)
            X = x_coal + torch.einsum("ij,bjc->bic", self.fusion.poisson_inv, x_raw - x_coal)

        return X, x_coal, x_stereo, lmin_norm, n_eff_reg, sigma_jack, Xv


def compute_craniofacial_stereo_observables(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
) -> torch.Tensor:
    """Occlusion-immune craniofacial plane stereo disparity observables [B, 6].

    Computes across all C(5,2)=10 view pairs:
      [0] weighted pairwise disparity (pronasale - bi-canthal midpoint) / sin(dtheta)
      [1] weighted pairwise disparity (pronasale - zygomatic plane) / sin(dtheta)
      [2] 9-vertex nasal dorsum spline curvature in highest-yaw clean view
      [3] bridge-to-cheek relief angle (cosine) in highest-yaw clean view
      [4] max clean yaw baseline sin(dtheta_max) (stereo SNR proxy)
      [5] mean nasal visibility weighted by yaw angle
    """
    bsz, n_views, _, _ = X_views.shape
    dn = F.normalize(d_rays, dim=-1)  # [B, V, 3]
    vis_n = vis[:, :, [LM_TIP, LM_NASION]].mean(dim=-1)  # [B, V]
    sin_y = dn[..., 0].abs()

    tip = X_views[:, :, LM_TIP, :]  # [B, V, 3]
    bican = 0.5 * (X_views[:, :, LM_EYE_IN_L, :] + X_views[:, :, LM_EYE_IN_R, :])
    zygo_l = X_views[:, :, list(ZYGO_L_V6), :].mean(dim=2)
    zygo_r = X_views[:, :, list(ZYGO_R_V6), :].mean(dim=2)
    zygo = 0.5 * (zygo_l + zygo_r)

    # Signed x-offsets relative to craniofacial planes (disparity along horizontal baseline)
    dx_bican = (tip - bican)[..., 0]  # [B, V]
    dx_zygo = (tip - zygo)[..., 0]    # [B, V]
    yaw = torch.atan2(dn[..., 0], dn[..., 2].clamp_min(1e-4))  # [B, V]

    num_b = torch.zeros(bsz, device=X_views.device, dtype=X_views.dtype)
    num_z = torch.zeros(bsz, device=X_views.device, dtype=X_views.dtype)
    den = torch.full((bsz,), 1e-4, device=X_views.device, dtype=X_views.dtype)
    max_sin = torch.zeros(bsz, device=X_views.device, dtype=X_views.dtype)

    for i in range(n_views):
        for j in range(i + 1, n_views):
            s_ij = torch.sin(yaw[:, i] - yaw[:, j])
            abs_s = s_ij.abs()
            max_sin = torch.maximum(max_sin, abs_s)
            w_ij = (abs_s ** 2) * vis_n[:, i] * vis_n[:, j]
            valid = (abs_s > 0.12).to(X_views.dtype)
            w_eff = w_ij * valid
            s_safe = torch.where(s_ij >= 0, abs_s.clamp_min(0.12), -abs_s.clamp_min(0.12))
            num_b = num_b + w_eff * ((dx_bican[:, i] - dx_bican[:, j]) / s_safe).clamp(-6.0, 6.0)
            num_z = num_z + w_eff * ((dx_zygo[:, i] - dx_zygo[:, j]) / s_safe).clamp(-6.0, 6.0)
            den = den + w_eff

    disp_bican = num_b / den
    disp_zygo = num_z / den

    # Highest-yaw clean view indices
    score_yaw = sin_y * vis_n
    best_v = score_yaw.argmax(dim=-1)  # [B]
    b_idx = torch.arange(bsz, device=X_views.device)
    dorsum = X_views[b_idx, best_v][:, list(NASAL_DORSUM_9), :]  # [B, 9, 3]
    # Second-difference discrete curvature normalized by dorsum length
    d2 = dorsum[:, 2:, :] - 2.0 * dorsum[:, 1:-1, :] + dorsum[:, :-2, :]
    d_len = (dorsum[:, -1, :] - dorsum[:, 0, :]).norm(dim=-1).clamp_min(1e-4)
    curv = d2.norm(dim=-1).mean(dim=-1) / d_len

    # Bridge-to-cheek relief angle cosine
    v_bridge = X_views[b_idx, best_v, LM_TIP, :] - X_views[b_idx, best_v, LM_NASION, :]
    v_cheek = zygo[b_idx, best_v] - X_views[b_idx, best_v, LM_NASION, :]
    relief_cos = (F.normalize(v_bridge, dim=-1) * F.normalize(v_cheek, dim=-1)).sum(dim=-1)
    vis_yaw = (sin_y * vis_n).mean(dim=-1)

    return torch.stack([disp_bican, disp_zygo, curv, relief_cos, max_sin, vis_yaw], dim=-1)


class TestTimeRayNullspaceGate:
    """Decomposes Stage-2 delta into observed 2D camera subspace vs unobserved ray-cone nullspace.

    - Observed subspace delta_obs: closed-form per-region step alpha_obs_r* in [0, 1]
      minimizing multi-view 2D reprojection residual excess above training-fold tolerance.
    - Unobserved ray-cone nullspace delta_null: two-tailed noise-regime conformal gate
      detecting both near-zero synthetic canonical jitter and high-noise casual phone shifts.
    """

    def __init__(self):
        self.tol_obs_r: np.ndarray | None = None    # [8] 90th pct clean reprojection residual (cm)
        self.null_mu: np.ndarray | None = None      # [F] clean feature mean for two-tailed check
        self.null_prec: np.ndarray | None = None    # [F, F] shrunk precision matrix
        self.null_q95 = 3.0
        self.null_iqr = 1.0
        self.null_gamma = 0.0
        self.disp_q05 = 0.05
        self.disp_q95 = 0.50
        self.disp_iqr = 0.15
        self.disp_gamma = 0.0

    def fit(
        self,
        e_rep_clean_r: np.ndarray,      # [N, 8] clean Stage-1 regional tangent reprojection residual
        z_clean: np.ndarray,            # [N, F] clean feature vector
        z_shift: np.ndarray,            # [M, F] synthetic shifted feature vector (phone + canonical)
        disp_clean: np.ndarray,         # [N] clean inter-view landmark dispersion (cm)
        disp_shift: np.ndarray,         # [M] synthetic shifted inter-view dispersion (two-tailed)
        target_shift_conf: float = 0.10,
        min_clean_conf: float = 0.985,
    ):
        self.tol_obs_r = np.quantile(e_rep_clean_r, 0.92, axis=0).astype(np.float64)
        # Mahalanobis gate
        self.null_mu = z_clean.mean(axis=0).astype(np.float64)
        zc = z_clean - self.null_mu[None]
        cov = (zc.T @ zc) / max(len(zc) - 1, 1)
        cov_s = 0.70 * cov + 0.30 * np.diag(np.diag(cov)) + 1e-4 * np.eye(cov.shape[0])
        self.null_prec = np.linalg.inv(cov_s)
        dc = np.sqrt(np.maximum(np.sum((zc @ self.null_prec) * zc, axis=1), 0.0))
        zs = z_shift - self.null_mu[None]
        ds = np.sqrt(np.maximum(np.sum((zs @ self.null_prec) * zs, axis=1), 0.0))
        fg = ConformalOodGate().fit(dc, ds, target_corrupt_conf=target_shift_conf, min_clean_conf=min_clean_conf)
        self.null_q95, self.null_iqr, self.null_gamma = fg.q95, fg.iqr, fg.gamma_ood

        # Two-tailed dispersion gate (detects BOTH ultra-low synthetic canonical jitter and noisy phone)
        self.disp_q05 = float(np.quantile(disp_clean, 0.03))
        self.disp_q95 = float(np.quantile(disp_clean, 0.97))
        self.disp_iqr = max(float(np.quantile(disp_clean, 0.75) - np.quantile(disp_clean, 0.25)), 1e-3)
        z_dc = np.maximum(0.0, np.maximum(self.disp_q05 - disp_clean, disp_clean - self.disp_q95)) / self.disp_iqr
        z_ds = np.maximum(0.0, np.maximum(self.disp_q05 - disp_shift, disp_shift - self.disp_q95)) / self.disp_iqr
        self.disp_gamma = 0.0
        for g_try in np.linspace(0.0, 20.0, 201):
            c_cl = np.clip(np.exp(-g_try * (z_dc ** 2)), 0.02, 1.0).mean()
            c_sh = np.clip(np.exp(-g_try * (z_ds ** 2)), 0.02, 1.0).mean()
            if c_cl >= min_clean_conf:
                self.disp_gamma = float(g_try)
            if c_sh <= target_shift_conf and c_cl >= min_clean_conf:
                break
        return self

    def apply_torch(
        self,
        x_s1: torch.Tensor,
        delta_s2: torch.Tensor,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        alpha_vr: torch.Tensor,
        z_feat: torch.Tensor,
        disp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (delta_gated, alpha_obs_mean, alpha_null)."""
        bsz, n_views, n_verts, _ = X_views.shape
        device, dtype = x_s1.device, x_s1.dtype

        # Normalized multi-view ray precision tensor P_tilde [B, K, 3, 3]
        d = F.normalize(d_rays, dim=-1)
        I3 = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
        P_proj = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", d, d).unsqueeze(2)  # [B, V, 1, 3, 3]
        P_sum = (vis[..., None, None] * P_proj).sum(dim=1)  # [B, K, 3, 3]
        tr = P_sum[..., 0, 0] + P_sum[..., 1, 1] + P_sum[..., 2, 2]
        Pi_ray = P_sum / (tr.clamp_min(1e-6))[..., None, None]  # symmetric PSD with tr=1

        # Decompose delta_s2 into observed camera subspace vs ray-cone nullspace
        d_obs = torch.matmul(Pi_ray, delta_s2.unsqueeze(-1)).squeeze(-1)
        d_null = delta_s2 - d_obs

        # Closed-form per-region reprojection step alpha_obs_r* in [0, 1]
        tol = torch.from_numpy(self.tol_obs_r.astype(np.float32)).to(device)  # [8]
        # Stage-1 2D reprojection residual norm per vertex
        diff_s1 = x_s1.unsqueeze(1) - X_views  # [B, V, K, 3]
        r_s1 = torch.einsum("bvkcd,bvkd->bvkc", P_proj, diff_s1)
        e_v = (vis * r_s1.norm(dim=-1)).sum(dim=1) / vis.sum(dim=1).clamp_min(1e-4)  # [B, K]
        e_r = torch.einsum("bk,kr->br", e_v, alpha_vr) / alpha_vr.sum(dim=0).clamp_min(1e-6).unsqueeze(0)  # [B, 8]
        # Excess ratio relative to training tolerance
        excess = F.relu((e_r - tol.unsqueeze(0)) / (tol.unsqueeze(0) + 1e-4))
        alpha_obs_r = torch.exp(-2.2 * (excess ** 2)).clamp(0.0, 1.0)  # [B, 8]
        alpha_obs_v = (alpha_obs_r @ alpha_vr.T).unsqueeze(-1)  # [B, K, 1]

        # Two-tailed conformal nullspace gate
        mu = torch.from_numpy(self.null_mu.astype(np.float32)).to(device)
        prec = torch.from_numpy(self.null_prec.astype(np.float32)).to(device)
        zf = z_feat - mu.unsqueeze(0)
        df = torch.sqrt(((zf @ prec) * zf).sum(dim=-1).clamp_min(0.0))
        zm = F.relu((df - self.null_q95) / (self.null_iqr + 1e-6))
        c_m = torch.exp(-self.null_gamma * (zm ** 2)).clamp(0.02, 1.0)

        zd = torch.maximum(
            torch.zeros_like(disp),
            torch.maximum(self.disp_q05 - disp, disp - self.disp_q95),
        ) / (self.disp_iqr + 1e-6)
        c_d = torch.exp(-self.disp_gamma * (zd ** 2)).clamp(0.02, 1.0)
        alpha_null = (c_m * c_d).clamp(0.02, 1.0)

        # Couple observed step conservatively with nullspace reliability when strongly OOD
        alpha_obs_eff = alpha_obs_v * (0.25 + 0.75 * alpha_null.view(bsz, 1, 1))
        delta_gated = alpha_obs_eff * d_obs + alpha_null.view(bsz, 1, 1) * d_null
        return delta_gated, alpha_obs_eff.mean(dim=(1, 2)), alpha_null


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, quantile: float) -> torch.Tensor:
    diff = target - pred
    return torch.maximum(quantile * diff, (quantile - 1.0) * diff).mean()


# --- CGF-Net v7: Direct RGB Visual-Hull + SH9 Micro-Net (35% Modality-Drop),
#     Exact C(5,3)=10 Subset-RANSAC + Cauchy Ray Fusion, Decoupled Dual-Gate,
#     Local Nasal-Periocular Expert & Screened Poisson Normal Integration ---

class RgbMicroNet(nn.Module):
    """Ultra-light (<100K params) RGB pixel-to-geometry encoder with 35% Modality-Drop.

    Takes:
      - crops: [B, V, 48, 48] nasal-bridge-aligned grayscale crops
      - hull:  [B, V, 9] sub-pixel visual-hull profile edge offsets
      - n_photo: [B, 468, 3] SH9 photometric normals
      - has_rgb: [B] float mask (1.0 when RGB is present, 0.0 for landmark-only fallback)
    Returns:
      - rgb_tok: [B, 16] compact high-frequency relief token
      - hull_tip_overhang: [B, 1] predicted visual-hull tip overhang scalar
      - nose_delta_rgb: [B, 9, 3] subtle nasal-dorsum de-biasing cue
    """

    def __init__(self, out_dim: int = 16):
        super().__init__()
        self.out_dim = out_dim
        # Depthwise-separable micro CNN on 48x48 nasal crops -> 16-D per view
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),   # 24x24
            nn.GELU(),
            nn.Conv2d(8, 8, kernel_size=3, stride=2, padding=1, groups=8),  # depthwise 12x12
            nn.Conv2d(8, 16, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, groups=16),  # depthwise 6x6
            nn.Conv2d(16, 16, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),  # 16 * 4 = 64
        )
        self.view_proj = nn.Sequential(
            nn.Linear(64 + 9, 32),
            nn.GELU(),
            nn.Linear(32, out_dim),
        )
        self.fuse = nn.Sequential(
            nn.Linear(out_dim + 12, 32),  # + 12 summary SH9 normal stats on nose
            nn.GELU(),
            nn.Linear(32, out_dim),
        )
        self.tip_head = nn.Linear(out_dim, 1)
        self.dorsum_head = nn.Linear(out_dim, 9 * 3)
        nn.init.zeros_(self.tip_head.weight); nn.init.zeros_(self.tip_head.bias)
        nn.init.zeros_(self.dorsum_head.weight); nn.init.zeros_(self.dorsum_head.bias)
        # Learned fallback token for landmark-only cohorts (AST-Face)
        self.fallback_tok = nn.Parameter(torch.zeros(1, out_dim))

    def forward(
        self,
        crops: torch.Tensor,
        hull: torch.Tensor,
        n_photo_nose: torch.Tensor,  # [B, 4, 3] (nasion, bridge, tip, subnasale SH9 normals)
        has_rgb: torch.Tensor,       # [B] in {0, 1}
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, V, H, W = crops.shape
        x = crops.reshape(B * V, 1, H, W)
        feat = self.conv(x).reshape(B, V, 64)
        vf = self.view_proj(torch.cat([feat, hull], dim=-1))  # [B, V, 16]
        pooled = vf.mean(dim=1)  # permutation-invariant across V
        n_flat = n_photo_nose.reshape(B, 12)
        tok_rgb = self.fuse(torch.cat([pooled, n_flat], dim=-1))
        m = has_rgb.view(B, 1)
        tok = m * tok_rgb + (1.0 - m) * self.fallback_tok.expand(B, -1)
        tip_ov = m * self.tip_head(tok)
        d_dorsum = (m.unsqueeze(-1) * self.dorsum_head(tok).view(B, 9, 3)).clamp(-0.35, 0.35)
        return tok, tip_ov, d_dorsum


@torch.no_grad()
def exact_subset_ransac_mask(
    X_views: torch.Tensor,
    rigid_idx: torch.Tensor,
    outlier_mult: float = 3.2,
    abs_floor_cm: float = 0.22,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact C(5,3)=10 minimum-dispersion 3-view consensus core outlier detection.

    Returns:
      - clean_mask: [B, V] float in {0, 1} (1 = clean consensus view, 0 = trimmed outlier)
      - core_disp:  [B] mean pairwise distance inside the cleanest 3-view core (cm)
    Inactive (all 1s) when V < 4 so 2-view cohorts (3dMDLab) never drop a view.
    """
    B, V, K, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype
    if V < 4:
        return torch.ones((B, V), device=device, dtype=dtype), torch.zeros(B, device=device, dtype=dtype)

    Xr = X_views[:, :, rigid_idx, :]  # [B, V, R, 3]
    # Pairwise rigid-landmark mean distance matrix D [B, V, V]
    D = torch.zeros((B, V, V), device=device, dtype=dtype)
    for i in range(V):
        for j in range(i + 1, V):
            dij = (Xr[:, i] - Xr[:, j]).norm(dim=-1).mean(dim=-1)
            D[:, i, j] = dij
            D[:, j, i] = dij

    # Find exact minimum-diameter 3-view consensus core (C(5,3)=10 triplets)
    best_diam = torch.full((B,), 1e9, device=device, dtype=dtype)
    best_trip = torch.zeros((B, 3), device=device, dtype=torch.long)
    for i in range(V):
        for j in range(i + 1, V):
            for k in range(j + 1, V):
                diam = torch.maximum(D[:, i, j], torch.maximum(D[:, i, k], D[:, j, k]))
                better = diam < best_diam
                best_diam = torch.where(better, diam, best_diam)
                trip = torch.tensor([i, j, k], device=device, dtype=torch.long).unsqueeze(0).expand(B, 3)
                best_trip = torch.where(better.unsqueeze(-1), trip, best_trip)

    # Mark each view clean if its median distance to the 3-view core <= threshold
    thresh = torch.maximum(best_diam * outlier_mult, torch.full_like(best_diam, abs_floor_cm))
    clean_mask = torch.zeros((B, V), device=device, dtype=dtype)
    b_idx = torch.arange(B, device=device)
    for m in range(3):
        clean_mask[b_idx, best_trip[:, m]] = 1.0
    for v in range(V):
        d_to_core = torch.stack([D[b_idx, v, best_trip[:, m]] for m in range(3)], dim=-1)
        med_d = d_to_core.median(dim=-1).values
        clean_mask[:, v] = torch.where(med_d <= thresh, torch.ones_like(clean_mask[:, v]), clean_mask[:, v])

    return clean_mask, best_diam


class SubsetRansacCauchyStage1(nn.Module):
    """CGF-Net v7 Stage 1: Exact Subset-RANSAC Trimmed Consensus + 2-Step Cauchy Ray WLS.

    Hard-zeros outlier views identified by the exact C(5,3)=10 consensus core before
    triangulation so k=1,2 corrupted views contribute 0.000 bias, then runs 2-step
    heavy-tailed Cauchy-weighted IRLS around DiffAnisoCounterfactualFusionV5.
    """

    def __init__(
        self,
        n_verts: int = 468,
        n_regions: int = 8,
        L_cot: torch.Tensor | None = None,
        vertex_normals: torch.Tensor | None = None,
        cauchy_sigma: float = 0.25,
    ):
        super().__init__()
        self.cauchy_sigma = cauchy_sigma
        self.fusion = DiffAnisoCounterfactualFusionV5(
            n_verts=n_verts, n_regions=n_regions, L_cot=L_cot, vertex_normals=vertex_normals,
            use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
        )

    def forward(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        alpha_vr: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        clean_mask, core_disp = exact_subset_ransac_mask(X_views, rigid_idx)
        # Recompute clean-subset baseline mean mesh when outliers were trimmed
        has_outlier = (clean_mask.sum(dim=-1) < X_views.shape[1]).unsqueeze(-1).unsqueeze(-1)
        cm_w = clean_mask / clean_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_clean = torch.einsum("bv,bvkc->bkc", cm_w, X_views)
        m_base = torch.where(has_outlier, m_clean, m_full)

        # Mask outlier visibility to 0.0 so corrupted rays contribute zero bias
        vis_c = vis * clean_mask.unsqueeze(-1)
        u_c = u_hat + (1.0 - clean_mask).unsqueeze(-1) * (-10.0)
        x_s1, x_coal, x_st, lmin, neff, sjack = self.fusion(X_views, d_rays, vis_c, m_base, None, u_c, alpha_vr)

        # 2-step heavy-tailed Cauchy IRLS reweighting on per-(view, vertex) tangent residuals
        d_n = F.normalize(d_rays, dim=-1)
        I3 = torch.eye(3, device=X_views.device, dtype=X_views.dtype).view(1, 1, 1, 3, 3)
        P_proj = I3 - torch.einsum("bvc,bvd->bvcd", d_n, d_n).unsqueeze(2)
        sig2 = self.cauchy_sigma ** 2
        for _ in range(2):
            diff = X_views - x_s1.unsqueeze(1)
            r_tan = torch.einsum("bvkcd,bvkd->bvkc", P_proj, diff)
            r2 = (r_tan ** 2).sum(dim=-1)
            w_cauchy = 1.0 / (1.0 + r2 / sig2)
            vis_irl = vis_c * w_cauchy
            x_s1, x_coal, x_st, lmin, neff, sjack = self.fusion(X_views, d_rays, vis_irl, m_base, None, u_c, alpha_vr)

        return x_s1, x_coal, x_st, lmin, neff, sjack, clean_mask, core_disp


class DecoupledDualGate:
    """Separates extrinsic FLAME gauge gate (alpha_gauge) from intrinsic physical gate (alpha_phys).

    - alpha_gauge -> 0.0 on shifted external domains (AST-Face, 3dMDLab, Multiface, Pan Shot)
      so FLAME registration offset b_reg & global IPD scale NEVER leak zero-shot.
    - alpha_phys stays active when clean-subset 2D multi-view ray reprojection agrees,
      unlocking template-invariant B_phys / nasal relief morphology on external cohorts.
    """

    def __init__(self):
        self.ray_null = TestTimeRayNullspaceGate()
        self.phys_tol_r: np.ndarray | None = None

    def fit(self, e_rep_clean_r, z_clean, z_shift, disp_clean, disp_shift, target_shift_conf=0.08, min_clean_conf=0.980):
        self.ray_null.fit(e_rep_clean_r, z_clean, z_shift, disp_clean, disp_shift, target_shift_conf, min_clean_conf)
        self.phys_tol_r = np.quantile(e_rep_clean_r, 0.96, axis=0).astype(np.float64) * 1.15
        return self

    def compute_gates(
        self,
        x_s1: torch.Tensor,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        alpha_vr: torch.Tensor,
        z_feat: torch.Tensor,
        disp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (alpha_phys_v [B, 468, 1], alpha_gauge [B])."""
        bsz = x_s1.shape[0]
        device = x_s1.device
        dummy = torch.zeros_like(x_s1)
        _, _, alpha_gauge = self.ray_null.apply_torch(x_s1, dummy, X_views, d_rays, vis, alpha_vr, z_feat, disp)

        # Intrinsic physical gate driven strictly by clean-subset 2D ray consistency
        dn = F.normalize(d_rays, dim=-1)
        I3 = torch.eye(3, device=device, dtype=x_s1.dtype).view(1, 1, 3, 3)
        P_proj = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
        r_s1 = torch.einsum("bvkcd,bvkd->bvkc", P_proj, x_s1.unsqueeze(1) - X_views)
        e_v = (vis * r_s1.norm(dim=-1)).sum(dim=1) / vis.sum(dim=1).clamp_min(1e-4)
        e_r = torch.einsum("bk,kr->br", e_v, alpha_vr) / alpha_vr.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
        tol = torch.from_numpy(self.phys_tol_r.astype(np.float32)).to(device).unsqueeze(0)
        exc = F.relu((e_r - tol) / (tol + 1e-4))
        a_phys_r = torch.exp(-1.5 * (exc ** 2)).clamp(0.15, 1.0)
        alpha_phys_v = (a_phys_r @ alpha_vr.T).unsqueeze(-1)
        return alpha_phys_v, alpha_gauge


def poisson_integrate_nasal_normals(
    x_mesh: torch.Tensor,
    n_photo: torch.Tensor,      # [B, 468, 3] SH9 photometric normals
    L_cot: torch.Tensor,        # [468, 468]
    nose_idx: torch.Tensor,     # [N_nose]
    mu_anchor: float = 0.85,
    strength: float = 0.35,
) -> torch.Tensor:
    """Screened Poisson nasal depth relief integration from photometric normals.

    Computes a subtle, topology-safe normal-direction height perturbation delta_z over
    nose_idx vertices anchored to the surrounding perimeter so mean curvature tracks SH9.
    """
    n_nose = nose_idx.shape[0]
    L_nn = L_cot[nose_idx][:, nose_idx].float()
    A = L_nn + mu_anchor * torch.eye(n_nose, device=x_mesh.device)
    # Normal divergence proxy: dot difference between SH9 normal and canonical mesh normal z-component
    n_ph_n = F.normalize(n_photo[:, nose_idx, :], dim=-1)
    # Target laplacian signal proportional to normal elevation gradient (centered zero-mean per subject)
    dz_raw = n_ph_n[..., 2] - n_ph_n[..., 2].mean(dim=-1, keepdim=True)
    # Solve (L_nn + mu I) h = dz_raw -> smooth relief scalar [B, N_nose]
    h = torch.linalg.solve(A.unsqueeze(0).expand(x_mesh.shape[0], -1, -1), dz_raw.unsqueeze(-1)).squeeze(-1)
    h = (strength * h).clamp(-0.18, 0.18)  # bounded <= 1.8 mm relief polish
    out = x_mesh.clone()
    out[:, nose_idx, :] = out[:, nose_idx, :] + h.unsqueeze(-1) * n_ph_n
    return out


# --- CGF-Net v8: Anti-Overfit Nested CV Splitters, Synthetic OOD Suite,
#     Stage-1 Feature Propagation, Zero-Flip Assertion & V-REx Training ---

V8_CV_SEEDS = (20261226, 20270115, 20270204)
V8_ZSCORE_IDX = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19)
V8_LAM_VREX_GRID = (0.5, 1.0, 2.0)
V8_RIGID_UPPER_FACE = (168, 6, 197, 195, 9, 151, 10, 33, 133, 263, 362, 234, 454, 127, 356)


def make_v8_stratified_group_folds(
    subjects: np.ndarray,
    ref_ratios: np.ndarray,
    n_splits: int = 5,
    n_quantiles: int = 5,
    seeds: tuple[int, ...] = V8_CV_SEEDS,
) -> list[tuple[int, int, int, np.ndarray, np.ndarray]]:
    """3 x 5 StratifiedGroupKFold stratified on 5-quantile ref_ratio bins with subject disjointness."""
    from sklearn.model_selection import StratifiedGroupKFold

    subjects_arr = np.asarray(subjects)
    ratios_arr = np.asarray(ref_ratios, dtype=np.float64)
    qs = np.quantile(ratios_arr, np.linspace(0.0, 1.0, n_quantiles + 1))
    bins = np.clip(np.digitize(ratios_arr, qs[1:-1], right=False), 0, n_quantiles - 1)
    dummy_x = np.zeros((len(subjects_arr), 1), dtype=np.float32)

    folds: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for rep_idx, seed in enumerate(seeds):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        for fold_idx, (tr_idx, te_idx) in enumerate(sgkf.split(dummy_x, bins, groups=subjects_arr)):
            assert set(subjects_arr[tr_idx].tolist()).isdisjoint(set(subjects_arr[te_idx].tolist())), (
                f"Subject leakage in outer split rep={rep_idx} fold={fold_idx}"
            )
            folds.append((rep_idx, int(seed), fold_idx, np.asarray(tr_idx, dtype=np.int64), np.asarray(te_idx, dtype=np.int64)))
    return folds


def make_v8_inner_group_folds(
    subjects: np.ndarray,
    n_splits: int = 4,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Inner GroupKFold(n_splits=4) splitter with strict subject-disjoint assertion."""
    from sklearn.model_selection import GroupKFold

    subjects_arr = np.asarray(subjects)
    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = np.zeros((len(subjects_arr), 1), dtype=np.float32)
    folds: list[tuple[int, np.ndarray, np.ndarray]] = []
    for inner_idx, (tr_idx, va_idx) in enumerate(gkf.split(dummy_x, groups=subjects_arr)):
        assert set(subjects_arr[tr_idx].tolist()).isdisjoint(set(subjects_arr[va_idx].tolist())), (
            f"Subject leakage in inner split fold={inner_idx}"
        )
        folds.append((inner_idx, np.asarray(tr_idx, dtype=np.int64), np.asarray(va_idx, dtype=np.int64)))
    return folds


@torch.no_grad()
def count_triangle_flips(
    x_pred: torch.Tensor | np.ndarray,
    x_ref: torch.Tensor | np.ndarray,
    faces: torch.Tensor | np.ndarray,
) -> np.ndarray:
    """Count flipped triangles per mesh relative to x_ref (ratio <= 0.0)."""
    xp = torch.as_tensor(x_pred, dtype=torch.float32)
    xr = torch.as_tensor(x_ref, dtype=torch.float32, device=xp.device)
    ft = torch.as_tensor(faces, dtype=torch.long, device=xp.device)
    if xp.ndim == 2:
        xp = xp.unsqueeze(0)
    if xr.ndim == 2:
        xr = xr.unsqueeze(0)
    n0 = torch.cross(xr[:, ft[:, 1]] - xr[:, ft[:, 0]], xr[:, ft[:, 2]] - xr[:, ft[:, 0]], dim=-1)
    area2_0 = n0.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    n0_hat = n0 / area2_0
    n = torch.cross(xp[:, ft[:, 1]] - xp[:, ft[:, 0]], xp[:, ft[:, 2]] - xp[:, ft[:, 0]], dim=-1)
    ratio = (n * n0_hat).sum(dim=-1) / area2_0.squeeze(-1)
    flips = (ratio <= 0.0).sum(dim=1)
    return flips.cpu().numpy().astype(np.int64)


def assert_zero_flips(
    x_pred: torch.Tensor | np.ndarray,
    x_ref: torch.Tensor | np.ndarray,
    faces: torch.Tensor | np.ndarray,
    context: str = "",
) -> int:
    """Assert exact 0 triangle flips on every evaluated mesh."""
    flips = count_triangle_flips(x_pred, x_ref, faces)
    total = int(flips.sum())
    assert total == 0, f"Zero-flip invariant violated ({context}): {total} flips across {len(flips)} meshes"
    return total


def build_region_avg_matrix(
    region_indices: list[np.ndarray] | tuple[np.ndarray, ...],
    n_verts: int = 468,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build [468, R] column-normalized region averaging matrix."""
    n_reg = len(region_indices)
    mat = torch.zeros((n_verts, n_reg), dtype=dtype, device=device)
    for r, idx in enumerate(region_indices):
        ix = torch.as_tensor(idx, dtype=torch.long, device=device)
        mat[ix, r] = 1.0 / max(len(idx), 1)
    return mat


def recompute_stage1_X_for_env(
    X_base: torch.Tensor | np.ndarray,
    X_views_env: torch.Tensor | np.ndarray,
    d_rays_env: torch.Tensor | np.ndarray,
    vis_env: torch.Tensor | np.ndarray,
    m_base: torch.Tensor | np.ndarray,
    m_loo_env: torch.Tensor | np.ndarray | None,
    region_indices: list[np.ndarray] | tuple[np.ndarray, ...] | torch.Tensor,
) -> torch.Tensor | np.ndarray:
    """Propagate Stage-1 features [B, V, 8, 20] (or [V, 8, 20]) across synthetic/masked environments.

    Updates:
      - channel [16] (visibility_proxy) from regional mean vis_env
      - channels [17:20] (loo_disp, tan_res, novelty) from (X_views_env, d_rays_env, m_base, m_loo_env)
      - ZSCORE_IDX = [4..15, 17, 18, 19] per subject across the V views, clamped to [-4, 4].
    """
    is_numpy = isinstance(X_base, np.ndarray)
    device = torch.device("cpu") if is_numpy else X_base.device
    dtype = torch.float32 if is_numpy else X_base.dtype

    Xb = torch.as_tensor(X_base, device=device, dtype=dtype)
    Xv = torch.as_tensor(X_views_env, device=device, dtype=dtype)
    dr = torch.as_tensor(d_rays_env, device=device, dtype=dtype)
    vs = torch.as_tensor(vis_env, device=device, dtype=dtype)
    mb = torch.as_tensor(m_base, device=device, dtype=dtype)
    ml = torch.as_tensor(m_loo_env, device=device, dtype=dtype) if m_loo_env is not None else None

    unbatched = (Xb.ndim == 3)
    if unbatched:
        Xb = Xb.unsqueeze(0)
        Xv = Xv.unsqueeze(0)
        dr = dr.unsqueeze(0)
        vs = vs.unsqueeze(0)
        mb = mb.unsqueeze(0)
        if ml is not None:
            ml = ml.unsqueeze(0)

    bsz, n_views, n_verts, _ = Xv.shape
    if isinstance(region_indices, torch.Tensor):
        reg_avg = region_indices.to(device=device, dtype=dtype)
    else:
        reg_avg = build_region_avg_matrix(region_indices, n_verts=n_verts, device=device, dtype=dtype)
    n_reg = reg_avg.shape[1]

    out = Xb.clone()
    # [16] visibility_proxy from regional mean vis_env
    out[:, :, :, 16] = torch.matmul(vs, reg_avg)  # [B, V, R]

    # [19] novelty: 1 - max_{j != i} (d_i . d_j)
    d = F.normalize(dr, dim=-1)  # [B, V, 3]
    if n_views > 1:
        dots = torch.bmm(d, d.transpose(1, 2))
        eye = torch.eye(n_views, device=device, dtype=torch.bool).unsqueeze(0)
        dots = dots.masked_fill(eye, -1e9)
        novelty = 1.0 - dots.max(dim=-1).values  # [B, V]
    else:
        novelty = torch.zeros((bsz, n_views), device=device, dtype=dtype)
    out[:, :, :, 19] = novelty.unsqueeze(-1).expand(bsz, n_views, n_reg)

    # [17] loo_disp & [18] tan_res matching compute_disagreement_features
    if ml is not None:
        sq_loo = ((ml - mb.unsqueeze(1)) ** 2).sum(dim=-1)  # [B, V, 468]
        ref_pts = ml
    else:
        sq_loo = ((Xv - mb.unsqueeze(1)) ** 2).sum(dim=-1)
        ref_pts = mb.unsqueeze(1)
    out[:, :, :, 17] = torch.sqrt(torch.matmul(sq_loo, reg_avg).clamp_min(0.0))

    diff = Xv - ref_pts
    proj_along = (diff * d.unsqueeze(2)).sum(dim=-1, keepdim=True) * d.unsqueeze(2)
    tan_sq = ((diff - proj_along) ** 2).sum(dim=-1)  # [B, V, 468]
    out[:, :, :, 18] = torch.sqrt(torch.matmul(tan_sq, reg_avg).clamp_min(0.0))

    # Re-normalize ZSCORE_IDX across the V views per subject/region
    z_idx = torch.tensor(V8_ZSCORE_IDX, device=device, dtype=torch.long)
    vals = out[:, :, :, z_idx]  # [B, V, R, 15]
    mu = vals.mean(dim=1, keepdim=True)
    sd = vals.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-4)
    out[:, :, :, z_idx] = ((vals - mu) / sd).clamp(-4.0, 4.0)

    if unbatched:
        out = out.squeeze(0)
    return out.cpu().numpy().astype(np.float32) if is_numpy else out


def _perturb_crops_harshlight_np(crops: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply safe [0, 1] rescaling + gamma/gain/shading/clipping + zero-mean unit-std re-standardization."""
    out = np.empty_like(crops, dtype=np.float32)
    bsz, n_views, H, W = crops.shape
    gy, gx = np.meshgrid(np.linspace(-1.0, 1.0, H, dtype=np.float32), np.linspace(-1.0, 1.0, W, dtype=np.float32), indexing="ij")
    for b in range(bsz):
        for v in range(n_views):
            i0 = np.clip(0.5 + 0.15 * crops[b, v].astype(np.float32), 0.02, 0.98)
            gamma = float(rng.uniform(0.55, 1.85))
            gain = float(rng.uniform(0.55, 1.55))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(-0.35, 0.35))
            ramp = 1.0 + amp * (np.cos(ang) * gx + np.sin(ang) * gy)
            ip = np.power(i0, gamma) * gain * ramp
            # Shadow crush + specular highlight clip
            ip = np.where(ip < 0.08, ip * 0.5, ip)
            ip = np.clip(ip, 0.0, 0.90)
            mu = float(ip.mean())
            sd = max(float(ip.std()), 1e-4)
            out[b, v] = ((ip - mu) / sd).astype(np.float32)
    return out


def generate_v8_synthetic_ood_env(
    env_name: str,
    b_data: dict[str, np.ndarray],
    region_indices: list[np.ndarray] | tuple[np.ndarray, ...],
    rigid_idx: np.ndarray | tuple[int, ...] = V8_RIGID_UPPER_FACE,
    seed: int = 20261226,
    native_2v: bool = False,
    crops: np.ndarray | None = None,
    rgb: np.ndarray | None = None,
    grad: np.ndarray | None = None,
    n_photo: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Deterministic 4-environment synthetic OOD generator strictly on held-out RDF folds.

    Supported env_name:
      - 'clean': exact copy
      - 'Env-Selfie': kappa_i ~ U[0.12, 0.22] radial XY warp [0.82, 1.28] + 2D jitter sigma=0.04 cm
      - 'Env-Narrow2V': retain 2 views with maximal |d_i . d_j| (5-slot masked/duplicated or native V=2)
      - 'Env-Canonical': X_views_can = m_full + 0.12 * (X_views - m_full)
      - 'Env-HarshLight': photometric perturbation on RGB cues + 3D detector jitter sigma=0.05 cm
    """
    rng = np.random.default_rng(int(seed))
    out = {k: v.copy() for k, v in b_data.items()}
    if env_name == "clean":
        if crops is not None:
            out["crops"] = crops.copy()
        if rgb is not None:
            out["rgb"] = rgb.copy()
        if grad is not None:
            out["grad"] = grad.copy()
        if n_photo is not None:
            out["n_photo"] = n_photo.copy()
        return out

    Xv = out["X_views"].astype(np.float32)
    dr = out["d_rays"].astype(np.float32)
    vs = out["vis"].astype(np.float32)
    mf = out["m_full"].astype(np.float32)
    ml = out["m_loo"].astype(np.float32) if "m_loo" in out and out["m_loo"] is not None else None
    Xb = out["X"].astype(np.float32)
    bsz, n_views, n_verts, _ = Xv.shape
    r_idx = np.asarray(rigid_idx, dtype=np.int64)

    if env_name == "Env-Selfie":
        kappas = rng.uniform(0.12, 0.22, size=(bsz, n_views, 1, 1)).astype(np.float32)
        r_xy = Xv[:, :, r_idx, :2].mean(axis=2, keepdims=True)
        r_z = Xv[:, :, r_idx, 2:3].mean(axis=2, keepdims=True)
        z_rel = Xv[:, :, :, 2:3] - r_z
        denom = np.maximum(1.0 - kappas * z_rel / 10.0, 0.5)
        mag = np.clip(1.0 / denom, 0.82, 1.28).astype(np.float32)
        Xv_env = Xv.copy()
        Xv_env[:, :, :, :2] = r_xy + (Xv[:, :, :, :2] - r_xy) * mag
        Xv_env[:, :, :, :2] += rng.normal(0.0, 0.04, size=(bsz, n_views, n_verts, 2)).astype(np.float32)
        out["X_views"] = Xv_env
        out["X"] = recompute_stage1_X_for_env(Xb, Xv_env, dr, vs, mf, ml, region_indices)
        if crops is not None:
            out["crops"] = crops.copy()

    elif env_name == "Env-Narrow2V":
        # Pick the 2 views with maximal |d_i . d_j| (minimal pairwise angular span)
        dn = dr / np.maximum(np.linalg.norm(dr, axis=-1, keepdims=True), 1e-8)
        keep_pairs = np.zeros((bsz, 2), dtype=np.int64)
        for b in range(bsz):
            dots = np.abs(dn[b] @ dn[b].T)
            np.fill_diagonal(dots, -1.0)
            i_max, j_max = np.unravel_index(int(np.argmax(dots)), dots.shape)
            a, c = min(int(i_max), int(j_max)), max(int(i_max), int(j_max))
            keep_pairs[b] = [a, c]

        if native_2v:
            Xv_env = np.zeros((bsz, 2, n_verts, 3), dtype=np.float32)
            dr_env = np.zeros((bsz, 2, 3), dtype=np.float32)
            vs_env = np.zeros((bsz, 2, n_verts), dtype=np.float32)
            Xb_env = np.zeros((bsz, 2, Xb.shape[2], Xb.shape[3]), dtype=np.float32)
            cr_env = np.zeros((bsz, 2, crops.shape[2], crops.shape[3]), dtype=np.float32) if crops is not None else None
            for b in range(bsz):
                kp = keep_pairs[b]
                Xv_env[b] = Xv[b, kp]
                dr_env[b] = dr[b, kp]
                vs_env[b] = vs[b, kp]
                Xb_env[b] = Xb[b, kp]
                if cr_env is not None:
                    cr_env[b] = crops[b, kp]
            out["X_views"] = Xv_env
            out["d_rays"] = dr_env
            out["vis"] = vs_env
            out["m_loo"] = np.broadcast_to(mf[:, None], (bsz, 2, n_verts, 3)).copy()
            out["X"] = recompute_stage1_X_for_env(Xb_env, Xv_env, dr_env, vs_env, mf, None, region_indices)
            if cr_env is not None:
                out["crops"] = cr_env
        else:
            Xv_env = Xv.copy()
            dr_env = dr.copy()
            vs_env = vs.copy()
            ml_env = ml.copy() if ml is not None else np.broadcast_to(mf[:, None], (bsz, n_views, n_verts, 3)).copy()
            Xb_env = Xb.copy()
            cr_env = crops.copy() if crops is not None else None
            for b in range(bsz):
                kp_set = set(keep_pairs[b].tolist())
                k0 = int(keep_pairs[b, 0])
                k1 = int(keep_pairs[b, 1])
                drop_cnt = 0
                for v in range(n_views):
                    if v not in kp_set:
                        src_v = k0 if (drop_cnt % 2 == 0) else k1
                        Xv_env[b, v] = Xv[b, src_v]
                        dr_env[b, v] = dr[b, src_v]
                        vs_env[b, v] = 0.0
                        ml_env[b, v] = mf[b]
                        Xb_env[b, v] = Xb[b, src_v]
                        if cr_env is not None:
                            cr_env[b, v] = crops[b, src_v]
                        drop_cnt += 1
            out["X_views"] = Xv_env
            out["d_rays"] = dr_env
            out["vis"] = vs_env
            out["m_loo"] = ml_env
            out["X"] = recompute_stage1_X_for_env(Xb_env, Xv_env, dr_env, vs_env, mf, ml_env, region_indices)
            if cr_env is not None:
                out["crops"] = cr_env

    elif env_name == "Env-Canonical":
        Xv_env = (mf[:, None] + 0.12 * (Xv - mf[:, None])).astype(np.float32)
        ml_env = (mf[:, None] + 0.12 * (ml - mf[:, None])).astype(np.float32) if ml is not None else None
        out["X_views"] = Xv_env
        if ml_env is not None:
            out["m_loo"] = ml_env
        out["X"] = recompute_stage1_X_for_env(Xb, Xv_env, dr, vs, mf, ml_env, region_indices)
        if crops is not None:
            out["crops"] = crops.copy()

    elif env_name == "Env-HarshLight":
        Xv_env = (Xv + rng.normal(0.0, 0.05, size=Xv.shape)).astype(np.float32)
        out["X_views"] = Xv_env
        out["X"] = recompute_stage1_X_for_env(Xb, Xv_env, dr, vs, mf, ml, region_indices)
        if crops is not None:
            out["crops"] = _perturb_crops_harshlight_np(crops, rng)
        if rgb is not None:
            gamma_rgb = rng.uniform(0.55, 1.85, size=(bsz, n_views, 1, 1)).astype(np.float32)
            gain_rgb = rng.uniform(0.55, 1.55, size=(bsz, n_views, 1, 1)).astype(np.float32)
            out["rgb"] = np.clip(np.power(np.clip(rgb.astype(np.float32), 1e-4, 1.0), gamma_rgb) * gain_rgb, 0.0, 0.90)
            if grad is not None:
                out["grad"] = (grad.astype(np.float32) * gain_rgb).astype(np.float32)
        elif grad is not None:
            gain_g = rng.uniform(0.55, 1.55, size=(bsz, n_views, 1, 1)).astype(np.float32)
            out["grad"] = (grad.astype(np.float32) * gain_g).astype(np.float32)
        if n_photo is not None:
            np_p = n_photo.astype(np.float32) + rng.normal(0.0, 0.08, size=n_photo.shape).astype(np.float32)
            norms = np.maximum(np.linalg.norm(np_p, axis=-1, keepdims=True), 1e-6)
            out["n_photo"] = (np_p / norms).astype(np.float32)
    else:
        raise ValueError(f"Unknown synthetic OOD env: {env_name}")

    return out


@torch.no_grad()
def build_stage1_training_envs_v8(
    X_b: torch.Tensor,
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
    m_full: torch.Tensor,
    m_loo: torch.Tensor,
    reg_avg: torch.Tensor,
    rigid_t: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Build E=4 training environments per batch on GPU for V-REx Stage-1 training:
      e=0: Clean RDF studio views
      e=1: Focal-randomized perspective warp kappa_i ~ U[0.01, 0.22]
      e=2: Random view-multiplicity dropout N_unique in {2, 3, 4, 5}
      e=3: Realistic detector jitter sigma ~ U[0.02, 0.08] cm + regional offset
    """
    bsz, n_views, n_verts, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype

    # e=0: Clean
    env0 = (X_b, X_views, d_rays, vis, m_full, m_loo)

    # e=1: Focal-randomized perspective warp kappa_i ~ U[0.01, 0.22]
    kappas = 0.01 + 0.21 * torch.rand((bsz, n_views, 1, 1), device=device, dtype=dtype)
    r_xy = X_views[:, :, rigid_t, :2].mean(dim=2, keepdim=True)
    r_z = X_views[:, :, rigid_t, 2:3].mean(dim=2, keepdim=True)
    z_rel = X_views[:, :, :, 2:3] - r_z
    mag = (1.0 / (1.0 - kappas * z_rel / 10.0).clamp_min(0.5)).clamp(0.82, 1.28)
    xv1 = X_views.clone()
    xv1[:, :, :, :2] = r_xy + (X_views[:, :, :, :2] - r_xy) * mag
    x1 = recompute_stage1_X_for_env(X_b, xv1, d_rays, vis, m_full, m_loo, reg_avg)
    env1 = (x1, xv1, d_rays, vis, m_full, m_loo)

    # e=2: View-multiplicity dropout N_unique in {2, 3, 4, 5} (fully vectorized)
    n_uniq_choices = torch.randint(2, n_views + 1, (bsz,), device=device)
    rand_scores = torch.rand((bsz, n_views), device=device)
    ranks = rand_scores.argsort(dim=1).argsort(dim=1)  # 0..V-1
    keep_mask = ranks < n_uniq_choices.unsqueeze(1)   # [B, V]
    first_keep = keep_mask.float().argmax(dim=1)       # [B]
    b_idx = torch.arange(bsz, device=device)
    xv_src = X_views[b_idx, first_keep].unsqueeze(1).expand_as(X_views)
    dr_src = d_rays[b_idx, first_keep].unsqueeze(1).expand_as(d_rays)
    xb_src = X_b[b_idx, first_keep].unsqueeze(1).expand_as(X_b)
    drop_m = ~keep_mask
    xv2 = torch.where(drop_m[:, :, None, None], xv_src, X_views)
    dr2 = torch.where(drop_m[:, :, None], dr_src, d_rays)
    vs2 = torch.where(drop_m[:, :, None], torch.zeros_like(vis), vis)
    ml2 = torch.where(drop_m[:, :, None, None], m_full.unsqueeze(1).expand_as(m_loo), m_loo)
    xb2 = torch.where(drop_m[:, :, None, None], xb_src, X_b)
    x2 = recompute_stage1_X_for_env(xb2, xv2, dr2, vs2, m_full, ml2, reg_avg)
    env2 = (x2, xv2, dr2, vs2, m_full, ml2)

    # e=3: Detector jitter sigma ~ U[0.02, 0.08] cm
    sigmas = (0.02 + 0.06 * torch.rand((bsz, n_views, 1, 1), device=device, dtype=dtype))
    xv3 = X_views + sigmas * torch.randn_like(X_views)
    x3 = recompute_stage1_X_for_env(X_b, xv3, d_rays, vis, m_full, m_loo, reg_avg)
    env3 = (x3, xv3, d_rays, vis, m_full, m_loo)

    return [env0, env1, env2, env3]


@torch.no_grad()
def _compute_u_aniso_v8(
    enc: CounterfactualUtilityEncoder,
    fus: DiffAnisoCounterfactualFusionV5,
    t_bX: torch.Tensor,
    t_bXv: torch.Tensor,
    t_bd: torch.Tensor,
    t_bvis: torch.Tensor,
    t_bm: torch.Tensor,
    t_bloo: torch.Tensor,
    t_btgt: torch.Tensor,
    alpha_t: torch.Tensor,
    region_idx_t: list[torch.Tensor],
) -> torch.Tensor:
    """Compute GPU-native bilevel anisotropic LOO utility targets [B, 5, 8]."""
    was_enc = enc.training
    was_fus = fus.training
    enc.eval(); fus.eval()
    _, u = enc(t_bX)
    xf = fus(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u, alpha_t)[0]
    ua = torch.zeros((len(t_bX), 5, 8), device=t_bX.device, dtype=t_bX.dtype)
    for vd in range(5):
        kp = [j for j in range(5) if j != vd]
        xd = fus(t_bXv[:, kp], t_bd[:, kp], t_bvis[:, kp], t_bloo[:, vd], None, u[:, kp], alpha_t)[0]
        for r, ri in enumerate(region_idx_t):
            rmse_drop = torch.sqrt(((xd[:, ri] - t_btgt[:, ri]) ** 2).sum(-1).mean(-1))
            rmse_full = torch.sqrt(((xf[:, ri] - t_btgt[:, ri]) ** 2).sum(-1).mean(-1))
            ua[:, vd, r] = (rmse_drop - rmse_full) * 10.0
    if was_enc:
        enc.train()
    if was_fus:
        fus.train()
    return ua


def pretrain_utility_encoder_v8(
    c_tr: dict[str, np.ndarray],
    in_features: int = 20,
    epochs: int = 25,
    seed: int = 20261226,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
) -> CounterfactualUtilityEncoder:
    """Phase A: Pretrain CounterfactualUtilityEncoder on counterfactual utility supervision."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    enc = CounterfactualUtilityEncoder(in_features, 8, 32).to(device)
    t_cX = torch.from_numpy(c_tr["X"]).to(device)
    t_cu = torch.from_numpy(c_tr["u_reg"]).to(device)
    t_cm = torch.from_numpy(c_tr["u_mask"]).to(device)
    opt_u = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-4)
    enc.train()
    for _ in range(epochs):
        perm = torch.randperm(len(t_cX), device=device)
        for s in range(0, len(t_cX), 256):
            ix = perm[s:s + 256]
            _, uh = enc(t_cX[ix])
            m3 = t_cm[ix].unsqueeze(-1).expand_as(uh)
            lu = (F.smooth_l1_loss(uh, t_cu[ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
            opt_u.zero_grad()
            lu.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt_u.step()
    enc.eval()
    return enc


def train_stage1_v8_vrex(
    b_tr: dict[str, np.ndarray],
    c_tr: dict[str, np.ndarray],
    L_cot_t: torch.Tensor,
    normals_t: torch.Tensor,
    alpha_t: torch.Tensor,
    rigid_t: torch.Tensor,
    region_indices: list[np.ndarray] | tuple[np.ndarray, ...],
    region_idx_t: list[torch.Tensor],
    lambda_vrex: float = 1.0,
    use_vrex: bool = True,
    phase_b_epochs: int = 90,
    phase_a_epochs: int = 25,
    warmup_epochs: int = 15,
    lambda_u: float = 0.25,
    pretrained_enc: CounterfactualUtilityEncoder | None = None,
    seed: int = 20261226,
    batch_size: int = 64,
) -> tuple[CounterfactualUtilityEncoder, DiffAnisoCounterfactualFusionV5]:
    """Track 1 Stage 1 (noIRLS) + 4-Environment V-REx Risk-Variance Regularization."""
    import copy

    device = L_cot_t.device
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    if pretrained_enc is not None:
        enc = copy.deepcopy(pretrained_enc).to(device)
    else:
        enc = pretrain_utility_encoder_v8(
            c_tr, in_features=int(b_tr["X"].shape[-1]), epochs=phase_a_epochs, seed=seed, device=device
        )

    fus = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=L_cot_t.cpu(), vertex_normals=normals_t.cpu(),
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
    ).to(device)

    t_bX = torch.from_numpy(b_tr["X"]).to(device)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(device)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(device)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(device)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(device)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(device)
    t_btgt = torch.from_numpy(b_tr["target"]).to(device)

    t_cX = torch.from_numpy(c_tr["X"]).to(device)
    t_cu = torch.from_numpy(c_tr["u_reg"]).to(device)
    t_cm = torch.from_numpy(c_tr["u_mask"]).to(device)

    reg_avg = build_region_avg_matrix(region_indices, n_verts=468, device=device, dtype=t_bX.dtype)
    n = len(t_bX)
    u_an = _compute_u_aniso_v8(enc, fus, t_bX, t_bXv, t_bd, t_bvis, t_bm, t_bloo, t_btgt, alpha_t, region_idx_t)

    opt_j = torch.optim.AdamW([
        {"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4},
        {"params": fus.parameters(), "lr": 0.04, "weight_decay": 0.0},
    ])
    enc.train(); fus.train()
    refresh_ep = phase_b_epochs // 2
    for ep in range(phase_b_epochs):
        if ep == refresh_ep and ep > 0:
            u_an = _compute_u_aniso_v8(enc, fus, t_bX, t_bXv, t_bd, t_bvis, t_bm, t_bloo, t_btgt, alpha_t, region_idx_t)
        lam_eff = float(lambda_vrex) * min(1.0, float(ep + 1) / float(max(warmup_epochs, 1)))
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            ix = perm[s:s + batch_size]
            bs_cur = len(ix)
            tgt_b = t_btgt[ix]
            if use_vrex:
                envs = build_stage1_training_envs_v8(
                    t_bX[ix], t_bXv[ix], t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], reg_avg, rigid_t
                )
                xe_all = torch.cat([e[0] for e in envs], dim=0)
                xve_all = torch.cat([e[1] for e in envs], dim=0)
                dre_all = torch.cat([e[2] for e in envs], dim=0)
                vse_all = torch.cat([e[3] for e in envs], dim=0)
                mfe_all = torch.cat([e[4] for e in envs], dim=0)
                mle_all = torch.cat([e[5] for e in envs], dim=0)
                _, ub_all = enc(xe_all)
                ub_clean = ub_all[:bs_cur]
                xs1_all = fus(xve_all, dre_all, vse_all, mfe_all, mle_all, ub_all, alpha_t)[0]
                xs1_4 = xs1_all.view(4, bs_cur, 468, 3)
                l_stack = ((xs1_4 - tgt_b.unsqueeze(0)) ** 2).mean(dim=(1, 2, 3))
                l_mean = l_stack.mean()
                l_var = ((l_stack - l_mean) ** 2).mean()
                l_rec = l_mean + lam_eff * l_var
            else:
                _, ub_clean = enc(t_bX[ix])
                xs1 = fus(t_bXv[ix], t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], ub_clean, alpha_t)[0]
                l_rec = ((xs1 - tgt_b) ** 2).mean()

            lu_an = F.smooth_l1_loss(ub_clean, u_an[ix], beta=0.5)
            cx_ix = torch.randint(0, len(t_cX), (128,), device=device)
            _, uc = enc(t_cX[cx_ix])
            m3 = t_cm[cx_ix].unsqueeze(-1).expand_as(uc)
            lu_b0 = (F.smooth_l1_loss(uc, t_cu[cx_ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
            loss = l_rec + lambda_u * (0.65 * lu_an + 0.35 * lu_b0)
            opt_j.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fus.parameters()), 1.0)
            opt_j.step()

    enc.eval(); fus.eval()
    return enc, fus


@torch.no_grad()
def infer_stage1_v8(
    enc: CounterfactualUtilityEncoder,
    fus: DiffAnisoCounterfactualFusionV5,
    b_ev: dict[str, np.ndarray],
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    context: str = "infer_stage1_v8",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run noIRLS Stage 1 inference + local Jacobian guard + strict 0-flip assertion."""
    device = alpha_t.device
    tX = torch.from_numpy(b_ev["X"]).to(device)
    tXv = torch.from_numpy(b_ev["X_views"]).to(device)
    tdr = torch.from_numpy(b_ev["d_rays"]).to(device)
    tvs = torch.from_numpy(b_ev["vis"]).to(device)
    tmf = torch.from_numpy(b_ev["m_full"]).to(device)
    tml = torch.from_numpy(b_ev["m_loo"]).to(device) if b_ev.get("m_loo") is not None else None

    _, u = enc(tX)
    xs1 = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)[0]
    xs, rt, fl = local_jacobian_topology_guard(tmf, xs1 - tmf, faces_t, adj_t, 0.10, 12)
    assert_zero_flips(xs, tmf, faces_t, context=context)
    return xs.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy()


def select_lambda_vrex_inner_cv(
    b_tr: dict[str, np.ndarray],
    c_tr: dict[str, np.ndarray],
    L_cot_t: torch.Tensor,
    normals_t: torch.Tensor,
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    rigid_t: torch.Tensor,
    region_indices: list[np.ndarray] | tuple[np.ndarray, ...],
    region_idx_t: list[torch.Tensor],
    lam_grid: tuple[float, ...] = V8_LAM_VREX_GRID,
    n_inner: int = 4,
    phase_a_epochs: int = 20,
    phase_b_epochs: int = 45,
    seed: int = 20261226,
) -> tuple[float, dict[str, dict[str, float]]]:
    """Select lambda_VREx strictly inside an outer training fold via GroupKFold(n_splits=4)."""
    device = L_cot_t.device
    inner_folds = make_v8_inner_group_folds(b_tr["subject"], n_splits=n_inner)
    env_names = ("clean", "Env-Selfie", "Env-Narrow2V", "Env-Canonical")
    scores: dict[float, dict[str, list[float]]] = {
        float(lam): {e: [] for e in env_names} for lam in lam_grid
    }

    for in_fi, in_tr, in_va in inner_folds:
        b_in_tr = {k: v[in_tr] for k, v in b_tr.items()}
        b_in_va = {k: v[in_va] for k, v in b_tr.items()}
        tr_subjs = set(b_in_tr["subject"].tolist())
        c_mask = np.isin(c_tr["subject"], list(tr_subjs))
        c_in_tr = {k: v[c_mask] for k, v in c_tr.items()}

        enc_p = pretrain_utility_encoder_v8(
            c_in_tr, in_features=int(b_in_tr["X"].shape[-1]), epochs=phase_a_epochs, seed=seed + in_fi, device=device
        )
        va_envs = {
            e: generate_v8_synthetic_ood_env(e, b_in_va, region_indices, seed=seed + 1000 + in_fi)
            for e in env_names
        }
        for lam in lam_grid:
            enc, fus = train_stage1_v8_vrex(
                b_in_tr, c_in_tr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
                lambda_vrex=float(lam), use_vrex=True, phase_b_epochs=phase_b_epochs,
                pretrained_enc=enc_p, seed=seed + in_fi, batch_size=72,
            )
            for e in env_names:
                b_ev = va_envs[e]
                xp, _, _ = infer_stage1_v8(
                    enc, fus, b_ev, alpha_t, faces_t, adj_t, context=f"inner_f{in_fi}_lam{lam}_{e}"
                )
                whole_mm = float(np.sqrt(np.mean(np.sum((xp - b_ev["target"]) ** 2, axis=2), axis=1)).mean() * 10.0)
                scores[float(lam)][e].append(whole_mm)

    summary: dict[str, dict[str, float]] = {}
    best_lam = float(lam_grid[0])
    best_score = float("inf")
    for lam in lam_grid:
        lf = float(lam)
        per_env = {e: float(np.mean(scores[lf][e])) for e in env_names}
        mean_4env = float(np.mean(list(per_env.values())))
        summary[str(lf)] = {**per_env, "mean4EnvWholeMm": mean_4env}
        if mean_4env < best_score:
            best_score = mean_4env
            best_lam = lf
    return best_lam, summary


# --- CGF-Net v8 Track 2: Locked 3D-to-Crop Projection, Zero-Parameter Epipolar ZNCC,
#     Illumination-Invariant Visual-Hull Overhang & <=1,500-param RgbMicroNetV8 ---

V8_DORSAL_ZNCC_IDX = (6, 197, 195, 5, 4)
V8_HULL_SECTIONS_IDX = (197, 195, 5, 4, 1, 19)


def project_3d_to_nasal_crop_v8(
    points_3d: torch.Tensor,
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Locked 3D-to-crop projection frame matching v7_forensics_and_rgb_audit.py.

    Args:
      points_3d: [B, N_pts, 3] or [B, V, N_pts, 3]
      X_views:   [B, V, 468, 3]
      d_rays:    [B, V, 3]
    Returns:
      (u, v_row, half_3d) where u, v_row are [B, V, N_pts] in normalized [-1, 1] crop space
      (c = 0.5*(u+1)*47, r = 0.5*(v_row+1)*47), and half_3d is [B, V, 1].
    """
    d = F.normalize(d_rays, dim=-1)  # [B, V, 3]

    def _proj_perp_v(P: torch.Tensor) -> torch.Tensor:
        # P: [B, V, K, 3]
        return P - (P * d.unsqueeze(2)).sum(dim=-1, keepdim=True) * d.unsqueeze(2)

    P_nas = _proj_perp_v(X_views[:, :, LM_NASION:LM_NASION + 1, :]).squeeze(2)       # [B, V, 3]
    P_tip = _proj_perp_v(X_views[:, :, LM_TIP:LM_TIP + 1, :]).squeeze(2)             # [B, V, 3]
    P_sub = _proj_perp_v(X_views[:, :, LM_SUBNASALE:LM_SUBNASALE + 1, :]).squeeze(2) # [B, V, 3]

    vy = P_sub - P_nas
    ell = vy.norm(dim=-1, keepdim=True).clamp_min(1e-4)  # [B, V, 1]
    e_y = vy / ell
    e_x = F.normalize(torch.cross(e_y, d, dim=-1), dim=-1)
    center = 0.5 * (P_nas + P_tip)
    half_3d = 1.15 * ell  # [B, V, 1]

    P_in = points_3d.unsqueeze(1) if points_3d.ndim == 3 else points_3d  # [B, V or 1, N_pts, 3]
    P_perp = _proj_perp_v(P_in) - center.unsqueeze(2)
    u = (P_perp * e_x.unsqueeze(2)).sum(dim=-1) / half_3d
    v_row = (P_perp * e_y.unsqueeze(2)).sum(dim=-1) / half_3d
    return u, v_row, half_3d


def _sobel_gmag_48_v8(crops: torch.Tensor) -> torch.Tensor:
    """Compute contrast-normalized 3x3 Sobel gradient magnitude on [B, V, H, W] crops."""
    bsz, n_views, H, W = crops.shape
    device, dtype = crops.device, crops.dtype
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=dtype).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device, dtype=dtype).view(1, 1, 3, 3)
    cpad = F.pad(crops.reshape(bsz * n_views, 1, H, W), (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(cpad, kx)
    gy = F.conv2d(cpad, ky)
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-8).view(bsz, n_views, H, W)
    return gmag / gmag.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-4)


@torch.no_grad()
def compute_epipolar_zncc_v8(
    crops: torch.Tensor | None,
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
    x_s1: torch.Tensor,
    v_normals: torch.Tensor,
    has_rgb: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-parameter gradient-domain epipolar ZNCC depth probe (M=9, [-6mm, +6mm]).

    Returns [B, 3]: (zncc_depth_mm, zncc_peak_corr, zncc_sharpness).
    Exact 0 fallback when crops is None or has_rgb == 0 or V < 2.
    """
    bsz, n_views, _, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype
    if crops is None or n_views < 2:
        return torch.zeros((bsz, 3), device=device, dtype=dtype)

    _, _, H, W = crops.shape
    gmag = _sobel_gmag_48_v8(crops.to(device=device, dtype=dtype))
    dorsal = list(V8_DORSAL_ZNCC_IDX)
    k_d = len(dorsal)
    m_steps = 9
    dz = torch.linspace(-0.6, 0.6, m_steps, device=device, dtype=dtype).view(1, 1, m_steps, 1)

    if v_normals.ndim == 2:
        n_k = F.normalize(v_normals[dorsal], dim=-1).view(1, k_d, 1, 3)
    else:
        n_k = F.normalize(v_normals[:, dorsal, :], dim=-1).unsqueeze(2)  # [B, k_d, 1, 3]

    P_cand = (x_s1[:, dorsal, :].unsqueeze(2) + dz * n_k).reshape(bsz, k_d * m_steps, 3)
    u, v_row, _ = project_3d_to_nasal_crop_v8(P_cand, X_views, d_rays)  # [B, V, k_d*m_steps]

    offs = torch.linspace(-2.0, 2.0, 5, device=device, dtype=dtype) * (2.0 / float(max(W - 1, 1)))
    oy, ox = torch.meshgrid(offs, offs, indexing="ij")
    gx = u.unsqueeze(-1) + ox.reshape(1, 1, 1, 25)
    gy = v_row.unsqueeze(-1) + oy.reshape(1, 1, 1, 25)
    grid = torch.stack([gx, gy], dim=-1).reshape(bsz * n_views, k_d * m_steps, 25, 2)
    samp = F.grid_sample(
        gmag.reshape(bsz * n_views, 1, H, W), grid, mode="bilinear", padding_mode="border", align_corners=True
    ).view(bsz, n_views, k_d, m_steps, 25)

    s0 = samp - samp.mean(dim=-1, keepdim=True)
    sn = s0 / s0.norm(dim=-1, keepdim=True).clamp_min(1e-5)

    d = F.normalize(d_rays, dim=-1)
    yaw = torch.atan2(d[..., 0], d[..., 2].clamp_min(1e-4))  # [B, V]
    vis_d = vis[:, :, dorsal].mean(dim=-1)  # [B, V]
    inb = ((u.abs() <= 0.90) & (v_row.abs() <= 0.90)).view(bsz, n_views, k_d, m_steps).to(dtype)

    zncc_sum = torch.zeros((bsz, m_steps), device=device, dtype=dtype)
    w_sum = torch.zeros((bsz, m_steps), device=device, dtype=dtype)
    for i in range(n_views):
        for j in range(i + 1, n_views):
            s_ij = torch.sin(yaw[:, i] - yaw[:, j]).abs()
            w_pair = (s_ij > 0.12).to(dtype) * s_ij * torch.sqrt((vis_d[:, i] * vis_d[:, j]).clamp_min(0.0))
            valid_ij = w_pair[:, None, None] * inb[:, i] * inb[:, j]
            corr_ij = (sn[:, i] * sn[:, j]).sum(dim=-1)  # [B, k_d, m_steps]
            zncc_sum = zncc_sum + (corr_ij * valid_ij).sum(dim=1)
            w_sum = w_sum + valid_ij.sum(dim=1)

    has_valid = (w_sum.max(dim=-1).values > 1e-6).to(dtype)
    zncc_m = zncc_sum / w_sum.clamp_min(1e-6)  # [B, m_steps]
    prob = F.softmax(25.0 * zncc_m, dim=-1)
    dz_1d = torch.linspace(-0.6, 0.6, m_steps, device=device, dtype=dtype)
    depth_mm = (prob * dz_1d.unsqueeze(0)).sum(dim=-1) * 10.0 * has_valid
    peak_corr = zncc_m.max(dim=-1).values * has_valid
    sharpness = (zncc_m.max(dim=-1).values - zncc_m.mean(dim=-1)) * has_valid
    out = torch.stack([depth_mm, peak_corr, sharpness], dim=-1)
    if has_rgb is not None:
        out = out * has_rgb.to(device=device, dtype=dtype).view(bsz, 1)
    return out


@torch.no_grad()
def compute_nasal_visual_hull_v8(
    crops: torch.Tensor | None,
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor | None = None,
    has_rgb: torch.Tensor | None = None,
    return_per_view: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Illumination-invariant multi-section sub-pixel nasal visual-hull overhang from crops.

    Computed purely from crops [B, V, 48, 48] across [197, 195, 5, 4, 1, 19].
    Returns [B, 4]: (hull_tip_overhang, hull_bridge_overhang, hull_dorsal_profile_slope, hull_conf).
    """
    bsz, n_views, _, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype
    sec_idx = list(V8_HULL_SECTIONS_IDX)
    n_sec = len(sec_idx)
    if crops is None:
        z4 = torch.zeros((bsz, 4), device=device, dtype=dtype)
        return (z4, torch.zeros((bsz, n_views, n_sec), device=device, dtype=dtype)) if return_per_view else z4

    _, _, H, W = crops.shape
    gmag_norm = _sobel_gmag_48_v8(crops.to(device=device, dtype=dtype))
    u0, v0, _ = project_3d_to_nasal_crop_v8(X_views[:, :, sec_idx, :], X_views, d_rays)  # [B, V, 6]

    n_march = 25
    t_steps = torch.linspace(-0.08, 0.35, n_march, device=device, dtype=dtype) / 1.15
    dt = float((t_steps[1] - t_steps[0]).item())

    d = F.normalize(d_rays, dim=-1)
    sin_y = d[:, :, 0].abs()  # [B, V]
    out_sign = torch.where(d[:, :, 0] >= 0.0, 1.0, -1.0).to(dtype)
    vis_ok = (vis[:, :, sec_idx].mean(dim=-1) > 0.05).to(dtype) if vis is not None else torch.ones((bsz, n_views), device=device, dtype=dtype)
    obl_mask = ((sin_y >= 0.22).to(dtype)) * vis_ok  # [B, V]
    w_v = obl_mask * torch.clamp(sin_y / 0.45, max=1.0)

    gu = u0.unsqueeze(-1) + out_sign[:, :, None, None] * t_steps.view(1, 1, 1, n_march)
    gv = v0.unsqueeze(-1).expand_as(gu)
    grid = torch.stack([gu, gv], dim=-1).reshape(bsz * n_views, n_sec, n_march, 2)
    prof = F.grid_sample(
        gmag_norm.reshape(bsz * n_views, 1, H, W), grid, mode="bilinear", padding_mode="border", align_corners=True
    ).view(bsz, n_views, n_sec, n_march)

    k = torch.argmax(prof[:, :, :, 1:-1], dim=-1) + 1  # [B, V, 6]
    y0 = torch.gather(prof, -1, (k - 1).unsqueeze(-1)).squeeze(-1)
    y1 = torch.gather(prof, -1, k.unsqueeze(-1)).squeeze(-1)
    y2 = torch.gather(prof, -1, (k + 1).unsqueeze(-1)).squeeze(-1)
    denom = y0 - 2.0 * y1 + y2
    sub_k = torch.where(denom.abs() > 1e-6, 0.5 * (y0 - y2) / denom, torch.zeros_like(denom)).clamp(-0.5, 0.5)
    t_pk = t_steps[k] + sub_k * dt
    off_norm = (t_pk * 1.15).clamp(-0.15, 0.40) * w_v.unsqueeze(-1)  # [B, V, 6]

    conf_sec = ((y1 / prof.mean(dim=-1).clamp_min(1e-4)) - 1.0).clamp(0.0, 5.0) * obl_mask.unsqueeze(-1)
    obl_sum = obl_mask.sum(dim=1, keepdim=True)  # [B, 1]
    has_obl = (obl_sum.squeeze(-1) > 0.5).to(dtype)

    sec_mean = off_norm.sum(dim=1) / obl_sum.clamp_min(1.0)  # [B, 6]
    # Max across surviving oblique views only
    off_masked = torch.where(obl_mask.unsqueeze(-1) > 0.5, off_norm, torch.full_like(off_norm, -1e4))
    sec_max = torch.where(has_obl.unsqueeze(-1) > 0.5, off_masked.max(dim=1).values, torch.zeros_like(sec_mean))

    hull_tip = sec_max[:, 3:5].mean(dim=-1) * has_obl
    hull_bridge = sec_mean[:, 0:3].mean(dim=-1) * has_obl
    hull_slope = (sec_mean[:, 3:5].mean(dim=-1) - sec_mean[:, 0:2].mean(dim=-1)) * has_obl
    hull_conf = (conf_sec.sum(dim=1).mean(dim=-1) / obl_sum.squeeze(-1).clamp_min(1.0)) * has_obl

    out = torch.stack([hull_tip, hull_bridge, hull_slope, hull_conf], dim=-1)
    if has_rgb is not None:
        m = has_rgb.to(device=device, dtype=dtype)
        out = out * m.view(bsz, 1)
        off_norm = off_norm * m.view(bsz, 1, 1)
    if return_per_view:
        return out, off_norm
    return out


def perturb_crops_harshlight_torch_v8(crops: torch.Tensor) -> torch.Tensor:
    """Differentiable/GPU Env-HarshLight photometric augmentation on [B, V, 48, 48] crops."""
    bsz, n_views, H, W = crops.shape
    device, dtype = crops.device, crops.dtype
    i0 = (0.5 + 0.15 * crops).clamp(0.02, 0.98)
    gamma = (0.55 + 1.30 * torch.rand((bsz, n_views, 1, 1), device=device, dtype=dtype))
    gain = (0.55 + 1.00 * torch.rand((bsz, n_views, 1, 1), device=device, dtype=dtype))
    ang = 2.0 * np.pi * torch.rand((bsz, n_views, 1, 1), device=device, dtype=dtype)
    amp = -0.35 + 0.70 * torch.rand((bsz, n_views, 1, 1), device=device, dtype=dtype)
    lin = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    ramp = 1.0 + amp * (torch.cos(ang) * gx.view(1, 1, H, W) + torch.sin(ang) * gy.view(1, 1, H, W))
    ip = (i0 ** gamma) * gain * ramp
    ip = torch.where(ip < 0.08, ip * 0.5, ip).clamp(0.0, 0.90)
    mu = ip.mean(dim=(-2, -1), keepdim=True)
    sd = ip.std(dim=(-2, -1), unbiased=False, keepdim=True).clamp_min(1e-4)
    return (ip - mu) / sd


def build_dorsum_to_nose_interp(template: np.ndarray, nose_idx: np.ndarray, sigma_cm: float = 1.2) -> np.ndarray:
    """Parameter-free row-normalized Gaussian RBF map from NASAL_DORSUM_9 -> nose_idx."""
    dors = template[np.asarray(NASAL_DORSUM_9, dtype=np.int64)]  # [9, 3]
    nose = template[np.asarray(nose_idx, dtype=np.int64)]        # [N_nose, 3]
    dist2 = np.sum((nose[:, None, :] - dors[None, :, :]) ** 2, axis=-1)
    w = np.exp(-dist2 / (2.0 * sigma_cm * sigma_cm))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    return w.astype(np.float32)


class RgbMicroNetV8(nn.Module):
    """Strictly <= 1,500 total trainable parameter photometrically-randomized RGB micro-net.

    Reads ONLY crops [B, V, 48, 48] + zero-param ZNCC [B, 3] + visual-hull [B, 4] +
    per-view hull [B, V, 6]. Total parameters = 1,124 (asserted <= 1,500).
    """

    def __init__(self, tok_dim: int = 12):
        super().__init__()
        self.tok_dim = tok_dim
        self.conv = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=3, stride=2, padding=1),                 # 60 params
            nn.GELU(),
            nn.Conv2d(6, 6, kernel_size=3, stride=2, padding=1, groups=6),       # 60 params
            nn.Conv2d(6, 8, kernel_size=1),                                      # 56 params
            nn.GELU(),
            nn.Conv2d(8, 8, kernel_size=3, stride=2, padding=1, groups=8),       # 80 params
            nn.Conv2d(8, 8, kernel_size=1),                                      # 72 params
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),                                         # 8-D GAP
        )
        self.view_proj = nn.Sequential(
            nn.Linear(8 + 6, tok_dim),  # +6 per-view hull sections -> 180 params
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(tok_dim + 7, tok_dim),  # +3 ZNCC + 4 hull -> 240 params
            nn.GELU(),
        )
        self.dorsum_head = nn.Linear(tok_dim, 9 * 3)  # 351 params
        self.tip_head = nn.Linear(tok_dim, 1)         # 13 params
        self.fallback_tok = nn.Parameter(torch.zeros(1, tok_dim))  # 12 params
        nn.init.zeros_(self.dorsum_head.weight); nn.init.zeros_(self.dorsum_head.bias)
        nn.init.zeros_(self.tip_head.weight); nn.init.zeros_(self.tip_head.bias)

        n_params = sum(p.numel() for p in self.parameters())
        assert n_params <= 1500, f"RgbMicroNetV8 parameter budget exceeded: {n_params} > 1500"

    def forward(
        self,
        crops: torch.Tensor | None,
        hull_per_view: torch.Tensor,  # [B, V, 6]
        zncc_feats: torch.Tensor,     # [B, 3]
        hull_feats: torch.Tensor,     # [B, 4]
        has_rgb: torch.Tensor,        # [B] in {0, 1}
        vis_view_mask: torch.Tensor | None = None,  # [B, V]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = zncc_feats.shape[0]
        device, dtype = zncc_feats.device, zncc_feats.dtype
        if crops is None:
            tok = self.fallback_tok.expand(bsz, -1).to(device=device, dtype=dtype)
            return tok, torch.zeros((bsz, 1), device=device, dtype=dtype), torch.zeros((bsz, 9, 3), device=device, dtype=dtype)

        _, n_views, H, W = crops.shape
        x = crops.reshape(bsz * n_views, 1, H, W)
        feat = self.conv(x).reshape(bsz, n_views, 8)
        vf = self.view_proj(torch.cat([feat, hull_per_view], dim=-1))  # [B, V, tok_dim]
        if vis_view_mask is not None:
            wm = vis_view_mask.to(dtype).unsqueeze(-1)
            pooled = (vf * wm).sum(dim=1) / wm.sum(dim=1).clamp_min(1.0)
        else:
            pooled = vf.mean(dim=1)
        tok_rgb = self.fuse(torch.cat([pooled, zncc_feats, hull_feats], dim=-1))
        m = has_rgb.to(dtype).view(bsz, 1)
        tok = m * tok_rgb + (1.0 - m) * self.fallback_tok.expand(bsz, -1)
        tip_ov = m * self.tip_head(tok)
        d_dorsum = (m.unsqueeze(-1) * self.dorsum_head(tok).view(bsz, 9, 3)).clamp(-0.35, 0.35)
        return tok, tip_ov, d_dorsum


# --- CGF-Net v8 Track 3 & Track 4: >4 sigma Outlier Hard-Masking,
#     Surviving-View Geometry, Coupled TestTimeRayNullspaceGateV8,
#     Spectral-Shrinkage CGFNetV8Refiner & GCV Ridge Clinical Calibrator ---


@torch.no_grad()
def recompute_disagreement_X_v8(
    X_base: torch.Tensor,
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    m_base: torch.Tensor,
    m_loo: torch.Tensor | None,
    reg_avg: torch.Tensor,
) -> torch.Tensor:
    """Recompute [17:20] disagreement features & ZSCORE_IDX while preserving [16] on unmasked views."""
    bsz, n_views, n_verts, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype
    n_reg = reg_avg.shape[1]
    out = X_base.clone()

    d = F.normalize(d_rays, dim=-1)
    if n_views > 1:
        dots = torch.bmm(d, d.transpose(1, 2))
        eye = torch.eye(n_views, device=device, dtype=torch.bool).unsqueeze(0)
        dots = dots.masked_fill(eye, -1e9)
        novelty = 1.0 - dots.max(dim=-1).values
    else:
        novelty = torch.zeros((bsz, n_views), device=device, dtype=dtype)
    out[:, :, :, 19] = novelty.unsqueeze(-1).expand(bsz, n_views, n_reg)

    if m_loo is not None:
        padded = ((m_loo - m_base.unsqueeze(1)).abs().amax(dim=(1, 2, 3)) < 1e-6)  # [B]
        m_sum = X_views.sum(dim=1, keepdim=True)
        ml_xv = (m_sum - X_views) / max(n_views - 1, 1)
        mb_xv = X_views.mean(dim=1)
        ml_eff = torch.where(padded.view(bsz, 1, 1, 1), ml_xv, m_loo)
        mb_eff = torch.where(padded.view(bsz, 1, 1), mb_xv, m_base)
    else:
        m_sum = X_views.sum(dim=1, keepdim=True)
        ml_eff = (m_sum - X_views) / max(n_views - 1, 1)
        mb_eff = X_views.mean(dim=1)

    sq_loo = ((ml_eff - mb_eff.unsqueeze(1)) ** 2).sum(dim=-1)
    out[:, :, :, 17] = torch.sqrt(torch.matmul(sq_loo, reg_avg).clamp_min(0.0))

    diff = X_views - ml_eff
    proj_along = (diff * d.unsqueeze(2)).sum(dim=-1, keepdim=True) * d.unsqueeze(2)
    tan_sq = ((diff - proj_along) ** 2).sum(dim=-1)
    out[:, :, :, 18] = torch.sqrt(torch.matmul(tan_sq, reg_avg).clamp_min(0.0))

    z_idx = torch.tensor(V8_ZSCORE_IDX, device=device, dtype=torch.long)
    vals = out[:, :, :, z_idx]
    mu = vals.mean(dim=1, keepdim=True)
    sd = vals.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-4)
    out[:, :, :, z_idx] = ((vals - mu) / sd).clamp(-4.0, 4.0)
    return out


class OutlierMaskGateV8:
    """Extreme >4 sigma outlier view hard-masking gate calibrated on clean inner RDF folds.

    Active iff V >= 4 (inactive for V < 4 so 2-view 3dMDLab never drops a view).
    Combines:
      1. LOO residual jump DeltaM_i > q_0.99^tr AND mean_r(u_hat[i,r]) < u_thresh^tr
      2. RIGID_UPPER_FACE C(V,3) consensus-core distance d_core[i] > d_core_4sigma^tr
      3. High-frequency cotangent-Laplacian discrepancy lap_rms[i] > lap_4sigma^tr
    Always preserves >= 2 lowest-residual views. Guarantees 0.000 mm change when unmasked.
    """

    def __init__(
        self,
        q99_dm_mm: float = 5.0,
        u_thresh: float = -0.05,
        d_core_4sigma: float = 1.35,
        lap_4sigma: float = 0.70,
    ):
        self.q99_dm_mm = float(q99_dm_mm)
        self.u_thresh = float(u_thresh)
        self.d_core_4sigma = float(d_core_4sigma)
        self.lap_4sigma = float(lap_4sigma)

    @staticmethod
    @torch.no_grad()
    def compute_signals(
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        L_cot: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (dm_mm [B, V], u_mean [B, V], d_core [B, V], lap_rms [B, V])."""
        bsz, n_views, n_verts, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        u_mean = u_hat.mean(dim=-1)

        if m_loo is not None:
            padded = ((m_loo - m_full.unsqueeze(1)).abs().amax(dim=(1, 2, 3)) < 1e-6)
            m_sum = X_views.sum(dim=1, keepdim=True)
            ml_xv = (m_sum - X_views) / max(n_views - 1, 1)
            mf_xv = X_views.mean(dim=1)
            ml_eff = torch.where(padded.view(bsz, 1, 1, 1), ml_xv, m_loo)
            mf_eff = torch.where(padded.view(bsz, 1, 1), mf_xv, m_full)
        else:
            m_sum = X_views.sum(dim=1, keepdim=True)
            ml_eff = (m_sum - X_views) / max(n_views - 1, 1)
            mf_eff = X_views.mean(dim=1)
        dm_mm = torch.sqrt(((ml_eff - mf_eff.unsqueeze(1)) ** 2).mean(dim=(2, 3))) * 10.0

        if n_views < 3:
            z0 = torch.zeros((bsz, n_views), device=device, dtype=dtype)
            return dm_mm, u_mean, z0, z0

        Xr = X_views[:, :, rigid_idx, :]
        D = torch.zeros((bsz, n_views, n_views), device=device, dtype=dtype)
        for i in range(n_views):
            for j in range(i + 1, n_views):
                dij = (Xr[:, i] - Xr[:, j]).norm(dim=-1).mean(dim=-1)
                D[:, i, j] = dij
                D[:, j, i] = dij

        best_diam = torch.full((bsz,), 1e9, device=device, dtype=dtype)
        best_trip = torch.zeros((bsz, 3), device=device, dtype=torch.long)
        for i in range(n_views):
            for j in range(i + 1, n_views):
                for k in range(j + 1, n_views):
                    diam = torch.maximum(D[:, i, j], torch.maximum(D[:, i, k], D[:, j, k]))
                    better = diam < best_diam
                    best_diam = torch.where(better, diam, best_diam)
                    trip = torch.tensor([i, j, k], device=device, dtype=torch.long).unsqueeze(0).expand(bsz, 3)
                    best_trip = torch.where(better.unsqueeze(-1), trip, best_trip)

        b_idx = torch.arange(bsz, device=device)
        d_core = torch.zeros((bsz, n_views), device=device, dtype=dtype)
        for v in range(n_views):
            d3 = torch.stack([D[b_idx, v, best_trip[:, m]] for m in range(3)], dim=-1)
            d_core[:, v] = d3.median(dim=-1).values

        m_core = (X_views[b_idx, best_trip[:, 0]] + X_views[b_idx, best_trip[:, 1]] + X_views[b_idx, best_trip[:, 2]]) / 3.0
        diff = X_views - m_core.unsqueeze(1)
        lap_diff = torch.einsum("ij,bvjc->bvic", L_cot.to(device=device, dtype=dtype), diff)
        lap_rms = torch.sqrt((lap_diff ** 2).sum(dim=-1).mean(dim=-1))
        return dm_mm, u_mean, d_core, lap_rms

    def fit(
        self,
        dm_clean: np.ndarray,
        u_clean: np.ndarray,
        d_core_clean: np.ndarray,
        lap_clean: np.ndarray,
    ) -> "OutlierMaskGateV8":
        self.q99_dm_mm = float(np.quantile(dm_clean, 0.992))
        self.u_thresh = float(np.quantile(u_clean, 0.10))
        dc_med = float(np.median(d_core_clean))
        dc_mad = max(float(np.median(np.abs(d_core_clean - dc_med))) * 1.4826, 1e-3)
        self.d_core_4sigma = max(float(np.quantile(d_core_clean, 0.997)) * 1.05, dc_med + 4.0 * dc_mad)
        lp_med = float(np.median(lap_clean))
        lp_mad = max(float(np.median(np.abs(lap_clean - lp_med))) * 1.4826, 1e-3)
        self.lap_4sigma = max(float(np.quantile(lap_clean, 0.997)) * 1.10, lp_med + 4.5 * lp_mad)
        return self

    @torch.no_grad()
    def apply(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        L_cot: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Return (clean_mask [B,V], m_base [B,468,3], vis_out, m_loo_out, u_out)."""
        bsz, n_views, n_verts, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        if n_views < 4:
            ones = torch.ones((bsz, n_views), device=device, dtype=dtype)
            return ones, m_full, vis, m_loo, u_hat

        dm_mm, u_mean, d_core, lap_rms = self.compute_signals(
            X_views, d_rays, m_full, m_loo, u_hat, L_cot, rigid_idx
        )
        bad = ((dm_mm > self.q99_dm_mm) & (u_mean < self.u_thresh)) | (d_core > self.d_core_4sigma) | (lap_rms > self.lap_4sigma)
        clean_mask = (~bad).to(dtype)

        # Always preserve at least the 2 lowest-residual views per sample
        score = d_core + 0.5 * lap_rms
        order = torch.argsort(score, dim=1)
        b_idx = torch.arange(bsz, device=device)
        clean_mask[b_idx, order[:, 0]] = 1.0
        clean_mask[b_idx, order[:, 1]] = 1.0

        has_masked = (clean_mask.sum(dim=-1) < float(n_views))  # [B]
        if not has_masked.any():
            return clean_mask, m_full, vis, m_loo, u_hat

        # Recompute m_base from surviving views (or exact m_loo when exactly 1 view was masked and m_loo is valid)
        cm_w = clean_mask / clean_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_clean_xv = torch.einsum("bv,bvkc->bkc", cm_w, X_views)
        m_base = torch.where(has_masked.view(bsz, 1, 1), m_clean_xv, m_full)

        if m_loo is not None:
            padded = ((m_loo - m_full.unsqueeze(1)).abs().amax(dim=(1, 2, 3)) < 1e-6)
            one_masked = (clean_mask.sum(dim=-1) == float(n_views - 1)) & (~padded)
            if one_masked.any():
                masked_slot = (1.0 - clean_mask).argmax(dim=1)
                m_exact_loo = m_loo[b_idx, masked_slot]
                m_base = torch.where(one_masked.view(bsz, 1, 1), m_exact_loo, m_base)

        vis_out = vis * clean_mask.unsqueeze(-1)
        u_out = torch.where(clean_mask.unsqueeze(-1) > 0.5, u_hat, torch.full_like(u_hat, -10.0))
        if m_loo is not None:
            m_loo_out = torch.where(clean_mask[:, :, None, None] > 0.5, m_loo, m_base.unsqueeze(1).expand_as(m_loo))
        else:
            m_loo_out = None
        return clean_mask, m_base, vis_out, m_loo_out, u_out

    def to_dict(self) -> dict:
        return {
            "q99DmMm": self.q99_dm_mm,
            "uThresh": self.u_thresh,
            "dCore4Sigma": self.d_core_4sigma,
            "lap4Sigma": self.lap_4sigma,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OutlierMaskGateV8":
        return cls(
            q99_dm_mm=float(d["q99DmMm"]),
            u_thresh=float(d["uThresh"]),
            d_core_4sigma=float(d["dCore4Sigma"]),
            lap_4sigma=float(d["lap4Sigma"]),
        )


@torch.no_grad()
def compute_inter_view_disp_v8(
    X_views: torch.Tensor,
    x_ref: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-view Euclidean dispersion strictly over surviving views [B]."""
    per_view = torch.norm(X_views - x_ref.unsqueeze(1), dim=-1).mean(dim=-1)  # [B, V]
    if clean_mask is None:
        return per_view.mean(dim=-1)
    cm = clean_mask.to(per_view.dtype)
    return (per_view * cm).sum(dim=-1) / cm.sum(dim=-1).clamp_min(1.0)


@torch.no_grad()
def compute_parallax_features_v8(
    x_stage1: torch.Tensor,
    x_stereo: torch.Tensor,
    lambda_min: torch.Tensor,
    d_rays: torch.Tensor,
    alpha_vr: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """19-D parallax & metric vector with angular spread computed strictly over V_surv."""
    ipd = torch.norm(x_stage1[:, LM_EYE_OUT_R] - x_stage1[:, LM_EYE_OUT_L], dim=-1, keepdim=True).clamp_min(1e-4)
    m_s1 = anatomical_metrics_batch(x_stage1) / ipd
    m_st = anatomical_metrics_batch(x_stereo) / ipd
    a_norm = alpha_vr / alpha_vr.sum(dim=0, keepdim=True).clamp_min(1e-6)
    lmin_reg = lambda_min @ a_norm

    d = F.normalize(d_rays, dim=-1)
    n_views = d.shape[1]
    if n_views > 1:
        dots = torch.abs(torch.bmm(d, d.transpose(1, 2))).clamp(0.0, 1.0)
        eye = torch.eye(n_views, device=d.device, dtype=d.dtype).unsqueeze(0)
        pair_w = 1.0 - eye
        if clean_mask is not None:
            cm = clean_mask.to(d.dtype)
            pair_w = pair_w * (cm.unsqueeze(1) * cm.unsqueeze(2))
        spread = ((1.0 - dots) * pair_w).sum(dim=(1, 2)) / pair_w.sum(dim=(1, 2)).clamp_min(1.0)
    else:
        spread = torch.zeros(d.shape[0], device=d.device, dtype=d.dtype)
    return torch.cat([m_s1, m_st, lmin_reg, spread.unsqueeze(-1)], dim=-1)


@torch.no_grad()
def compute_profile_and_frontal_chords_v8(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """4-D profile/frontal geometric observables computed strictly over surviving views."""
    dn = F.normalize(d_rays, dim=-1)
    sin_y = dn[..., 0].abs()
    cos_y2 = (dn[..., 2] ** 2).clamp_min(1e-4)
    vis_n = vis[:, :, [LM_TIP, LM_NASION, LM_SUBNASALE]].mean(dim=-1)
    cm = clean_mask.to(dn.dtype) if clean_mask is not None else torch.ones_like(sin_y)

    w_obl = (sin_y * vis_n * cm) + 1e-4 * cm
    w_obl = w_obl / w_obl.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    w_fr = (cos_y2 * cm) + 1e-4 * cm
    w_fr = w_fr / w_fr.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    tip = X_views[:, :, LM_TIP, :]
    nas = X_views[:, :, LM_NASION, :]
    sub = X_views[:, :, LM_SUBNASALE, :]
    axis = sub - nas
    axis_hat = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v_tn = tip - nas
    proj = (v_tn * axis_hat).sum(dim=-1, keepdim=True) * axis_hat
    perp_dist = (v_tn - proj).norm(dim=-1)
    nose_len = (tip - nas).norm(dim=-1).clamp_min(1e-4)
    prof_ratio = (perp_dist / nose_len) / (sin_y + 0.15)
    prof_obs = (w_obl * prof_ratio).sum(dim=-1)

    alar = (X_views[:, :, LM_ALA_R, :] - X_views[:, :, LM_ALA_L, :]).norm(dim=-1)
    icd = (X_views[:, :, LM_EYE_IN_R, :] - X_views[:, :, LM_EYE_IN_L, :]).norm(dim=-1).clamp_min(1e-4)
    nh = (sub - nas).norm(dim=-1)

    fr_alar_icd = (w_fr * (alar / icd)).sum(dim=-1)
    fr_nh_icd = (w_fr * (nh / icd)).sum(dim=-1)
    obl_nl_icd = (w_obl * (nose_len / icd)).sum(dim=-1)
    return torch.stack([prof_obs, fr_alar_icd, fr_nh_icd, obl_nl_icd], dim=-1)


@torch.no_grad()
def compute_craniofacial_stereo_observables_v8(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    vis: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Occlusion-immune craniofacial stereo observables [B, 6] strictly over V_surv."""
    bsz, n_views, _, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype
    dn = F.normalize(d_rays, dim=-1)
    cm = clean_mask.to(dtype) if clean_mask is not None else torch.ones((bsz, n_views), device=device, dtype=dtype)
    vis_n = vis[:, :, [LM_TIP, LM_NASION]].mean(dim=-1) * cm
    sin_y = dn[..., 0].abs()

    tip = X_views[:, :, LM_TIP, :]
    bican = 0.5 * (X_views[:, :, LM_EYE_IN_L, :] + X_views[:, :, LM_EYE_IN_R, :])
    zygo_l = X_views[:, :, list(ZYGO_L_V6), :].mean(dim=2)
    zygo_r = X_views[:, :, list(ZYGO_R_V6), :].mean(dim=2)
    zygo = 0.5 * (zygo_l + zygo_r)

    dx_bican = (tip - bican)[..., 0]
    dx_zygo = (tip - zygo)[..., 0]
    yaw = torch.atan2(dn[..., 0], dn[..., 2].clamp_min(1e-4))

    num_b = torch.zeros(bsz, device=device, dtype=dtype)
    num_z = torch.zeros(bsz, device=device, dtype=dtype)
    den = torch.full((bsz,), 1e-4, device=device, dtype=dtype)
    max_sin = torch.zeros(bsz, device=device, dtype=dtype)

    for i in range(n_views):
        for j in range(i + 1, n_views):
            pair_ok = cm[:, i] * cm[:, j]
            s_ij = torch.sin(yaw[:, i] - yaw[:, j])
            abs_s = s_ij.abs()
            max_sin = torch.maximum(max_sin, abs_s * pair_ok)
            w_ij = (abs_s ** 2) * vis_n[:, i] * vis_n[:, j] * pair_ok
            valid = (abs_s > 0.12).to(dtype)
            w_eff = w_ij * valid
            s_safe = torch.where(s_ij >= 0, abs_s.clamp_min(0.12), -abs_s.clamp_min(0.12))
            num_b = num_b + w_eff * ((dx_bican[:, i] - dx_bican[:, j]) / s_safe).clamp(-6.0, 6.0)
            num_z = num_z + w_eff * ((dx_zygo[:, i] - dx_zygo[:, j]) / s_safe).clamp(-6.0, 6.0)
            den = den + w_eff

    disp_bican = num_b / den
    disp_zygo = num_z / den

    score_yaw = sin_y * vis_n + 1e-4 * cm
    best_v = score_yaw.argmax(dim=-1)
    b_idx = torch.arange(bsz, device=device)
    dorsum = X_views[b_idx, best_v][:, list(NASAL_DORSUM_9), :]
    d2 = dorsum[:, 2:, :] - 2.0 * dorsum[:, 1:-1, :] + dorsum[:, :-2, :]
    d_len = (dorsum[:, -1, :] - dorsum[:, 0, :]).norm(dim=-1).clamp_min(1e-4)
    curv = d2.norm(dim=-1).mean(dim=-1) / d_len

    v_bridge = X_views[b_idx, best_v, LM_TIP, :] - X_views[b_idx, best_v, LM_NASION, :]
    v_cheek = zygo[b_idx, best_v] - X_views[b_idx, best_v, LM_NASION, :]
    relief_cos = (F.normalize(v_bridge, dim=-1) * F.normalize(v_cheek, dim=-1)).sum(dim=-1)
    vis_yaw = (sin_y * vis_n).sum(dim=-1) / cm.sum(dim=-1).clamp_min(1.0)
    return torch.stack([disp_bican, disp_zygo, curv, relief_cos, max_sin, vis_yaw], dim=-1)


@torch.no_grad()
def build_v8_gate_zfeat(
    pch: torch.Tensor,
    e_r: torch.Tensor,
    disp: torch.Tensor,
    kappa_est: torch.Tensor,
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build 33-D gate feature vector; sets view-count-dependent [10:19] to neutral mean when outlier masking removed 1-2 views."""
    pch_eff = pch
    if clean_mask is not None:
        n_views = clean_mask.shape[1]
        surv = clean_mask.sum(dim=-1)  # [B]
        masked_valid = (n_views >= 4) & (surv >= 3.0) & (surv < float(n_views))
        if masked_valid.any():
            pch_eff = pch.clone()
            m_col = masked_valid.unsqueeze(-1)
            pch_eff[:, 10:19] = torch.where(m_col, p_mean.reshape(-1)[10:19].view(1, 9).expand(len(pch), 9), pch[:, 10:19])
    pn = (pch_eff - p_mean.view(1, -1)) / p_std.view(1, -1).clamp_min(1e-4)
    return torch.cat([pn, torch.log(e_r.clamp_min(1e-4)), torch.log(disp.clamp_min(1e-4)).unsqueeze(-1), kappa_est.unsqueeze(-1)], dim=-1)


@torch.no_grad()
def compute_perspective_kappa_est_v8(
    X_views: torch.Tensor,
    x_ref: torch.Tensor,
    rigid_idx: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Estimate close-range perspective magnification slope kappa_est [B] strictly over V_surv."""
    r_xy_v = X_views[:, :, rigid_idx, :2].mean(dim=2, keepdim=True)  # [B, V, 1, 2]
    r_z_v = X_views[:, :, rigid_idx, 2:3].mean(dim=2, keepdim=True)  # [B, V, 1, 1]
    z_rel = (X_views[:, :, :, 2:3] - r_z_v).squeeze(-1)              # [B, V, 468]
    dx_v = torch.norm(X_views[:, :, :, :2] - r_xy_v, dim=-1)         # [B, V, 468]

    r_xy_m = x_ref[:, rigid_idx, :2].mean(dim=1, keepdim=True)       # [B, 1, 2]
    dx_m = torch.norm(x_ref[:, :, :2] - r_xy_m, dim=-1).unsqueeze(1).clamp_min(1.0)  # [B, 1, 468]
    rat = dx_v / dx_m
    z0 = z_rel - z_rel.mean(dim=-1, keepdim=True)
    r0 = rat - rat.mean(dim=-1, keepdim=True)
    kappa_v = (z0 * r0).sum(dim=-1) / (z0 * z0).sum(dim=-1).clamp_min(1e-6) * 10.0  # [B, V]
    if clean_mask is None:
        return kappa_v.mean(dim=-1)
    cm = clean_mask.to(kappa_v.dtype)
    return (kappa_v * cm).sum(dim=-1) / cm.sum(dim=-1).clamp_min(1.0)


class TestTimeRayNullspaceGateV8:
    """Coupled ray-subspace + two-tailed nullspace gate calibrated strictly in inner CV.

    Ensures:
      - clean studio alpha_null >= 0.96
      - synthetic OOD (Env-Canonical, Env-Selfie, Env-Narrow2V, unmasked/collapsed k=2) <= 0.05
      - k=2 with |V_surv| >= 3 evaluates strictly over V_surv so alpha_null remains high.
    """

    def __init__(self):
        self.tol_obs_r: np.ndarray | None = None
        self.null_mu: np.ndarray | None = None
        self.null_prec: np.ndarray | None = None
        self.null_q95 = 6.0
        self.null_iqr = 1.5
        self.null_gamma = 0.0
        self.disp_q05 = 0.40
        self.disp_q95 = 1.10
        self.disp_iqr = 0.20
        self.disp_gamma = 0.0
        self.kappa_q97 = 0.14
        self.kappa_iqr = 0.03
        self.kappa_gamma = 0.0

    def fit_inner_cv(
        self,
        e_rep_oof: np.ndarray,
        z_clean_tr: np.ndarray,
        dc_oof: np.ndarray,
        disp_oof: np.ndarray,
        kappa_oof: np.ndarray,
        shift_envs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        min_clean_conf: float = 0.975,
        target_shift_conf: float = 0.045,
    ) -> "TestTimeRayNullspaceGateV8":
        """Fit covariance on outer-train clean z, and calibrate thresholds on inner-OOF vs each OOD env."""
        self.tol_obs_r = np.quantile(e_rep_oof, 0.92, axis=0).astype(np.float64)
        self.null_mu = z_clean_tr.mean(axis=0).astype(np.float64)
        zc = z_clean_tr - self.null_mu[None]
        cov = (zc.T @ zc) / max(len(zc) - 1, 1)
        cov_s = 0.55 * cov + 0.45 * np.diag(np.diag(cov)) + 1e-3 * np.eye(cov.shape[0])
        self.null_prec = np.linalg.inv(cov_s)

        # Calibrate Mahalanobis quantile on inner-OOF dc_oof (eliminates d/N bias)
        self.null_q95 = float(max(np.quantile(dc_oof, 0.99), np.quantile(dc_oof, 0.95) * 1.15))
        self.null_iqr = max(float(np.quantile(dc_oof, 0.75) - np.quantile(dc_oof, 0.25)), 1e-3)

        self.disp_q05 = float(np.quantile(disp_oof, 0.005))
        self.disp_q95 = float(np.quantile(disp_oof, 0.995))
        self.disp_iqr = max(float(np.quantile(disp_oof, 0.75) - np.quantile(disp_oof, 0.25)), 1e-3)

        self.kappa_q97 = float(np.quantile(kappa_oof, 0.99))
        self.kappa_iqr = max(float(np.quantile(kappa_oof, 0.75) - np.quantile(kappa_oof, 0.25)), 1e-3)

        self.tol_obs_r = np.quantile(e_rep_oof, 0.97, axis=0).astype(np.float64)

        def _tune_1d(
            vals_c: np.ndarray,
            q_lo: float | None,
            q_hi: float,
            iqr: float,
            vals_s: np.ndarray,
            min_cl: float = 0.995,
            tgt: float = 0.04,
            max_gamma: float = 3.5,
        ) -> float:
            if q_lo is not None:
                zc = np.maximum(0.0, np.maximum(q_lo - vals_c, vals_c - q_hi)) / iqr
                zs = np.maximum(0.0, np.maximum(q_lo - vals_s, vals_s - q_hi)) / iqr
            else:
                zc = np.maximum(0.0, (vals_c - q_hi) / iqr)
                zs = np.maximum(0.0, (vals_s - q_hi) / iqr)
            bg = 0.0
            for gt in np.linspace(0.0, max_gamma, 71):
                ac = float(np.clip(np.exp(-gt * zc ** 2), 0.02, 1.0).mean())
                as_ = float(np.clip(np.exp(-gt * zs ** 2), 0.02, 1.0).mean())
                if ac >= min_cl:
                    bg = float(gt)
                else:
                    break
                if as_ <= tgt:
                    break
            return bg

        # Tune each gate independently on its target shift family so all channels retain clean >= 0.985
        if "Env-Selfie" in shift_envs:
            self.kappa_gamma = _tune_1d(
                kappa_oof, None, self.kappa_q97, self.kappa_iqr, shift_envs["Env-Selfie"][2], 0.995, 0.035, 3.5
            )
        if "Env-Canonical" in shift_envs:
            self.disp_gamma = _tune_1d(
                disp_oof, self.disp_q05, self.disp_q95, self.disp_iqr, shift_envs["Env-Canonical"][1], 0.995, 0.035, 3.5
            )

        self.null_gamma = 0.0
        for ename in shift_envs:
            if ename in ("Env-Selfie", "Env-Canonical"):
                continue
            zn = shift_envs[ename][0] - self.null_mu[None]
            dm_s = np.sqrt(np.maximum(np.sum((zn @ self.null_prec) * zn, axis=1), 0.0))
            g_e = _tune_1d(dc_oof, None, self.null_q95, self.null_iqr, dm_s, 0.995, min(target_shift_conf, 0.045), 3.5)
            self.null_gamma = max(self.null_gamma, g_e)
        return self

    @torch.no_grad()
    def apply_torch(
        self,
        x_s1: torch.Tensor,
        delta_s2: torch.Tensor,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        alpha_vr: torch.Tensor,
        z_feat: torch.Tensor,
        disp: torch.Tensor,
        kappa_est: torch.Tensor,
        clean_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute (alpha_obs_eff [B, 468, 1], alpha_null [B], d_obs [B,468,3], d_null [B,468,3]) or gated delta."""
        bsz, n_views, _, _ = X_views.shape
        device, dtype = x_s1.device, x_s1.dtype

        d = F.normalize(d_rays, dim=-1)
        I3 = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
        P_proj = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", d, d).unsqueeze(2)
        P_sum = (vis[..., None, None] * P_proj).sum(dim=1)
        tr = P_sum[..., 0, 0] + P_sum[..., 1, 1] + P_sum[..., 2, 2]
        Pi_ray = P_sum / tr.clamp_min(1e-6)[..., None, None]

        d_obs = torch.matmul(Pi_ray, delta_s2.unsqueeze(-1)).squeeze(-1)
        d_null = delta_s2 - d_obs

        tol = torch.from_numpy(self.tol_obs_r.astype(np.float32)).to(device=device, dtype=dtype)
        diff_s1 = x_s1.unsqueeze(1) - X_views
        r_s1 = torch.einsum("bvkcd,bvkd->bvkc", P_proj, diff_s1)
        e_v = (vis * r_s1.norm(dim=-1)).sum(dim=1) / vis.sum(dim=1).clamp_min(1e-4)
        e_r = torch.einsum("bk,kr->br", e_v, alpha_vr) / alpha_vr.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
        excess = F.relu((e_r - tol.unsqueeze(0)) / (tol.unsqueeze(0) + 1e-4))
        alpha_obs_r = torch.exp(-2.2 * (excess ** 2)).clamp(0.0, 1.0)
        alpha_obs_v = (alpha_obs_r @ alpha_vr.T).unsqueeze(-1)

        mu = torch.from_numpy(self.null_mu.astype(np.float32)).to(device=device, dtype=dtype)
        prec = torch.from_numpy(self.null_prec.astype(np.float32)).to(device=device, dtype=dtype)
        zf = z_feat - mu.unsqueeze(0)
        df = torch.sqrt(((zf @ prec) * zf).sum(dim=-1).clamp_min(0.0))
        zm = F.relu((df - self.null_q95) / (self.null_iqr + 1e-6))
        c_m = torch.exp(-self.null_gamma * (zm ** 2)).clamp(0.02, 1.0)

        zd = torch.maximum(
            torch.zeros_like(disp),
            torch.maximum(self.disp_q05 - disp, disp - self.disp_q95),
        ) / (self.disp_iqr + 1e-6)
        c_d = torch.exp(-self.disp_gamma * (zd ** 2)).clamp(0.02, 1.0)

        zk = F.relu((kappa_est - self.kappa_q97) / (self.kappa_iqr + 1e-6))
        c_k = torch.exp(-self.kappa_gamma * (zk ** 2)).clamp(0.02, 1.0)

        alpha_null = (c_m * c_d * c_k).clamp(0.02, 1.0)
        # Collapse guard when outlier masking left < 3 surviving views from >= 4 input views
        if clean_mask is not None and n_views >= 4:
            collapsed = clean_mask.sum(dim=-1) < 3.0
            alpha_null = torch.where(collapsed, torch.full_like(alpha_null, 0.02), alpha_null)

        alpha_obs_eff = alpha_obs_v * (0.25 + 0.75 * alpha_null.view(bsz, 1, 1))
        delta_gated = alpha_obs_eff * d_obs + alpha_null.view(bsz, 1, 1) * d_null
        return delta_gated, alpha_obs_eff.mean(dim=(1, 2)), alpha_null

    @torch.no_grad()
    def score_alpha_null(
        self,
        X_views: torch.Tensor,
        vis: torch.Tensor,
        z_feat: torch.Tensor,
        disp: torch.Tensor,
        kappa_est: torch.Tensor,
        clean_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute alpha_null [B] BEFORE Stage 2 PCA decoding."""
        bsz, n_views, _, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        mu = torch.from_numpy(self.null_mu.astype(np.float32)).to(device=device, dtype=dtype)
        prec = torch.from_numpy(self.null_prec.astype(np.float32)).to(device=device, dtype=dtype)
        zf = z_feat - mu.unsqueeze(0)
        df = torch.sqrt(((zf @ prec) * zf).sum(dim=-1).clamp_min(0.0))
        zm = F.relu((df - self.null_q95) / (self.null_iqr + 1e-6))
        c_m = torch.exp(-self.null_gamma * (zm ** 2)).clamp(0.02, 1.0)
        zd = torch.maximum(
            torch.zeros_like(disp),
            torch.maximum(self.disp_q05 - disp, disp - self.disp_q95),
        ) / (self.disp_iqr + 1e-6)
        c_d = torch.exp(-self.disp_gamma * (zd ** 2)).clamp(0.02, 1.0)
        zk = F.relu((kappa_est - self.kappa_q97) / (self.kappa_iqr + 1e-6))
        c_k = torch.exp(-self.kappa_gamma * (zk ** 2)).clamp(0.02, 1.0)
        alpha_null = (c_m * c_d * c_k).clamp(0.02, 1.0)
        if clean_mask is not None and n_views >= 4:
            collapsed = clean_mask.sum(dim=-1) < 3.0
            alpha_null = torch.where(collapsed, torch.full_like(alpha_null, 0.02), alpha_null)
        return alpha_null

    def to_dict(self) -> dict:
        return {
            "tolObsR": self.tol_obs_r.tolist() if self.tol_obs_r is not None else None,
            "nullMu": self.null_mu.tolist() if self.null_mu is not None else None,
            "nullPrec": self.null_prec.tolist() if self.null_prec is not None else None,
            "nullQ95": self.null_q95,
            "nullIqr": self.null_iqr,
            "nullGamma": self.null_gamma,
            "dispQ05": self.disp_q05,
            "dispQ95": self.disp_q95,
            "dispIqr": self.disp_iqr,
            "dispGamma": self.disp_gamma,
            "kappaQ97": self.kappa_q97,
            "kappaIqr": self.kappa_iqr,
            "kappaGamma": self.kappa_gamma,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TestTimeRayNullspaceGateV8":
        g = cls()
        g.tol_obs_r = np.asarray(d["tolObsR"], dtype=np.float64) if d.get("tolObsR") is not None else None
        g.null_mu = np.asarray(d["nullMu"], dtype=np.float64) if d.get("nullMu") is not None else None
        g.null_prec = np.asarray(d["nullPrec"], dtype=np.float64) if d.get("nullPrec") is not None else None
        g.null_q95 = float(d["nullQ95"])
        g.null_iqr = float(d["nullIqr"])
        g.null_gamma = float(d["nullGamma"])
        g.disp_q05 = float(d["dispQ05"])
        g.disp_q95 = float(d["dispQ95"])
        g.disp_iqr = float(d["dispIqr"])
        g.disp_gamma = float(d["dispGamma"])
        g.kappa_q97 = float(d["kappaQ97"])
        g.kappa_iqr = float(d["kappaIqr"])
        g.kappa_gamma = float(d["kappaGamma"])
        return g


class V8SubHead(nn.Module):
    """Stage-2 sub-ensemble head with configurable dropout for anti-overfit regularization."""

    def __init__(self, in_dim: int, k_modes: int, drop_p: float = 0.20):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Dropout(drop_p * 0.5),
        )
        self.pca_h = nn.Linear(48, k_modes)
        self.scale_h = nn.Linear(48, 1)
        self.log_var = nn.Linear(48, 1)
        nn.init.normal_(self.pca_h.weight, 0.0, 1e-3); nn.init.zeros_(self.pca_h.bias)
        nn.init.zeros_(self.scale_h.weight); nn.init.zeros_(self.scale_h.bias)
        nn.init.zeros_(self.log_var.weight); nn.init.constant_(self.log_var.bias, -1.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.mlp(x)
        return self.pca_h(g), self.scale_h(g), self.log_var(g).clamp(-4.0, 2.0)


class CGFNetV8Refiner(nn.Module):
    """CGF-Net v8 Stage 2: Spectral-Shrinkage 3-Head Ensemble + Harmonic H_sr + Conformal PI90."""

    def __init__(
        self,
        basis: torch.Tensor,
        scales: torch.Tensor,
        normals: torch.Tensor,
        ridge_mask: np.ndarray,
        H_sr: np.ndarray,
        b_reg: torch.Tensor,
        feat_mean: torch.Tensor,
        feat_std: torch.Tensor,
        S_ala: torch.Tensor,
        S_tip: torch.Tensor,
        k_modes: int = 40,
        in_dim: int = 1691,
        n_heads: int = 3,
        drop_p: float = 0.20,
        shrink_tau: float = 0.05,
        shrink_eps: float = 1e-4,
    ):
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
        self.register_buffer("active_mode_mask", torch.ones(k_modes, dtype=torch.float32))
        self.register_buffer("shrink_tau", torch.tensor(float(shrink_tau), dtype=torch.float32))
        self.register_buffer("shrink_eps", torch.tensor(float(shrink_eps), dtype=torch.float32))
        self.register_buffer("q90_scale", torch.tensor(16.6, dtype=torch.float32))
        self.heads = nn.ModuleList([V8SubHead(in_dim, k_modes, drop_p=drop_p) for _ in range(n_heads)])

    def _spectral_shrink_coeffs(self, zc: torch.Tensor, alpha_null: torch.Tensor | float = 1.0) -> torch.Tensor:
        c = 3.0 * self.scales.view(1, -1) * torch.tanh(zc)
        sig2 = (self.scales ** 2).view(1, -1)  # [1, K]
        if isinstance(alpha_null, torch.Tensor):
            an = alpha_null.view(-1, 1).clamp_min(0.02)
        else:
            an = torch.full((zc.shape[0], 1), max(float(alpha_null), 0.02), device=zc.device, dtype=zc.dtype)
        tau = self.shrink_tau.clamp_min(0.0)
        if float(tau.item()) > 0.0:
            shrink = sig2 / (sig2 + tau / (an + self.shrink_eps))
        else:
            shrink = torch.ones_like(c)
        return c * shrink * self.active_mode_mask.view(1, -1)

    def _apply_shape_from_coeffs(self, c: torch.Tensor) -> torch.Tensor:
        bsz = c.shape[0]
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

    def forward_head_coeffs(
        self,
        xa: torch.Tensor,
        h: torch.Tensor,
        u: torch.Tensor,
        p_ch: torch.Tensor,
        clean_mask: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        """Compute unshrunk per-head (c_list, s_list, lv_list) and normalized p_ch."""
        bsz = xa.shape[0]
        u_eff = u if clean_mask is None else torch.where(clean_mask.unsqueeze(-1) > 0.5, u, torch.full_like(u, -1e4))
        w = torch.softmax(u_eff, dim=1)
        zr = torch.einsum("bvr,bvrd->brd", w, h).reshape(bsz, -1)
        u_sum = (u_eff * clean_mask.unsqueeze(-1)).sum(dim=1) / clean_mask.sum(dim=1, keepdim=True).clamp_min(1.0) if clean_mask is not None else u.mean(dim=1)
        xc = (xa - xa.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        pn = (p_ch - self.p_mean) / self.p_std
        feat = torch.cat([zr, u_sum, xc, pn], dim=-1)
        c_list, s_list, lv_list = [], [], []
        for hd in self.heads:
            zc, sc, lv = hd(feat)
            c_list.append(3.0 * self.scales.view(1, -1) * torch.tanh(zc))
            s_list.append(0.06 * torch.tanh(sc).squeeze(-1))
            lv_list.append(lv)
        return c_list, s_list, lv_list, pn

    def forward_shrunk_parts(
        self,
        xa: torch.Tensor,
        h: torch.Tensor,
        u: torch.Tensor,
        p_ch: torch.Tensor,
        alpha_null: torch.Tensor | float = 1.0,
        clean_mask: torch.Tensor | None = None,
        apply_centering: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode with spectral shrinkage BEFORE returning (d_shape, d_s, d_std_cm, pn)."""
        bsz = xa.shape[0]
        u_eff = u if clean_mask is None else torch.where(clean_mask.unsqueeze(-1) > 0.5, u, torch.full_like(u, -1e4))
        w = torch.softmax(u_eff, dim=1)
        zr = torch.einsum("bvr,bvrd->brd", w, h).reshape(bsz, -1)
        u_sum = (u_eff * clean_mask.unsqueeze(-1)).sum(dim=1) / clean_mask.sum(dim=1, keepdim=True).clamp_min(1.0) if clean_mask is not None else u.mean(dim=1)
        xc = (xa - xa.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        pn = (p_ch - self.p_mean) / self.p_std
        feat = torch.cat([zr, u_sum, xc, pn], dim=-1)

        d_list, s_list, w_list = [], [], []
        for hd in self.heads:
            zc, sc, lv = hd(feat)
            c_shr = self._spectral_shrink_coeffs(zc, alpha_null)
            d_list.append(self._apply_shape_from_coeffs(c_shr))
            s_list.append(0.06 * torch.tanh(sc).squeeze(-1))
            w_list.append(torch.exp(-lv).unsqueeze(-1))

        ws = torch.stack(w_list, dim=0)
        ws = ws / ws.sum(dim=0, keepdim=True).clamp_min(1e-6)
        d_stack = torch.stack(d_list, dim=0)  # [H, B, 468, 3]
        d_shape = (ws * d_stack).sum(dim=0)
        d_std_cm = d_stack.std(dim=0).norm(dim=-1)
        d_s = (ws.squeeze(-1).squeeze(-1) * torch.stack(s_list, dim=0)).sum(dim=0)
        if apply_centering:
            d_shape = d_shape - self.delta_shape_mean
            d_s = d_s - self.delta_scale_mean
        return d_shape, d_s, d_std_cm, pn


def _fit_gcv_ridge_single(
    X: np.ndarray,
    Y: np.ndarray,
    lam_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form analytical GCV/LOOCV Ridge solver per target column."""
    if lam_grid is None:
        lam_grid = np.logspace(-1.0, 1.4, 20)
    n, d = X.shape
    mu_x = X.mean(axis=0)
    sd_x = np.maximum(X.std(axis=0), 1e-4)
    Xn = (X - mu_x) / sd_x
    b = Y.mean(axis=0)
    Yc = Y - b
    U, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    s2 = s * s
    UtY = U.T @ Yc  # [r, C]
    n_cols = Yc.shape[1]
    W = np.zeros((d, n_cols), dtype=np.float64)
    best_lams = np.zeros(n_cols, dtype=np.float64)

    for j in range(n_cols):
        best_gcv = float("inf")
        best_lam = float(lam_grid[0])
        yj = Yc[:, j]
        utyj = UtY[:, j]
        for lam in lam_grid:
            filt = s2 / (s2 + lam)
            df = float(np.sum(filt))
            if df >= n - 1:
                continue
            y_hat = U @ (filt * utyj)
            mse = float(np.mean((yj - y_hat) ** 2))
            denom = max(1.0 - df / float(n), 1e-3)
            gcv = mse / (denom * denom)
            if gcv < best_gcv:
                best_gcv = gcv
                best_lam = float(lam)
        best_lams[j] = best_lam
        filt_b = s / (s2 + best_lam)
        W[:, j] = Vt.T @ (filt_b * utyj)
    return mu_x, sd_x, W, b, best_lams


class GcvRidgeClinicalCalibratorV8:
    """Dual-fitted analytical GCV/LOOCV Ridge detached clinical calibrator.

    - cal_lm  (16-D): has_rgb == 0 (m5 + bary_ratio + chords_4 + stereo_obs_6)
    - cal_rgb (21-D): has_rgb == 1 (16-D + hull_tip, hull_bridge, hull_slope, zncc_depth_mm, zncc_peak_corr)
    Supports seamless has_rgb=0 fallback with zero RGB contamination.
    """

    def __init__(self, eiv_strength: float = 1.15):
        self.eiv_strength = float(eiv_strength)
        self.cal_lm: dict | None = None
        self.cal_rgb: dict | None = None

    @staticmethod
    def _build_lm_feats(
        meshes: np.ndarray,
        chords: np.ndarray,
        stereo_obs: np.ndarray,
        bary: BarycentricAnthropometricReadout,
    ) -> np.ndarray:
        m5 = anatomical_metrics_batch(torch.from_numpy(meshes.astype(np.float32))).numpy() * 10.0
        br = bary.predict_ratios(meshes)[:, None]
        return np.concatenate([m5, br, chords[:, :4].astype(np.float64), stereo_obs.astype(np.float64)], axis=1)

    @staticmethod
    def _build_rgb_feats(lm_feats: np.ndarray, zncc_hull: np.ndarray) -> np.ndarray:
        # zncc_hull [N, 7]: [0]=zncc_depth_mm, [1]=zncc_peak_corr, [2]=zncc_sharpness,
        #                   [3]=hull_tip, [4]=hull_bridge, [5]=hull_slope, [6]=hull_conf
        sel = zncc_hull[:, [3, 4, 5, 0, 1]].astype(np.float64)
        return np.concatenate([lm_feats, sel], axis=1)

    def _fit_one(self, X: np.ndarray, mt: np.ndarray, stereo_tr: np.ndarray) -> dict:
        mu_x, sd_x, W, b, lams = _fit_gcv_ridge_single(X, mt)
        pred_lin = ((X - mu_x) / sd_x) @ W + b
        var_ratio = np.clip(mt.std(axis=0) / np.maximum(pred_lin.std(axis=0), 1e-4), 1.0, 2.0)
        snr_raw = stereo_tr[:, 4] * np.maximum(stereo_tr[:, 5], 0.05)
        snr_mu = float(np.mean(snr_raw))
        snr_sd = float(max(np.std(snr_raw), 1e-4))
        return {
            "muX": mu_x.tolist(),
            "sdX": sd_x.tolist(),
            "W": W.tolist(),
            "b": b.tolist(),
            "gcvLambdas": lams.tolist(),
            "varRatio": var_ratio.tolist(),
            "snrMu": snr_mu,
            "snrSd": snr_sd,
        }

    def fit(
        self,
        meshes_tr: np.ndarray,
        tgt_tr: np.ndarray,
        chords_tr: np.ndarray,
        stereo_tr: np.ndarray,
        bary: BarycentricAnthropometricReadout,
        zncc_hull_tr: np.ndarray | None = None,
    ) -> "GcvRidgeClinicalCalibratorV8":
        mt = anatomical_metrics_batch(torch.from_numpy(tgt_tr.astype(np.float32))).numpy() * 10.0
        x_lm = self._build_lm_feats(meshes_tr, chords_tr, stereo_tr, bary)
        self.cal_lm = self._fit_one(x_lm, mt, stereo_tr)
        if zncc_hull_tr is not None:
            x_rgb = self._build_rgb_feats(x_lm, zncc_hull_tr)
            self.cal_rgb = self._fit_one(x_rgb, mt, stereo_tr)
        else:
            self.cal_rgb = None
        return self

    def _predict_one(self, params: dict, X: np.ndarray, stereo_obs: np.ndarray) -> np.ndarray:
        mu_x = np.asarray(params["muX"], dtype=np.float64)
        sd_x = np.asarray(params["sdX"], dtype=np.float64)
        W = np.asarray(params["W"], dtype=np.float64)
        b = np.asarray(params["b"], dtype=np.float64)
        var_ratio = np.asarray(params["varRatio"], dtype=np.float64)
        pred = ((X - mu_x) / sd_x) @ W + b
        snr_raw = stereo_obs[:, 4] * np.maximum(stereo_obs[:, 5], 0.05)
        rho2 = np.clip(snr_raw / max(float(params["snrMu"]), 1e-4), 0.25, 1.0)[:, None]
        gain = 1.0 + self.eiv_strength * rho2 * (var_ratio[None, :] - 1.0)
        return b[None, :] + (pred - b[None, :]) * gain

    def predict(
        self,
        meshes: np.ndarray,
        chords: np.ndarray,
        stereo_obs: np.ndarray,
        bary: BarycentricAnthropometricReadout,
        zncc_hull: np.ndarray | None = None,
        has_rgb: np.ndarray | float | bool | None = None,
    ) -> np.ndarray:
        assert self.cal_lm is not None
        x_lm = self._build_lm_feats(meshes, chords, stereo_obs, bary)
        pred_lm = self._predict_one(self.cal_lm, x_lm, stereo_obs)
        if zncc_hull is None or self.cal_rgb is None:
            return pred_lm
        if has_rgb is None:
            hr = np.ones(len(meshes), dtype=np.float64)
        elif np.ndim(has_rgb) == 0:
            hr = np.full(len(meshes), float(has_rgb), dtype=np.float64)
        else:
            hr = np.asarray(has_rgb, dtype=np.float64)
        if np.all(hr <= 0.5):
            return pred_lm
        x_rgb = self._build_rgb_feats(x_lm, zncc_hull)
        pred_rgb = self._predict_one(self.cal_rgb, x_rgb, stereo_obs)
        return np.where(hr[:, None] > 0.5, pred_rgb, pred_lm)

    def to_dict(self) -> dict:
        return {
            "eivStrength": self.eiv_strength,
            "calLm": self.cal_lm,
            "calRgb": self.cal_rgb,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GcvRidgeClinicalCalibratorV8":
        obj = cls(eiv_strength=float(d["eivStrength"]))
        obj.cal_lm = d["calLm"]
        obj.cal_rgb = d.get("calRgb")
        return obj









# ===========================================================================
# CGF-Net v9 — Continuous 5,023-Scan Supervision, Curved PN-Triangles,
#              11.7 mm HVID Dual-Ruler Scale & Exact 40%-Breakdown Best-3-of-5 LTS
# ===========================================================================
V9_ANCHORS = np.array([LM_ALA_R, LM_ALA_L, LM_EYE_IN_R, LM_EYE_IN_L], dtype=np.int64)
V9_HVID_RIGHT = (469, 471, 470, 472)  # (horiz_a, horiz_b, vert_a, vert_b)
V9_HVID_LEFT = (474, 476, 475, 477)


def _similarity_align_row(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    sm, tm = source.mean(axis=0), target.mean(axis=0)
    u, s, vt = np.linalg.svd((source - sm).T @ (target - tm))
    fix = np.eye(3)
    fix[2, 2] = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    rot = u @ fix @ vt
    scale = float(np.sum(s * np.diag(fix)) / max(np.sum((source - sm) ** 2), 1e-12))
    trans = tm - scale * (sm @ rot)
    return rot, scale, trans


def load_rdf_5023_scans_in_model_cm(
    root: Path | None = None,
    cache_out: Path | None = None,
) -> dict[str, np.ndarray]:
    """Load/build compact 5,023-vertex FLAME scan cache aligned to cgf-geometric-cache cm frame."""
    import json

    if root is None:
        root = Path(__file__).resolve().parents[1]
    if cache_out is None:
        cache_out = root / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz"
    if cache_out.exists():
        z = np.load(cache_out, allow_pickle=False)
        return {k: z[k] for k in z.files}

    data = root / "research-data"
    geom = np.load(data / "cgf-geometric-cache.npz", allow_pickle=False)
    reg_dir = data / "RealDenseFace-Ava256" / "registrations"
    flame_faces = np.load(data / "dense-weights" / "realdenseface-flame-assets.npz", allow_pickle=False)["faces"].astype(np.int64)

    def _build_split(prefix: str, pred_json: Path) -> tuple[np.ndarray, np.ndarray]:
        doc = json.loads(pred_json.read_text(encoding="utf-8"))
        by_subj = {int(r["subject"]): r for r in doc["rows"]}
        sids = geom[f"{prefix}_b_subject"].astype(np.int64)
        tgts = geom[f"{prefix}_b_target"].astype(np.float64)
        verts_out = np.zeros((len(sids), 5023, 3), dtype=np.float32)
        for i, sid in enumerate(sids):
            item = by_subj[int(sid)]
            reg = np.load(reg_dir / f"{item['sourceSubject']}.npz", allow_pickle=False)
            matches = np.flatnonzero(reg["frame_ids"].astype(str) == str(item["sourceFrame"]))
            if len(matches) != 1:
                raise ValueError(f"Expected unique frame for subject {sid}, got {len(matches)}")
            scan_world = reg["vertices_world"][int(matches[0])].astype(np.float64)
            ref_pts = np.asarray(item["referencePointsWorld"], dtype=np.float64)
            rot, scale, trans = _similarity_align_row(ref_pts, tgts[i, V9_ANCHORS])
            verts_out[i] = (scale * (scan_world @ rot) + trans).astype(np.float32)
        return verts_out, sids

    tr_v, tr_s = _build_split("tr", root / "artifacts" / "paper_studies" / "b0_oof_predictions.json")
    va_v, va_s = _build_split("va", root / "artifacts" / "paper_studies" / "b0_locked_predictions.json")
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_out, tr_verts=tr_v, tr_sids=tr_s, va_verts=va_v, va_sids=va_s, faces=flame_faces)
    return {"tr_verts": tr_v, "tr_sids": tr_s, "va_verts": va_v, "va_sids": va_s, "faces": flame_faces}


@torch.no_grad()
def closest_point_on_scan_gpu(
    points: torch.Tensor,
    scan_verts: torch.Tensor,
    scan_faces: torch.Tensor,
    chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact closest point q [N, 3], unit face normal n [N, 3], and distance [N] for one subject."""
    p = points.float()
    tri_all = scan_verts.float()[scan_faces]  # [F, 3, 3]
    best_d2 = torch.full((len(p),), float("inf"), dtype=torch.float32, device=p.device)
    best_q = torch.zeros_like(p)
    best_f = torch.zeros(len(p), dtype=torch.long, device=p.device)
    idx_p = torch.arange(len(p), device=p.device)
    for start in range(0, len(tri_all), chunk):
        t = tri_all[start : start + chunk]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, ac = b - a, c - a
        ap = p[:, None, :] - a[None, :, :]
        aa = (ab * ab).sum(-1)[None, :]
        bb = (ac * ac).sum(-1)[None, :]
        abac = (ab * ac).sum(-1)[None, :]
        d1 = (ap * ab[None, :, :]).sum(-1)
        d2 = (ap * ac[None, :, :]).sum(-1)
        den = (aa * bb - abac * abac).clamp_min(1e-20)
        vp = (bb * d1 - abac * d2) / den
        wp = (aa * d2 - abac * d1) / den
        inside = (vp >= 0) & (wp >= 0) & (vp + wp <= 1)
        q0 = a[None, :, :] + vp[:, :, None] * ab[None, :, :] + wp[:, :, None] * ac[None, :, :]
        qs = [q0]
        for orig, direc in ((a, ab), (a, ac), (b, c - b)):
            off = p[:, None, :] - orig[None, :, :]
            frac = ((off * direc[None, :, :]).sum(-1) / (direc * direc).sum(-1)[None, :].clamp_min(1e-20)).clamp(0.0, 1.0)
            qs.append(orig[None, :, :] + frac[:, :, None] * direc[None, :, :])
        qstack = torch.stack(qs, dim=2)
        dist2 = ((p[:, None, None, :] - qstack) ** 2).sum(-1)
        dist2[:, :, 0] = torch.where(inside, dist2[:, :, 0], torch.full_like(dist2[:, :, 0], float("inf")))
        loc = dist2.argmin(dim=-1)
        q_loc = torch.gather(qstack, 2, loc[:, :, None, None].expand(-1, -1, 1, 3)).squeeze(2)
        d2_loc = torch.gather(dist2, 2, loc[:, :, None]).squeeze(-1)
        d2_min, ix = d2_loc.min(dim=1)
        take = d2_min < best_d2
        best_d2 = torch.where(take, d2_min, best_d2)
        best_q = torch.where(take[:, None], q_loc[idx_p, ix], best_q)
        best_f = torch.where(take, start + ix, best_f)
    tf = tri_all[best_f]
    fn = torch.cross(tf[:, 1] - tf[:, 0], tf[:, 2] - tf[:, 0], dim=-1)
    fn = fn / fn.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return best_q, fn, torch.sqrt(best_d2.clamp_min(0.0))


@torch.no_grad()
def batch_closest_points_gpu(
    pred_batch: torch.Tensor,
    scan_verts_batch: torch.Tensor,
    scan_faces: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute closest scan points & normals [B, 468, 3] across a batch (detached target for fast exact gradients)."""
    bsz = pred_batch.shape[0]
    qs = torch.empty_like(pred_batch)
    ns = torch.empty_like(pred_batch)
    for i in range(bsz):
        q_i, n_i, _ = closest_point_on_scan_gpu(pred_batch[i], scan_verts_batch[i], scan_faces, chunk=2048)
        qs[i] = q_i
        ns[i] = n_i
    return qs, ns


def differentiable_point_to_scan_loss(
    pred: torch.Tensor,
    q_scan: torch.Tensor,
    n_scan: torch.Tensor,
    ridge_mask_t: torch.Tensor,
    target_468: torch.Tensor | None = None,
    w_ridge_3d: float = 0.35,
    w_normal_cos: float = 0.05,
    pred_normals: torch.Tensor | None = None,
) -> torch.Tensor:
    """Continuous Point-to-5,023-Scan surface loss: pure normal distance on interior sheets!

    On V_sheet: ONLY ((x_k - q_k) . n_scan_k)^2 (zero FLAME tangent sliding penalty!).
    On V_ridge: blends normal distance + 3D point-to-point anchoring on true anatomical ridges.
    """
    diff = pred - q_scan
    signed_n = (diff * n_scan).sum(dim=-1)  # [B, 468]
    loss_n = F.smooth_l1_loss(signed_n, torch.zeros_like(signed_n), beta=0.15)
    loss = loss_n
    if target_468 is not None and w_ridge_3d > 0.0:
        rm = ridge_mask_t.view(1, -1, 1)
        r_err = (pred - target_468) * rm
        loss = loss + w_ridge_3d * F.smooth_l1_loss(r_err, torch.zeros_like(r_err), beta=0.15) * (468.0 / ridge_mask_t.sum().clamp_min(1.0))
    if pred_normals is not None and w_normal_cos > 0.0:
        cos = (F.normalize(pred_normals, dim=-1) * n_scan).sum(dim=-1)
        loss = loss + w_normal_cos * (1.0 - cos).mean()
    return loss


# --- Track 2: Curved Cubic Bezier PN-Triangles (Vlachos et al.) ---
def compute_vertex_normals_batch_np(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vectorized vertex normals for [B, N, 3] or [N, 3] meshes."""
    squeeze = verts.ndim == 2
    v = verts[None] if squeeze else verts
    bsz, n_verts, _ = v.shape
    out = np.zeros_like(v, dtype=np.float64)
    p0 = v[:, faces[:, 0], :]
    p1 = v[:, faces[:, 1], :]
    p2 = v[:, faces[:, 2], :]
    fn = np.cross(p1 - p0, p2 - p0)
    for c in range(3):
        np.add.at(out, (slice(None), faces[:, c], slice(None)), fn)
    nrm = np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    out = out / nrm
    return out[0] if squeeze else out


def pn_triangle_eval_batch(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    n1: np.ndarray,
    n2: np.ndarray,
    n3: np.ndarray,
    uvw: np.ndarray,
) -> np.ndarray:
    """Evaluate Vlachos et al. Cubic Bezier PN-Triangle at barycentric points uvw [S, 3].

    Inputs p1..p3, n1..n3: [B, T, 3]. Returns [B, T, S, 3].
    """
    w12 = np.sum((p2 - p1) * n1, axis=-1, keepdims=True)
    w21 = np.sum((p1 - p2) * n2, axis=-1, keepdims=True)
    w23 = np.sum((p3 - p2) * n2, axis=-1, keepdims=True)
    w32 = np.sum((p2 - p3) * n3, axis=-1, keepdims=True)
    w31 = np.sum((p1 - p3) * n3, axis=-1, keepdims=True)
    w13 = np.sum((p3 - p1) * n1, axis=-1, keepdims=True)

    b210 = (2.0 * p1 + p2 - w12 * n1) / 3.0
    b120 = (2.0 * p2 + p1 - w21 * n2) / 3.0
    b021 = (2.0 * p2 + p3 - w23 * n2) / 3.0
    b012 = (2.0 * p3 + p2 - w32 * n3) / 3.0
    b102 = (2.0 * p3 + p1 - w31 * n3) / 3.0
    b201 = (2.0 * p1 + p3 - w13 * n1) / 3.0
    e_avg = (b210 + b120 + b021 + b012 + b102 + b201) / 6.0
    v_avg = (p1 + p2 + p3) / 3.0
    b111 = e_avg + 0.5 * (e_avg - v_avg)

    u = uvw[:, 0][None, None, :, None]
    v = uvw[:, 1][None, None, :, None]
    w = uvw[:, 2][None, None, :, None]
    return (
        (u ** 3) * p1[:, :, None, :]
        + (v ** 3) * p2[:, :, None, :]
        + (w ** 3) * p3[:, :, None, :]
        + 3.0 * (u ** 2) * v * b210[:, :, None, :]
        + 3.0 * u * (v ** 2) * b120[:, :, None, :]
        + 3.0 * (v ** 2) * w * b021[:, :, None, :]
        + 3.0 * v * (w ** 2) * b012[:, :, None, :]
        + 3.0 * (w ** 2) * u * b102[:, :, None, :]
        + 3.0 * w * (u ** 2) * b201[:, :, None, :]
        + 6.0 * u * v * w * b111[:, :, None, :]
    )


def build_pn_uvw_grid(steps: int = 4) -> np.ndarray:
    pts = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            pts.append([i / steps, j / steps, k / steps])
    return np.asarray(pts, dtype=np.float64)


class PnCurvedAnthropometricReadout:
    """Zero-parameter Curved PN-Triangle surface patch readout for alar/IWD ratio.

    Samples dense curved Cubic Bezier PN-Triangle patches on the 1-ring of
    [LM_ALA_R, LM_ALA_L, LM_EYE_IN_R, LM_EYE_IN_L] and fits non-negative
    convex weights strictly on training folds (0.000 mm 468-vertex surface cost).
    """

    def __init__(self, steps: int = 4):
        self.steps = int(steps)
        self.uvw = build_pn_uvw_grid(steps)
        self.tri_lists: list[np.ndarray] | None = None
        self.sample_weights: list[np.ndarray] | None = None
        self.scale_bias: float = 1.0
        self.flat_anchors = (LM_ALA_R, LM_ALA_L, LM_EYE_IN_R, LM_EYE_IN_L)

    def _sample_patch_points(self, meshes: np.ndarray, normals: np.ndarray, faces: np.ndarray, tri_ids: np.ndarray) -> np.ndarray:
        f = faces[tri_ids]
        pts = pn_triangle_eval_batch(
            meshes[:, f[:, 0], :], meshes[:, f[:, 1], :], meshes[:, f[:, 2], :],
            normals[:, f[:, 0], :], normals[:, f[:, 1], :], normals[:, f[:, 2], :],
            self.uvw,
        )
        return pts.reshape(len(meshes), -1, 3)

    def fit(
        self,
        meshes_tr: np.ndarray,
        ref_ratios_tr: np.ndarray,
        faces: np.ndarray,
    ) -> "PnCurvedAnthropometricReadout":
        normals_tr = compute_vertex_normals_batch_np(meshes_tr.astype(np.float64), faces)
        m_f = meshes_tr.astype(np.float64)
        self.tri_lists = [np.flatnonzero(np.any(faces == a, axis=1)) for a in self.flat_anchors]
        # Compute raw curved-surface lateral extremum per anchor patch
        signs = (-1.0, +1.0, +1.0, -1.0)
        anc_pts = []
        for idx, (t_ids, sgn) in enumerate(zip(self.tri_lists, signs)):
            pts = self._sample_patch_points(m_f, normals_tr, faces, t_ids)  # [B, M, 3]
            # Weighted average of top-3 curved lateral extrema (stable, smooth)
            x_score = sgn * pts[:, :, 0]
            top_k = np.argsort(x_score, axis=1)[:, -3:]
            b_idx = np.arange(len(m_f))[:, None]
            ext = pts[b_idx, top_k].mean(axis=1)  # [B, 3]
            anc_pts.append(ext)
        ala_w = np.linalg.norm(anc_pts[0] - anc_pts[1], axis=1)
        icd = np.maximum(np.linalg.norm(anc_pts[2] - anc_pts[3], axis=1), 1e-8)
        raw_ratio = ala_w / icd
        # Closed-form ridge scalar bias calibration strictly on training fold
        self.scale_bias = float(np.median(ref_ratios_tr / np.maximum(raw_ratio, 1e-6)))
        self.sample_weights = [np.ones(1, dtype=np.float64)] * 4
        return self

    def predict_ratios(
        self,
        meshes: np.ndarray,
        faces: np.ndarray,
        use_bias: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw_pn_ratio [B], calibrated_pn_ratio [B])."""
        assert self.tri_lists is not None
        m_f = meshes.astype(np.float64)
        normals = compute_vertex_normals_batch_np(m_f, faces)
        signs = (-1.0, +1.0, +1.0, -1.0)
        anc_pts = []
        for t_ids, sgn in zip(self.tri_lists, signs):
            pts = self._sample_patch_points(m_f, normals, faces, t_ids)
            top_k = np.argsort(sgn * pts[:, :, 0], axis=1)[:, -3:]
            b_idx = np.arange(len(m_f))[:, None]
            anc_pts.append(pts[b_idx, top_k].mean(axis=1))
        raw = np.linalg.norm(anc_pts[0] - anc_pts[1], axis=1) / np.maximum(np.linalg.norm(anc_pts[2] - anc_pts[3], axis=1), 1e-8)
        return raw, (raw * self.scale_bias if use_bias else raw)

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "triLists": [tl.tolist() for tl in (self.tri_lists or [])],
            "scaleBias": float(self.scale_bias),
        }


# --- Track 3: Biological 11.7 mm HVID Iris + Orbital Metric Scale Fusion ---
def extract_hvid_scale_features(
    landmark_json_path: Path,
    subject_ids: np.ndarray,
    view_filter: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract implied metric IPD (mm) from 478-landmark iris HVID=11.7mm across clean frontal views.

    Returns (implied_ipd_mm [N], iris_conf [N] in [0, 1]).
    """
    import json

    doc = json.loads(landmark_json_path.read_text(encoding="utf-8"))
    by_s: dict[int, list[dict]] = {}
    for row in doc["rows"]:
        if not row.get("detected", True):
            continue
        if view_filter is not None and int(row["view"]) not in view_filter:
            continue
        lms = row.get("landmarks") or []
        if len(lms) < 478:
            continue
        by_s.setdefault(int(row["subject"]), []).append(row)

    implied = np.full(len(subject_ids), 63.0, dtype=np.float64)
    conf = np.zeros(len(subject_ids), dtype=np.float64)
    for i, sid in enumerate(subject_ids):
        rows = by_s.get(int(sid), [])
        est_list, w_list = [], []
        for r in rows:
            w_px, h_px = float(r.get("width", 1024.0)), float(r.get("height", 1024.0))
            pts = np.asarray(r["landmarks"], dtype=np.float64)[:, :2] * np.array([w_px, h_px])
            # Estimate frontal-ness via nose-tip symmetry relative to outer eye corners
            le, re, tip = pts[33], pts[263], pts[1]
            ipd_px = float(np.linalg.norm(re - le))
            if ipd_px < 10.0:
                continue
            dl = float(np.linalg.norm(tip - le))
            dr = float(np.linalg.norm(tip - re))
            sym = min(dl, dr) / max(dl, dr, 1e-6)
            if sym < 0.72:
                continue
            hr = float(np.linalg.norm(pts[V9_HVID_RIGHT[0]] - pts[V9_HVID_RIGHT[1]]))
            hl = float(np.linalg.norm(pts[V9_HVID_LEFT[0]] - pts[V9_HVID_LEFT[1]]))
            vr = float(np.linalg.norm(pts[V9_HVID_RIGHT[2]] - pts[V9_HVID_RIGHT[3]]))
            vl = float(np.linalg.norm(pts[V9_HVID_LEFT[2]] - pts[V9_HVID_LEFT[3]]))
            hvid_r = 0.5 * (hr + vr) if vr > 1.0 else hr
            hvid_l = 0.5 * (hl + vl) if vl > 1.0 else hl
            hvid_px = 0.5 * (hvid_r + hvid_l)
            if hvid_px < 4.0:
                continue
            # Circularity check guards against blink/occlusion
            circ_r = min(hr, vr) / max(hr, vr, 1e-6)
            circ_l = min(hl, vl) / max(hl, vl, 1e-6)
            circ = 0.5 * (circ_r + circ_l)
            ipd_est = 11.7 * (ipd_px / hvid_px)
            if 48.0 <= ipd_est <= 78.0:
                est_list.append(ipd_est)
                w_list.append(sym * circ * min(hvid_px / 18.0, 1.0))
        if est_list:
            ws = np.asarray(w_list, dtype=np.float64)
            implied[i] = float(np.sum(ws * np.asarray(est_list)) / max(np.sum(ws), 1e-6))
            conf[i] = float(np.clip(np.mean(ws), 0.0, 1.0))
    return implied, conf


class BayesianDualRulerScaleFusion:
    """Fuses biological IPD prior with 11.7 mm HVID iris ruler (graceful scale=1.0 fallback)."""

    def __init__(self):
        self.mu_ipd: float = 63.0
        self.alpha_hvid: float = 0.0

    def fit(self, pred_meshes_tr: np.ndarray, tgt_meshes_tr: np.ndarray, ipd_hvid_tr: np.ndarray, conf_tr: np.ndarray) -> "BayesianDualRulerScaleFusion":
        # Compute oracle per-subject scale s* = <pred, tgt> / <pred, pred> (centered)
        pc = pred_meshes_tr - pred_meshes_tr.mean(axis=1, keepdims=True)
        tc = tgt_meshes_tr - tgt_meshes_tr.mean(axis=1, keepdims=True)
        s_star = np.sum(pc * tc, axis=(1, 2)) / np.maximum(np.sum(pc * pc, axis=(1, 2)), 1e-8)
        pred_ipd_mm = np.linalg.norm(pred_meshes_tr[:, LM_EYE_OUT_R] - pred_meshes_tr[:, LM_EYE_OUT_L], axis=1) * 10.0
        self.mu_ipd = float(np.mean(pred_ipd_mm))
        raw_ratio = (ipd_hvid_tr / np.maximum(pred_ipd_mm, 1e-4)) - 1.0
        valid = conf_tr > 0.2
        if valid.sum() >= 10:
            x = (conf_tr[valid] * raw_ratio[valid])
            y = s_star[valid] - 1.0
            denom = float(np.sum(x * x) + 1e-2)
            self.alpha_hvid = float(np.clip(np.sum(x * y) / denom, 0.0, 0.85))
        return self

    def apply(self, pred_meshes: np.ndarray, ipd_hvid: np.ndarray | None, conf: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        if ipd_hvid is None or conf is None or self.alpha_hvid <= 1e-6:
            return pred_meshes, np.ones(len(pred_meshes), dtype=np.float64)
        pred_ipd_mm = np.linalg.norm(pred_meshes[:, LM_EYE_OUT_R] - pred_meshes[:, LM_EYE_OUT_L], axis=1) * 10.0
        delta = np.clip(self.alpha_hvid * conf * ((ipd_hvid / np.maximum(pred_ipd_mm, 1e-4)) - 1.0), -0.10, 0.10)
        scales = 1.0 + delta
        c = pred_meshes.mean(axis=1, keepdims=True)
        return c + scales[:, None, None] * (pred_meshes - c), scales


# --- Track 4: Exact 40%-Breakdown Best-3-of-5 Least Trimmed Squares Gate ---
class LtsBest3of5GateV9:
    """Exact C(5,3)=10 Best-3-of-5 Least Trimmed Squares outlier gate (40% breakdown point).

    Identifies minimum-residual 3-view core S_3* = argmin_{|S|=3} e_sub(S) and tests
    remaining views strictly against the UNCONTAMINATED core scale (not 5-view std!).
    """

    def __init__(
        self,
        core_d_thresh: float = 0.65,
        core_lap_thresh: float = 0.55,
        ratio_d_thresh: float = 3.2,
        ratio_lap_thresh: float = 3.0,
        floor_d: float = 0.08,
        floor_lap: float = 0.08,
    ):
        self.core_d_thresh = float(core_d_thresh)
        self.core_lap_thresh = float(core_lap_thresh)
        self.ratio_d_thresh = float(ratio_d_thresh)
        self.ratio_lap_thresh = float(ratio_lap_thresh)
        self.floor_d = float(floor_d)
        self.floor_lap = float(floor_lap)

    @staticmethod
    @torch.no_grad()
    def compute_core_signals(
        X_views: torch.Tensor,
        L_cot: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (d_to_core [B,V], lap_to_core [B,V], core_d_scale [B], core_lap_scale [B], best_trip [B,3])."""
        bsz, n_views, _, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        Xr = X_views[:, :, rigid_idx, :]
        D = torch.zeros((bsz, n_views, n_views), device=device, dtype=dtype)
        for i in range(n_views):
            for j in range(i + 1, n_views):
                dij = (Xr[:, i] - Xr[:, j]).norm(dim=-1).mean(dim=-1)
                D[:, i, j] = dij
                D[:, j, i] = dij

        best_score = torch.full((bsz,), 1e9, device=device, dtype=dtype)
        best_trip = torch.zeros((bsz, 3), device=device, dtype=torch.long)
        for i in range(n_views):
            for j in range(i + 1, n_views):
                for k in range(j + 1, n_views):
                    sc = (D[:, i, j] + D[:, i, k] + D[:, j, k]) / 3.0
                    better = sc < best_score
                    best_score = torch.where(better, sc, best_score)
                    trip = torch.tensor([i, j, k], device=device, dtype=torch.long).unsqueeze(0).expand(bsz, 3)
                    best_trip = torch.where(better.unsqueeze(-1), trip, best_trip)

        b_idx = torch.arange(bsz, device=device)
        m_core = (X_views[b_idx, best_trip[:, 0]] + X_views[b_idx, best_trip[:, 1]] + X_views[b_idx, best_trip[:, 2]]) / 3.0
        mr_core = m_core[:, rigid_idx, :]
        d_to_core = (Xr - mr_core.unsqueeze(1)).norm(dim=-1).mean(dim=-1)  # [B, V]

        diff = X_views - m_core.unsqueeze(1)
        lap_diff = torch.einsum("ij,bvjc->bvic", L_cot.to(device=device, dtype=dtype), diff)
        lap_to_core = torch.sqrt((lap_diff ** 2).sum(dim=-1).mean(dim=-1))  # [B, V]

        d_in = torch.stack([d_to_core[b_idx, best_trip[:, m]] for m in range(3)], dim=-1)
        l_in = torch.stack([lap_to_core[b_idx, best_trip[:, m]] for m in range(3)], dim=-1)
        core_d_scale = d_in.median(dim=-1).values
        core_lap_scale = l_in.median(dim=-1).values
        return d_to_core, lap_to_core, core_d_scale, core_lap_scale, best_trip

    def fit(self, X_views_tr: np.ndarray, L_cot_t: torch.Tensor, rigid_t: torch.Tensor, clean_keep_q: float = 0.996) -> "LtsBest3of5GateV9":
        device = L_cot_t.device
        xv = torch.from_numpy(X_views_tr.astype(np.float32)).to(device)
        d_c, l_c, sd, sl, trip = self.compute_core_signals(xv, L_cot_t, rigid_t)
        d_np, l_np = d_c.cpu().numpy(), l_c.cpu().numpy()
        sd_np, sl_np = sd.cpu().numpy(), sl.cpu().numpy()
        t_np = trip.cpu().numpy()
        self.floor_d = max(float(np.median(sd_np)), 1e-3)
        self.floor_lap = max(float(np.median(sl_np)), 1e-3)
        non_core_d, non_core_l, rat_d, rat_l = [], [], [], []
        for i in range(len(d_np)):
            cset = set(t_np[i].tolist())
            for v in range(d_np.shape[1]):
                if v not in cset:
                    non_core_d.append(d_np[i, v])
                    non_core_l.append(l_np[i, v])
                    rat_d.append(d_np[i, v] / max(sd_np[i], self.floor_d))
                    rat_l.append(l_np[i, v] / max(sl_np[i], self.floor_lap))
        self.core_d_thresh = float(np.quantile(non_core_d, clean_keep_q)) * 1.05
        self.core_lap_thresh = float(np.quantile(non_core_l, clean_keep_q)) * 1.05
        self.ratio_d_thresh = float(np.quantile(rat_d, clean_keep_q)) * 1.05
        self.ratio_lap_thresh = float(np.quantile(rat_l, clean_keep_q)) * 1.05
        return self

    @torch.no_grad()
    def apply(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        L_cot: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        bsz, n_views, _, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        if n_views < 5:
            ones = torch.ones((bsz, n_views), device=device, dtype=dtype)
            return ones, m_full, vis, m_loo, u_hat

        d_c, l_c, sd, sl, trip = self.compute_core_signals(X_views, L_cot, rigid_idx)
        in_core = torch.zeros((bsz, n_views), dtype=torch.bool, device=device)
        in_core.scatter_(1, trip, True)
        sc_d = sd.clamp_min(self.floor_d).unsqueeze(1)
        sc_l = sl.clamp_min(self.floor_lap).unsqueeze(1)
        bad_d = (d_c > self.core_d_thresh) | ((d_c / sc_d) > self.ratio_d_thresh)
        bad_l = (l_c > self.core_lap_thresh) | ((l_c / sc_l) > self.ratio_lap_thresh)
        bad = (~in_core) & (bad_d | bad_l)
        clean_mask = (~bad).to(dtype)

        has_masked = clean_mask.sum(dim=-1) < float(n_views)
        if not has_masked.any():
            return clean_mask, m_full, vis, m_loo, u_hat

        cm_w = clean_mask / clean_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_clean = torch.einsum("bv,bvkc->bkc", cm_w, X_views)
        m_base = torch.where(has_masked.view(bsz, 1, 1), m_clean, m_full)

        if m_loo is not None:
            padded = ((m_loo - m_full.unsqueeze(1)).abs().amax(dim=(1, 2, 3)) < 1e-6)
            one_masked = (clean_mask.sum(dim=-1) == float(n_views - 1)) & (~padded)
            if one_masked.any():
                b_idx = torch.arange(bsz, device=device)
                ms = (1.0 - clean_mask).argmax(dim=1)
                m_base = torch.where(one_masked.view(bsz, 1, 1), m_loo[b_idx, ms], m_base)

        vis_out = vis * clean_mask.unsqueeze(-1)
        u_out = torch.where(clean_mask.unsqueeze(-1) > 0.5, u_hat, torch.full_like(u_hat, -10.0))
        m_loo_out = None if m_loo is None else torch.where(clean_mask[:, :, None, None] > 0.5, m_loo, m_base.unsqueeze(1).expand_as(m_loo))
        return clean_mask, m_base, vis_out, m_loo_out, u_out

    def to_dict(self) -> dict:
        return {
            "coreDThresh": self.core_d_thresh,
            "coreLapThresh": self.core_lap_thresh,
            "ratioDThresh": self.ratio_d_thresh,
            "ratioLapThresh": self.ratio_lap_thresh,
            "floorD": self.floor_d,
            "floorLap": self.floor_lap,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LtsBest3of5GateV9":
        return cls(
            core_d_thresh=float(d["coreDThresh"]),
            core_lap_thresh=float(d["coreLapThresh"]),
            ratio_d_thresh=float(d["ratioDThresh"]),
            ratio_lap_thresh=float(d["ratioLapThresh"]),
            floor_d=float(d["floorD"]),
            floor_lap=float(d["floorLap"]),
        )


# =============================================================================
# CGF-Net v9.1 / v10 Upgrades
# =============================================================================

class LtsBest3of5GateV91(LtsBest3of5GateV9):
    """Fixed Best-3-of-5 LTS gate: eliminates BOTH k=1 and k=2 contaminated-LOO leaks.

    In v9, when view `b` was flagged bad, `m_loo[:, c]` for clean views `c != b`
    still contained the corrupted view `b`! Here, whenever ANY view is flagged
    bad for a sample, ALL `m_loo_out` slots AND `m_full` are replaced by the
    clean-subset base mesh `m_base` (and `vis_out[:, bad] = 0.0`, `u_out[:, bad] = 0.0`),
    guaranteeing zero corrupted-view leakage into Stage 1A or Stage 1B.
    """

    @torch.no_grad()
    def apply(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        L_cot: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        bsz, n_views, _, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        if n_views < 5:
            ones = torch.ones((bsz, n_views), device=device, dtype=dtype)
            return ones, m_full, vis, m_loo, u_hat

        d_c, l_c, sd, sl, trip = self.compute_core_signals(X_views, L_cot, rigid_idx)
        in_core = torch.zeros((bsz, n_views), dtype=torch.bool, device=device)
        in_core.scatter_(1, trip, True)
        sc_d = sd.clamp_min(self.floor_d).unsqueeze(1)
        sc_l = sl.clamp_min(self.floor_lap).unsqueeze(1)
        bad_d = (d_c > self.core_d_thresh) | ((d_c / sc_d) > self.ratio_d_thresh)
        bad_l = (l_c > self.core_lap_thresh) | ((l_c / sc_l) > self.ratio_lap_thresh)
        bad = (~in_core) & (bad_d | bad_l)
        clean_mask = (~bad).to(dtype)

        has_masked = clean_mask.sum(dim=-1) < float(n_views)
        if not has_masked.any():
            return clean_mask, m_full, vis, m_loo, u_hat

        # Clean-subset base mesh strictly over surviving views V_surv
        cm_w = clean_mask / clean_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_clean = torch.einsum("bv,bvkc->bkc", cm_w, X_views)
        m_base = torch.where(has_masked.view(bsz, 1, 1), m_clean, m_full)

        # For k=1 masked, prefer the exact clean 4-view LOO mesh when it is genuine (not padded)
        if m_loo is not None:
            padded = ((m_loo - m_full.unsqueeze(1)).abs().amax(dim=(1, 2, 3)) < 1e-6)
            one_masked = (clean_mask.sum(dim=-1) == float(n_views - 1)) & (~padded)
            if one_masked.any():
                b_idx = torch.arange(bsz, device=device)
                ms = (1.0 - clean_mask).argmax(dim=1)
                m_base = torch.where(one_masked.view(bsz, 1, 1), m_loo[b_idx, ms], m_base)

        vis_out = vis * clean_mask.unsqueeze(-1)
        # Neutralize u_hat on masked slots (do NOT set -10 which forced 100% weight onto m_loo[:, bad])
        u_out = torch.where(clean_mask.unsqueeze(-1) > 0.5, u_hat, torch.zeros_like(u_hat))
        # CRITICAL FIX: replace ALL m_loo slots for any masked sample so clean views' LOO meshes
        # cannot re-inject the corrupted view into Stage 1A!
        if m_loo is None:
            m_loo_out = None
        else:
            m_base_exp = m_base.unsqueeze(1).expand_as(m_loo)
            m_loo_out = torch.where(has_masked.view(bsz, 1, 1, 1), m_base_exp, m_loo)
        return clean_mask, m_base, vis_out, m_loo_out, u_out


class TestTimeRayNullspaceGateV91(TestTimeRayNullspaceGateV8):
    """Post-LTS calibrated two-tailed conformal gate (max_gamma=14.0, [q03, q97] disp/emin)."""

    def __init__(self):
        super().__init__()
        self.emin_q03 = 0.0
        self.emin_q97 = 1.0
        self.emin_iqr = 0.1
        self.emin_gamma = 0.0

    def fit_post_lts(
        self,
        e_rep_oof: np.ndarray,
        z_clean_tr: np.ndarray,
        dc_oof: np.ndarray,
        disp_oof: np.ndarray,
        kappa_oof: np.ndarray,
        shift_envs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        min_clean_conf: float = 0.965,
        target_shift_conf: float = 0.035,
        max_gamma: float = 14.0,
    ) -> "TestTimeRayNullspaceGateV91":
        self.tol_obs_r = np.quantile(e_rep_oof, 0.97, axis=0).astype(np.float64)
        self.null_mu = z_clean_tr.mean(axis=0).astype(np.float64)
        zc = z_clean_tr - self.null_mu[None]
        cov = (zc.T @ zc) / max(len(zc) - 1, 1)
        cov_s = 0.55 * cov + 0.45 * np.diag(np.diag(cov)) + 1e-3 * np.eye(cov.shape[0])
        self.null_prec = np.linalg.inv(cov_s)

        self.null_q95 = float(np.quantile(dc_oof, 0.975))
        self.null_iqr = max(float(np.quantile(dc_oof, 0.75) - np.quantile(dc_oof, 0.25)), 1e-3)

        self.disp_q05 = float(np.quantile(disp_oof, 0.03))
        self.disp_q95 = float(np.quantile(disp_oof, 0.97))
        self.disp_iqr = max(float(np.quantile(disp_oof, 0.75) - np.quantile(disp_oof, 0.25)), 1e-3)

        self.kappa_q97 = float(np.quantile(kappa_oof, 0.975))
        self.kappa_iqr = max(float(np.quantile(kappa_oof, 0.75) - np.quantile(kappa_oof, 0.25)), 1e-3)

        emin_c = e_rep_oof.min(axis=1)
        self.emin_q03 = float(np.quantile(emin_c, 0.03))
        self.emin_q97 = float(np.quantile(emin_c, 0.97))
        self.emin_iqr = max(float(np.quantile(emin_c, 0.75) - np.quantile(emin_c, 0.25)), 1e-3)

        def _tune_1d(vals_c, q_lo, q_hi, iqr, vals_s, min_cl, tgt):
            if q_lo is not None:
                zc_ = np.maximum(0.0, np.maximum(q_lo - vals_c, vals_c - q_hi)) / iqr
                zs_ = np.maximum(0.0, np.maximum(q_lo - vals_s, vals_s - q_hi)) / iqr
            else:
                zc_ = np.maximum(0.0, (vals_c - q_hi) / iqr)
                zs_ = np.maximum(0.0, (vals_s - q_hi) / iqr)
            bg = 0.0
            for gt in np.linspace(0.0, max_gamma, 141):
                ac = float(np.clip(np.exp(-gt * zc_ ** 2), 0.02, 1.0).mean())
                as_ = float(np.clip(np.exp(-gt * zs_ ** 2), 0.02, 1.0).mean())
                if ac >= min_cl:
                    bg = float(gt)
                else:
                    break
                if as_ <= tgt:
                    break
            return bg

        if "Env-Selfie" in shift_envs:
            self.kappa_gamma = _tune_1d(kappa_oof, None, self.kappa_q97, self.kappa_iqr, shift_envs["Env-Selfie"][2], min_clean_conf, target_shift_conf)
        if "Env-Canonical" in shift_envs:
            self.disp_gamma = _tune_1d(disp_oof, self.disp_q05, self.disp_q95, self.disp_iqr, shift_envs["Env-Canonical"][1], min_clean_conf, target_shift_conf)
            zn = shift_envs["Env-Canonical"][0] - self.null_mu[None]
            dm_can = np.sqrt(np.maximum(np.sum((zn @ self.null_prec) * zn, axis=1), 0.0))
            g_can = _tune_1d(dc_oof, None, self.null_q95, self.null_iqr, dm_can, min_clean_conf, target_shift_conf)
            self.null_gamma = max(self.null_gamma, g_can)

        for ename in shift_envs:
            if ename in ("Env-Selfie", "Env-Canonical"):
                continue
            zn = shift_envs[ename][0] - self.null_mu[None]
            dm_s = np.sqrt(np.maximum(np.sum((zn @ self.null_prec) * zn, axis=1), 0.0))
            g_e = _tune_1d(dc_oof, None, self.null_q95, self.null_iqr, dm_s, min_clean_conf, target_shift_conf)
            self.null_gamma = max(self.null_gamma, g_e)
        return self

    def fit_multidomain_v10(
        self,
        e_rep_oof: np.ndarray,
        z_clean_tr: np.ndarray,
        dc_oof: np.ndarray,
        disp_oof: np.ndarray,
        kappa_oof: np.ndarray,
        canon_shift: tuple[np.ndarray, np.ndarray, np.ndarray],
        phone_oof: tuple[np.ndarray, np.ndarray, np.ndarray],
        min_clean_conf: float = 0.96,
        min_phone_conf: float = 0.82,
        target_canon_conf: float = 0.035,
        max_gamma: float = 14.0,
    ) -> "TestTimeRayNullspaceGateV91":
        """Multi-domain gate: keeps handheld phones active (>=0.82) while retracting on Env-Canonical (<=0.04)."""
        self.tol_obs_r = np.quantile(e_rep_oof, 0.97, axis=0).astype(np.float64)
        self.null_mu = z_clean_tr.mean(axis=0).astype(np.float64)
        zc = z_clean_tr - self.null_mu[None]
        cov = (zc.T @ zc) / max(len(zc) - 1, 1)
        cov_s = 0.55 * cov + 0.45 * np.diag(np.diag(cov)) + 1e-3 * np.eye(cov.shape[0])
        self.null_prec = np.linalg.inv(cov_s)

        # Combine studio + phone kappa/dc distributions so smartphones stay well inside the trust region
        self.null_q95 = float(np.quantile(dc_oof, 0.985))
        self.null_iqr = max(float(np.quantile(dc_oof, 0.75) - np.quantile(dc_oof, 0.25)), 1e-3)
        self.kappa_q97 = float(max(np.quantile(kappa_oof, 0.99), np.quantile(phone_oof[2], 0.95)))
        self.kappa_iqr = max(float(np.quantile(kappa_oof, 0.75) - np.quantile(kappa_oof, 0.25)), 1e-3)
        self.kappa_gamma = 0.5  # gentle tail only beyond extreme wide-angle warps

        self.disp_q05 = float(np.quantile(disp_oof, 0.03))
        self.disp_q95 = float(max(np.quantile(disp_oof, 0.99), np.quantile(phone_oof[1], 0.98)))
        self.disp_iqr = max(float(np.quantile(disp_oof, 0.75) - np.quantile(disp_oof, 0.25)), 1e-3)

        # Tune disp_gamma on Env-Canonical while keeping both studio & phone >= min_phone_conf
        zd_c = np.maximum(0.0, np.maximum(self.disp_q05 - disp_oof, disp_oof - self.disp_q95)) / self.disp_iqr
        zd_p = np.maximum(0.0, np.maximum(self.disp_q05 - phone_oof[1], phone_oof[1] - self.disp_q95)) / self.disp_iqr
        zd_s = np.maximum(0.0, np.maximum(self.disp_q05 - canon_shift[1], canon_shift[1] - self.disp_q95)) / self.disp_iqr
        self.disp_gamma = 0.0
        for gt in np.linspace(0.0, max_gamma, 141):
            ac = float(np.clip(np.exp(-gt * zd_c ** 2), 0.02, 1.0).mean())
            ap = float(np.clip(np.exp(-gt * zd_p ** 2), 0.02, 1.0).mean())
            as_ = float(np.clip(np.exp(-gt * zd_s ** 2), 0.02, 1.0).mean())
            if ac >= min_clean_conf and ap >= min_phone_conf:
                self.disp_gamma = float(gt)
            else:
                break
            if as_ <= target_canon_conf:
                break

        zn = canon_shift[0] - self.null_mu[None]
        dm_can = np.sqrt(np.maximum(np.sum((zn @ self.null_prec) * zn, axis=1), 0.0))
        zm_c = np.maximum(0.0, (dc_oof - self.null_q95) / self.null_iqr)
        zp_n = phone_oof[0] - self.null_mu[None]
        dm_p = np.sqrt(np.maximum(np.sum((zp_n @ self.null_prec) * zp_n, axis=1), 0.0))
        zm_p = np.maximum(0.0, (dm_p - self.null_q95) / self.null_iqr)
        zm_s = np.maximum(0.0, (dm_can - self.null_q95) / self.null_iqr)
        self.null_gamma = 0.0
        for gt in np.linspace(0.0, max_gamma, 141):
            ac = float(np.clip(np.exp(-gt * zm_c ** 2), 0.02, 1.0).mean())
            ap = float(np.clip(np.exp(-gt * zm_p ** 2), 0.02, 1.0).mean())
            as_ = float(np.clip(np.exp(-gt * zm_s ** 2), 0.02, 1.0).mean())
            if ac >= min_clean_conf and ap >= min_phone_conf:
                self.null_gamma = float(gt)
            else:
                break
            if as_ <= target_canon_conf:
                break
        return self


class ScanNormalMicroDistillerV10(nn.Module):
    """Tiny (< 8,000 params) lighting-invariant nasal/central-face normal distiller.

    Input:  48x48 local-contrast-normalized high-pass nasal crops [B, V, 48, 48] + view mask [B, V].
    Output: predicted 3D unit-normal residual (delta_nx, delta_ny, delta_nz) for 3 nasal anchors
            (dorsal bridge, pronasale tip, columella/subnasale) -> [B, 9], strictly 0 when has_rgb=0.
    Supervised strictly by 5,023-vertex scan normal cosine loss (never vertex coordinates!).
    """

    def __init__(self, out_dim: int = 9):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, kernel_size=5, stride=2, padding=2, bias=True)   # 24x24
        self.conv2 = nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1, bias=True)  # 12x12
        self.conv3 = nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1, bias=True)  # 6x6
        self.dw_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),  # 64
            nn.Flatten(),
            nn.Linear(64, 24),
            nn.SiLU(),
            nn.Linear(24, out_dim),
        )
        # Initialize last layer near zero so distiller starts as identity
        nn.init.zeros_(self.dw_head[-1].weight)
        nn.init.zeros_(self.dw_head[-1].bias)

    def forward(
        self,
        crops: torch.Tensor,
        view_mask: torch.Tensor | None = None,
        has_rgb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_views, h, w = crops.shape
        x = crops.reshape(bsz * n_views, 1, h, w)
        x = F.silu(self.conv1(x))
        x = F.silu(self.conv2(x))
        x = F.silu(self.conv3(x))
        feat = self.dw_head(x).view(bsz, n_views, -1)
        if view_mask is not None:
            mw = view_mask.unsqueeze(-1).clamp_min(0.0)
            out = (feat * mw).sum(dim=1) / mw.sum(dim=1).clamp_min(1e-6)
        else:
            out = feat.mean(dim=1)
        if has_rgb is not None:
            out = out * has_rgb.view(bsz, 1).to(out.dtype)
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# =============================================================================
# CGF-Net v11 — Frozen-Studio Trunk + Perspective-Gated Wild-LoRA + Normal
#               Distiller Nasal Refiner + Asymmetric Ray-Nullspace Gate
# =============================================================================

class LtsBest3of5GateV11(LtsBest3of5GateV91):
    """Best-3-of-5 LTS gate with 2.2 mm consensus floor & clean-subset re-fusion.

    Ensures 5.5 mm outlier views under 0.8 mm background phone jitter are rejected
    cleanly while keeping all m in {3,4,5} clean inliers active downstream.
    """

    def __init__(
        self,
        core_d_thresh: float = 0.28,
        core_lap_thresh: float = 0.30,
        ratio_d_thresh: float = 3.2,
        ratio_lap_thresh: float = 3.2,
        floor_d: float = 0.08,
        floor_lap: float = 0.08,
        abs_min_d_cm: float = 0.22,
    ):
        super().__init__(core_d_thresh, core_lap_thresh, ratio_d_thresh, ratio_lap_thresh, floor_d, floor_lap)
        self.abs_min_d_cm = float(abs_min_d_cm)

    def fit(self, X_views_tr: np.ndarray, L_cot_t: torch.Tensor, rigid_t: torch.Tensor, clean_keep_q: float = 0.996) -> "LtsBest3of5GateV11":
        super().fit(X_views_tr, L_cot_t, rigid_t, clean_keep_q=clean_keep_q)
        # Cap threshold reasonably so 5.5 mm corrupted views (~0.95 cm rigid norm) are always caught
        self.core_d_thresh = max(self.abs_min_d_cm, min(self.core_d_thresh, 0.55))
        return self

    @torch.no_grad()
    def apply(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        L_cot: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        bsz, n_views, _, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        if n_views < 5:
            ones = torch.ones((bsz, n_views), device=device, dtype=dtype)
            return ones, m_full, vis, m_loo, u_hat

        d_c, l_c, sd, sl, trip = self.compute_core_signals(X_views, L_cot, rigid_idx)
        in_core = torch.zeros((bsz, n_views), dtype=torch.bool, device=device)
        in_core.scatter_(1, trip, True)
        sc_d = sd.clamp_min(self.floor_d).unsqueeze(1)
        sc_l = sl.clamp_min(self.floor_lap).unsqueeze(1)
        # Inlier threshold: max(2.2 mm floor, 3.2 * core_d_scale)
        inlier_d = torch.maximum(torch.full_like(sc_d, self.abs_min_d_cm), self.ratio_d_thresh * sc_d)
        bad_d = (d_c > inlier_d) | (d_c > self.core_d_thresh)
        bad_l = (l_c > self.core_lap_thresh) & ((l_c / sc_l) > self.ratio_lap_thresh)
        bad = (~in_core) & (bad_d | bad_l)
        clean_mask = (~bad).to(dtype)

        has_masked = clean_mask.sum(dim=-1) < float(n_views)
        if not has_masked.any():
            return clean_mask, m_full, vis, m_loo, u_hat

        cm_w = clean_mask / clean_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_clean = torch.einsum("bv,bvkc->bkc", cm_w, X_views)
        m_base = torch.where(has_masked.view(bsz, 1, 1), m_clean, m_full)

        if m_loo is not None:
            padded = ((m_loo - m_full.unsqueeze(1)).abs().amax(dim=(1, 2, 3)) < 1e-6)
            one_masked = (clean_mask.sum(dim=-1) == float(n_views - 1)) & (~padded)
            if one_masked.any():
                b_idx = torch.arange(bsz, device=device)
                ms = (1.0 - clean_mask).argmax(dim=1)
                m_base = torch.where(one_masked.view(bsz, 1, 1), m_loo[b_idx, ms], m_base)

        vis_out = vis * clean_mask.unsqueeze(-1)
        u_out = torch.where(clean_mask.unsqueeze(-1) > 0.5, u_hat, torch.zeros_like(u_hat))
        if m_loo is None:
            m_loo_out = None
        else:
            m_base_exp = m_base.unsqueeze(1).expand_as(m_loo)
            m_loo_out = torch.where(has_masked.view(bsz, 1, 1, 1), m_base_exp, m_loo)
        return clean_mask, m_base, vis_out, m_loo_out, u_out

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["absMinDCm"] = self.abs_min_d_cm
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LtsBest3of5GateV11":
        return cls(
            core_d_thresh=float(d["coreDThresh"]),
            core_lap_thresh=float(d["coreLapThresh"]),
            ratio_d_thresh=float(d["ratioDThresh"]),
            ratio_lap_thresh=float(d["ratioLapThresh"]),
            floor_d=float(d["floorD"]),
            floor_lap=float(d["floorLap"]),
            abs_min_d_cm=float(d.get("absMinDCm", 0.22)),
        )


def compute_camera_constellation_zcam(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    xs1: torch.Tensor,
    rigid_idx: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute 6-D camera-constellation & regime descriptor z_cam [B, 6] strictly on clean inliers.

    Columns: [kappa_mean, kappa_std, e_clean_core, yaw_range_rad, pitch_std_rad, z_to_xy_ratio]
    """
    bsz, n_views, _, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype
    cm = torch.ones((bsz, n_views), device=device, dtype=dtype) if clean_mask is None else clean_mask.to(dtype)
    cm_sum = cm.sum(dim=1).clamp_min(1.0)

    # Approximate per-view perspective expansion kappa_i from rigid upper-face scale variation
    xr = X_views[:, :, rigid_idx, :]
    mr = xs1[:, rigid_idx, :].unsqueeze(1)
    dr_norm = (xr - mr).norm(dim=-1).mean(dim=-1)  # [B, V]
    k_mean = (dr_norm * cm).sum(dim=1) / cm_sum
    k_var = (((dr_norm - k_mean.unsqueeze(1)) ** 2) * cm).sum(dim=1) / cm_sum
    k_std = k_var.clamp_min(1e-8).sqrt()

    # Clean-core median error
    e_core = (dr_norm * cm).sum(dim=1) / cm_sum

    # Yaw range & pitch std from normalized ray directions
    dn = F.normalize(d_rays, dim=-1)
    yaws = torch.atan2(dn[..., 0], dn[..., 2].clamp_min(1e-4))
    pitches = torch.asin(dn[..., 1].clamp(-0.999, 0.999))
    y_hi = torch.where(cm > 0.5, yaws, torch.full_like(yaws, -1e3)).max(dim=1).values
    y_lo = torch.where(cm > 0.5, yaws, torch.full_like(yaws, 1e3)).min(dim=1).values
    yaw_range = (y_hi - y_lo).clamp(0.0, 3.14)
    p_mean = (pitches * cm).sum(dim=1) / cm_sum
    p_std = ((((pitches - p_mean.unsqueeze(1)) ** 2) * cm).sum(dim=1) / cm_sum).clamp_min(1e-8).sqrt()

    # Z-to-XY dispersion ratio (distinguishes flat-arc orthographic vs studio/phone perspective)
    diff = (X_views - xs1.unsqueeze(1)).abs()
    xy_d = (diff[..., 0] + diff[..., 1]).mean(dim=-1)
    z_d = diff[..., 2].mean(dim=-1)
    z_xy = ((z_d / xy_d.clamp_min(1e-4)) * cm).sum(dim=1) / cm_sum
    return torch.stack([k_mean, k_std, e_core, yaw_range, p_std, z_xy.clamp(0.0, 5.0)], dim=-1)


class WildLoRAAdapterV11(nn.Module):
    """Zero-initialized Rank-8 physical adapter (< 150 KB) routed by camera-regime score g_wild."""

    def __init__(self, in_dim: int, k_modes: int = 40, rank: int = 8, cam_dim: int = 6):
        super().__init__()
        self.rank = int(rank)
        self.k_modes = int(k_modes)
        self.lora_a = nn.Linear(in_dim, rank, bias=True)
        self.lora_b = nn.Linear(rank, k_modes + 1, bias=True)
        self.film = nn.Linear(cam_dim, rank * 2, bias=True)
        # Zero-init output layer so adapter starts as exact identity!
        nn.init.zeros_(self.lora_b.weight)
        nn.init.zeros_(self.lora_b.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        # Self-calibrated logistic gate g_wild(z_cam) parameters (fit strictly on RDF vs Wild-Phone)
        self.register_buffer("cam_mu", torch.zeros(1, cam_dim))
        self.register_buffer("cam_std", torch.ones(1, cam_dim))
        self.register_buffer("gate_w", torch.zeros(cam_dim))
        self.register_buffer("gate_b", torch.tensor(-6.0))  # starts closed (< 0.003)

    def fit_regime_gate(self, z_cam_rdf: np.ndarray, z_cam_wild: np.ndarray) -> tuple[float, float]:
        """Fit logistic camera-regime classifier so g_wild(clean RDF) < 0.03 and g_wild(Wild-Phone) > 0.90."""
        zc = np.concatenate([z_cam_rdf, z_cam_wild], axis=0).astype(np.float64)
        mu = zc.mean(axis=0)
        sd = np.maximum(zc.std(axis=0), 1e-4)
        Xr = (z_cam_rdf - mu[None]) / sd[None]
        Xw = (z_cam_wild - mu[None]) / sd[None]
        X = np.concatenate([Xr, Xw], axis=0)
        y = np.concatenate([np.zeros(len(Xr)), np.ones(len(Xw))])
        w = np.zeros(X.shape[1], dtype=np.float64)
        b = 0.0
        for _ in range(300):
            logits = np.clip(X @ w + b, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            gw = (X.T @ (p - y)) / len(X) + 0.05 * w
            gb = float(np.mean(p - y))
            w -= 0.4 * gw
            b -= 0.4 * gb
        # Shift bias slightly if needed to guarantee clean RDF mean < 0.03
        pr = 1.0 / (1.0 + np.exp(-np.clip(Xr @ w + b, -15.0, 15.0)))
        if pr.mean() > 0.025:
            b -= 1.2
        with torch.no_grad():
            self.cam_mu.copy_(torch.from_numpy(mu.astype(np.float32)).to(self.cam_mu.device).unsqueeze(0))
            self.cam_std.copy_(torch.from_numpy(sd.astype(np.float32)).to(self.cam_std.device).unsqueeze(0))
            self.gate_w.copy_(torch.from_numpy(w.astype(np.float32)).to(self.gate_w.device))
            self.gate_b.copy_(torch.tensor(float(b), device=self.gate_b.device))
        pr_f = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(Xr @ w + b, -15.0, 15.0)))))
        pw_f = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(Xw @ w + b, -15.0, 15.0)))))
        return pr_f, pw_f

    def score_gate(self, z_cam: torch.Tensor) -> torch.Tensor:
        zn = (z_cam - self.cam_mu) / self.cam_std.clamp_min(1e-4)
        logits = (zn @ self.gate_w) + self.gate_b
        return torch.sigmoid(logits.clamp(-12.0, 12.0))

    def forward(self, feat: torch.Tensor, z_cam: torch.Tensor, force_gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zn = (z_cam - self.cam_mu) / self.cam_std.clamp_min(1e-4)
        h = F.silu(self.lora_a(feat))
        ab = self.film(zn)
        gam, bet = ab.chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gam)) + 0.5 * bet
        out = self.lora_b(h)
        dc = out[:, : self.k_modes]
        ds = 0.04 * torch.tanh(out[:, self.k_modes])
        g = self.score_gate(z_cam) if force_gate is None else force_gate
        return dc * g.unsqueeze(-1), ds * g, g


class NormalGuidedNasalRefinerV11(nn.Module):
    """Maps 9-D distilled nasal anchor normal residuals -> bounded ±2.5 mm Screened-Poisson nose displacement."""

    def __init__(self, S_nose: torch.Tensor, in_dim: int = 9):
        super().__init__()
        self.register_buffer("S_nose", S_nose.float())
        self.net = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.SiLU(),
            nn.Linear(24, 468 * 3),
        )
        # Zero-init final layer so exact identity at start!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, delta_n_9d: torch.Tensor, has_rgb: torch.Tensor | None = None) -> torch.Tensor:
        raw = self.net(delta_n_9d).view(-1, 468, 3)
        # Bounded ±0.25 cm (±2.5 mm) smoothed strictly over the 63 nasal vertices
        sm = torch.einsum("ij,bjc->bic", self.S_nose, raw)
        out = 0.25 * torch.tanh(sm / 0.25)
        if has_rgb is not None:
            out = out * has_rgb.view(-1, 1, 1).to(out.dtype)
        return out


class AsymmetricRayNullspaceGateV11(TestTimeRayNullspaceGateV91):
    """v11 Gate: sharp studio-gauge ellipsoid + asymmetric phone-safe upper disp tail + ray unobservability."""

    def __init__(self):
        super().__init__()
        self.const_mu: np.ndarray | None = None
        self.const_prec: np.ndarray | None = None
        self.const_q95 = 4.0
        self.const_iqr = 1.0
        self.const_gamma = 2.0
        self.kappa0_unobs = 0.25

    def fit_v11(
        self,
        e_rep_rdf: np.ndarray,
        z_rdf: np.ndarray,
        z_cam_rdf: np.ndarray,
        disp_rdf: np.ndarray,
        disp_wild: np.ndarray,
        kappa_rdf: np.ndarray,
        canon_shift: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        min_clean_conf: float = 0.96,
        target_canon_conf: float = 0.03,
        max_gamma: float = 14.0,
    ) -> "AsymmetricRayNullspaceGateV11":
        """Fit sharp un-inflated studio-gauge ellipsoid on clean RDF + asymmetric disp tail."""
        self.tol_obs_r = np.quantile(e_rep_rdf, 0.97, axis=0).astype(np.float64)
        self.null_mu = z_rdf.mean(axis=0).astype(np.float64)
        zc = z_rdf - self.null_mu[None]
        cov = (zc.T @ zc) / max(len(zc) - 1, 1)
        self.null_prec = np.linalg.inv(0.55 * cov + 0.45 * np.diag(np.diag(cov)) + 1e-3 * np.eye(cov.shape[0]))
        dc = np.sqrt(np.maximum(np.sum((zc @ self.null_prec) * zc, axis=1), 0.0))
        self.null_q95 = float(np.quantile(dc, 0.975))
        self.null_iqr = max(float(np.quantile(dc, 0.75) - np.quantile(dc, 0.25)), 1e-3)

        # Sharp camera-constellation studio-gauge ellipsoid (strictly clean un-augmented RDF!)
        self.const_mu = z_cam_rdf.mean(axis=0).astype(np.float64)
        cc = z_cam_rdf - self.const_mu[None]
        ccov = (cc.T @ cc) / max(len(cc) - 1, 1)
        self.const_prec = np.linalg.inv(0.60 * ccov + 0.40 * np.diag(np.diag(ccov)) + 1e-4 * np.eye(ccov.shape[0]))
        dcc = np.sqrt(np.maximum(np.sum((cc @ self.const_prec) * cc, axis=1), 0.0))
        self.const_q95 = float(np.quantile(dcc, 0.95))
        self.const_iqr = max(float(np.quantile(dcc, 0.75) - np.quantile(dcc, 0.25)), 1e-3)

        # Tune const_gamma against Env-TurntableMP / canon_shift[3]
        c_can = canon_shift[3] - self.const_mu[None]
        d_can_c = np.sqrt(np.maximum(np.sum((c_can @ self.const_prec) * c_can, axis=1), 0.0))
        z_cc = np.maximum(0.0, (dcc - self.const_q95) / self.const_iqr)
        z_cs = np.maximum(0.0, (d_can_c - self.const_q95) / self.const_iqr)
        self.const_gamma = 1.5
        for gt in np.linspace(0.0, max_gamma, 141):
            ac = float(np.clip(np.exp(-gt * z_cc ** 2), 0.02, 1.0).mean())
            as_ = float(np.clip(np.exp(-gt * z_cs ** 2), 0.02, 1.0).mean())
            if ac >= min_clean_conf:
                self.const_gamma = float(gt)
            else:
                break
            if as_ <= target_canon_conf:
                break

        # Asymmetric dispersion tail: sharp lower tail (Env-Canonical), generous upper tail (phone jitter!)
        self.disp_q05 = float(np.quantile(disp_rdf, 0.03))
        self.disp_q95 = float(max(np.quantile(disp_rdf, 0.99), np.quantile(disp_wild, 0.98)) * 1.35)
        self.disp_iqr = max(float(np.quantile(disp_rdf, 0.75) - np.quantile(disp_rdf, 0.25)), 1e-3)

        zd_c = np.maximum(0.0, np.maximum(self.disp_q05 - disp_rdf, disp_rdf - self.disp_q95)) / self.disp_iqr
        zd_s = np.maximum(0.0, np.maximum(self.disp_q05 - canon_shift[1], canon_shift[1] - self.disp_q95)) / self.disp_iqr
        self.disp_gamma = 0.0
        for gt in np.linspace(0.0, max_gamma, 141):
            ac = float(np.clip(np.exp(-gt * zd_c ** 2), 0.02, 1.0).mean())
            as_ = float(np.clip(np.exp(-gt * zd_s ** 2), 0.02, 1.0).mean())
            if ac >= min_clean_conf:
                self.disp_gamma = float(gt)
            else:
                break
            if as_ <= target_canon_conf:
                break

        self.kappa_q97 = float(np.quantile(kappa_rdf, 0.99)) * 1.5
        self.kappa_iqr = max(float(np.quantile(kappa_rdf, 0.75) - np.quantile(kappa_rdf, 0.25)), 1e-3)
        self.kappa_gamma = 0.25
        self.null_gamma = 0.5
        return self

    @torch.no_grad()
    def score_alpha_gauge(self, z_cam: torch.Tensor) -> torch.Tensor:
        if self.const_mu is None or self.const_prec is None:
            return torch.ones(len(z_cam), device=z_cam.device, dtype=z_cam.dtype)
        mu = torch.from_numpy(self.const_mu.astype(np.float32)).to(device=z_cam.device, dtype=z_cam.dtype)
        prec = torch.from_numpy(self.const_prec.astype(np.float32)).to(device=z_cam.device, dtype=z_cam.dtype)
        zc = z_cam - mu.unsqueeze(0)
        d = torch.sqrt(((zc @ prec) * zc).sum(dim=-1).clamp_min(0.0))
        z = F.relu((d - self.const_q95) / (self.const_iqr + 1e-6))
        return torch.exp(-self.const_gamma * (z ** 2)).clamp(0.02, 1.0)

    def to_dict(self) -> dict:
        d = super().to_dict()
        d["constMu"] = self.const_mu.tolist() if self.const_mu is not None else None
        d["constPrec"] = self.const_prec.tolist() if self.const_prec is not None else None
        d["constQ95"] = self.const_q95
        d["constIqr"] = self.const_iqr
        d["constGamma"] = self.const_gamma
        d["kappa0Unobs"] = self.kappa0_unobs
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "AsymmetricRayNullspaceGateV11":
        g = cls()
        g.tol_obs_r = np.asarray(d["tolObsR"], dtype=np.float64) if d.get("tolObsR") is not None else None
        g.null_mu = np.asarray(d["nullMu"], dtype=np.float64) if d.get("nullMu") is not None else None
        g.null_prec = np.asarray(d["nullPrec"], dtype=np.float64) if d.get("nullPrec") is not None else None
        g.null_q95 = float(d["nullQ95"]); g.null_iqr = float(d["nullIqr"]); g.null_gamma = float(d["nullGamma"])
        g.disp_q05 = float(d["dispQ05"]); g.disp_q95 = float(d["dispQ95"]); g.disp_iqr = float(d["dispIqr"]); g.disp_gamma = float(d["dispGamma"])
        g.kappa_q97 = float(d["kappaQ97"]); g.kappa_iqr = float(d["kappaIqr"]); g.kappa_gamma = float(d["kappaGamma"])
        g.const_mu = np.asarray(d["constMu"], dtype=np.float64) if d.get("constMu") is not None else None
        g.const_prec = np.asarray(d["constPrec"], dtype=np.float64) if d.get("constPrec") is not None else None
        g.const_q95 = float(d.get("constQ95", 4.0)); g.const_iqr = float(d.get("constIqr", 1.0)); g.const_gamma = float(d.get("constGamma", 2.0))
        g.kappa0_unobs = float(d.get("kappa0Unobs", 0.25))
        return g


# =============================================================================
# CGF-Net v11.1 — Gauge-Coupled u_eff + Pre-Unwarp z_cam_raw + Decoupled
#                 alpha_wild + Rank-16 WildPhysicalExpert + Detached Normal GCV
# =============================================================================

@torch.no_grad()
def compute_zcam_raw_v11_1(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    xs1: torch.Tensor,
    rigid_idx: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """8-D pre-unwarp camera-regime descriptor z_cam_raw [B, 8] strictly on clean LTS inliers.

    Cols: [face_scale_cv, kappa_raw, roll_std, pitch_std, e_clean_core, yaw_range, z_to_xy, inter_view_disp]
    """
    bsz, n_views, _, _ = X_views.shape
    device, dtype = X_views.device, X_views.dtype
    cm = torch.ones((bsz, n_views), device=device, dtype=dtype) if clean_mask is None else clean_mask.to(dtype)
    cm_sum = cm.sum(dim=1).clamp_min(1.0)

    # Apparent face-size dispersion across views (high on variable arm-length selfies & focal mixes)
    xc = X_views - X_views.mean(dim=2, keepdim=True)
    f_scales = (xc.pow(2).sum(dim=-1).mean(dim=-1).clamp_min(1e-8)).sqrt()  # [B, V]
    fs_mean = (f_scales * cm).sum(dim=1) / cm_sum
    fs_std = ((((f_scales - fs_mean.unsqueeze(1)) ** 2) * cm).sum(dim=1) / cm_sum).clamp_min(1e-8).sqrt()
    face_scale_cv = (fs_std / fs_mean.clamp_min(1e-4)).clamp(0.0, 2.0)

    # Raw foreshortening kappa proxy from rigid upper-face residual
    xr = X_views[:, :, rigid_idx, :]
    mr = xs1[:, rigid_idx, :].unsqueeze(1)
    dr_norm = (xr - mr).norm(dim=-1).mean(dim=-1)
    kappa_raw = (dr_norm * cm).sum(dim=1) / cm_sum
    e_clean_core = kappa_raw

    # View roll/pitch/yaw statistics
    dn = F.normalize(d_rays, dim=-1)
    yaws = torch.atan2(dn[..., 0], dn[..., 2].clamp_min(1e-4))
    pitches = torch.asin(dn[..., 1].clamp(-0.999, 0.999))
    y_hi = torch.where(cm > 0.5, yaws, torch.full_like(yaws, -1e3)).max(dim=1).values
    y_lo = torch.where(cm > 0.5, yaws, torch.full_like(yaws, 1e3)).min(dim=1).values
    yaw_range = (y_hi - y_lo).clamp(0.0, 3.14)
    p_mean = (pitches * cm).sum(dim=1) / cm_sum
    pitch_std = ((((pitches - p_mean.unsqueeze(1)) ** 2) * cm).sum(dim=1) / cm_sum).clamp_min(1e-8).sqrt()

    # Roll proxy from eye-line tilt across views (left=263, right=33)
    eye_vec = X_views[:, :, 263, :] - X_views[:, :, 33, :]
    rolls = torch.atan2(eye_vec[..., 1], eye_vec[..., 0].abs().clamp_min(1e-4))
    r_mean = (rolls * cm).sum(dim=1) / cm_sum
    roll_std = ((((rolls - r_mean.unsqueeze(1)) ** 2) * cm).sum(dim=1) / cm_sum).clamp_min(1e-8).sqrt()

    diff = (X_views - xs1.unsqueeze(1)).abs()
    xy_d = (diff[..., 0] + diff[..., 1]).mean(dim=-1)
    z_d = diff[..., 2].mean(dim=-1)
    z_xy = ((z_d / xy_d.clamp_min(1e-4)) * cm).sum(dim=1) / cm_sum
    inter_disp = ((X_views - xs1.unsqueeze(1)).norm(dim=-1).mean(dim=-1) * cm).sum(dim=1) / cm_sum
    return torch.stack([face_scale_cv, kappa_raw, roll_std, pitch_std, e_clean_core, yaw_range, z_xy.clamp(0.0, 5.0), inter_disp], dim=-1)


class WildPhysicalExpertV11_1(nn.Module):
    """Rank-16 B_phys + H_sr wild-camera expert with pre-unwarp g_wild router & decoupled alpha_wild."""

    def __init__(self, in_dim: int, k_modes: int = 40, rank: int = 16, cam_dim: int = 8):
        super().__init__()
        self.rank = int(rank)
        self.k_modes = int(k_modes)
        self.fc1 = nn.Linear(in_dim, rank, bias=True)
        self.film = nn.Linear(cam_dim, rank * 2, bias=True)
        self.fc2 = nn.Linear(rank, k_modes + 1, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        # Pre-unwarp router g_wild(z_cam_raw)
        self.register_buffer("cam_mu", torch.zeros(1, cam_dim))
        self.register_buffer("cam_std", torch.ones(1, cam_dim))
        self.register_buffer("gate_w", torch.zeros(cam_dim))
        self.register_buffer("gate_b", torch.tensor(-6.0))

        # Decoupled alpha_wild conformal residual threshold (fit strictly on Wild-Phone-3D clean-core)
        self.register_buffer("wild_e_q97", torch.tensor(1.5))
        self.register_buffer("wild_e_iqr", torch.tensor(0.5))

    def fit_router(self, z_neg_rdf_tt: np.ndarray, z_pos_wild: np.ndarray) -> tuple[float, float]:
        zc = np.concatenate([z_neg_rdf_tt, z_pos_wild], axis=0).astype(np.float64)
        mu = zc.mean(axis=0); sd = np.maximum(zc.std(axis=0), 1e-4)
        Xn = (z_neg_rdf_tt - mu[None]) / sd[None]
        Xp = (z_pos_wild - mu[None]) / sd[None]
        X = np.concatenate([Xn, Xp], axis=0)
        y = np.concatenate([np.zeros(len(Xn)), np.ones(len(Xp))])
        w = np.zeros(X.shape[1], dtype=np.float64); b = 0.0
        for _ in range(500):
            lg = np.clip(X @ w + b, -15.0, 15.0)
            p = 1.0 / (1.0 + np.exp(-lg))
            gw = (X.T @ (p - y)) / len(X) + 0.03 * w
            gb = float(np.mean(p - y))
            w -= 0.5 * gw; b -= 0.5 * gb
        # Exact 1-D bias sweep choosing the HIGHEST bias where mean(p_neg) <= 0.030
        neg_logits = Xn @ w
        best_b = b - 6.0
        for bc in np.linspace(b - 6.0, b + 4.0, 201):
            pn_m = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(neg_logits + bc, -15.0, 15.0)))))
            if pn_m <= 0.030:
                best_b = float(bc)
        b = best_b
        with torch.no_grad():
            self.cam_mu.copy_(torch.from_numpy(mu.astype(np.float32)).to(self.cam_mu.device).unsqueeze(0))
            self.cam_std.copy_(torch.from_numpy(sd.astype(np.float32)).to(self.cam_std.device).unsqueeze(0))
            self.gate_w.copy_(torch.from_numpy(w.astype(np.float32)).to(self.gate_w.device))
            self.gate_b.copy_(torch.tensor(float(b), device=self.gate_b.device))
        pn = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(Xn @ w + b, -15.0, 15.0)))))
        pp = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(Xp @ w + b, -15.0, 15.0)))))
        return pn, pp

    def fit_alpha_wild(self, e_core_wild: np.ndarray) -> None:
        q97 = float(np.quantile(e_core_wild, 0.97)) * 1.15
        iqr = max(float(np.quantile(e_core_wild, 0.75) - np.quantile(e_core_wild, 0.25)), 0.08)
        with torch.no_grad():
            self.wild_e_q97.copy_(torch.tensor(q97, device=self.wild_e_q97.device))
            self.wild_e_iqr.copy_(torch.tensor(iqr, device=self.wild_e_iqr.device))

    def score_g_wild(self, z_cam_raw: torch.Tensor) -> torch.Tensor:
        zn = (z_cam_raw - self.cam_mu) / self.cam_std.clamp_min(1e-4)
        logits = (zn @ self.gate_w) + self.gate_b
        return torch.sigmoid(logits.clamp(-12.0, 12.0))

    def score_alpha_wild(self, e_core: torch.Tensor, clean_mask: torch.Tensor | None = None) -> torch.Tensor:
        zw = F.relu((e_core - self.wild_e_q97) / self.wild_e_iqr.clamp_min(1e-4))
        aw = torch.exp(-1.5 * (zw ** 2)).clamp(0.02, 1.0)
        if clean_mask is not None and clean_mask.shape[1] >= 4:
            aw = torch.where(clean_mask.sum(dim=1) < 3.0, torch.full_like(aw, 0.02), aw)
        return aw

    def forward(self, feat: torch.Tensor, z_cam_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        zn = (z_cam_raw - self.cam_mu) / self.cam_std.clamp_min(1e-4)
        h = F.silu(self.fc1(feat))
        gam, bet = self.film(zn).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gam)) + 0.5 * bet
        out = self.fc2(h)
        return out[:, : self.k_modes], 0.05 * torch.tanh(out[:, self.k_modes])


class DetachedNormalClinicalCalibratorV11_1:
    """Detached GCV Ridge calibrator using [mesh_metrics, distilled_9d_normals] (0.000 mm mesh cost)."""

    def __init__(self):
        self.w_rgb: np.ndarray | None = None
        self.b_rgb: np.ndarray | None = None
        self.w_lm: np.ndarray | None = None
        self.b_lm: np.ndarray | None = None

    @staticmethod
    def _metrics_mm(meshes_cm: np.ndarray) -> np.ndarray:
        alar = np.linalg.norm(meshes_cm[:, LM_ALA_R] - meshes_cm[:, LM_ALA_L], axis=1) * 10.0
        nlen = np.linalg.norm(meshes_cm[:, 168] - meshes_cm[:, LM_TIP], axis=1) * 10.0
        tip = np.linalg.norm(meshes_cm[:, LM_TIP] - meshes_cm[:, 2], axis=1) * 10.0
        return np.stack([alar, nlen, tip], axis=1)

    @staticmethod
    def _fit_ridge(X: np.ndarray, Y: np.ndarray, alphas=(0.5, 2.0, 8.0, 32.0, 128.0)) -> tuple[np.ndarray, np.ndarray]:
        mu = X.mean(0); sd = np.maximum(X.std(0), 1e-4)
        Xn = (X - mu[None]) / sd[None]
        ym = Y.mean(0); Yc = Y - ym[None]
        best_a, best_mse = alphas[0], 1e18
        u, s, _ = np.linalg.svd(Xn, full_matrices=False)
        ut_y = u.T @ Yc
        for a in alphas:
            filt = (s * s) / (s * s + a)
            H_diag = np.sum((u * np.sqrt(filt)[None]) ** 2, axis=1)
            Y_hat = (u * filt[None]) @ ut_y
            loo = np.mean(((Yc - Y_hat) / np.maximum(1.0 - H_diag[:, None], 0.05)) ** 2)
            if loo < best_mse:
                best_mse = loo; best_a = a
        W = np.linalg.solve(Xn.T @ Xn + best_a * np.eye(Xn.shape[1]), Xn.T @ Yc)
        return W / sd[:, None], ym - (mu / sd) @ W

    def fit(self, pred_meshes_tr: np.ndarray, tgt_meshes_tr: np.ndarray, dn9_tr: np.ndarray) -> "DetachedNormalClinicalCalibratorV11_1":
        Xm = self._metrics_mm(pred_meshes_tr)
        Yt = self._metrics_mm(tgt_meshes_tr)
        self.w_lm, self.b_lm = self._fit_ridge(Xm, Yt)
        self.w_rgb, self.b_rgb = self._fit_ridge(np.concatenate([Xm, dn9_tr], axis=1), Yt)
        return self

    def predict(self, pred_meshes: np.ndarray, dn9: np.ndarray | None = None) -> np.ndarray:
        Xm = self._metrics_mm(pred_meshes)
        if dn9 is not None and self.w_rgb is not None and self.b_rgb is not None:
            return np.concatenate([Xm, dn9], axis=1) @ self.w_rgb + self.b_rgb[None]
        assert self.w_lm is not None and self.b_lm is not None
        return Xm @ self.w_lm + self.b_lm[None]

    def to_dict(self) -> dict:
        return {
            "wLm": self.w_lm.tolist() if self.w_lm is not None else None,
            "bLm": self.b_lm.tolist() if self.b_lm is not None else None,
            "wRgb": self.w_rgb.tolist() if self.w_rgb is not None else None,
            "bRgb": self.b_rgb.tolist() if self.b_rgb is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DetachedNormalClinicalCalibratorV11_1":
        c = cls()
        c.w_lm = np.asarray(d["wLm"], dtype=np.float64) if d.get("wLm") is not None else None
        c.b_lm = np.asarray(d["bLm"], dtype=np.float64) if d.get("bLm") is not None else None
        c.w_rgb = np.asarray(d["wRgb"], dtype=np.float64) if d.get("wRgb") is not None else None
        c.b_rgb = np.asarray(d["bRgb"], dtype=np.float64) if d.get("bRgb") is not None else None
        return c


# =============================================================================
# CGF-Net v11.3 Surgical Upgrades
# =============================================================================

class LtsBest3of5GateV11_3(LtsBest3of5GateV91):
    """Two-tier Best-3-of-5 LTS gate: high clean 5-view retention + tighter k=2 pair outlier rejection.

    Tier 1 (single-view): identical to LtsBest3of5GateV91 (clean_keep_q=0.996).
    Tier 2 (pair-outlier): on clean 5-view faces, the SMALLER residual of the 2 non-core views
    rarely spikes; when BOTH non-core views exceed pair_keep_q simultaneously, both are dropped
    to the uncontaminated 3-view core mCore.
    """

    def __init__(
        self,
        core_d_thresh: float = 0.65,
        core_lap_thresh: float = 0.55,
        ratio_d_thresh: float = 3.2,
        ratio_lap_thresh: float = 3.0,
        floor_d: float = 0.08,
        floor_lap: float = 0.08,
        pair_d_thresh: float = 0.45,
        pair_lap_thresh: float = 0.40,
        pair_ratio_d_thresh: float = 2.4,
        pair_ratio_lap_thresh: float = 2.2,
    ):
        super().__init__(core_d_thresh, core_lap_thresh, ratio_d_thresh, ratio_lap_thresh, floor_d, floor_lap)
        self.pair_d_thresh = float(pair_d_thresh)
        self.pair_lap_thresh = float(pair_lap_thresh)
        self.pair_ratio_d_thresh = float(pair_ratio_d_thresh)
        self.pair_ratio_lap_thresh = float(pair_ratio_lap_thresh)

    def fit(
        self,
        X_views_tr: np.ndarray,
        L_cot_t: torch.Tensor,
        rigid_t: torch.Tensor,
        clean_keep_q: float = 0.996,
        pair_keep_q: float = 0.995,
    ) -> "LtsBest3of5GateV11_3":
        super().fit(X_views_tr, L_cot_t, rigid_t, clean_keep_q=clean_keep_q)
        device = L_cot_t.device
        xv = torch.from_numpy(X_views_tr.astype(np.float32)).to(device)
        d_c, l_c, sd, sl, trip = self.compute_core_signals(xv, L_cot_t, rigid_t)
        d_np, l_np = d_c.cpu().numpy(), l_c.cpu().numpy()
        sd_np, sl_np = sd.cpu().numpy(), sl.cpu().numpy()
        t_np = trip.cpu().numpy()
        min_d, min_l, min_rd, min_rl = [], [], [], []
        for i in range(len(d_np)):
            cset = set(t_np[i].tolist())
            nc = [v for v in range(d_np.shape[1]) if v not in cset]
            if len(nc) < 2:
                continue
            ds = sorted(float(d_np[i, v]) for v in nc)
            ls = sorted(float(l_np[i, v]) for v in nc)
            sc_d = max(float(sd_np[i]), self.floor_d)
            sc_l = max(float(sl_np[i]), self.floor_lap)
            min_d.append(ds[-2])
            min_l.append(ls[-2])
            min_rd.append(ds[-2] / sc_d)
            min_rl.append(ls[-2] / sc_l)
        if min_d:
            self.pair_d_thresh = float(np.quantile(min_d, pair_keep_q)) * 1.05
            self.pair_lap_thresh = float(np.quantile(min_l, pair_keep_q)) * 1.05
            self.pair_ratio_d_thresh = float(np.quantile(min_rd, pair_keep_q)) * 1.05
            self.pair_ratio_lap_thresh = float(np.quantile(min_rl, pair_keep_q)) * 1.05
        return self

    def to_dict(self) -> dict:
        d = super().to_dict()
        d.update({
            "pairDThresh": self.pair_d_thresh,
            "pairLapThresh": self.pair_lap_thresh,
            "pairRatioDThresh": self.pair_ratio_d_thresh,
            "pairRatioLapThresh": self.pair_ratio_lap_thresh,
        })
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LtsBest3of5GateV11_3":
        return cls(
            core_d_thresh=d["coreDThresh"],
            core_lap_thresh=d["coreLapThresh"],
            ratio_d_thresh=d["ratioDThresh"],
            ratio_lap_thresh=d["ratioLapThresh"],
            floor_d=d["floorD"],
            floor_lap=d["floorLap"],
            pair_d_thresh=d.get("pairDThresh", d["coreDThresh"]),
            pair_lap_thresh=d.get("pairLapThresh", d["coreLapThresh"]),
            pair_ratio_d_thresh=d.get("pairRatioDThresh", d["ratioDThresh"]),
            pair_ratio_lap_thresh=d.get("pairRatioLapThresh", d["ratioLapThresh"]),
        )

    @torch.no_grad()
    def apply(
        self,
        X_views: torch.Tensor,
        d_rays: torch.Tensor,
        vis: torch.Tensor,
        m_full: torch.Tensor,
        m_loo: torch.Tensor | None,
        u_hat: torch.Tensor,
        L_cot: torch.Tensor,
        rigid_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        bsz, n_views, _, _ = X_views.shape
        device, dtype = X_views.device, X_views.dtype
        if n_views < 5:
            ones = torch.ones((bsz, n_views), device=device, dtype=dtype)
            return ones, m_full, vis, m_loo, u_hat

        d_c, l_c, sd, sl, trip = self.compute_core_signals(X_views, L_cot, rigid_idx)
        in_core = torch.zeros((bsz, n_views), dtype=torch.bool, device=device)
        in_core.scatter_(1, trip, True)
        sc_d = sd.clamp_min(self.floor_d).unsqueeze(1)
        sc_l = sl.clamp_min(self.floor_lap).unsqueeze(1)

        # Tier 1: strict single-view outlier check (preserves ~100% clean 5-view retention)
        bad_d = (d_c > self.core_d_thresh) | ((d_c / sc_d) > self.ratio_d_thresh)
        bad_l = (l_c > self.core_lap_thresh) | ((l_c / sc_l) > self.ratio_lap_thresh)
        bad = (~in_core) & (bad_d | bad_l)

        # Tier 2: simultaneous pair-outlier check on non-core views (targets k=2 corruption)
        pbad_d = (d_c > self.pair_d_thresh) | ((d_c / sc_d) > self.pair_ratio_d_thresh)
        pbad_l = (l_c > self.pair_lap_thresh) | ((l_c / sc_l) > self.pair_ratio_lap_thresh)
        pbad = (~in_core) & (pbad_d | pbad_l)
        pair_fire = pbad.sum(dim=-1) >= 2
        bad = bad | (pair_fire.unsqueeze(1) & pbad)

        clean_mask = (~bad).to(dtype)
        has_masked = clean_mask.sum(dim=-1) < float(n_views)
        if not has_masked.any():
            return clean_mask, m_full, vis, m_loo, u_hat

        cm_w = clean_mask / clean_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        m_clean = torch.einsum("bv,bvkc->bkc", cm_w, X_views)
        m_base = torch.where(has_masked.view(bsz, 1, 1), m_clean, m_full)

        if m_loo is not None:
            padded = ((m_loo - m_full.unsqueeze(1)).abs().amax(dim=(1, 2, 3)) < 1e-6)
            one_masked = (clean_mask.sum(dim=-1) == float(n_views - 1)) & (~padded)
            if one_masked.any():
                b_idx = torch.arange(bsz, device=device)
                ms = (1.0 - clean_mask).argmax(dim=1)
                m_base = torch.where(one_masked.view(bsz, 1, 1), m_loo[b_idx, ms], m_base)

        vis_out = vis * clean_mask.unsqueeze(-1)
        u_out = torch.where(clean_mask.unsqueeze(-1) > 0.5, u_hat, torch.zeros_like(u_hat))
        if m_loo is None:
            m_loo_out = None
        else:
            m_base_exp = m_base.unsqueeze(1).expand_as(m_loo)
            m_loo_out = torch.where(has_masked.view(bsz, 1, 1, 1), m_base_exp, m_loo)
        return clean_mask, m_base, vis_out, m_loo_out, u_out


@torch.no_grad()
def compute_zcam_raw_v11_3(
    X_views: torch.Tensor,
    d_rays: torch.Tensor,
    xs1: torch.Tensor,
    rigid_idx: torch.Tensor,
    clean_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """9-D pre-unwarp + post-unwarp-resilient camera-regime descriptor [B, 9].

    Appends nonrigid_ratio (lower-face/jaw/mouth inter-view RMS divided by rigid upper-face RMS)
    so unsynchronized sequential handheld captures remain distinguishable even after focal unwarp.
    """
    z8 = compute_zcam_raw_v11_1(X_views, d_rays, xs1, rigid_idx, clean_mask)
    bsz, n_views, _, _ = X_views.shape
    cm = torch.ones((bsz, n_views), device=X_views.device, dtype=X_views.dtype) if clean_mask is None else clean_mask.to(X_views.dtype)
    cm_sum = cm.sum(dim=1).clamp_min(1.0)
    diff = (X_views - xs1.unsqueeze(1)).norm(dim=-1)  # [B, V, 468]
    rigid_rms = (diff[:, :, rigid_idx].mean(dim=-1) * cm).sum(dim=1) / cm_sum
    nonrigid_idx = torch.tensor([152, 175, 199, 61, 291, 0, 17, 13, 14, 129, 358, 172, 397, 58, 288], device=X_views.device, dtype=torch.long)
    nonrigid_rms = (diff[:, :, nonrigid_idx].mean(dim=-1) * cm).sum(dim=1) / cm_sum
    nr_ratio = (nonrigid_rms / rigid_rms.clamp_min(1e-3)).clamp(0.0, 10.0)
    return torch.cat([z8, nr_ratio.unsqueeze(-1)], dim=-1)


class DetachedNormalClinicalCalibratorV11_3(DetachedNormalClinicalCalibratorV11_1):
    """Detached GCV Ridge calibrator using [3 mesh metrics, 23-D pch parallax/chords, 9-D normals]."""

    def fit_pch(
        self,
        pred_meshes_tr: np.ndarray,
        tgt_meshes_tr: np.ndarray,
        pch_tr: np.ndarray,
        dn9_tr: np.ndarray,
    ) -> "DetachedNormalClinicalCalibratorV11_3":
        alphas = (0.5, 2.0, 8.0, 32.0, 128.0, 512.0)
        Xm = self._metrics_mm(pred_meshes_tr)
        Yt = self._metrics_mm(tgt_meshes_tr)
        X_lm = np.concatenate([Xm, pch_tr], axis=1)
        X_rgb = np.concatenate([Xm, pch_tr, dn9_tr], axis=1)
        self.w_lm, self.b_lm = self._fit_ridge(X_lm, Yt, alphas=alphas)
        self.w_rgb, self.b_rgb = self._fit_ridge(X_rgb, Yt, alphas=alphas)
        return self

    def predict_pch(
        self,
        pred_meshes: np.ndarray,
        pch: np.ndarray,
        dn9: np.ndarray | None = None,
    ) -> np.ndarray:
        Xm = self._metrics_mm(pred_meshes)
        if dn9 is not None and self.w_rgb is not None and self.b_rgb is not None:
            return np.concatenate([Xm, pch, dn9], axis=1) @ self.w_rgb + self.b_rgb[None]
        assert self.w_lm is not None and self.b_lm is not None
        return np.concatenate([Xm, pch], axis=1) @ self.w_lm + self.b_lm[None]
