"""Controlled E1-E9 Counterfactual View Supervision Ablation Suite.

Implements Modules 3, 4 and 5 of the Revised Research Plan on top of the frozen
Face Studio 468-vertex mesh with a single unified PyTorch architecture across
all E1-E9 variants.

Key comparison: E7 (regional utility + pairwise ranking) vs E3 (standard learned
attention without utility supervision), keeping encoder capacity, graph refiner,
training data, optimizer and epoch budget identical.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from torch import nn

from build_counterfactual_8region_dataset import (
    ANCHORS,
    REGION_NAMES,
    mesh_ratio,
    region_rmse_mm,
    whole_rmse_mm,
)
from train_counterfactual_graph_refiner import adjacency_from_triangles
from train_counterfactual_mesh_refiner import topology_guard

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
DATASET_PATH = DATA / "counterfactual-8region-dataset.npz"
CKPT_DIR = DATA / "counterfactual-e1-e9-checkpoints"
OUT_JSON = DATA / "counterfactual-e1-e9-suite.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_SEED = 20261224
FINALIST_SEEDS = (20261224, 101, 202, 303, 404)
ALL_VARIANTS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9")
VIS_FEAT_IDX = 17  # visibility_proxy inside FEATURE_NAMES
NOSE_REG_IDX = REGION_NAMES.index("nose")

# Landmarks for direct anatomical measurements (canonical MediaPipe indices).
LM_ALA_L, LM_ALA_R = 129, 358
LM_EYE_IN_L, LM_EYE_IN_R = 133, 362
LM_EYE_OUT_L, LM_EYE_OUT_R = 33, 263
LM_NASION, LM_TIP, LM_SUBNASALE = 6, 4, 2


class CounterfactualViewFusionNet(nn.Module):
    """Unified context-conditioned view-region encoder + graph mesh refiner."""

    def __init__(
        self,
        in_features: int,
        adjacency: torch.Tensor,
        region_alpha: torch.Tensor,
        n_regions: int = 8,
        embed_dim: int = 32,
        graph_hidden: int = 48,
        mode: str = "E7",
    ):
        super().__init__()
        self.mode = mode
        self.n_regions = n_regions
        self.embed_dim = embed_dim
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("region_alpha", region_alpha)

        self.reg_emb = nn.Embedding(n_regions, 16)
        self.view_enc = nn.Sequential(
            nn.Linear(in_features + 16, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        # Context-conditioned utility / attention head: [h_{i,r}, mean_{j!=i}, max_{j!=i}]
        self.utility_head = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
        )
        # 2-hop topology-aware graph mesh refiner
        self.g_in = nn.Linear(3 + embed_dim, graph_hidden)
        self.g_mid = nn.Linear(graph_hidden, graph_hidden)
        self.g_norm = nn.LayerNorm(graph_hidden)
        self.g_out = nn.Linear(graph_hidden, 3)
        # Small init so refinement starts close to identity B0 mesh.
        nn.init.normal_(self.g_out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.g_out.bias)

    def propagate(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ij,bjk->bik", self.adjacency, x)

    def encode_and_score(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 5, R, F) -> h: (B, 5, R, D), u_hat: (B, 5, R)."""
        bsz, n_views, n_reg, _ = x.shape
        reg_ids = torch.arange(n_reg, device=x.device)
        re = self.reg_emb(reg_ids).view(1, 1, n_reg, 16).expand(bsz, n_views, n_reg, 16)
        h = self.view_enc(torch.cat([x, re], dim=-1))  # (B, 5, R, D)

        # Permutation-invariant 4-view context c_{-i, r} = [mean_{j!=i}, max_{j!=i}]
        h_sum = h.sum(dim=1, keepdim=True)
        ctx_mean = (h_sum - h) / max(n_views - 1, 1)
        ctx_max_list = []
        for i in range(n_views):
            others = [h[:, j] for j in range(n_views) if j != i]
            ctx_max_list.append(torch.stack(others, dim=1).max(dim=1).values)
        ctx_max = torch.stack(ctx_max_list, dim=1)  # (B, 5, R, D)

        ctx_in = torch.cat([h, ctx_mean, ctx_max], dim=-1)
        u_hat = self.utility_head(ctx_in).squeeze(-1)  # (B, 5, R)
        return h, u_hat

    def forward(
        self,
        x: torch.Tensor,
        mesh: torch.Tensor,
        vis_raw: torch.Tensor,
        instab: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (delta_mesh, u_hat, view_weights)."""
        h, u_hat = self.encode_and_score(x)
        bsz, n_views, n_reg, _ = h.shape

        if self.mode == "E1":
            w = torch.full((bsz, n_views, n_reg), 1.0 / n_views, device=x.device)
        elif self.mode == "E2":
            w = torch.softmax(vis_raw * 2.0, dim=1)
        elif self.mode == "E4":
            if instab is not None:
                s = instab.sum(dim=1, keepdim=True)
                scores = torch.where(s > 1e-6, -instab, torch.zeros_like(instab))
                w = torch.softmax(scores, dim=1)
            else:
                w = torch.full((bsz, n_views, n_reg), 1.0 / n_views, device=x.device)
        elif self.mode == "E5":
            # Whole-face utility broadcast across all 8 regions.
            u_whole = u_hat.mean(dim=2, keepdim=True)  # (B, 5, 1)
            w = torch.softmax(u_whole, dim=1).expand(bsz, n_views, n_reg)
        else:
            # E3 (unsupervised attention), E6, E7, E8, E9 (regional utility/ranking)
            w = torch.softmax(u_hat, dim=1)

        z_r = torch.einsum("bvr,bvrd->brd", w, h)  # (B, R, D)
        z_v = torch.einsum("nr,brd->bnd", self.region_alpha, z_r)  # (B, 468, D)

        # Center mesh coordinates before passing to graph refiner.
        m_center = mesh.mean(dim=1, keepdim=True)
        m_in = torch.cat([mesh - m_center, z_v], dim=-1)  # (B, 468, 3+D)
        gh = F.relu(self.g_in(m_in))
        g_mixed = F.relu(self.g_mid(self.propagate(gh)))
        gh = self.g_norm(gh + g_mixed)
        gh = F.relu(self.propagate(gh))
        delta = self.g_out(gh)
        return delta, u_hat, w


def nose_dimensions_mm(mesh: np.ndarray) -> dict[str, float]:
    """Compute direct 3D anatomical measurements (mm) from a 468-vertex mesh (cm)."""
    alar = float(np.linalg.norm(mesh[LM_ALA_L] - mesh[LM_ALA_R]) * 10.0)
    icd = float(np.linalg.norm(mesh[LM_EYE_IN_L] - mesh[LM_EYE_IN_R]) * 10.0)
    nose_len = float(np.linalg.norm(mesh[LM_NASION] - mesh[LM_TIP]) * 10.0)
    nasal_h = float(np.linalg.norm(mesh[LM_NASION] - mesh[LM_SUBNASALE]) * 10.0)

    # Tip projection perpendicular to the 4-eye-corner plane.
    eye_pts = mesh[[LM_EYE_OUT_L, LM_EYE_IN_L, LM_EYE_IN_R, LM_EYE_OUT_R]]
    eye_center = eye_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(eye_pts - eye_center)
    normal = vt[-1]
    if np.dot(normal, mesh[LM_TIP] - eye_center) < 0:
        normal = -normal
    tip_proj = float(abs(np.dot(mesh[LM_TIP] - eye_center, normal)) * 10.0)
    return {
        "alarWidthMm": alar,
        "icdMm": icd,
        "noseLengthMm": nose_len,
        "nasalHeightMm": nasal_h,
        "tipProjectionMm": tip_proj,
    }


def anatomical_loss_torch(pred_mesh: torch.Tensor, tgt_mesh: torch.Tensor) -> torch.Tensor:
    """Differentiable distance & tip-projection loss (in cm units)."""
    pairs = [
        (LM_ALA_L, LM_ALA_R),
        (LM_EYE_IN_L, LM_EYE_IN_R),
        (LM_NASION, LM_TIP),
        (LM_NASION, LM_SUBNASALE),
    ]
    loss = 0.0
    for a, b in pairs:
        dp = torch.norm(pred_mesh[:, a] - pred_mesh[:, b], dim=-1)
        dt = torch.norm(tgt_mesh[:, a] - tgt_mesh[:, b], dim=-1)
        loss = loss + F.smooth_l1_loss(dp, dt, beta=0.05)

    # Approximate face-normal tip projection using eye-corner plane vectors.
    def tip_proj_vec(m: torch.Tensor) -> torch.Tensor:
        v1 = m[:, LM_EYE_OUT_R] - m[:, LM_EYE_OUT_L]
        v2 = ((m[:, LM_EYE_IN_L] + m[:, LM_EYE_IN_R]) * 0.5) - ((m[:, LM_EYE_OUT_L] + m[:, LM_EYE_OUT_R]) * 0.5)
        n = torch.cross(v1, v2, dim=-1)
        n = n / torch.clamp(torch.norm(n, dim=-1, keepdim=True), min=1e-6)
        c = (m[:, LM_EYE_IN_L] + m[:, LM_EYE_IN_R]) * 0.5
        return torch.abs(((m[:, LM_TIP] - c) * n).sum(dim=-1))

    loss = loss + F.smooth_l1_loss(tip_proj_vec(pred_mesh), tip_proj_vec(tgt_mesh), beta=0.05)
    # Also gentle log-ratio consistency term.
    p_alar = torch.norm(pred_mesh[:, LM_ALA_L] - pred_mesh[:, LM_ALA_R], dim=-1)
    p_icd = torch.clamp(torch.norm(pred_mesh[:, LM_EYE_IN_L] - pred_mesh[:, LM_EYE_IN_R], dim=-1), min=1e-4)
    t_alar = torch.norm(tgt_mesh[:, LM_ALA_L] - tgt_mesh[:, LM_ALA_R], dim=-1)
    t_icd = torch.clamp(torch.norm(tgt_mesh[:, LM_EYE_IN_L] - tgt_mesh[:, LM_EYE_IN_R], dim=-1), min=1e-4)
    loss = loss + 0.5 * F.smooth_l1_loss(torch.log(p_alar / p_icd), torch.log(t_alar / t_icd), beta=0.02)
    return loss


def build_context_pairs(subjects: np.ndarray, ctx_idx: np.ndarray, u_reg: np.ndarray, max_pairs_per_ctx: int = 12, seed: int = BASE_SEED):
    """Build same-context replacement pairs (i, j) where |U_i - U_j| > 0.05 mm on >=1 region."""
    rng = np.random.default_rng(seed)
    groups: dict[tuple[int, int], list[int]] = {}
    for idx in range(len(subjects)):
        c = int(ctx_idx[idx])
        if c >= 0:
            groups.setdefault((int(subjects[idx]), c), []).append(idx)
    pair_a, pair_b = [], []
    for _, idxs in groups.items():
        if len(idxs) < 2:
            continue
        local = []
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                a, b = idxs[ii], idxs[jj]
                if np.max(np.abs(u_reg[a, 4] - u_reg[b, 4])) > 0.05:
                    local.append((a, b))
        if len(local) > max_pairs_per_ctx:
            pick = rng.choice(len(local), size=max_pairs_per_ctx, replace=False)
            local = [local[k] for k in pick]
        for a, b in local:
            pair_a.append(a)
            pair_b.append(b)
    return np.asarray(pair_a, dtype=np.int64), np.asarray(pair_b, dtype=np.int64)


def train_one(
    mode: str,
    X_tr: np.ndarray,
    mesh_tr: np.ndarray,
    tgt_tr: np.ndarray,
    subj_tr: np.ndarray,
    ctx_tr: np.ndarray,
    u_reg_tr: np.ndarray,
    u_whole_tr: np.ndarray,
    u_mask_tr: np.ndarray,
    instab_tr: np.ndarray,
    adj_t: torch.Tensor,
    alpha_t: torch.Tensor,
    region_labels: np.ndarray,
    seed: int = BASE_SEED,
    epochs: int = 28,
    batch_size: int = 128,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Feature standardization strictly inside the training fold.
    feat_mean = X_tr.mean(axis=(0, 1, 2), keepdims=True).astype(np.float32)
    feat_std = np.maximum(X_tr.std(axis=(0, 1, 2), keepdims=True), 1e-5).astype(np.float32)
    Xn = (X_tr - feat_mean) / feat_std
    vis_raw = X_tr[:, :, :, VIS_FEAT_IDX].astype(np.float32)

    u_reg_use = u_reg_tr.copy()
    u_whole_use = u_whole_tr.copy()
    if mode == "E9":
        # Negative control: randomly permute utility labels across training rows.
        perm = rng.permutation(len(u_reg_use))
        u_reg_use = u_reg_use[perm]
        u_whole_use = u_whole_use[perm]

    # Subject-balanced sample weights so 31 counterfactuals of 1 identity == weight 1.
    unique_s, counts = np.unique(subj_tr, return_counts=True)
    cnt_map = dict(zip(unique_s.tolist(), counts.tolist()))
    sw = np.asarray([1.0 / cnt_map[int(s)] for s in subj_tr], dtype=np.float32)

    # Vertex weights for E8 (nose vertices get 2.0x weight).
    vw = torch.ones((1, 468, 1), dtype=torch.float32, device=DEVICE)
    vw[0, region_labels == NOSE_REG_IDX, 0] = 2.0

    # Move training tensors to GPU (dataset is compact ~100-150 MB).
    t_X = torch.from_numpy(Xn).to(DEVICE)
    t_vis = torch.from_numpy(vis_raw).to(DEVICE)
    t_mesh = torch.from_numpy(mesh_tr).to(DEVICE)
    t_tgt = torch.from_numpy(tgt_tr).to(DEVICE)
    t_ureg = torch.from_numpy(u_reg_use).to(DEVICE)
    t_uwhole = torch.from_numpy(u_whole_use).to(DEVICE)
    t_umask = torch.from_numpy(u_mask_tr).to(DEVICE)
    t_instab = torch.from_numpy(instab_tr).to(DEVICE)
    t_sw = torch.from_numpy(sw).to(DEVICE)

    use_rank = mode in ("E7", "E8", "E9")
    if use_rank:
        pa, pb = build_context_pairs(subj_tr, ctx_tr, u_reg_use, max_pairs_per_ctx=10, seed=seed)
        t_pa = torch.from_numpy(pa).to(DEVICE)
        t_pb = torch.from_numpy(pb).to(DEVICE)
    else:
        t_pa = t_pb = None

    net = CounterfactualViewFusionNet(
        in_features=X_tr.shape[-1],
        adjacency=adj_t,
        region_alpha=alpha_t,
        n_regions=len(REGION_NAMES),
        embed_dim=32,
        graph_hidden=48,
        mode=mode,
    ).to(DEVICE)

    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(X_tr)
    net.train()
    for _ in range(epochs):
        order = torch.randperm(n, device=DEVICE)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb, vb, mb, tb = t_X[idx], t_vis[idx], t_mesh[idx], t_tgt[idx]
            ub, uwb, umb, ib, wb = t_ureg[idx], t_uwhole[idx], t_umask[idx], t_instab[idx], t_sw[idx]

            delta, u_hat, _ = net(xb, mb, vb, ib)
            pred = mb + delta
            if mode == "E8":
                rec_v = (((pred - tb) ** 2) * vw).mean(dim=(1, 2))
                loss_rec = (wb * rec_v).sum() / wb.sum()
                loss_rec = loss_rec + 0.08 * anatomical_loss_torch(pred, tb)
            else:
                rec_v = ((pred - tb) ** 2).mean(dim=(1, 2))
                loss_rec = (wb * rec_v).sum() / wb.sum()

            smooth = ((net.propagate(delta) - delta) ** 2).mean()
            loss = loss_rec + 0.05 * smooth

            # Explicit utility supervision losses
            if mode == "E5":
                uw_hat = u_hat.mean(dim=2)
                denom = torch.clamp(umb.sum(), min=1.0)
                loss_u = (F.smooth_l1_loss(uw_hat, uwb, reduction="none", beta=0.5) * umb).sum() / denom
                loss = loss + 0.15 * loss_u
            elif mode in ("E6", "E7", "E8", "E9"):
                mask3 = umb.unsqueeze(-1).expand_as(u_hat)
                denom = torch.clamp(mask3.sum(), min=1.0)
                loss_u = (F.smooth_l1_loss(u_hat, ub, reduction="none", beta=0.5) * mask3).sum() / denom
                loss = loss + 0.15 * loss_u

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        # Pairwise relative ranking step per epoch for E7 / E8 / E9
        if use_rank and t_pa is not None and len(t_pa) > 0:
            p_order = torch.randperm(len(t_pa), device=DEVICE)
            max_p = min(len(t_pa), 1536)
            p_sel = p_order[:max_p]
            for start in range(0, max_p, 256):
                sl = p_sel[start:start + 256]
                ia, ib_idx = t_pa[sl], t_pb[sl]
                _, ua = net.encode_and_score(t_X[ia])
                _, ub_hat = net.encode_and_score(t_X[ib_idx])
                # Slot 4 is the replaced 5th view for both candidates in context drop{k}.
                diff_pred = ua[:, 4, :] - ub_hat[:, 4, :]
                diff_true = t_ureg[ia, 4, :] - t_ureg[ib_idx, 4, :]
                valid = (diff_true.abs() > 0.05).float()
                sign = torch.sign(diff_true)
                # Logistic pairwise ranking loss.
                rank_loss = (F.softplus(-sign * diff_pred) * valid).sum() / torch.clamp(valid.sum(), min=1.0)
                opt.zero_grad()
                (0.10 * rank_loss).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        scheduler.step()

    net.eval()
    return net, feat_mean, feat_std


@torch.no_grad()
def predict_batch(net: CounterfactualViewFusionNet, X: np.ndarray, mesh: np.ndarray, feat_mean: np.ndarray, feat_std: np.ndarray, instab: np.ndarray | None = None):
    Xn = ((X - feat_mean) / feat_std).astype(np.float32)
    vis_raw = X[:, :, :, VIS_FEAT_IDX].astype(np.float32)
    deltas, u_hats = [], []
    bs = 256
    for s in range(0, len(X), bs):
        xb = torch.from_numpy(Xn[s:s + bs]).to(DEVICE)
        mb = torch.from_numpy(mesh[s:s + bs].astype(np.float32)).to(DEVICE)
        vb = torch.from_numpy(vis_raw[s:s + bs]).to(DEVICE)
        ib = torch.from_numpy(instab[s:s + bs].astype(np.float32)).to(DEVICE) if instab is not None else None
        d, u, _ = net(xb, mb, vb, ib)
        deltas.append(d.cpu().numpy())
        u_hats.append(u.cpu().numpy())
    return np.concatenate(deltas, axis=0), np.concatenate(u_hats, axis=0)


def evaluate_predictions(
    pred_deltas: np.ndarray,
    base_meshes: np.ndarray,
    targets: np.ndarray,
    ref_ratios: np.ndarray,
    region_indices: list[np.ndarray],
    triangles: np.ndarray,
    apply_guard: bool = True,
):
    n = len(base_meshes)
    n_reg = len(REGION_NAMES)
    whole_err = np.zeros(n, dtype=np.float64)
    reg_err = np.zeros((n, n_reg), dtype=np.float64)
    ref_ape = np.zeros(n, dtype=np.float64)
    tgt_ape = np.zeros(n, dtype=np.float64)
    flips = 0
    guard_scales = np.zeros(n, dtype=np.float64)
    dim_maes = {k: [] for k in ("alarWidthMm", "icdMm", "noseLengthMm", "nasalHeightMm", "tipProjectionMm")}
    pred_alar, tgt_alar = [], []
    pred_nlen, tgt_nlen = [], []
    pred_ratio, tgt_ratio_arr = [], []

    for i in range(n):
        base = base_meshes[i].astype(np.float64)
        cand = base + pred_deltas[i].astype(np.float64)
        if apply_guard:
            safe, sc, st = topology_guard(base, cand, triangles)
            guard_scales[i] = sc
            flips += int(st["flips"])
        else:
            safe = cand
            guard_scales[i] = 1.0
        tgt = targets[i].astype(np.float64)

        whole_err[i] = whole_rmse_mm(safe, tgt)
        for r, idx in enumerate(region_indices):
            reg_err[i, r] = region_rmse_mm(safe, tgt, idx)

        pr = mesh_ratio(safe)
        tr = mesh_ratio(tgt)
        rr = float(ref_ratios[i])
        ref_ape[i] = abs(pr / rr - 1.0) * 100.0
        tgt_ape[i] = abs(pr / tr - 1.0) * 100.0

        pd = nose_dimensions_mm(safe)
        td = nose_dimensions_mm(tgt)
        for k in dim_maes:
            dim_maes[k].append(abs(pd[k] - td[k]))
        pred_alar.append(pd["alarWidthMm"]); tgt_alar.append(td["alarWidthMm"])
        pred_nlen.append(pd["noseLengthMm"]); tgt_nlen.append(td["noseLengthMm"])
        pred_ratio.append(pr); tgt_ratio_arr.append(tr)

    def safe_pearson(a, b):
        if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return float(pearsonr(a, b).statistic)

    return {
        "subjects": int(n),
        "wholeRmseMm": float(whole_err.mean()),
        "noseRmseMm": float(reg_err[:, NOSE_REG_IDX].mean()),
        "meanRegionRmseMm": float(reg_err.mean()),
        "regionsMm": {REGION_NAMES[r]: float(reg_err[:, r].mean()) for r in range(n_reg)},
        "refRatioMapePercent": float(ref_ape.mean()),
        "targetRatioMapePercent": float(tgt_ape.mean()),
        "dimensionMaeMm": {k: float(np.mean(v)) for k, v in dim_maes.items()},
        "betweenPersonPearsonR": {
            "alarWidth": safe_pearson(pred_alar, tgt_alar),
            "noseLength": safe_pearson(pred_nlen, tgt_nlen),
            "widthIcdRatio": safe_pearson(pred_ratio, tgt_ratio_arr),
        },
        "meanGuardScale": float(guard_scales.mean()),
        "totalTopologyFlips": int(flips),
        "_perSubject": {
            "wholeRmseMm": whole_err.tolist(),
            "noseRmseMm": reg_err[:, NOSE_REG_IDX].tolist(),
            "meanRegionRmseMm": reg_err.mean(axis=1).tolist(),
            "refRatioApe": ref_ape.tolist(),
            "targetRatioApe": tgt_ape.tolist(),
        },
    }


def eval_utility_metrics(u_hat: np.ndarray, u_reg: np.ndarray, ctx_idx: np.ndarray, subjects: np.ndarray):
    """Evaluate predicted utility Spearman rho and same-context pairwise ranking accuracy."""
    rep = ctx_idx >= 0
    if not np.any(rep):
        return {"meanSpearman": None, "pairwiseAcc": None, "regions": {}}
    reg_stats = {}
    rhos, accs = [], []
    for r, name in enumerate(REGION_NAMES):
        yp = u_hat[rep, 4, r]
        yt = u_reg[rep, 4, r]
        rho = float(spearmanr(yp, yt).statistic) if np.std(yp) > 1e-8 and np.std(yt) > 1e-8 else 0.0
        # Pairwise ranking within same (subject, ctx_idx)
        groups: dict[tuple[int, int], list[int]] = {}
        for idx in np.flatnonzero(rep):
            groups.setdefault((int(subjects[idx]), int(ctx_idx[idx])), []).append(idx)
        correct = total = 0
        for idxs in groups.values():
            for ii in range(len(idxs)):
                for jj in range(ii + 1, len(idxs)):
                    a, b = idxs[ii], idxs[jj]
                    dt = u_reg[a, 4, r] - u_reg[b, 4, r]
                    if abs(dt) > 0.05:
                        dp = u_hat[a, 4, r] - u_hat[b, 4, r]
                        if (dp > 0) == (dt > 0):
                            correct += 1
                        total += 1
        acc = float(correct / total) if total > 0 else 0.5
        reg_stats[name] = {"spearman": rho, "pairwiseAcc": acc, "pairs": int(total)}
        rhos.append(rho); accs.append(acc)
    return {"meanSpearman": float(np.mean(rhos)), "pairwiseAcc": float(np.mean(accs)), "regions": reg_stats}


def paired_bootstrap_ci(a_vals, b_vals, n_boot: int = 10_000, seed: int = 20261224):
    """Bootstrap 95% CI for mean(a - b) (negative = a is lower/better error)."""
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "meanDelta": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "improvedCount": int(np.sum(diff < 0)),
        "subjects": int(len(diff)),
    }


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    t0 = time.time()
    print(f"Running E1-E9 suite on device: {DEVICE}")
    data = np.load(DATASET_PATH, allow_pickle=False)
    triangles = data["triangles"]
    region_labels = data["region_labels"]
    region_alpha = data["region_alpha"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(REGION_NAMES))]

    adj_t = adjacency_from_triangles(triangles).to(DEVICE)
    alpha_t = torch.from_numpy(region_alpha).to(DEVICE)

    tr_X = data["tr_X"]; tr_mesh = data["tr_mesh"]; tr_target = data["tr_target"]
    tr_ref = data["tr_ref_ratio"]; tr_subj = data["tr_subject"]; tr_base = data["tr_is_base"]
    tr_ctx = data["tr_ctx_idx"]; tr_ureg = data["tr_u_reg"]; tr_uwhole = data["tr_u_whole"]
    tr_umask = data["tr_u_mask"]; tr_instab = data["tr_instab"]

    va_X = data["va_X"]; va_mesh = data["va_mesh"]; va_target = data["va_target"]
    va_ref = data["va_ref_ratio"]; va_subj = data["va_subject"]; va_base = data["va_is_base"]
    va_ctx = data["va_ctx_idx"]; va_ureg = data["va_u_reg"]; va_instab = data["va_instab"]

    tr_base_idx = np.flatnonzero(tr_base == 1)
    va_base_idx = np.flatnonzero(va_base == 1)
    assert len(tr_base_idx) == len(set(tr_subj.tolist()))
    assert len(va_base_idx) == len(set(va_subj.tolist()))

    # Baseline B0 (zero displacement)
    b0_tr = evaluate_predictions(
        np.zeros_like(tr_mesh[tr_base_idx]), tr_mesh[tr_base_idx], tr_target[tr_base_idx],
        tr_ref[tr_base_idx], region_indices, triangles, apply_guard=False,
    )
    b0_va = evaluate_predictions(
        np.zeros_like(va_mesh[va_base_idx]), va_mesh[va_base_idx], va_target[va_base_idx],
        va_ref[va_base_idx], region_indices, triangles, apply_guard=False,
    )
    print(f"B0 train (n={len(tr_base_idx)}): whole={b0_tr['wholeRmseMm']:.3f}mm nose={b0_tr['noseRmseMm']:.3f}mm refMAPE={b0_tr['refRatioMapePercent']:.3f}% tgtMAPE={b0_tr['targetRatioMapePercent']:.3f}%")
    print(f"B0 val   (n={len(va_base_idx)}): whole={b0_va['wholeRmseMm']:.3f}mm nose={b0_va['noseRmseMm']:.3f}mm refMAPE={b0_va['refRatioMapePercent']:.3f}% tgtMAPE={b0_va['targetRatioMapePercent']:.3f}%")

    # 5-fold subject-disjoint CV across all 232 train subjects for E1-E9
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(tr_X, groups=tr_subj))
    cv_results = {"B0": strip_private(b0_tr)}
    cv_per_subj = {"B0": b0_tr["_perSubject"]}

    for mode in ALL_VARIANTS:
        tm = time.time()
        oof_delta = np.zeros_like(tr_mesh)
        oof_uhat = np.zeros_like(tr_ureg)
        for fi, (tr_i, te_i) in enumerate(folds):
            # Strict disjointness check
            assert len(set(tr_subj[tr_i].tolist()) & set(tr_subj[te_i].tolist())) == 0
            net, fm, fs = train_one(
                mode, tr_X[tr_i], tr_mesh[tr_i], tr_target[tr_i], tr_subj[tr_i],
                tr_ctx[tr_i], tr_ureg[tr_i], tr_uwhole[tr_i], tr_umask[tr_i], tr_instab[tr_i],
                adj_t, alpha_t, region_labels, seed=BASE_SEED + fi, epochs=28,
            )
            d, u = predict_batch(net, tr_X[te_i], tr_mesh[te_i], fm, fs, tr_instab[te_i])
            oof_delta[te_i] = d
            oof_uhat[te_i] = u

        ev = evaluate_predictions(
            oof_delta[tr_base_idx], tr_mesh[tr_base_idx], tr_target[tr_base_idx],
            tr_ref[tr_base_idx], region_indices, triangles, apply_guard=True,
        )
        util = eval_utility_metrics(oof_uhat, tr_ureg, tr_ctx, tr_subj)
        ev["utilityOOF"] = util
        cv_results[mode] = strip_private(ev)
        cv_per_subj[mode] = ev["_perSubject"]
        print(
            f"[5-fold CV] {mode}: whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"meanReg={ev['meanRegionRmseMm']:.3f}mm refMAPE={ev['refRatioMapePercent']:.3f}% "
            f"tgtMAPE={ev['targetRatioMapePercent']:.3f}% uSpearman={util['meanSpearman']:.3f} "
            f"uPairAcc={util['pairwiseAcc']:.3f} flips={ev['totalTopologyFlips']} ({time.time()-tm:.1f}s)"
        )

    # Full 232-train -> locked 11-validation evaluation (plus save E3/E7/E8 checkpoints)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    val_results = {"B0": strip_private(b0_va)}
    val_per_subj = {"B0": b0_va["_perSubject"]}
    for mode in ALL_VARIANTS:
        net, fm, fs = train_one(
            mode, tr_X, tr_mesh, tr_target, tr_subj, tr_ctx, tr_ureg, tr_uwhole, tr_umask, tr_instab,
            adj_t, alpha_t, region_labels, seed=BASE_SEED, epochs=28,
        )
        if mode in ("E3", "E7", "E8"):
            torch.save({
                "mode": mode,
                "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                "feat_mean": fm,
                "feat_std": fs,
                "in_features": int(tr_X.shape[-1]),
                "embed_dim": 32,
                "graph_hidden": 48,
                "n_regions": len(REGION_NAMES),
                "region_names": list(REGION_NAMES),
                "triangles": triangles.tolist(),
                "region_alpha": region_alpha.tolist(),
                "seed": BASE_SEED,
            }, CKPT_DIR / f"{mode}.pt")
        d, u = predict_batch(net, va_X, va_mesh, fm, fs, va_instab)
        ev = evaluate_predictions(
            d[va_base_idx], va_mesh[va_base_idx], va_target[va_base_idx],
            va_ref[va_base_idx], region_indices, triangles, apply_guard=True,
        )
        util = eval_utility_metrics(u, va_ureg, va_ctx, va_subj)
        ev["utilityVal"] = util
        val_results[mode] = strip_private(ev)
        val_per_subj[mode] = ev["_perSubject"]
        print(
            f"[Val n=11]  {mode}: whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"meanReg={ev['meanRegionRmseMm']:.3f}mm refMAPE={ev['refRatioMapePercent']:.3f}% "
            f"tgtMAPE={ev['targetRatioMapePercent']:.3f}% uSpearman={util['meanSpearman']:.3f} "
            f"uPairAcc={util['pairwiseAcc']:.3f}"
        )

    # 5-seed stability for finalists E3, E7, E8 on locked validation
    seed_stability = {}
    for mode in ("E3", "E7", "E8"):
        runs = []
        for s in FINALIST_SEEDS:
            net, fm, fs = train_one(
                mode, tr_X, tr_mesh, tr_target, tr_subj, tr_ctx, tr_ureg, tr_uwhole, tr_umask, tr_instab,
                adj_t, alpha_t, region_labels, seed=s, epochs=28,
            )
            d, u = predict_batch(net, va_X, va_mesh, fm, fs, va_instab)
            ev = evaluate_predictions(
                d[va_base_idx], va_mesh[va_base_idx], va_target[va_base_idx],
                va_ref[va_base_idx], region_indices, triangles, apply_guard=True,
            )
            util = eval_utility_metrics(u, va_ureg, va_ctx, va_subj)
            runs.append({
                "seed": int(s),
                "wholeRmseMm": ev["wholeRmseMm"],
                "noseRmseMm": ev["noseRmseMm"],
                "refRatioMapePercent": ev["refRatioMapePercent"],
                "targetRatioMapePercent": ev["targetRatioMapePercent"],
                "utilitySpearman": util["meanSpearman"],
                "utilityPairwiseAcc": util["pairwiseAcc"],
            })
        seed_stability[mode] = {
            "seeds": list(FINALIST_SEEDS),
            "runs": runs,
            "summary": {
                k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))}
                for k in ("wholeRmseMm", "noseRmseMm", "refRatioMapePercent", "targetRatioMapePercent", "utilitySpearman", "utilityPairwiseAcc")
            },
        }
        sm = seed_stability[mode]["summary"]
        print(f"[5-seed]    {mode}: whole={sm['wholeRmseMm']['mean']:.3f}+-{sm['wholeRmseMm']['std']:.3f}mm nose={sm['noseRmseMm']['mean']:.3f}+-{sm['noseRmseMm']['std']:.3f}mm tgtMAPE={sm['targetRatioMapePercent']['mean']:.3f}+-{sm['targetRatioMapePercent']['std']:.3f}%")

    # Paired subject-bootstrap 95% CIs (10,000 resamples)
    def make_comparisons(store: dict):
        pairs = [("E7", "E3"), ("E8", "E3"), ("E8", "B0"), ("E7", "E9"), ("E6", "E3"), ("E5", "E3")]
        out = {}
        for a, b in pairs:
            out[f"{a}_minus_{b}"] = {
                metric: paired_bootstrap_ci(store[a][metric], store[b][metric])
                for metric in ("wholeRmseMm", "noseRmseMm", "meanRegionRmseMm", "refRatioApe", "targetRatioApe")
            }
        return out

    report = {
        "protocol": {
            "description": "Controlled E1-E9 Counterfactual View Supervision ablation on RealDenseFace-Ava256.",
            "device": str(DEVICE),
            "epochs": 28,
            "embedDim": 32,
            "graphHidden": 48,
            "regionNames": list(REGION_NAMES),
            "inferenceInput": "Baseline 5-photo set only; no extra candidates or scan target at inference.",
            "ratioNote": "Both direct scan referenceRatio MAPE (~14.95% B0 val) and mapped-468 targetRatio MAPE (~7.18% B0 val) are reported separately.",
        },
        "fiveFoldCV_n232": cv_results,
        "lockedValidation_n11": val_results,
        "finalistSeedStability_n11": seed_stability,
        "pairedBootstrapCV_n232": make_comparisons(cv_per_subj),
        "pairedBootstrapVal_n11": make_comparisons(val_per_subj),
        "runtimeSeconds": float(time.time() - t0),
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
