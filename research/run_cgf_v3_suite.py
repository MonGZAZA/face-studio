"""CGF-Net v3 Suite: Stereo-Conditioned Stage 1B + Domain-Decoupled Zero-Mean Stage 2
+ Explicit Parallax Features + PCGrad Pairwise Metric Loss + Post-Hoc Conformal OOD Gate.

Upgrades over CGF-Net v2:
  1. Stereo-conditioned anchor stiffness mu_k(s) = mu0_r * exp(-tau_r * lambda_min_k(s))
     and pure tangent-triangulated reference mesh X^stereo (1e-3 ridge, no x_coal pull).
  2. Domain-decoupled zero-mean Stage 2: decomposes training-only mean offset b_reg into
     b_perp + b_para, fits K=40 PCA strictly on zero-mean centered identity residuals, and
     enforces E_train[delta_id] == 0 so Stage 2 cannot memorize template offsets.
  3. Explicit unnormalized (IPD-scaled) 19-D parallax & metric vector + PCGrad-projected
     pairwise subject-difference SmoothL1 loss (replacing unstable batch CCC loss).
  4. Exact zero-flip iterative 1-ring topology guard + post-hoc conformal OOD gate
     (clean c_conf >= 0.985, synthetic k=2 corruption c_conf <= 0.25).

Outputs:
  - research-data/cgf-v3-results.json
  - artifacts/cgf_v3_checkpoints/{CGF-v3-Stage1,CGF-v3-E3-Control,CGF-v3-Full}.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    BarycentricAnthropometricReadout,
    ConformalOodGate,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV3,
    TopologySafePCABiharmonicRefinerV3,
    compute_parallax_features,
    compute_rigid_epipolar_residual,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    pairwise_metric_loss,
    pcgrad_backward,
)
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DATA,
    DEVICE,
    build_pairs,
    eval_utility,
    evaluate,
    paired_boot,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = DATA / "cgf-v3-results.json"
CKPT_DIR = ROOT / "artifacts" / "cgf_v3_checkpoints"
FINALIST_SEEDS = (20261226, 101, 202, 303, 404)
PCA_MODES = 40


def fit_zero_mean_pca(residuals_centered: np.ndarray, k: int = PCA_MODES) -> tuple[np.ndarray, np.ndarray]:
    """Fit K-mode orthogonal PCA basis strictly on zero-mean centered residuals [N, 468, 3]."""
    R = residuals_centered.reshape(len(residuals_centered), -1).astype(np.float64)
    R = R - R.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(R, full_matrices=False)
    k_eff = min(k, len(S))
    basis = Vt[:k_eff].T.astype(np.float32)  # [1404, K]
    scales = (S[:k_eff] / np.sqrt(max(len(R) - 1, 1))).astype(np.float32)
    scales = np.maximum(scales, 1e-4)
    return basis, scales


def decompose_offset_normal_tangent(
    b_reg: np.ndarray, template: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Decompose mean offset b_reg [468, 3] into normal (b_perp) and FLAME tangent sliding (b_para)."""
    normals = compute_vertex_normals(template.astype(np.float64), faces.astype(np.int64))
    proj = np.sum(b_reg.astype(np.float64) * normals, axis=1, keepdims=True)
    b_perp = proj * normals
    b_para = b_reg.astype(np.float64) - b_perp
    return b_perp.astype(np.float32), b_para.astype(np.float32)


def fit_topology_safe_breg(
    b_reg_raw: np.ndarray,
    x_aniso_tr: torch.Tensor,
    t_bm: torch.Tensor,
    t_btgt: torch.Tensor,
    faces_t: torch.Tensor,
    edges_t: torch.Tensor,
    steps: int = 120,
) -> np.ndarray:
    """Project training-only mean offset b_reg directly via barrier loss relative to m_full."""
    init = torch.from_numpy(b_reg_raw.astype(np.float32)).to(DEVICE)
    b_param = torch.nn.Parameter(init.clone())
    opt = torch.optim.Adam([b_param], lr=0.015)
    for _ in range(steps):
        pred = x_aniso_tr + b_param.unsqueeze(0)
        l_rec = ((pred - t_btgt) ** 2).mean()
        l_topo = jacobian_barrier_loss(pred, t_bm, faces_t, edges_t, rho_min=0.20, beta=0.04, lambda_edge=0.5)
        l_fid = ((b_param - init) ** 2).mean()
        loss = l_rec + 0.08 * l_topo + 0.02 * l_fid
        opt.zero_grad(); loss.backward(); opt.step()
    return b_param.detach().cpu().numpy().astype(np.float32)


def train_stage1_v3(
    mode: str,
    b_tr: dict,
    c_tr: dict,
    L_cot_t: torch.Tensor,
    alpha_t: torch.Tensor,
    seed: int = BASE_SEED,
    lambda_u: float = 0.25,
):
    """Joint utility-anchored Stage 1 with stereo-conditioned Stage 1B stiffness."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    in_feat = b_tr["X"].shape[-1]
    enc = CounterfactualUtilityEncoder(in_features=in_feat, n_regions=8, embed_dim=32).to(DEVICE)
    fusion = DiffAnisoCounterfactualFusionV3(n_verts=468, n_regions=8, L_cot=L_cot_t.cpu(), use_coalition=True).to(DEVICE)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)

    if mode == "CGF-v3":
        t_cX = torch.from_numpy(c_tr["X"]).to(DEVICE)
        t_cu = torch.from_numpy(c_tr["u_reg"]).to(DEVICE)
        t_cm = torch.from_numpy(c_tr["u_mask"]).to(DEVICE)
        pa, pb = build_pairs(c_tr["subject"], c_tr["ctx_idx"], c_tr["u_reg"], max_per_ctx=8, seed=seed)
        t_pa = torch.from_numpy(pa).to(DEVICE)
        t_pb = torch.from_numpy(pb).to(DEVICE)

        # Phase A: Pretrain utility encoder on counterfactual utility + pairwise ranking.
        opt_u = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-4)
        enc.train()
        for _ in range(25):
            perm = torch.randperm(len(t_cX), device=DEVICE)
            for s in range(0, len(t_cX), 256):
                ix = perm[s:s + 256]
                _, u_hat = enc(t_cX[ix])
                mask3 = t_cm[ix].unsqueeze(-1).expand_as(u_hat)
                loss_u = (F.smooth_l1_loss(u_hat, t_cu[ix], reduction="none", beta=0.5) * mask3).sum() / mask3.sum().clamp_min(1.0)
                opt_u.zero_grad(); loss_u.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()
            if len(t_pa) > 0:
                po = torch.randperm(len(t_pa), device=DEVICE)[:1536]
                for s in range(0, len(po), 256):
                    sl = po[s:s + 256]
                    _, ua = enc(t_cX[t_pa[sl]])
                    _, ub = enc(t_cX[t_pb[sl]])
                    dp = ua[:, 4, :] - ub[:, 4, :]
                    dt = t_cu[t_pa[sl], 4, :] - t_cu[t_pb[sl], 4, :]
                    valid = (dt.abs() > 0.05).float()
                    loss_r = (F.softplus(-torch.sign(dt) * dp) * valid).sum() / valid.sum().clamp_min(1.0)
                    opt_u.zero_grad(); (0.5 * loss_r).backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()

        # Phase B: Jointly unfreeze enc (low LR=4e-4) + fusion (lr=0.04) with utility anchor.
        opt_j = torch.optim.AdamW([
            {"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4},
            {"params": fusion.parameters(), "lr": 0.04, "weight_decay": 0.0},
        ])
        enc.train(); fusion.train()
        for _ in range(90):
            _, u_base = enc(t_bX)
            x_aniso, _, _, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_base, alpha_t)
            loss_rec = ((x_aniso - t_btgt) ** 2).mean()

            cx_ix = torch.randint(0, len(t_cX), (256,), device=DEVICE)
            _, u_c = enc(t_cX[cx_ix])
            mask3 = t_cm[cx_ix].unsqueeze(-1).expand_as(u_c)
            loss_u = (F.smooth_l1_loss(u_c, t_cu[cx_ix], reduction="none", beta=0.5) * mask3).sum() / mask3.sum().clamp_min(1.0)

            loss_r = torch.tensor(0.0, device=DEVICE)
            if len(t_pa) > 0:
                ps = torch.randint(0, len(t_pa), (256,), device=DEVICE)
                _, ua = enc(t_cX[t_pa[ps]])
                _, ub = enc(t_cX[t_pb[ps]])
                dp = ua[:, 4, :] - ub[:, 4, :]
                dt = t_cu[t_pa[ps], 4, :] - t_cu[t_pb[ps], 4, :]
                valid = (dt.abs() > 0.05).float()
                loss_r = (F.softplus(-torch.sign(dt) * dp) * valid).sum() / valid.sum().clamp_min(1.0)

            loss = loss_rec + lambda_u * (loss_u + 0.5 * loss_r)
            opt_j.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fusion.parameters()), 1.0)
            opt_j.step()
    else:
        # Unsupervised E3 control using identical Stage 1 architecture.
        opt = torch.optim.AdamW(list(enc.parameters()) + list(fusion.parameters()), lr=3e-3, weight_decay=1e-4)
        enc.train(); fusion.train()
        for _ in range(90):
            _, u_hat = enc(t_bX)
            x_aniso, _, _, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_hat, alpha_t)
            loss = ((x_aniso - t_btgt) ** 2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fusion.parameters()), 1.0)
            opt.step()

    enc.eval(); fusion.eval()
    return enc, fusion


def _fit_posthoc_conformal_ood(
    t_bXv: torch.Tensor,
    t_bd: torch.Tensor,
    x_aniso_tr: torch.Tensor,
    rigid_t: torch.Tensor,
    seed: int = BASE_SEED,
) -> ConformalOodGate:
    """Fit ConformalOodGate post-hoc on training-fold clean vs synthetic k=2 view corruption."""
    with torch.no_grad():
        e_clean = compute_rigid_epipolar_residual(t_bXv, t_bd, x_aniso_tr, rigid_t).cpu().numpy()
        g = torch.Generator(device=t_bXv.device).manual_seed(seed)
        Xv_bad = t_bXv.clone()
        n = Xv_bad.shape[0]
        # Synthetic k=2 corrupted views (same magnitude as RDF-11 stress test: sigma=0.8 cm).
        for i in range(n):
            perm = torch.randperm(Xv_bad.shape[1], generator=g, device=t_bXv.device)[:2]
            noise = torch.randn((2, Xv_bad.shape[2], 3), generator=g, device=t_bXv.device, dtype=t_bXv.dtype) * 0.8
            Xv_bad[i, perm] = Xv_bad[i, perm] + noise
        e_corrupt = compute_rigid_epipolar_residual(Xv_bad, t_bd, x_aniso_tr, rigid_t).cpu().numpy()
    gate = ConformalOodGate().fit(e_clean, e_corrupt, target_corrupt_conf=0.25, min_clean_conf=0.985)
    return gate


def train_full_v3(
    s1_mode: str,
    b_tr: dict,
    c_tr: dict,
    L_cot_t: torch.Tensor,
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    edges_t: torch.Tensor,
    aperture_t: torch.Tensor,
    rigid_t: torch.Tensor,
    region_labels: np.ndarray,
    template: np.ndarray,
    faces_np: np.ndarray,
    seed: int = BASE_SEED,
    use_stage2: bool = True,
    s2_epochs: int = 150,
    lambda_u: float = 0.25,
    w_pair: float = 1.0,
    l_reg_w: float = 0.012,
    l_zm_w: float = 1.0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    enc, fusion = train_stage1_v3(s1_mode, b_tr, c_tr, L_cot_t, alpha_t, seed=seed, lambda_u=lambda_u)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)

    with torch.no_grad():
        h_tr, u_tr = enc(t_bX)
        x_aniso_tr, _, x_stereo_tr, lmin_tr = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_tr, alpha_t)
        res_tr = (t_btgt - x_aniso_tr).cpu().numpy()
        p_tr = compute_parallax_features(x_aniso_tr, x_stereo_tr, lmin_tr, t_bd, alpha_t)

    if not use_stage2:
        return enc, fusion, None, None, None

    # Domain-decoupled, topology-safe mean registration offset + normal/tangent decomposition.
    b_reg_raw = res_tr.mean(axis=0).astype(np.float32)  # [468, 3]
    b_reg_np = fit_topology_safe_breg(b_reg_raw, x_aniso_tr, t_bm, t_btgt, faces_t, edges_t, steps=120)
    b_perp_np, b_para_np = decompose_offset_normal_tangent(b_reg_np, template, faces_np)
    res_centered = res_tr - b_reg_np[None, :, :]
    basis_np, scales_np = fit_zero_mean_pca(res_centered, k=PCA_MODES)

    p_mean = p_tr.mean(dim=0)
    p_std = p_tr.std(dim=0).clamp_min(1e-4)

    refiner = TopologySafePCABiharmonicRefinerV3(
        pca_basis=torch.from_numpy(basis_np),
        pca_scales=torch.from_numpy(scales_np),
        L_cot=L_cot_t.cpu(),
        aperture_mask=aperture_t.cpu(),
        b_reg=torch.from_numpy(b_reg_np),
        b_perp=torch.from_numpy(b_perp_np),
        b_para=torch.from_numpy(b_para_np),
        parallax_mean=p_mean.cpu(),
        parallax_std=p_std.cpu(),
        embed_dim=32,
        n_regions=8,
        parallax_dim=p_tr.shape[-1],
        eta_ref=3.0,
    ).to(DEVICE)

    vw = torch.ones((1, 468, 1), dtype=torch.float32, device=DEVICE)
    vw[0, region_labels == 3, 0] = 1.8

    params = list(refiner.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s2_epochs)
    b_reg_t = refiner.b_reg
    n = len(x_aniso_tr)

    refiner.train()
    for _ in range(s2_epochs):
        noise_x = 0.01 * torch.randn_like(x_aniso_tr)
        noise_h = 0.03 * torch.randn_like(h_tr)
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, 64):
            ix = perm[s:s + 64]
            xa = x_aniso_tr[ix]
            tg = t_btgt[ix]
            delta_id = refiner.forward_raw_id(xa + noise_x[ix], h_tr[ix] + noise_h[ix], u_tr[ix], p_tr[ix])
            pred = xa + b_reg_t + delta_id
            l_rec = (((pred - tg) ** 2) * vw).mean()
            l_topo = jacobian_barrier_loss(pred, t_bm[ix], faces_t, edges_t, rho_min=0.22, beta=0.04, lambda_edge=0.5)
            l_zm = (delta_id.mean(dim=0) ** 2).mean()
            l_reg = (delta_id ** 2).mean()
            loss_surf = l_rec + 0.08 * l_topo + l_zm_w * l_zm + l_reg_w * l_reg
            loss_pair = w_pair * pairwise_metric_loss(pred, tg, beta=0.05)

            opt.zero_grad()
            pcgrad_backward(loss_surf, loss_pair, params)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        sched.step()

    refiner.eval()
    with torch.no_grad():
        raw_id_tr = refiner.forward_raw_id(x_aniso_tr, h_tr, u_tr, p_tr)
        refiner.delta_id_mean.copy_(raw_id_tr.mean(dim=0, keepdim=True))

    ood_gate = _fit_posthoc_conformal_ood(t_bXv, t_bd, x_aniso_tr, rigid_t, seed=seed)
    refiner.set_ood_gate(ood_gate)
    return enc, fusion, refiner, basis_np, scales_np


@torch.no_grad()
def infer_v3(
    enc,
    fusion,
    refiner,
    b_eval: dict,
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    rigid_t: torch.Tensor,
    domain: str = "rdf",
    eta_perp: float = 0.0,
    use_ood: bool = True,
):
    t_bX = torch.from_numpy(b_eval["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_eval["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_eval["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_eval["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_eval["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_eval["m_loo"]).to(DEVICE)

    h, u_hat = enc(t_bX)
    x_aniso, _, x_stereo, lmin = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_hat, alpha_t)
    if refiner is not None:
        p = compute_parallax_features(x_aniso, x_stereo, lmin, t_bd, alpha_t)
        e_rig = compute_rigid_epipolar_residual(t_bXv, t_bd, x_aniso, rigid_t)
        delta_s2, _, c_conf = refiner(x_aniso, h, u_hat, p, e_rig, domain=domain, eta_perp=eta_perp, use_ood_gate=use_ood)
        x_raw = x_aniso + delta_s2
        conf_np = c_conf.cpu().numpy()
    else:
        x_raw = x_aniso
        conf_np = np.ones(len(t_bX))

    x_safe, ret, flips = local_jacobian_topology_guard(t_bm, x_raw - t_bm, faces_t, adj_t, min_ratio=0.10, steps=12)
    assert int(flips.sum().item()) == 0, f"Exact zero-flip invariant violated: {int(flips.sum().item())}"
    return x_safe.cpu().numpy(), ret.cpu().numpy(), flips.cpu().numpy(), conf_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-pair", type=float, default=1.0)
    ap.add_argument("--s2-epochs", type=int, default=150)
    ap.add_argument("--l-reg", type=float, default=0.012)
    ap.add_argument("--lambda-u", type=float, default=0.25)
    args = ap.parse_args()

    t0 = time.time()
    print(f"CGF-Net v3 Suite on {DEVICE} (w_pair={args.w_pair}, s2_epochs={args.s2_epochs}, l_reg={args.l_reg})")
    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]
    faces_np = d["triangles"]
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"]
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]

    def slice_b(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def slice_c(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b_all = slice_b("tr"); va_b_all = slice_b("va")
    tr_c_all = slice_c("tr"); va_c_all = slice_c("va")

    configs = (
        ("CGF-v3-Stage1", "CGF-v3", False),
        ("CGF-v3-E3-Control", "E3", True),
        ("CGF-v3-Full", "CGF-v3", True),
    )

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(tr_b_all["X"], groups=tr_b_all["subject"]))

    b0_cv = evaluate(tr_b_all["m_full"], tr_b_all["target"], tr_b_all["ref_ratio"], region_indices, region_names)
    b0_va = evaluate(va_b_all["m_full"], va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names)
    cv_res = {"B0": {k: v for k, v in b0_cv.items() if k != "_perSubject"}}
    cv_ps = {"B0": b0_cv["_perSubject"]}
    val_res = {"B0": {k: v for k, v in b0_va.items() if k != "_perSubject"}}

    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    for name, s1_mode, use_s2 in configs:
        oof_preds = np.zeros_like(tr_b_all["m_full"])
        oof_ret = np.zeros(len(tr_b_all["X"]))
        oof_flips = np.zeros(len(tr_b_all["X"]))
        oof_bary = np.zeros(len(tr_b_all["X"]))
        oof_conf = np.zeros(len(tr_b_all["X"]))
        rhos, accs = [], []

        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_subjs = set(tr_b_all["subject"][tr_bi].tolist())
            te_subjs = set(tr_b_all["subject"][te_bi].tolist())
            assert len(tr_subjs & te_subjs) == 0
            tr_ci = np.flatnonzero(np.isin(tr_c_all["subject"], list(tr_subjs)))
            te_ci = np.flatnonzero(np.isin(tr_c_all["subject"], list(te_subjs)))

            enc, fusion, refiner, _, _ = train_full_v3(
                s1_mode, slice_b("tr", tr_bi), slice_c("tr", tr_ci),
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
                seed=BASE_SEED + fi, use_stage2=use_s2, s2_epochs=args.s2_epochs,
                lambda_u=args.lambda_u, w_pair=args.w_pair, l_reg_w=args.l_reg,
            )
            xp_tr, _, _, _ = infer_v3(enc, fusion, refiner, slice_b("tr", tr_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            xp_te, rt_te, fl_te, cf_te = infer_v3(enc, fusion, refiner, slice_b("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            oof_preds[te_bi] = xp_te; oof_ret[te_bi] = rt_te; oof_flips[te_bi] = fl_te; oof_conf[te_bi] = cf_te

            ro = BarycentricAnthropometricReadout().fit(xp_tr, tr_b_all["ref_ratio"][tr_bi], template, faces_np)
            oof_bary[te_bi] = np.abs(ro.predict_ratios(xp_te) / tr_b_all["ref_ratio"][te_bi] - 1.0) * 100.0
            rh, ac = eval_utility(enc, slice_c("tr", te_ci))
            rhos.append(rh); accs.append(ac)

        ev = evaluate(oof_preds, tr_b_all["target"], tr_b_all["ref_ratio"], region_indices, region_names, oof_ret, oof_flips)
        ev["barycentricRefRatioMapePercent"] = float(oof_bary.mean())
        ev["utilitySpearman"] = float(np.mean(rhos))
        ev["utilityPairAcc"] = float(np.mean(accs))
        ev["meanOodConf"] = float(oof_conf.mean())
        cv_res[name] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[name] = ev["_perSubject"]
        cv_ps[name]["baryRefApe"] = oof_bary.tolist()
        print(
            f"[CV {name:18s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"tipSlope={ev['tipProjSlope']:.3f} alarSlope={ev['alarSlope']:.3f} "
            f"ref={ev['refRatioMapePercent']:.3f}% bary={ev['barycentricRefRatioMapePercent']:.3f}% "
            f"tgt={ev['targetRatioMapePercent']:.3f}% uRs={ev['utilitySpearman']:.3f} "
            f"conf={ev['meanOodConf']:.3f} ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}"
        )

        # Full 232-train -> locked n=11 validation + save frozen checkpoint
        enc, fusion, refiner, basis_np, scales_np = train_full_v3(
            s1_mode, tr_b_all, tr_c_all,
            L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
            seed=BASE_SEED, use_stage2=use_s2, s2_epochs=args.s2_epochs,
            lambda_u=args.lambda_u, w_pair=args.w_pair, l_reg_w=args.l_reg,
        )
        xp_tr_full, _, _, _ = infer_v3(enc, fusion, refiner, tr_b_all, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        xp_va, rt_va, fl_va, cf_va = infer_v3(enc, fusion, refiner, va_b_all, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        ro_full = BarycentricAnthropometricReadout().fit(xp_tr_full, tr_b_all["ref_ratio"], template, faces_np)
        va_bary = np.abs(ro_full.predict_ratios(xp_va) / va_b_all["ref_ratio"] - 1.0) * 100.0

        ev_v = evaluate(xp_va, va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names, rt_va, fl_va)
        ev_v["barycentricRefRatioMapePercent"] = float(va_bary.mean())
        ev_v["meanOodConf"] = float(cf_va.mean())
        rh_v, ac_v = eval_utility(enc, va_c_all)
        ev_v["utilitySpearman"] = rh_v; ev_v["utilityPairAcc"] = ac_v
        val_res[name] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        print(
            f"[VA {name:18s}] whole={ev_v['wholeRmseMm']:.3f}mm nose={ev_v['noseRmseMm']:.3f}mm "
            f"tipSlope={ev_v['tipProjSlope']:.3f} alarSlope={ev_v['alarSlope']:.3f} "
            f"bary={ev_v['barycentricRefRatioMapePercent']:.3f}% conf={ev_v['meanOodConf']:.3f} "
            f"uRs={rh_v:.3f} flips={ev_v['totalTopologyFlips']}"
        )

        ckpt_path = CKPT_DIR / f"{name}.pt"
        torch.save({
            "format": "cgf-net-v3",
            "name": name, "s1_mode": s1_mode, "use_stage2": use_s2,
            "in_features": int(tr_b_all["X"].shape[-1]),
            "parallax_dim": 19,
            "enc_state": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
            "fusion_state": {k: v.detach().cpu() for k, v in fusion.state_dict().items()},
            "refiner_state": ({k: v.detach().cpu() for k, v in refiner.state_dict().items()} if refiner is not None else None),
            "pca_basis": basis_np, "pca_scales": scales_np,
            "bary_readout": ro_full.to_dict(),
            "L_cot": d["L_cot"], "adj_1ring": d["adj_1ring"],
            "aperture_mask": d["aperture_mask"], "region_alpha": d["region_alpha"],
            "rigid_idx": RIGID_UPPER_FACE,
            "triangles": faces_np, "template": template,
            "hyperparams": {"w_pair": args.w_pair, "s2_epochs": args.s2_epochs, "l_reg": args.l_reg, "lambda_u": args.lambda_u},
        }, ckpt_path)

    # 5-seed stability on locked n=11 val
    seed_stab = {}
    for name, s1_mode in (("CGF-v3-E3-Control", "E3"), ("CGF-v3-Full", "CGF-v3")):
        runs = []
        for s in FINALIST_SEEDS:
            enc, fusion, refiner, _, _ = train_full_v3(
                s1_mode, tr_b_all, tr_c_all,
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
                seed=s, use_stage2=True, s2_epochs=args.s2_epochs,
                lambda_u=args.lambda_u, w_pair=args.w_pair, l_reg_w=args.l_reg,
            )
            xp_va, rt_va, fl_va, cf_va = infer_v3(enc, fusion, refiner, va_b_all, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            ev_v = evaluate(xp_va, va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names, rt_va, fl_va)
            runs.append({
                "seed": int(s),
                "wholeRmseMm": ev_v["wholeRmseMm"],
                "noseRmseMm": ev_v["noseRmseMm"],
                "tipSlope": ev_v["tipProjSlope"],
                "alarSlope": ev_v["alarSlope"],
                "meanOodConf": float(cf_va.mean()),
                "flips": int(ev_v["totalTopologyFlips"]),
            })
        seed_stab[name] = {
            "runs": runs,
            "summary": {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))} for k in ("wholeRmseMm", "noseRmseMm", "tipSlope", "alarSlope", "meanOodConf")},
        }
        sm = seed_stab[name]["summary"]
        print(
            f"[5-seed {name}] whole={sm['wholeRmseMm']['mean']:.3f}+-{sm['wholeRmseMm']['std']:.3f}mm "
            f"nose={sm['noseRmseMm']['mean']:.3f}+-{sm['noseRmseMm']['std']:.3f}mm "
            f"tipSlope={sm['tipSlope']['mean']:.3f} alarSlope={sm['alarSlope']['mean']:.3f} "
            f"conf={sm['meanOodConf']['mean']:.3f}"
        )

    comps = {}
    for a, b in (("CGF-v3-Full", "B0"), ("CGF-v3-Full", "CGF-v3-E3-Control"), ("CGF-v3-Full", "CGF-v3-Stage1")):
        comps[f"{a}_minus_{b}"] = {m: paired_boot(cv_ps[a][m], cv_ps[b][m]) for m in ("whole", "nose", "refApe", "tgtApe")}

    out = {
        "phase": "CGF-Net v3: Stereo-Conditioned Stage 1B + Domain-Decoupled Zero-Mean Stage 2 + Parallax + PCGrad + Conformal OOD",
        "hyperparams": {"w_pair": args.w_pair, "s2_epochs": args.s2_epochs, "l_reg": args.l_reg, "lambda_u": args.lambda_u},
        "fiveFoldCV_n232": cv_res,
        "lockedValidation_n11": val_res,
        "finalistSeedStability_n11": seed_stab,
        "pairedBootstrapCV_n232": comps,
        "checkpointDir": str(CKPT_DIR.relative_to(ROOT)).replace("\\", "/"),
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")
    print("CGF-v3-Full - CGF-v3-E3-Control:", json.dumps(comps["CGF-v3-Full_minus_CGF-v3-E3-Control"], indent=2))
    print("CGF-v3-Full - B0:", json.dumps(comps["CGF-v3-Full_minus_B0"], indent=2))


if __name__ == "__main__":
    main()
