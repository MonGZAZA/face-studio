"""Phase 2 & 3: Fiber-Bundle Manifold Decomposition + Jackknife Epistemic Gate
+ Morphometric-Nullspace Projection Pareto Sweep (strictly on RDF-232 CV & RDF-11 Val).

Sweeps structural variance weight lambda_struct in {0.0, 0.15, 0.30, 0.50, 0.75}
to verify tipProjSlope >= 0.70 and alarSlope >= 0.80 with < 0.03 mm whole-face RMSE impact.
Zero external peeking for model selection.

Output: artifacts/v4_campaign/phase_3_pareto.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE
from cgf_net import (
    BarycentricAnthropometricReadout,
    CGFNetV4Refiner,
    ConformalOodGate,
    anatomical_metrics_batch,
    build_fiber_bundle_masks,
    compute_face_scale_features,
    compute_measurement_jacobian,
    compute_parallax_features,
    compute_rigid_epipolar_residual,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    pairwise_metric_loss,
    project_to_phys_np,
)
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DATA,
    DEVICE,
    eval_utility,
    evaluate,
)
from run_cgf_v4_phase1_stage1 import train_s1

OUT_DIR = ROOT / "artifacts" / "v4_campaign"
OUT_JSON = OUT_DIR / "phase_3_pareto.json"


def fit_zero_mean_pca_k(res: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    R = res.reshape(len(res), -1).astype(np.float64)
    R = R - R.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(R, full_matrices=False)
    ke = min(k, len(S))
    basis = Vt[:ke].T.astype(np.float32)
    scales = np.maximum((S[:ke] / np.sqrt(max(len(R) - 1, 1))).astype(np.float32), 1e-4)
    return basis, scales


def fit_barrier_safe_b0_and_affine(
    x_s1_tr: torch.Tensor,
    t_bm: torch.Tensor,
    t_btgt: torch.Tensor,
    faces_t: torch.Tensor,
    edges_t: torch.Tensor,
    ridge: float = 50.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit barrier-safe b0 [468, 3] and ridge-regularized affine scale-gauge slopes B_aff [4, 468, 3]."""
    res_np = (t_btgt - x_s1_tr).detach().cpu().numpy()
    b0_raw = res_np.mean(axis=0).astype(np.float32)
    init = torch.from_numpy(b0_raw).to(DEVICE)
    b_param = torch.nn.Parameter(init.clone())
    opt = torch.optim.Adam([b_param], lr=0.015)
    for _ in range(100):
        pred = x_s1_tr + b_param.unsqueeze(0)
        l_rec = ((pred - t_btgt) ** 2).mean()
        l_topo = jacobian_barrier_loss(pred, t_bm, faces_t, edges_t, rho_min=0.20, beta=0.04, lambda_edge=0.5)
        l_fid = ((b_param - init) ** 2).mean()
        loss = l_rec + 0.08 * l_topo + 0.02 * l_fid
        opt.zero_grad(); loss.backward(); opt.step()
    b0_safe = b_param.detach().cpu().numpy().astype(np.float32)

    # Ridge-fit affine scale/aspect modulation B_aff [4, 468, 3] on zero-mean centered residuals
    with torch.no_grad():
        sc = compute_face_scale_features(x_s1_tr).cpu().numpy().astype(np.float64)
    sc_mean = sc.mean(axis=0)
    sc_std = np.maximum(sc.std(axis=0), 1e-4)
    A = (sc - sc_mean) / sc_std  # [N, 4]
    Y = (res_np - b0_safe[None]).reshape(len(res_np), -1).astype(np.float64)  # [N, 1404]
    W = np.linalg.solve(A.T @ A + ridge * np.eye(4), A.T @ Y)  # [4, 1404]
    B_aff = W.reshape(4, 468, 3).astype(np.float32)
    return b0_safe, B_aff, sc_mean.astype(np.float32), sc_std.astype(np.float32)


def fit_posthoc_conformal_ood(
    t_bXv: torch.Tensor,
    t_bd: torch.Tensor,
    x_s1_tr: torch.Tensor,
    rigid_t: torch.Tensor,
    seed: int = BASE_SEED,
) -> ConformalOodGate:
    with torch.no_grad():
        e_clean = compute_rigid_epipolar_residual(t_bXv, t_bd, x_s1_tr, rigid_t).cpu().numpy()
        g = torch.Generator(device=t_bXv.device).manual_seed(seed)
        Xv_bad = t_bXv.clone()
        for i in range(Xv_bad.shape[0]):
            perm = torch.randperm(Xv_bad.shape[1], generator=g, device=t_bXv.device)[:2]
            noise = torch.randn((2, Xv_bad.shape[2], 3), generator=g, device=t_bXv.device, dtype=t_bXv.dtype) * 0.8
            Xv_bad[i, perm] = Xv_bad[i, perm] + noise
        e_corrupt = compute_rigid_epipolar_residual(Xv_bad, t_bd, x_s1_tr, rigid_t).cpu().numpy()
    return ConformalOodGate().fit(e_clean, e_corrupt, target_corrupt_conf=0.25, min_clean_conf=0.985)


def train_v4_pipeline(
    s1_kind: str,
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
    lambda_struct: float = 0.30,
    use_fiber_bundle: bool = True,
    use_nullspace: bool = True,
    use_epistemic_gate: bool = True,
    use_stage2: bool = True,
    s2_epochs: int = 140,
    pre_s1: tuple | None = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if pre_s1 is not None:
        enc, fusion = pre_s1
    else:
        enc, fusion = train_s1(s1_kind, b_tr, c_tr, L_cot_t, alpha_t, seed=seed)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)

    with torch.no_grad():
        h_tr, u_tr = enc(t_bX)
        x_s1_tr, _, x_st_tr, lmin_tr, uc_tr, sj_tr = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_tr, alpha_t)
        p_tr = compute_parallax_features(x_s1_tr, x_st_tr, lmin_tr, t_bd, alpha_t)
        m_s1_tr = anatomical_metrics_batch(x_s1_tr)
        m_tg_tr = anatomical_metrics_batch(t_btgt)
        dm_target_tr = m_tg_tr - m_s1_tr

    if not use_stage2:
        return enc, fusion, None

    ridge_mask, sheet_mask, normals_np = build_fiber_bundle_masks(region_labels, template, faces_np)
    b0_np, B_aff_np, sc_mean_np, sc_std_np = fit_barrier_safe_b0_and_affine(x_s1_tr, t_bm, t_btgt, faces_t, edges_t)

    # Zero-mean residuals after removing barrier-safe affine sheet-gauge offset
    with torch.no_grad():
        a_sc = (compute_face_scale_features(x_s1_tr) - torch.from_numpy(sc_mean_np).to(DEVICE)) / torch.from_numpy(sc_std_np).to(DEVICE)
        b_aff_tr = torch.from_numpy(b0_np).to(DEVICE).unsqueeze(0) + torch.einsum("bf,fvc->bvc", a_sc, torch.from_numpy(B_aff_np).to(DEVICE))
        res_zm = (t_btgt - x_s1_tr - b_aff_tr).cpu().numpy()
        # Compute morphometric target residual RELATIVE TO x_s1_tr + b_aff_tr (no double-counting!)
        m_base_tr = anatomical_metrics_batch(x_s1_tr + b_aff_tr)
        dm_target_tr = m_tg_tr - m_base_tr

    if use_fiber_bundle:
        res_phys = project_to_phys_np(res_zm, normals_np, ridge_mask)
        res_gauge = res_zm - res_phys
        bp_np, sp_np = fit_zero_mean_pca_k(res_phys, k=32)
        bg_np, sg_np = fit_zero_mean_pca_k(res_gauge, k=16)
    else:
        bp_np, sp_np = fit_zero_mean_pca_k(res_zm, k=40)
        bg_np, sg_np = fit_zero_mean_pca_k(res_zm * 0.0, k=8)

    refiner = CGFNetV4Refiner(
        phys_pca_basis=torch.from_numpy(bp_np),
        phys_pca_scales=torch.from_numpy(sp_np),
        gauge_pca_basis=torch.from_numpy(bg_np),
        gauge_pca_scales=torch.from_numpy(sg_np),
        L_cot=L_cot_t.cpu(),
        aperture_mask=aperture_t.cpu(),
        vertex_normals=torch.from_numpy(normals_np),
        ridge_mask=torch.from_numpy(ridge_mask),
        b0=torch.from_numpy(b0_np),
        B_aff=torch.from_numpy(B_aff_np),
        scale_mean=torch.from_numpy(sc_mean_np),
        scale_std=torch.from_numpy(sc_std_np),
        parallax_mean=p_tr.mean(dim=0).cpu(),
        parallax_std=p_tr.std(dim=0).clamp_min(1e-4).cpu(),
        use_fiber_bundle=use_fiber_bundle,
        use_nullspace=use_nullspace,
        use_epistemic_gate=use_epistemic_gate,
    ).to(DEVICE)

    vw = torch.ones((1, 468, 1), dtype=torch.float32, device=DEVICE)
    vw[0, region_labels == 3, 0] = 1.8

    opt = torch.optim.AdamW(refiner.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s2_epochs)
    n = len(x_s1_tr)

    refiner.train()
    for _ in range(s2_epochs):
        noise_x = 0.01 * torch.randn_like(x_s1_tr)
        noise_h = 0.03 * torch.randn_like(h_tr)
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, 64):
            ix = perm[s:s + 64]
            xs1 = x_s1_tr[ix]
            tg = t_btgt[ix]
            d_tot, d_phys, dm_hat, _ = refiner(
                xs1 + noise_x[ix], h_tr[ix] + noise_h[ix], u_tr[ix], p_tr[ix], uc_tr[ix], sj_tr[ix],
                domain="rdf", use_ood_gate=False, apply_centering=False,
            )
            pred = xs1 + d_tot
            l_rec = (((pred - tg) ** 2) * vw).mean()
            l_topo = jacobian_barrier_loss(pred, t_bm[ix], faces_t, edges_t, rho_min=0.22, beta=0.04, lambda_edge=0.5)
            l_zm = (d_phys.mean(dim=0) ** 2).mean()
            l_reg = (d_phys ** 2).mean()

            if use_nullspace:
                dm_t = dm_target_tr[ix]
                l_m_huber = F.smooth_l1_loss(dm_hat, dm_t, beta=0.08)
                # Pairwise difference Huber on predicted vs target total metrics
                m_hat = m_base_tr[ix] + dm_hat
                m_tg = m_tg_tr[ix]
                ii, jj = torch.triu_indices(len(ix), len(ix), offset=1, device=DEVICE)
                l_m_pair = F.smooth_l1_loss(m_hat[ii] - m_hat[jj], m_tg[ii] - m_tg[jj], beta=0.08)
                # Structural std matching (counters regression-to-mean slope attenuation!)
                std_hat = m_hat.std(dim=0)
                std_tg = m_tg.std(dim=0)
                l_m_std = F.smooth_l1_loss(std_hat, std_tg, beta=0.05)
                l_meas = l_m_huber + 0.5 * l_m_pair + lambda_struct * l_m_std
                loss = l_rec + 0.08 * l_topo + 0.8 * l_zm + 0.008 * l_reg + 0.8 * l_meas
            else:
                # PCGrad ablation (A4)
                l_pair = 0.6 * pairwise_metric_loss(pred, tg, beta=0.05)
                loss = l_rec + 0.08 * l_topo + 0.8 * l_zm + 0.008 * l_reg + l_pair

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            opt.step()
        sched.step()

    refiner.eval()
    with torch.no_grad():
        d_raw_tr, _, dg_tr, _ = refiner.forward_parts(x_s1_tr, h_tr, u_tr, p_tr, uc_tr, sj_tr, apply_centering=False)
        # Re-center raw zero-mean heads strictly on training fold.
        refiner.delta_phys_mean.copy_(d_raw_tr.mean(dim=0, keepdim=True))
        refiner.delta_gauge_mean.copy_(dg_tr.mean(dim=0, keepdim=True))

    gate = fit_posthoc_conformal_ood(t_bXv, t_bd, x_s1_tr, rigid_t, seed=seed)
    refiner.set_ood_gate(gate)
    return enc, fusion, refiner


@torch.no_grad()
def infer_v4(enc, fusion, refiner, b_eval, alpha_t, faces_t, adj_t, rigid_t, domain="rdf", use_ood=True):
    t_bX = torch.from_numpy(b_eval["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_eval["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_eval["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_eval["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_eval["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_eval["m_loo"]).to(DEVICE)
    h, u = enc(t_bX)
    x_s1, _, x_st, lmin, uc, sj = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u, alpha_t)
    if refiner is not None:
        p = compute_parallax_features(x_s1, x_st, lmin, t_bd, alpha_t)
        er = compute_rigid_epipolar_residual(t_bXv, t_bd, x_s1, rigid_t)
        dt, _, _, cf = refiner(x_s1, h, u, p, uc, sj, er, domain=domain, use_ood_gate=use_ood)
        x_raw = x_s1 + dt
        conf_np = cf.cpu().numpy()
    else:
        x_raw = x_s1
        conf_np = np.ones(len(t_bX))
    x_safe, ret, flips = local_jacobian_topology_guard(t_bm, x_raw - t_bm, faces_t, adj_t, min_ratio=0.10, steps=12)
    assert int(flips.sum().item()) == 0
    return x_safe.cpu().numpy(), ret.cpu().numpy(), flips.cpu().numpy(), conf_np


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]
    faces_np = d["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]

    def slice_b(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def slice_c(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = slice_b("tr"); va_b = slice_b("va")
    tr_c = slice_c("tr"); va_c = slice_c("va")
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(tr_b["X"], groups=tr_b["subject"]))

    # Pre-train Stage 1 once per fold so the 5-point Pareto sweep isolates Stage 2 cleanly.
    fold_s1 = []
    for fi, (tr_bi, te_bi) in enumerate(folds):
        tr_subjs = set(tr_b["subject"][tr_bi].tolist())
        tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_subjs)))
        fold_s1.append(train_s1("v4-Stage1-Rational", slice_b("tr", tr_bi), slice_c("tr", tr_ci), L_cot_t, alpha_t, seed=BASE_SEED + fi))
    full_s1 = train_s1("v4-Stage1-Rational", tr_b, tr_c, L_cot_t, alpha_t, seed=BASE_SEED)

    lambdas = (0.0, 0.15, 0.30, 0.50, 0.75)
    sweep = {}
    for ls in lambdas:
        oof = np.zeros_like(tr_b["m_full"])
        oof_ret = np.zeros(len(tr_b["X"]))
        oof_fl = np.zeros(len(tr_b["X"]))
        oof_cf = np.zeros(len(tr_b["X"]))
        oof_bary = np.zeros(len(tr_b["X"]))
        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_subjs = set(tr_b["subject"][tr_bi].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_subjs)))
            enc, fus, ref = train_v4_pipeline(
                "v4-Stage1-Rational", slice_b("tr", tr_bi), slice_c("tr", tr_ci),
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
                seed=BASE_SEED + fi, lambda_struct=ls, pre_s1=fold_s1[fi],
            )
            xp_tr, _, _, _ = infer_v4(enc, fus, ref, slice_b("tr", tr_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            xp_te, rt, fl, cf = infer_v4(enc, fus, ref, slice_b("tr", te_bi), alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
            oof[te_bi] = xp_te; oof_ret[te_bi] = rt; oof_fl[te_bi] = fl; oof_cf[te_bi] = cf
            ro = BarycentricAnthropometricReadout().fit(xp_tr, tr_b["ref_ratio"][tr_bi], template, faces_np)
            oof_bary[te_bi] = np.abs(ro.predict_ratios(xp_te) / tr_b["ref_ratio"][te_bi] - 1.0) * 100.0
        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_ret, oof_fl)
        ev["baryRefMape"] = float(oof_bary.mean())
        ev["meanOodConf"] = float(oof_cf.mean())

        enc, fus, ref = train_v4_pipeline(
            "v4-Stage1-Rational", tr_b, tr_c,
            L_cot_t, alpha_t, faces_t, edges_t, aperture_t, rigid_t, region_labels, template, faces_np,
            seed=BASE_SEED, lambda_struct=ls, pre_s1=full_s1,
        )
        xp_va, rt_va, fl_va, cf_va = infer_v4(enc, fus, ref, va_b, alpha_t, faces_t, adj_t, rigid_t, domain="rdf")
        ev_v = evaluate(xp_va, va_b["target"], va_b["ref_ratio"], region_indices, region_names, rt_va, fl_va)

        sweep[str(ls)] = {
            "cv": {k: v for k, v in ev.items() if k != "_perSubject"},
            "val": {k: v for k, v in ev_v.items() if k != "_perSubject"},
        }
        print(
            f"[Pareto ls={ls:.2f}] CV whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"tipSlope={ev['tipProjSlope']:.3f} alarSlope={ev['alarSlope']:.3f} "
            f"ref={ev['refRatioMapePercent']:.3f}% bary={ev['baryRefMape']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% "
            f"conf={ev['meanOodConf']:.3f} ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}"
        )

    out = {
        "phase": "Phase 3 — Exact Biharmonic Morphometric-Nullspace Pareto Sweep",
        "lambdas": list(lambdas),
        "sweep": sweep,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
