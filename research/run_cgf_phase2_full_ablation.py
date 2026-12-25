"""Phase 2: Full CGF-Net Ablation (Stage 1 + Topology-Safe Stage 2 PCA+Biharmonic+LocalGuard).

Compares strictly subject-disjoint on 5-fold CV (n=232) + locked val (n=11, 5-seed finalists):
  - B0:                   Baseline Face Studio 5-view mesh
  - CGF-Stage1-Only:      Stage 1A+1B counterfactual geometric fusion (no Stage 2)
  - CGF-E3-Control:       Stage 1A+1B unsupervised attention + Stage 2 + Local Guard
  - CGF-Full-GlobalGuard: Stage 1A+1B CGF + Stage 2 + OLD Global Scalar Guard (ablation)
  - CGF-Full:             Stage 1A+1B CGF + Stage 2 PCA/Biharmonic + Jacobian Barrier + Local Guard

Also fits BarycentricAnthropometricReadout inside each training fold (3D vertices
detached, 0.000 mm surface penalty) and reports legacy refMAPE, tgtMAPE, AND
mesh-derived barycentric refMAPE separately.

Saves frozen full-train checkpoints to research-data/cgf-checkpoints/ for Phase 3.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from cgf_net import (
    BarycentricAnthropometricReadout,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusion,
    TopologySafePCABiharmonicRefiner,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
)
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DATA,
    DEVICE,
    alar_width_mm,
    build_pairs,
    eval_utility,
    evaluate,
    mesh_ratio,
    paired_boot,
    tip_projection_mm,
    train_stage1,
    whole_rmse_mm,
)
from train_counterfactual_mesh_refiner import topology_guard

OUT_JSON = DATA / "cgf-phase2-full-results.json"
CKPT_DIR = DATA / "cgf-checkpoints"
FINALIST_SEEDS = (20261225, 101, 202, 303, 404)
PCA_MODES = 40


def fit_residual_pca(residuals_cm: np.ndarray, k: int = PCA_MODES) -> tuple[np.ndarray, np.ndarray]:
    """Fit K-mode orthogonal PCA basis on training-fold residuals [N, 468, 3]."""
    R = residuals_cm.reshape(len(residuals_cm), -1).astype(np.float64)
    # Centering is NOT applied so basis captures systematic mean detector bias as mode 0.
    # SVD of R gives right singular vectors V^T and sample std scale per mode.
    _, S, Vt = np.linalg.svd(R, full_matrices=False)
    k_eff = min(k, len(S))
    basis = Vt[:k_eff].T.astype(np.float32)  # [1404, K]
    scales = (S[:k_eff] / np.sqrt(max(len(R) - 1, 1))).astype(np.float32)
    scales = np.maximum(scales, 1e-4)
    return basis, scales


def train_full_pipeline(
    s1_mode: str,
    b_tr: dict,
    c_tr: dict,
    L_cot_t: torch.Tensor,
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    edges_t: torch.Tensor,
    aperture_t: torch.Tensor,
    adj_t: torch.Tensor,
    region_labels: np.ndarray,
    seed: int = BASE_SEED,
    use_stage2: bool = True,
    s2_epochs: int = 120,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Step 1: Train Stage 1 (either S1_E7_CGF or S1_E3_Attn).
    enc, fusion = train_stage1(s1_mode, b_tr, c_tr, L_cot_t, alpha_t, faces_t, adj_t, seed=seed)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)

    with torch.no_grad():
        h_tr, u_tr = enc(t_bX)
        x_aniso_tr, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_tr, alpha_t)
        res_np = (t_btgt - x_aniso_tr).cpu().numpy()

    if not use_stage2:
        return enc, fusion, None, None, None

    # Step 2: Fit K=40 PCA basis strictly on training-fold residuals (G - X_aniso).
    basis_np, scales_np = fit_residual_pca(res_np, k=PCA_MODES)
    refiner = TopologySafePCABiharmonicRefiner(
        pca_basis=torch.from_numpy(basis_np),
        pca_scales=torch.from_numpy(scales_np),
        L_cot=L_cot_t.cpu(),
        aperture_mask=aperture_t.cpu(),
        in_features=b_tr["X"].shape[-1],
        embed_dim=32,
        n_regions=8,
        eta_ref=3.0,
    ).to(DEVICE)

    # Nose-weighted vertex mask (nose vertices get 1.8x weight).
    vw = torch.ones((1, 468, 1), dtype=torch.float32, device=DEVICE)
    vw[0, region_labels == 3, 0] = 1.8  # region 3 = nose

    opt = torch.optim.AdamW(refiner.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s2_epochs)

    n = len(x_aniso_tr)
    reproj_mean = t_bX[:, :, :, 15].abs().mean(dim=(1, 2))  # normalized reproj residual proxy
    refiner.train()
    for _ in range(s2_epochs):
        # Mild phone-degradation augmentation on inputs so Stage 2 stays robust under shift.
        noise_x = 0.015 * torch.randn_like(x_aniso_tr)
        noise_h = 0.05 * torch.randn_like(h_tr)
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, 64):
            ix = perm[s:s + 64]
            xa = x_aniso_tr[ix]
            tg = t_btgt[ix]
            delta, _ = refiner(xa + noise_x[ix], h_tr[ix] + noise_h[ix], u_tr[ix], reproj_mean[ix], use_ood_gate=False)
            pred = xa + delta
            l_rec = (((pred - tg) ** 2) * vw).mean()
            l_topo = jacobian_barrier_loss(pred, xa, faces_t, edges_t, rho_min=0.28, beta=0.04, lambda_edge=0.5)
            # Gentle L2 shrinkage on delta for cross-domain safety.
            l_reg = (delta ** 2).mean()
            loss = l_rec + 0.08 * l_topo + 0.02 * l_reg
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0); opt.step()
        sched.step()

    refiner.eval()
    return enc, fusion, refiner, basis_np, scales_np


@torch.no_grad()
def infer_full_pipeline(
    enc, fusion, refiner, b_eval: dict,
    alpha_t: torch.Tensor, faces_t: torch.Tensor, adj_t: torch.Tensor,
    guard_mode: str = "local",
):
    t_bX = torch.from_numpy(b_eval["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_eval["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_eval["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_eval["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_eval["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_eval["m_loo"]).to(DEVICE)

    h, u_hat = enc(t_bX)
    x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_hat, alpha_t)
    if refiner is not None:
        reproj_mean = t_bX[:, :, :, 15].abs().mean(dim=(1, 2))
        delta_s2, _ = refiner(x_aniso, h, u_hat, reproj_mean, use_ood_gate=False)
        x_raw = x_aniso + delta_s2
    else:
        x_raw = x_aniso

    if guard_mode == "local":
        x_safe, ret, flips = local_jacobian_topology_guard(t_bm, x_raw - t_bm, faces_t, adj_t, min_ratio=0.10, steps=12)
        return x_safe.cpu().numpy(), ret.cpu().numpy(), flips.cpu().numpy(), u_hat.cpu().numpy()
    else:
        # Old global scalar guard ablation
        bm_np = t_bm.cpu().numpy().astype(np.float64)
        xr_np = x_raw.cpu().numpy().astype(np.float64)
        tri_np = faces_t.cpu().numpy()
        out = np.zeros_like(bm_np)
        rets = np.zeros(len(bm_np))
        flips = np.zeros(len(bm_np))
        for i in range(len(bm_np)):
            safe, sc, st = topology_guard(bm_np[i], xr_np[i], tri_np)
            out[i] = safe; rets[i] = sc; flips[i] = st["flips"]
        return out.astype(np.float32), rets, flips, u_hat.cpu().numpy()


def main():
    t0 = time.time()
    print(f"Phase 2 Full CGF-Net Ablation on {DEVICE}")
    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]
    faces_np = d["triangles"]
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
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
        ("CGF-Stage1-Only", "S1_E7_CGF", False, "local"),
        ("CGF-E3-Control", "S1_E3_Attn", True, "local"),
        ("CGF-Full-GlobalGuard", "S1_E7_CGF", True, "global"),
        ("CGF-Full", "S1_E7_CGF", True, "local"),
    )

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(tr_b_all["X"], groups=tr_b_all["subject"]))

    b0_cv = evaluate(tr_b_all["m_full"], tr_b_all["target"], tr_b_all["ref_ratio"], region_indices, region_names)
    b0_va = evaluate(va_b_all["m_full"], va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names)
    cv_res = {"B0": {k: v for k, v in b0_cv.items() if k != "_perSubject"}}
    cv_ps = {"B0": b0_cv["_perSubject"]}
    val_res = {"B0": {k: v for k, v in b0_va.items() if k != "_perSubject"}}
    val_ps = {"B0": b0_va["_perSubject"]}

    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    for name, s1_mode, use_s2, gmode in configs:
        oof_preds = np.zeros_like(tr_b_all["m_full"])
        oof_ret = np.zeros(len(tr_b_all["X"]))
        oof_flips = np.zeros(len(tr_b_all["X"]))
        oof_bary_ape = np.zeros(len(tr_b_all["X"]))

        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_subjs = set(tr_b_all["subject"][tr_bi].tolist())
            te_subjs = set(tr_b_all["subject"][te_bi].tolist())
            assert len(tr_subjs & te_subjs) == 0
            tr_ci = np.flatnonzero(np.isin(tr_c_all["subject"], list(tr_subjs)))

            enc, fusion, refiner, _, _ = train_full_pipeline(
                s1_mode, slice_b("tr", tr_bi), slice_c("tr", tr_ci),
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, adj_t, region_labels,
                seed=BASE_SEED + fi, use_stage2=use_s2,
            )
            xp_tr, _, _, _ = infer_full_pipeline(enc, fusion, refiner, slice_b("tr", tr_bi), alpha_t, faces_t, adj_t, guard_mode=gmode)
            xp_te, rt_te, fl_te, _ = infer_full_pipeline(enc, fusion, refiner, slice_b("tr", te_bi), alpha_t, faces_t, adj_t, guard_mode=gmode)
            oof_preds[te_bi] = xp_te; oof_ret[te_bi] = rt_te; oof_flips[te_bi] = fl_te

            # Detached barycentric anthropometric readout fit on training fold ONLY.
            ro = BarycentricAnthropometricReadout().fit(xp_tr, tr_b_all["ref_ratio"][tr_bi], template, faces_np)
            pr_bary = ro.predict_ratios(xp_te)
            oof_bary_ape[te_bi] = np.abs(pr_bary / tr_b_all["ref_ratio"][te_bi] - 1.0) * 100.0

        ev = evaluate(oof_preds, tr_b_all["target"], tr_b_all["ref_ratio"], region_indices, region_names, oof_ret, oof_flips)
        ev["barycentricRefRatioMapePercent"] = float(oof_bary_ape.mean())
        cv_res[name] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[name] = ev["_perSubject"]
        cv_ps[name]["baryRefApe"] = oof_bary_ape.tolist()
        print(
            f"[CV {name:20s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm "
            f"tipSlope={ev['tipProjSlope']:.3f} alarSlope={ev['alarSlope']:.3f} "
            f"refMAPE={ev['refRatioMapePercent']:.3f}% baryRef={ev['barycentricRefRatioMapePercent']:.3f}% "
            f"tgtMAPE={ev['targetRatioMapePercent']:.3f}% ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}"
        )

        # Full 232-train -> locked n=11 validation + save frozen checkpoints for Phase 3.
        enc, fusion, refiner, basis_np, scales_np = train_full_pipeline(
            s1_mode, tr_b_all, tr_c_all,
            L_cot_t, alpha_t, faces_t, edges_t, aperture_t, adj_t, region_labels,
            seed=BASE_SEED, use_stage2=use_s2,
        )
        xp_tr_full, _, _, _ = infer_full_pipeline(enc, fusion, refiner, tr_b_all, alpha_t, faces_t, adj_t, guard_mode=gmode)
        xp_va, rt_va, fl_va, _ = infer_full_pipeline(enc, fusion, refiner, va_b_all, alpha_t, faces_t, adj_t, guard_mode=gmode)
        ro_full = BarycentricAnthropometricReadout().fit(xp_tr_full, tr_b_all["ref_ratio"], template, faces_np)
        va_bary_ape = np.abs(ro_full.predict_ratios(xp_va) / va_b_all["ref_ratio"] - 1.0) * 100.0

        ev_v = evaluate(xp_va, va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names, rt_va, fl_va)
        ev_v["barycentricRefRatioMapePercent"] = float(va_bary_ape.mean())
        val_res[name] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        val_ps[name] = ev_v["_perSubject"]
        val_ps[name]["baryRefApe"] = va_bary_ape.tolist()
        print(
            f"[VA {name:20s}] whole={ev_v['wholeRmseMm']:.3f}mm nose={ev_v['noseRmseMm']:.3f}mm "
            f"baryRef={ev_v['barycentricRefRatioMapePercent']:.3f}% ret={ev_v['meanDisplacementRetention']:.3f} flips={ev_v['totalTopologyFlips']}"
        )

        if name in ("CGF-Stage1-Only", "CGF-E3-Control", "CGF-Full"):
            ckpt = {
                "name": name,
                "s1_mode": s1_mode,
                "use_stage2": use_s2,
                "in_features": int(tr_b_all["X"].shape[-1]),
                "enc_state": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
                "fusion_state": {k: v.detach().cpu() for k, v in fusion.state_dict().items()},
                "refiner_state": ({k: v.detach().cpu() for k, v in refiner.state_dict().items()} if refiner is not None else None),
                "pca_basis": basis_np,
                "pca_scales": scales_np,
                "bary_readout": ro_full.to_dict(),
                "L_cot": d["L_cot"],
                "adj_1ring": d["adj_1ring"],
                "aperture_mask": d["aperture_mask"],
                "region_alpha": d["region_alpha"],
                "triangles": faces_np,
                "template": template,
            }
            torch.save(ckpt, CKPT_DIR / f"{name}.pt")

    # 5-seed stability for CGF-Full vs CGF-E3-Control on locked val (n=11)
    seed_stab = {}
    for name, s1_mode in (("CGF-E3-Control", "S1_E3_Attn"), ("CGF-Full", "S1_E7_CGF")):
        runs = []
        for s in FINALIST_SEEDS:
            enc, fusion, refiner, _, _ = train_full_pipeline(
                s1_mode, tr_b_all, tr_c_all,
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, adj_t, region_labels,
                seed=s, use_stage2=True,
            )
            xp_va, rt_va, fl_va, _ = infer_full_pipeline(enc, fusion, refiner, va_b_all, alpha_t, faces_t, adj_t, guard_mode="local")
            ev_v = evaluate(xp_va, va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names, rt_va, fl_va)
            runs.append({
                "seed": int(s),
                "wholeRmseMm": ev_v["wholeRmseMm"],
                "noseRmseMm": ev_v["noseRmseMm"],
                "refRatioMapePercent": ev_v["refRatioMapePercent"],
                "targetRatioMapePercent": ev_v["targetRatioMapePercent"],
                "retention": ev_v["meanDisplacementRetention"],
            })
        seed_stab[name] = {
            "runs": runs,
            "summary": {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))} for k in ("wholeRmseMm", "noseRmseMm", "targetRatioMapePercent", "retention")},
        }
        sm = seed_stab[name]["summary"]
        print(f"[5-seed {name}] whole={sm['wholeRmseMm']['mean']:.3f}+-{sm['wholeRmseMm']['std']:.3f}mm nose={sm['noseRmseMm']['mean']:.3f}+-{sm['noseRmseMm']['std']:.3f}mm ret={sm['retention']['mean']:.3f}")

    # Paired subject-bootstrap 95% CIs (10,000 resamples)
    comps = {}
    for a, b in (
        ("CGF-Full", "B0"),
        ("CGF-Full", "CGF-E3-Control"),
        ("CGF-Full", "CGF-Stage1-Only"),
        ("CGF-Full", "CGF-Full-GlobalGuard"),
    ):
        comps[f"{a}_minus_{b}"] = {m: paired_boot(cv_ps[a][m], cv_ps[b][m]) for m in ("whole", "nose", "refApe", "tgtApe")}

    out = {
        "phase": "Phase 2: Full CGF-Net (Stage 1A+1B + Stage 2 PCA/Biharmonic + Jacobian Barrier + Local Guard)",
        "fiveFoldCV_n232": cv_res,
        "lockedValidation_n11": val_res,
        "finalistSeedStability_n11": seed_stab,
        "pairedBootstrapCV_n232": comps,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")
    print("Key delta CGF-Full - CGF-E3-Control:", json.dumps(comps["CGF-Full_minus_CGF-E3-Control"], indent=2))
    print("Key delta CGF-Full - B0:", json.dumps(comps["CGF-Full_minus_B0"], indent=2))


if __name__ == "__main__":
    main()
