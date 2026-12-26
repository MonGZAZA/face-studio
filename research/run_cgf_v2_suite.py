"""CGF-Net v2 Suite: Joint Utility-Anchored Stage 1 + CCC Slope Loss + Trained OOD Gate.

Upgrades over CGF-Net v1:
  1. Jointly unfreezes CounterfactualUtilityEncoder inside Stage 1 with low LR (4e-4)
     and explicit utility-retention regularizer (0.25 * (L_util + 0.5 * L_rank)) so
     signed counterfactual semantics (r_s >= 0.40) are preserved while closing the
     Stage-1 whole-face gap against unconstrained E3 attention.
  2. Adds differentiable CCC + MAE anatomical loss inside Stage 2 to counter
     mean-face shrinkage on nasal tip projection and alar width.
  3. Trains log_gamma_ood explicitly with synthetic_phone_degrade_batch so c_conf
     stays near 1.0 on clean studio captures and smoothly shrinks Stage 2 on noisy
     handheld/OOD captures.

Output:
  - research-data/cgf-v2-results.json
  - research-data/cgf-v2-checkpoints/{CGF-v2-Stage1,CGF-v2-E3-Control,CGF-v2-Full}.pt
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
    anatomical_ccc_and_mae_loss,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    synthetic_phone_degrade_batch,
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
from run_cgf_phase2_full_ablation import PCA_MODES, fit_residual_pca

OUT_JSON = DATA / "cgf-v2-results.json"
CKPT_DIR = DATA / "cgf-v2-checkpoints"
FINALIST_SEEDS = (20261226, 101, 202, 303, 404)


def train_stage1_v2(
    mode: str,
    b_tr: dict,
    c_tr: dict,
    L_cot_t: torch.Tensor,
    alpha_t: torch.Tensor,
    seed: int = BASE_SEED,
    lambda_u: float = 0.25,
):
    """Joint utility-anchored Stage 1 training (unfreezes enc with low LR after pretrain)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    in_feat = b_tr["X"].shape[-1]
    enc = CounterfactualUtilityEncoder(in_features=in_feat, n_regions=8, embed_dim=32).to(DEVICE)
    fusion = DiffAnisoCounterfactualFusion(n_verts=468, n_regions=8, L_cot=L_cot_t.cpu(), use_coalition=True).to(DEVICE)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)

    if mode == "CGF-v2":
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

        # Phase B: JOINTLY unfreeze enc (low LR=4e-4) + fusion (lr=0.04) with utility anchor!
        opt_j = torch.optim.AdamW([
            {"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4},
            {"params": fusion.parameters(), "lr": 0.04, "weight_decay": 0.0},
        ])
        enc.train(); fusion.train()
        for _ in range(90):
            _, u_base = enc(t_bX)
            x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_base, alpha_t)
            loss_rec = ((x_aniso - t_btgt) ** 2).mean()

            # Sampled counterfactual utility + ranking retention batch.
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
            opt_j.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fusion.parameters()), 1.0); opt_j.step()
    else:
        # Unsupervised E3 control
        opt = torch.optim.AdamW(list(enc.parameters()) + list(fusion.parameters()), lr=3e-3, weight_decay=1e-4)
        enc.train(); fusion.train()
        for _ in range(90):
            _, u_hat = enc(t_bX)
            x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_hat, alpha_t)
            loss = ((x_aniso - t_btgt) ** 2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fusion.parameters()), 1.0); opt.step()

    enc.eval(); fusion.eval()
    return enc, fusion


def train_full_v2(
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
    s2_epochs: int = 130,
    lambda_u: float = 0.25,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    enc, fusion = train_stage1_v2(s1_mode, b_tr, c_tr, L_cot_t, alpha_t, seed=seed, lambda_u=lambda_u)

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

    vw = torch.ones((1, 468, 1), dtype=torch.float32, device=DEVICE)
    vw[0, region_labels == 3, 0] = 1.8

    opt = torch.optim.AdamW(refiner.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s2_epochs)
    reproj_base = t_bX[:, :, :, 15].abs().mean(dim=(1, 2))
    n = len(x_aniso_tr)

    refiner.train()
    for _ in range(s2_epochs):
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, 64):
            ix = perm[s:s + 64]
            xa = x_aniso_tr[ix]
            tg = t_btgt[ix]
            xa_aug, h_aug, rep_aug, is_deg = synthetic_phone_degrade_batch(
                xa, h_tr[ix], reproj_base[ix], degrade_frac=0.30
            )
            delta, c_conf = refiner(xa_aug, h_aug, u_tr[ix], rep_aug, use_ood_gate=True)
            pred = xa + delta
            l_rec = (((pred - tg) ** 2) * vw).mean()
            l_topo = jacobian_barrier_loss(pred, xa, faces_t, edges_t, rho_min=0.28, beta=0.04, lambda_edge=0.5)
            l_ccc = anatomical_ccc_and_mae_loss(pred, tg, ccc_weight=0.35)
            # Train OOD gate: stay ~1.0 on clean studio, decay cleanly on synthetic phone noise.
            clean_m = 1.0 - is_deg
            l_ood = (clean_m * (1.0 - c_conf) ** 2 + is_deg * (c_conf - 0.35) ** 2).mean()
            l_reg = (delta ** 2).mean()
            loss = l_rec + 0.08 * l_topo + 0.06 * l_ccc + 0.05 * l_ood + 0.005 * l_reg
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0); opt.step()
        sched.step()

    refiner.eval()
    return enc, fusion, refiner, basis_np, scales_np


@torch.no_grad()
def infer_v2(enc, fusion, refiner, b_eval: dict, alpha_t, faces_t, adj_t, use_ood=True):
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
        delta_s2, c_conf = refiner(x_aniso, h, u_hat, reproj_mean, use_ood_gate=use_ood)
        x_raw = x_aniso + delta_s2
        conf_np = c_conf.cpu().numpy()
    else:
        x_raw = x_aniso
        conf_np = np.ones(len(t_bX))

    x_safe, ret, flips = local_jacobian_topology_guard(t_bm, x_raw - t_bm, faces_t, adj_t, min_ratio=0.10, steps=12)
    return x_safe.cpu().numpy(), ret.cpu().numpy(), flips.cpu().numpy(), conf_np


def main():
    t0 = time.time()
    print(f"CGF-Net v2 Suite on {DEVICE}")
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
        ("CGF-v2-Stage1", "CGF-v2", False),
        ("CGF-v2-E3-Control", "E3", True),
        ("CGF-v2-Full", "CGF-v2", True),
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

            enc, fusion, refiner, _, _ = train_full_v2(
                s1_mode, slice_b("tr", tr_bi), slice_c("tr", tr_ci),
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, adj_t, region_labels,
                seed=BASE_SEED + fi, use_stage2=use_s2,
            )
            xp_tr, _, _, _ = infer_v2(enc, fusion, refiner, slice_b("tr", tr_bi), alpha_t, faces_t, adj_t)
            xp_te, rt_te, fl_te, cf_te = infer_v2(enc, fusion, refiner, slice_b("tr", te_bi), alpha_t, faces_t, adj_t)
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
        enc, fusion, refiner, basis_np, scales_np = train_full_v2(
            s1_mode, tr_b_all, tr_c_all,
            L_cot_t, alpha_t, faces_t, edges_t, aperture_t, adj_t, region_labels,
            seed=BASE_SEED, use_stage2=use_s2,
        )
        xp_tr_full, _, _, _ = infer_v2(enc, fusion, refiner, tr_b_all, alpha_t, faces_t, adj_t)
        xp_va, rt_va, fl_va, cf_va = infer_v2(enc, fusion, refiner, va_b_all, alpha_t, faces_t, adj_t)
        ro_full = BarycentricAnthropometricReadout().fit(xp_tr_full, tr_b_all["ref_ratio"], template, faces_np)
        va_bary = np.abs(ro_full.predict_ratios(xp_va) / va_b_all["ref_ratio"] - 1.0) * 100.0

        ev_v = evaluate(xp_va, va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names, rt_va, fl_va)
        ev_v["barycentricRefRatioMapePercent"] = float(va_bary.mean())
        ev_v["meanOodConf"] = float(cf_va.mean())
        rh_v, ac_v = eval_utility(enc, va_c_all)
        ev_v["utilitySpearman"] = rh_v; ev_v["utilityPairAcc"] = ac_v
        val_res[name] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        print(f"[VA {name:18s}] whole={ev_v['wholeRmseMm']:.3f}mm nose={ev_v['noseRmseMm']:.3f}mm tipSlope={ev_v['tipProjSlope']:.3f} alarSlope={ev_v['alarSlope']:.3f} bary={ev_v['barycentricRefRatioMapePercent']:.3f}% uRs={rh_v:.3f} flips={ev_v['totalTopologyFlips']}")

        torch.save({
            "name": name, "s1_mode": s1_mode, "use_stage2": use_s2,
            "in_features": int(tr_b_all["X"].shape[-1]),
            "enc_state": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
            "fusion_state": {k: v.detach().cpu() for k, v in fusion.state_dict().items()},
            "refiner_state": ({k: v.detach().cpu() for k, v in refiner.state_dict().items()} if refiner is not None else None),
            "pca_basis": basis_np, "pca_scales": scales_np,
            "bary_readout": ro_full.to_dict(),
            "L_cot": d["L_cot"], "adj_1ring": d["adj_1ring"],
            "aperture_mask": d["aperture_mask"], "region_alpha": d["region_alpha"],
            "triangles": faces_np, "template": template,
        }, CKPT_DIR / f"{name}.pt")

    # 5-seed stability on locked n=11 val
    seed_stab = {}
    for name, s1_mode in (("CGF-v2-E3-Control", "E3"), ("CGF-v2-Full", "CGF-v2")):
        runs = []
        for s in FINALIST_SEEDS:
            enc, fusion, refiner, _, _ = train_full_v2(
                s1_mode, tr_b_all, tr_c_all,
                L_cot_t, alpha_t, faces_t, edges_t, aperture_t, adj_t, region_labels,
                seed=s, use_stage2=True,
            )
            xp_va, rt_va, _, _ = infer_v2(enc, fusion, refiner, va_b_all, alpha_t, faces_t, adj_t)
            ev_v = evaluate(xp_va, va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names, rt_va)
            runs.append({"seed": int(s), "wholeRmseMm": ev_v["wholeRmseMm"], "noseRmseMm": ev_v["noseRmseMm"], "tipSlope": ev_v["tipProjSlope"], "alarSlope": ev_v["alarSlope"]})
        seed_stab[name] = {
            "runs": runs,
            "summary": {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))} for k in ("wholeRmseMm", "noseRmseMm", "tipSlope", "alarSlope")},
        }
        sm = seed_stab[name]["summary"]
        print(f"[5-seed {name}] whole={sm['wholeRmseMm']['mean']:.3f}+-{sm['wholeRmseMm']['std']:.3f}mm nose={sm['noseRmseMm']['mean']:.3f}+-{sm['noseRmseMm']['std']:.3f}mm tipSlope={sm['tipSlope']['mean']:.3f} alarSlope={sm['alarSlope']['mean']:.3f}")

    comps = {}
    for a, b in (("CGF-v2-Full", "B0"), ("CGF-v2-Full", "CGF-v2-E3-Control"), ("CGF-v2-Full", "CGF-v2-Stage1")):
        comps[f"{a}_minus_{b}"] = {m: paired_boot(cv_ps[a][m], cv_ps[b][m]) for m in ("whole", "nose", "refApe", "tgtApe")}

    out = {
        "phase": "CGF-Net v2: Joint Utility-Anchored Stage 1 + CCC Slope Loss + Trained OOD Gate",
        "fiveFoldCV_n232": cv_res,
        "lockedValidation_n11": val_res,
        "finalistSeedStability_n11": seed_stab,
        "pairedBootstrapCV_n232": comps,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")
    print("CGF-v2-Full - CGF-v2-E3-Control:", json.dumps(comps["CGF-v2-Full_minus_CGF-v2-E3-Control"], indent=2))
    print("CGF-v2-Full - B0:", json.dumps(comps["CGF-v2-Full_minus_B0"], indent=2))


if __name__ == "__main__":
    main()
