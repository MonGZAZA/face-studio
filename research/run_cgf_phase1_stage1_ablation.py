"""Phase 1: Isolate Stage 1 Geometric Utility Injection (Stage 2 refiner OFF).

Compares on 5-fold subject-disjoint CV (n=232) + locked val (n=11):
  - B0:              Baseline Face Studio 5-view mesh
  - S1_Uniform:      Fixed uniform weights inside Stage 1B (no LOO rejection)
  - S1_E3_Attn:      Stage 1A+1B with unsupervised utility logits (recon loss only)
  - S1_E7_CGF:       Stage 1A+1B with counterfactual signed utility + pairwise ranking
  - S1_E9_Shuffled:  Identical to S1_E7_CGF with shuffled utility labels

Go/No-Go gate from blueprint:
  - Stage-1 CGF beats B0 by >= 0.75 mm (whole-face RMSE)
  - Stage-1 CGF beats S1_E3_Attn by >= 0.18 mm (95% CI strictly < 0)
  - Nose tip projection regression slope rises substantially vs B0
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import linregress, pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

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
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusion,
    local_jacobian_topology_guard,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
CACHE_PATH = DATA / "cgf-geometric-cache.npz"
OUT_JSON = DATA / "cgf-phase1-stage1-results.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_SEED = 20261225
MODES = ("S1_Uniform", "S1_E3_Attn", "S1_E7_CGF", "S1_E9_Shuffled")


def mesh_ratio(m: np.ndarray) -> float:
    return float(
        np.linalg.norm(m[LM_ALA_R] - m[LM_ALA_L])
        / max(np.linalg.norm(m[LM_EYE_IN_R] - m[LM_EYE_IN_L]), 1e-8)
    )


def tip_projection_mm(m: np.ndarray) -> float:
    eye_pts = m[[LM_EYE_OUT_R, LM_EYE_IN_R, LM_EYE_IN_L, LM_EYE_OUT_L]]
    c = eye_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(eye_pts - c)
    n = vt[-1]
    if np.dot(n, m[LM_TIP] - c) < 0:
        n = -n
    return float(abs(np.dot(m[LM_TIP] - c, n)) * 10.0)


def alar_width_mm(m: np.ndarray) -> float:
    return float(np.linalg.norm(m[LM_ALA_R] - m[LM_ALA_L]) * 10.0)


def whole_rmse_mm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))) * 10.0)


def reg_rmse_mm(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a[idx] - b[idx]) ** 2, axis=1))) * 10.0)


def build_pairs(subjects: np.ndarray, ctx_idx: np.ndarray, u_reg: np.ndarray, max_per_ctx: int = 8, seed: int = BASE_SEED):
    rng = np.random.default_rng(seed)
    groups: dict[tuple[int, int], list[int]] = {}
    for i in range(len(subjects)):
        c = int(ctx_idx[i])
        if c >= 0:
            groups.setdefault((int(subjects[i]), c), []).append(i)
    pa, pb = [], []
    for idxs in groups.values():
        local = []
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                a, b = idxs[ii], idxs[jj]
                if np.max(np.abs(u_reg[a, 4] - u_reg[b, 4])) > 0.05:
                    local.append((a, b))
        if len(local) > max_per_ctx:
            sel = rng.choice(len(local), size=max_per_ctx, replace=False)
            local = [local[k] for k in sel]
        for a, b in local:
            pa.append(a); pb.append(b)
    return np.asarray(pa, dtype=np.int64), np.asarray(pb, dtype=np.int64)


def train_stage1(
    mode: str,
    b_data: dict,
    c_data: dict,
    L_cot_t: torch.Tensor,
    alpha_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    seed: int = BASE_SEED,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    in_feat = b_data["X"].shape[-1]
    enc = CounterfactualUtilityEncoder(in_features=in_feat, n_regions=8, embed_dim=32).to(DEVICE)
    fusion = DiffAnisoCounterfactualFusion(
        n_verts=468, n_regions=8, L_cot=L_cot_t.cpu(), use_coalition=(mode != "S1_Uniform")
    ).to(DEVICE)

    # Tensors for baseline 5-photo geometric fusion.
    t_bX = torch.from_numpy(b_data["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_data["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_data["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_data["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_data["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_data["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_data["target"]).to(DEVICE)

    # Counterfactual utility supervision phase (Step A for E7 & E9).
    if mode in ("S1_E7_CGF", "S1_E9_Shuffled"):
        u_reg = c_data["u_reg"].copy()
        if mode == "S1_E9_Shuffled":
            u_reg = u_reg[rng.permutation(len(u_reg))]
        t_cX = torch.from_numpy(c_data["X"]).to(DEVICE)
        t_cu = torch.from_numpy(u_reg).to(DEVICE)
        t_cm = torch.from_numpy(c_data["u_mask"]).to(DEVICE)
        pa, pb = build_pairs(c_data["subject"], c_data["ctx_idx"], u_reg, max_per_ctx=8, seed=seed)
        t_pa = torch.from_numpy(pa).to(DEVICE)
        t_pb = torch.from_numpy(pb).to(DEVICE)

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

        # Freeze encoder during Stage 1A/1B calibration so counterfactual semantics stay intact!
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        opt_f = torch.optim.Adam(fusion.parameters(), lr=0.05)
        fusion.train()
        with torch.no_grad():
            _, u_base_det = enc(t_bX)
        for _ in range(80):
            x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_base_det, alpha_t)
            loss = ((x_aniso - t_btgt) ** 2).mean()
            opt_f.zero_grad(); loss.backward(); opt_f.step()
    elif mode == "S1_Uniform":
        enc.eval()
        fusion.train()
        opt_f = torch.optim.Adam(fusion.parameters(), lr=0.05)
        u_zero = torch.zeros(len(t_bX), 5, 8, device=DEVICE)
        for _ in range(80):
            x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, None, u_zero, alpha_t)
            loss = ((x_aniso - t_btgt) ** 2).mean()
            opt_f.zero_grad(); loss.backward(); opt_f.step()
    else:
        # S1_E3_Attn: joint end-to-end reconstruction loss ONLY (no counterfactual utility supervision).
        opt = torch.optim.AdamW(list(enc.parameters()) + list(fusion.parameters()), lr=3e-3, weight_decay=1e-4)
        enc.train(); fusion.train()
        for _ in range(80):
            _, u_hat = enc(t_bX)
            x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_hat, alpha_t)
            loss = ((x_aniso - t_btgt) ** 2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fusion.parameters()), 1.0); opt.step()

    enc.eval(); fusion.eval()
    return enc, fusion


@torch.no_grad()
def infer_stage1(mode, enc, fusion, b_data, alpha_t, faces_t, adj_t):
    t_bX = torch.from_numpy(b_data["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_data["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_data["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_data["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_data["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_data["m_loo"]).to(DEVICE)

    if mode == "S1_Uniform":
        u_hat = torch.zeros(len(t_bX), 5, 8, device=DEVICE)
        x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, None, u_hat, alpha_t)
    else:
        _, u_hat = enc(t_bX)
        x_aniso, _ = fusion(t_bXv, t_bd, t_bvis, t_bm, t_bloo, u_hat, alpha_t)

    x_safe, ret, flips = local_jacobian_topology_guard(t_bm, x_aniso - t_bm, faces_t, adj_t)
    return x_safe.cpu().numpy(), u_hat.cpu().numpy(), ret.cpu().numpy(), flips.cpu().numpy()


@torch.no_grad()
def eval_utility(enc, c_data):
    t_cX = torch.from_numpy(c_data["X"]).to(DEVICE)
    u_preds = []
    for s in range(0, len(t_cX), 512):
        _, u = enc(t_cX[s:s + 512])
        u_preds.append(u.cpu().numpy())
    u_hat = np.concatenate(u_preds, axis=0)
    rep = c_data["ctx_idx"] >= 0
    u_true = c_data["u_reg"]
    rhos, accs = [], []
    for r in range(8):
        yp = u_hat[rep, 4, r]; yt = u_true[rep, 4, r]
        rhos.append(float(spearmanr(yp, yt).statistic) if np.std(yp) > 1e-8 and np.std(yt) > 1e-8 else 0.0)
        groups: dict[tuple[int, int], list[int]] = {}
        for ix in np.flatnonzero(rep):
            groups.setdefault((int(c_data["subject"][ix]), int(c_data["ctx_idx"][ix])), []).append(ix)
        cor = tot = 0
        for idxs in groups.values():
            for ii in range(len(idxs)):
                for jj in range(ii + 1, len(idxs)):
                    a, b = idxs[ii], idxs[jj]
                    dt = u_true[a, 4, r] - u_true[b, 4, r]
                    if abs(dt) > 0.05:
                        dp = u_hat[a, 4, r] - u_hat[b, 4, r]
                        if (dp > 0) == (dt > 0):
                            cor += 1
                        tot += 1
        accs.append(float(cor / tot) if tot > 0 else 0.5)
    return float(np.mean(rhos)), float(np.mean(accs))


def evaluate(preds, targets, ref_ratios, region_indices, region_names, ret=None, flips=None):
    n = len(preds)
    whole = np.asarray([whole_rmse_mm(preds[i], targets[i]) for i in range(n)])
    nose_idx = region_indices[list(region_names).index("nose")]
    nose = np.asarray([reg_rmse_mm(preds[i], targets[i], nose_idx) for i in range(n)])
    reg_all = np.asarray([[reg_rmse_mm(preds[i], targets[i], idx) for idx in region_indices] for i in range(n)])
    ref_ape = np.asarray([abs(mesh_ratio(preds[i]) / ref_ratios[i] - 1.0) * 100.0 for i in range(n)])
    tgt_ape = np.asarray([abs(mesh_ratio(preds[i]) / mesh_ratio(targets[i]) - 1.0) * 100.0 for i in range(n)])

    pt_proj = np.asarray([tip_projection_mm(preds[i]) for i in range(n)])
    gt_proj = np.asarray([tip_projection_mm(targets[i]) for i in range(n)])
    pt_alar = np.asarray([alar_width_mm(preds[i]) for i in range(n)])
    gt_alar = np.asarray([alar_width_mm(targets[i]) for i in range(n)])

    proj_slope = float(linregress(gt_proj, pt_proj).slope) if np.std(gt_proj) > 1e-6 else 0.0
    proj_r = float(pearsonr(gt_proj, pt_proj).statistic) if np.std(pt_proj) > 1e-6 else 0.0
    alar_slope = float(linregress(gt_alar, pt_alar).slope) if np.std(gt_alar) > 1e-6 else 0.0
    alar_r = float(pearsonr(gt_alar, pt_alar).statistic) if np.std(pt_alar) > 1e-6 else 0.0

    return {
        "subjects": int(n),
        "wholeRmseMm": float(whole.mean()),
        "noseRmseMm": float(nose.mean()),
        "meanRegionRmseMm": float(reg_all.mean()),
        "regionsMm": {str(region_names[r]): float(reg_all[:, r].mean()) for r in range(len(region_names))},
        "refRatioMapePercent": float(ref_ape.mean()),
        "targetRatioMapePercent": float(tgt_ape.mean()),
        "tipProjSlope": proj_slope,
        "tipProjPearsonR": proj_r,
        "tipProjMaeMm": float(np.mean(np.abs(pt_proj - gt_proj))),
        "alarSlope": alar_slope,
        "alarPearsonR": alar_r,
        "alarMaeMm": float(np.mean(np.abs(pt_alar - gt_alar))),
        "meanDisplacementRetention": float(np.mean(ret)) if ret is not None else 1.0,
        "totalTopologyFlips": int(np.sum(flips)) if flips is not None else 0,
        "_perSubject": {"whole": whole.tolist(), "nose": nose.tolist(), "refApe": ref_ape.tolist(), "tgtApe": tgt_ape.tolist()},
    }


def paired_boot(a, b, n_boot=10_000, seed=BASE_SEED):
    diff = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"meanDelta": float(diff.mean()), "ci95": [float(lo), float(hi)], "improved": int(np.sum(diff < 0)), "n": int(len(diff))}


def main():
    t0 = time.time()
    print(f"Phase 1 Stage-1 CGF Ablation on {DEVICE}")
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_t = torch.from_numpy(d["triangles"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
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

    tr_b_all = slice_b("tr")
    va_b_all = slice_b("va")
    tr_c_all = slice_c("tr")
    va_c_all = slice_c("va")

    b0_cv = evaluate(tr_b_all["m_full"], tr_b_all["target"], tr_b_all["ref_ratio"], region_indices, region_names)
    b0_va = evaluate(va_b_all["m_full"], va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names)
    print(f"[CV B0] whole={b0_cv['wholeRmseMm']:.3f}mm nose={b0_cv['noseRmseMm']:.3f}mm tipSlope={b0_cv['tipProjSlope']:.3f} refMAPE={b0_cv['refRatioMapePercent']:.3f}% tgtMAPE={b0_cv['targetRatioMapePercent']:.3f}%")

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(tr_b_all["X"], groups=tr_b_all["subject"]))
    cv_res = {"B0": {k: v for k, v in b0_cv.items() if k != "_perSubject"}}
    cv_ps = {"B0": b0_cv["_perSubject"]}
    val_res = {"B0": {k: v for k, v in b0_va.items() if k != "_perSubject"}}
    val_ps = {"B0": b0_va["_perSubject"]}

    for mode in MODES:
        oof_preds = np.zeros_like(tr_b_all["m_full"])
        oof_ret = np.zeros(len(tr_b_all["X"]))
        oof_flips = np.zeros(len(tr_b_all["X"]))
        rhos, accs = [], []

        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_subjs = set(tr_b_all["subject"][tr_bi].tolist())
            te_subjs = set(tr_b_all["subject"][te_bi].tolist())
            assert len(tr_subjs & te_subjs) == 0
            tr_ci = np.flatnonzero(np.isin(tr_c_all["subject"], list(tr_subjs)))
            te_ci = np.flatnonzero(np.isin(tr_c_all["subject"], list(te_subjs)))

            enc, fusion = train_stage1(mode, slice_b("tr", tr_bi), slice_c("tr", tr_ci), L_cot_t, alpha_t, faces_t, adj_t, seed=BASE_SEED + fi)
            xp, _, rt, fl = infer_stage1(mode, enc, fusion, slice_b("tr", te_bi), alpha_t, faces_t, adj_t)
            oof_preds[te_bi] = xp
            oof_ret[te_bi] = rt
            oof_flips[te_bi] = fl
            if mode != "S1_Uniform":
                rh, ac = eval_utility(enc, slice_c("tr", te_ci))
                rhos.append(rh); accs.append(ac)

        ev = evaluate(oof_preds, tr_b_all["target"], tr_b_all["ref_ratio"], region_indices, region_names, oof_ret, oof_flips)
        ev["utilitySpearman"] = float(np.mean(rhos)) if rhos else None
        ev["utilityPairAcc"] = float(np.mean(accs)) if accs else None
        cv_res[mode] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[mode] = ev["_perSubject"]
        print(f"[CV {mode:14s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm tipSlope={ev['tipProjSlope']:.3f} refMAPE={ev['refRatioMapePercent']:.3f}% tgtMAPE={ev['targetRatioMapePercent']:.3f}% ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']} uRs={ev['utilitySpearman']}")

        # Locked n=11 validation
        enc, fusion = train_stage1(mode, tr_b_all, tr_c_all, L_cot_t, alpha_t, faces_t, adj_t, seed=BASE_SEED)
        xp, _, rt, fl = infer_stage1(mode, enc, fusion, va_b_all, alpha_t, faces_t, adj_t)
        ev_v = evaluate(xp, va_b_all["target"], va_b_all["ref_ratio"], region_indices, region_names, rt, fl)
        if mode != "S1_Uniform":
            rh, ac = eval_utility(enc, va_c_all)
            ev_v["utilitySpearman"] = rh; ev_v["utilityPairAcc"] = ac
        val_res[mode] = {k: v for k, v in ev_v.items() if k != "_perSubject"}
        val_ps[mode] = ev_v["_perSubject"]
        print(f"[VA {mode:14s}] whole={ev_v['wholeRmseMm']:.3f}mm nose={ev_v['noseRmseMm']:.3f}mm tipSlope={ev_v['tipProjSlope']:.3f} ret={ev_v['meanDisplacementRetention']:.3f} flips={ev_v['totalTopologyFlips']}")

    comps = {}
    for a, b in (("S1_E7_CGF", "S1_E3_Attn"), ("S1_E7_CGF", "B0"), ("S1_E7_CGF", "S1_E9_Shuffled"), ("S1_E7_CGF", "S1_Uniform")):
        comps[f"{a}_minus_{b}"] = {m: paired_boot(cv_ps[a][m], cv_ps[b][m]) for m in ("whole", "nose", "refApe", "tgtApe")}

    out = {
        "phase": "Phase 1: Stage 1 Geometric Utility Injection ONLY (Stage 2 OFF)",
        "fiveFoldCV_n232": cv_res,
        "lockedValidation_n11": val_res,
        "pairedBootstrapCV_n232": comps,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")
    print("Key delta S1_E7_CGF - S1_E3_Attn:", json.dumps(comps["S1_E7_CGF_minus_S1_E3_Attn"], indent=2))
    print("Key delta S1_E7_CGF - B0:", json.dumps(comps["S1_E7_CGF_minus_B0"], indent=2))


if __name__ == "__main__":
    main()
