"""Track 2: Bilevel Operator-Consistent Counterfactual Supervision (U_aniso Refresh).

Computes exact leave-one-out regional counterfactual utilities under the anisotropic
Stage-1B operator F_aniso strictly inside each training fold, and compares on 5-fold CV:
  - U_B0_only: legacy isotropic B0 counterfactual supervision
  - U_aniso_only: pure operator-consistent anisotropic counterfactual supervision
  - Bilevel_Curriculum: U_B0 pretrain -> U_aniso refresh inside joint Stage 1

Output: artifacts/v5_campaign/track_2_bilevel.json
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

from cgf_net import (
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV3,
    local_jacobian_topology_guard,
)
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DEVICE,
    build_pairs,
    eval_utility,
    evaluate,
    paired_boot,
)

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_2_bilevel.json"


@torch.no_grad()
def compute_u_aniso_labels(enc, fus, b_tr: dict, alpha_t, region_idx_t):
    """Compute exact 5-view LOO anisotropic counterfactual utility U_aniso [N, 5, 8] in training fold."""
    tX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    tXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    tdr = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    tvs = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    tmf = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    tml = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    tgt = torch.from_numpy(b_tr["target"]).to(DEVICE)
    _, u = enc(tX)
    x_full = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)[0]
    u_an = torch.zeros((len(tX), 5, 8), device=DEVICE)
    for vd in range(5):
        keep = [j for j in range(5) if j != vd]
        x_drop = fus(tXv[:, keep], tdr[:, keep], tvs[:, keep], tml[:, vd], None, u[:, keep], alpha_t)[0]
        for r in range(8):
            ri = region_idx_t[r]
            ef = torch.sqrt(((x_full[:, ri] - tgt[:, ri]) ** 2).sum(-1).mean(-1)) * 10.0
            ed = torch.sqrt(((x_drop[:, ri] - tgt[:, ri]) ** 2).sum(-1).mean(-1)) * 10.0
            u_an[:, vd, r] = ed - ef
    return u_an


def train_t2(mode: str, b_tr, c_tr, L_cot_t, alpha_t, region_idx_t, seed=BASE_SEED, lambda_u=0.25):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = CounterfactualUtilityEncoder(b_tr["X"].shape[-1], 8, 32).to(DEVICE)
    fus = DiffAnisoCounterfactualFusionV3(468, 8, L_cot=L_cot_t.cpu(), use_coalition=True).to(DEVICE)

    t_bX = torch.from_numpy(b_tr["X"]).to(DEVICE)
    t_bXv = torch.from_numpy(b_tr["X_views"]).to(DEVICE)
    t_bd = torch.from_numpy(b_tr["d_rays"]).to(DEVICE)
    t_bvis = torch.from_numpy(b_tr["vis"]).to(DEVICE)
    t_bm = torch.from_numpy(b_tr["m_full"]).to(DEVICE)
    t_bloo = torch.from_numpy(b_tr["m_loo"]).to(DEVICE)
    t_btgt = torch.from_numpy(b_tr["target"]).to(DEVICE)

    t_cX = torch.from_numpy(c_tr["X"]).to(DEVICE)
    t_cu = torch.from_numpy(c_tr["u_reg"]).to(DEVICE)
    t_cm = torch.from_numpy(c_tr["u_mask"]).to(DEVICE)
    pa, pb = build_pairs(c_tr["subject"], c_tr["ctx_idx"], c_tr["u_reg"], max_per_ctx=8, seed=seed)
    t_pa = torch.from_numpy(pa).to(DEVICE); t_pb = torch.from_numpy(pb).to(DEVICE)

    # Phase A: pretrain on U_B0 (or skip for U_aniso_only and bootstrap 1-step from uniform)
    opt_u = torch.optim.AdamW(enc.parameters(), lr=3e-3, weight_decay=1e-4)
    if mode in ("U_B0_only", "Bilevel_Curriculum"):
        enc.train()
        for _ in range(25):
            perm = torch.randperm(len(t_cX), device=DEVICE)
            for s in range(0, len(t_cX), 256):
                ix = perm[s:s + 256]
                _, u_h = enc(t_cX[ix]); m3 = t_cm[ix].unsqueeze(-1).expand_as(u_h)
                lu = (F.smooth_l1_loss(u_h, t_cu[ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
                opt_u.zero_grad(); lu.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt_u.step()

    # Compute exact U_aniso labels on training fold if needed
    u_aniso_t = compute_u_aniso_labels(enc, fus, b_tr, alpha_t, region_idx_t) if mode in ("U_aniso_only", "Bilevel_Curriculum") else None

    opt_j = torch.optim.AdamW([
        {"params": enc.parameters(), "lr": 4e-4, "weight_decay": 1e-4},
        {"params": fus.parameters(), "lr": 0.04, "weight_decay": 0.0},
    ])
    enc.train(); fus.train()
    n = len(t_bX)
    for ep in range(90):
        # Refresh U_aniso once at halfway mark in bilevel curriculum
        if mode == "Bilevel_Curriculum" and ep == 45:
            u_aniso_t = compute_u_aniso_labels(enc, fus, b_tr, alpha_t, region_idx_t)
        perm = torch.randperm(n, device=DEVICE)
        for s in range(0, n, 64):
            ix = perm[s:s + 64]
            _, u_b = enc(t_bX[ix])
            xs1 = fus(t_bXv[ix], t_bd[ix], t_bvis[ix], t_bm[ix], t_bloo[ix], u_b, alpha_t)[0]
            l_rec = ((xs1 - t_btgt[ix]) ** 2).mean()
            if mode == "U_aniso_only":
                lu = F.smooth_l1_loss(u_b, u_aniso_t[ix], beta=0.5)
            elif mode == "Bilevel_Curriculum":
                lu_an = F.smooth_l1_loss(u_b, u_aniso_t[ix], beta=0.5)
                cx_ix = torch.randint(0, len(t_cX), (128,), device=DEVICE)
                _, u_c = enc(t_cX[cx_ix]); m3 = t_cm[cx_ix].unsqueeze(-1).expand_as(u_c)
                lu_b0 = (F.smooth_l1_loss(u_c, t_cu[cx_ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
                lu = 0.65 * lu_an + 0.35 * lu_b0
            else:
                cx_ix = torch.randint(0, len(t_cX), (128,), device=DEVICE)
                _, u_c = enc(t_cX[cx_ix]); m3 = t_cm[cx_ix].unsqueeze(-1).expand_as(u_c)
                lu = (F.smooth_l1_loss(u_c, t_cu[cx_ix], reduction="none", beta=0.5) * m3).sum() / m3.sum().clamp_min(1.0)
            loss = l_rec + lambda_u * lu
            opt_j.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(fus.parameters()), 1.0)
            opt_j.step()
    enc.eval(); fus.eval()
    return enc, fus


@torch.no_grad()
def infer_t2(enc, fus, b_ev, alpha_t, faces_t, adj_t):
    tX = torch.from_numpy(b_ev["X"]).to(DEVICE)
    tXv = torch.from_numpy(b_ev["X_views"]).to(DEVICE)
    tdr = torch.from_numpy(b_ev["d_rays"]).to(DEVICE)
    tvs = torch.from_numpy(b_ev["vis"]).to(DEVICE)
    tmf = torch.from_numpy(b_ev["m_full"]).to(DEVICE)
    tml = torch.from_numpy(b_ev["m_loo"]).to(DEVICE)
    _, u = enc(tX)
    xs1 = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)[0]
    xs, rt, fl = local_jacobian_topology_guard(tmf, xs1 - tmf, faces_t, adj_t, 0.10, 12)
    assert int(fl.sum().item()) == 0
    return xs.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy()


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_t = torch.from_numpy(d["triangles"].astype(np.int64)).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    region_labels = d["region_labels"]
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    region_idx_t = [torch.from_numpy(ix).to(DEVICE) for ix in region_indices]

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = sb("tr"); tr_c = sc("tr")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    cv_res, cv_ps = {}, {}
    for mode in ("U_B0_only", "U_aniso_only", "Bilevel_Curriculum"):
        oof = np.zeros_like(tr_b["m_full"]); oof_rt = np.zeros(len(tr_b["X"])); oof_fl = np.zeros(len(tr_b["X"])); rhos = []
        for fi, (tr_bi, te_bi) in enumerate(folds):
            tr_s = set(tr_b["subject"][tr_bi].tolist()); te_s = set(tr_b["subject"][te_bi].tolist())
            tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
            te_ci = np.flatnonzero(np.isin(tr_c["subject"], list(te_s)))
            enc, fus = train_t2(mode, sb("tr", tr_bi), sc("tr", tr_ci), L_cot_t, alpha_t, region_idx_t, seed=BASE_SEED + fi)
            xp, rt, fl = infer_t2(enc, fus, sb("tr", te_bi), alpha_t, faces_t, adj_t)
            oof[te_bi] = xp; oof_rt[te_bi] = rt; oof_fl[te_bi] = fl
            rhos.append(eval_utility(enc, sc("tr", te_ci))[0])
        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        ev["utilitySpearman_B0"] = float(np.mean(rhos))
        cv_res[mode] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[mode] = ev["_perSubject"]
        print(f"[T2 {mode:20s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm tip={ev['tipProjSlope']:.3f} alar={ev['alarSlope']:.3f} uRs_B0={ev['utilitySpearman_B0']:.3f} flips={ev['totalTopologyFlips']}")

    comps = {
        "Bilevel_minus_UB0": {m: paired_boot(cv_ps["Bilevel_Curriculum"][m], cv_ps["U_B0_only"][m]) for m in ("whole", "nose")},
        "Uaniso_minus_UB0": {m: paired_boot(cv_ps["U_aniso_only"][m], cv_ps["U_B0_only"][m]) for m in ("whole", "nose")},
    }
    out = {
        "track": "Track 2 — Bilevel Operator-Consistent Counterfactual Supervision (U_aniso Refresh)",
        "fiveFoldCV_n232": cv_res,
        "pairedBootstrapCV_n232": comps,
        "peakVramMb": float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s (peak VRAM {out['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
