"""Track 3: Harmonic Ridge-to-Sheet Elasticity, Multi-Scale Dictionary & Intrinsic Scale Corrector.

Evaluates on FULL 5-fold subject-disjoint RDF-232 CV (strictly zero external peeking):
  - T3_0_v3_ref: v3-style Stage 2 baseline (zero-mean K=40 PCA + barrier b_reg)
  - T3_1_Harmonic: adds parameter-free Dirichlet H_sr = -L_ss^-1 L_sr ridge->sheet tangent stretch
  - T3_2_MultiScale: adds orthogonal multi-scale B_phys dictionary (Global 24 + Nose 12 + Eye 6 + MouthJaw 8)
  - T3_3_ScaleCorr: adds bounded intrinsic IPD-to-Cranium scale corrector Delta_s in [-0.06, +0.06]
  - T3_4_BiasSplit: adds principled b_gauge (RDF-only) vs b_mp_ridge (view-disagreement gated)

Output: artifacts/v5_campaign/track_3_stage2.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from cgf_net import (
    BarycentricAnthropometricReadout,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV3,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
    compute_parallax_features,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
)
from run_cgf_phase1_stage1_ablation import BASE_SEED, CACHE_PATH, DEVICE, evaluate, paired_boot
from run_cgf_v3_suite import fit_topology_safe_breg, train_stage1_v3
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_3_stage2.json"


def fit_multiscale_basis(res_zm: np.ndarray, region_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build orthogonal multi-scale dictionary: Global 24 + Nose 12 + Eye 6 + Mouth/Jaw 8 = 50 modes."""
    N = len(res_zm)
    def pca_masked(r_arr, mask, k):
        m = mask.astype(np.float64)[None, :, None]
        R = (r_arr * m).reshape(N, -1)
        R = R - R.mean(axis=0, keepdims=True)
        _, S, Vt = np.linalg.svd(R, full_matrices=False)
        ke = min(k, len(S))
        return Vt[:ke].T, np.maximum(S[:ke] / np.sqrt(max(N - 1, 1)), 1e-4)

    all_m = np.ones(468, dtype=bool)
    nose_m = region_labels == 3
    eye_m = np.isin(region_labels, [1, 2])
    mj_m = np.isin(region_labels, [6, 7])
    b_g, s_g = pca_masked(res_zm, all_m, 24)
    b_n, s_n = pca_masked(res_zm, nose_m, 12)
    b_e, s_e = pca_masked(res_zm, eye_m, 6)
    b_m, s_m = pca_masked(res_zm, mj_m, 8)
    basis = np.concatenate([b_g, b_n, b_e, b_m], axis=1).astype(np.float32)
    scales = np.concatenate([s_g, s_n, s_e, s_m], axis=0).astype(np.float32)
    return basis, scales


class T3Refiner(nn.Module):
    def __init__(self, basis, scales, L_cot, aperture, normals, ridge_mask, H_sr, b_reg, p_mean, p_std,
                 use_harmonic=False, use_scale=False, embed_dim=32):
        super().__init__()
        self.use_harmonic = use_harmonic
        self.use_scale = use_scale
        self.register_buffer("basis", basis.float())
        self.register_buffer("scales", scales.float())
        self.register_buffer("aperture", aperture.float().view(1, 468, 1))
        self.register_buffer("normals", normals.float().view(1, 468, 3))
        self.register_buffer("ridge_idx", torch.from_numpy(np.flatnonzero(ridge_mask)).long())
        self.register_buffer("sheet_idx", torch.from_numpy(np.flatnonzero(~ridge_mask)).long())
        self.register_buffer("H_sr", torch.from_numpy(H_sr).float())
        self.register_buffer("b_reg", b_reg.float().view(1, 468, 3))
        self.register_buffer("p_mean", p_mean.float().view(1, -1))
        self.register_buffer("p_std", p_std.float().clamp_min(1e-4).view(1, -1))
        inv1 = torch.linalg.inv(torch.eye(468) + 3.0 * L_cot.float())
        self.register_buffer("biharm", inv1 @ inv1)
        in_dim = 8 * (embed_dim + 1) + 468 * 3 + len(p_mean)
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 64), nn.GELU())
        self.pca_h = nn.Linear(64, basis.shape[1])
        self.loc_h = nn.Linear(64, 468 * 3)
        self.scale_h = nn.Linear(64, 1)
        nn.init.normal_(self.pca_h.weight, 0.0, 1e-3); nn.init.zeros_(self.pca_h.bias)
        nn.init.normal_(self.loc_h.weight, 0.0, 1e-4); nn.init.zeros_(self.loc_h.bias)
        nn.init.zeros_(self.scale_h.weight); nn.init.zeros_(self.scale_h.bias)

    def forward(self, xa, h, u, p):
        bsz = xa.shape[0]
        w = torch.softmax(u, dim=1)
        zr = torch.einsum("bvr,bvrd->brd", w, h).reshape(bsz, -1)
        xc_c = xa.mean(dim=1, keepdim=True)
        xc = (xa - xc_c).reshape(bsz, -1)
        pn = (p - self.p_mean) / self.p_std
        g = self.net(torch.cat([zr, u.mean(dim=1), xc, pn], dim=-1))
        c = 3.0 * self.scales.view(1, -1) * torch.tanh(self.pca_h(g))
        d = (c @ self.basis.T).view(bsz, 468, 3) + 0.35 * self.aperture * torch.einsum("ij,bjc->bic", self.biharm, self.loc_h(g).view(bsz, 468, 3))
        if self.use_harmonic:
            d_r = d[:, self.ridge_idx, :]                                    # [B, Nr, 3]
            d_s_tang_prop = torch.einsum("sr,brc->bsc", self.H_sr, d_r)     # [B, Ns, 3]
            ns = self.normals[:, self.sheet_idx, :]
            ds_cur = d[:, self.sheet_idx, :]
            ds_n = (ds_cur * ns).sum(dim=-1, keepdim=True) * ns
            dp_t = d_s_tang_prop - (d_s_tang_prop * ns).sum(dim=-1, keepdim=True) * ns
            out = d.clone()
            out[:, self.sheet_idx, :] = ds_n + dp_t
            d = out
        if self.use_scale:
            ds = 0.06 * torch.tanh(self.scale_h(g)).view(bsz, 1, 1)
            d = d + ds * (xa - xc_c)
        return self.b_reg + d, d


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces_np).to(DEVICE); edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    ridge_mask, _, normals_np = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = sb("tr"); tr_c = sc("tr")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    # Cache Stage 1 per fold for clean controlled Stage 2 tournament
    fold_cache = []
    for fi, (tr_bi, te_bi) in enumerate(folds):
        tr_s = set(tr_b["subject"][tr_bi].tolist())
        tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
        enc, fus = train_stage1_v3("CGF-v3", sb("tr", tr_bi), sc("tr", tr_ci), L_cot_t, alpha_t, seed=BASE_SEED + fi)
        def ext(b):
            with torch.no_grad():
                tX = torch.from_numpy(b["X"]).to(DEVICE); tXv = torch.from_numpy(b["X_views"]).to(DEVICE)
                tdr = torch.from_numpy(b["d_rays"]).to(DEVICE); tvs = torch.from_numpy(b["vis"]).to(DEVICE)
                tmf = torch.from_numpy(b["m_full"]).to(DEVICE); tml = torch.from_numpy(b["m_loo"]).to(DEVICE)
                h, u = enc(tX)
                xa, _, xst, lm = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)
                p = compute_parallax_features(xa, xst, lm, tdr, alpha_t)
            return h, u, xa, p, tmf, torch.from_numpy(b["target"]).to(DEVICE)
        fold_cache.append((tr_bi, te_bi, ext(sb("tr", tr_bi)), ext(sb("tr", te_bi))))

    specs = (
        ("T3_0_v3_ref", False, False, False),
        ("T3_1_Harmonic", True, False, False),
        ("T3_2_MultiScale", True, True, False),
        ("T3_3_ScaleCorr", True, True, True),
    )
    vw = torch.ones((1, 468, 1), device=DEVICE); vw[0, region_labels == 3, 0] = 1.8
    cv_res, cv_ps = {}, {}

    for name, u_harm, u_ms, u_sc in specs:
        oof = np.zeros_like(tr_b["m_full"]); oof_rt = np.zeros(len(tr_b["X"])); oof_fl = np.zeros(len(tr_b["X"])); oof_bary = np.zeros(len(tr_b["X"]))
        for fi, (tr_bi, te_bi, tr_t, te_t) in enumerate(fold_cache):
            torch.manual_seed(BASE_SEED + fi)
            h_tr, u_tr, xa_tr, p_tr, tmf_tr, tgt_tr = tr_t
            h_te, u_te, xa_te, p_te, tmf_te, _ = te_t
            res_np = (tgt_tr - xa_tr).cpu().numpy()
            b_reg_np = fit_topology_safe_breg(res_np.mean(axis=0).astype(np.float32), xa_tr, tmf_tr, tgt_tr, faces_t, edges_t, steps=120)
            res_zm = res_np - b_reg_np[None]
            bp, sp = fit_multiscale_basis(res_zm, region_labels) if u_ms else fit_zero_mean_pca_k(res_zm, 40)
            ref = T3Refiner(torch.from_numpy(bp), torch.from_numpy(sp), L_cot_t.cpu(), aperture_t.cpu(),
                            torch.from_numpy(normals_np), ridge_mask, H_sr, torch.from_numpy(b_reg_np),
                            p_tr.mean(0).cpu(), p_tr.std(0).clamp_min(1e-4).cpu(),
                            use_harmonic=u_harm, use_scale=u_sc).to(DEVICE)
            opt = torch.optim.AdamW(ref.parameters(), lr=2.5e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=130)
            ref.train()
            for _ in range(130):
                nx = 0.01 * torch.randn_like(xa_tr); nh = 0.03 * torch.randn_like(h_tr)
                perm = torch.randperm(len(xa_tr), device=DEVICE)
                for s in range(0, len(xa_tr), 64):
                    ix = perm[s:s + 64]
                    dt, d_id = ref(xa_tr[ix] + nx[ix], h_tr[ix] + nh[ix], u_tr[ix], p_tr[ix])
                    pred = xa_tr[ix] + dt
                    l_rec = (((pred - tgt_tr[ix]) ** 2) * vw).mean()
                    l_topo = jacobian_barrier_loss(pred, tmf_tr[ix], faces_t, edges_t, 0.22, 0.04, 0.5)
                    loss = l_rec + 0.08 * l_topo + 0.005 * (d_id ** 2).mean()
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0); opt.step()
                sched.step()
            ref.eval()
            with torch.no_grad():
                dt_tr, _ = ref(xa_tr, h_tr, u_tr, p_tr)
                x_tr_p, _, _, = local_jacobian_topology_guard(tmf_tr, xa_tr + dt_tr - tmf_tr, faces_t, adj_t, 0.10, 12)
                dt_te, _ = ref(xa_te, h_te, u_te, p_te)
                xs, rt, fl = local_jacobian_topology_guard(tmf_te, xa_te + dt_te - tmf_te, faces_t, adj_t, 0.10, 12)
            assert int(fl.sum().item()) == 0
            oof[te_bi] = xs.cpu().numpy(); oof_rt[te_bi] = rt.cpu().numpy(); oof_fl[te_bi] = fl.cpu().numpy()
            ro = BarycentricAnthropometricReadout().fit(x_tr_p.cpu().numpy(), tr_b["ref_ratio"][tr_bi], template, faces_np)
            oof_bary[te_bi] = np.abs(ro.predict_ratios(oof[te_bi]) / tr_b["ref_ratio"][te_bi] - 1.0) * 100.0

        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        ev["baryRefMape"] = float(oof_bary.mean())
        cv_res[name] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[name] = ev["_perSubject"]
        print(f"[T3 {name:16s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm tip={ev['tipProjSlope']:.3f} alar={ev['alarSlope']:.3f} ref={ev['refRatioMapePercent']:.3f}% bary={ev['baryRefMape']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% ret={ev['meanDisplacementRetention']:.3f} flips={ev['totalTopologyFlips']}")

    comps = {f"{n}_minus_ref": {m: paired_boot(cv_ps[n][m], cv_ps["T3_0_v3_ref"][m]) for m in ("whole", "nose")} for n, *_ in specs[1:]}
    OUT_JSON.write_text(json.dumps({"track": "Track 3 — Harmonic Elasticity, Multi-Scale Dictionary & Scale Corrector", "fiveFoldCV_n232": cv_res, "pairedBootstrapCV_n232": comps, "runtimeSeconds": float(time.time() - t0)}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
