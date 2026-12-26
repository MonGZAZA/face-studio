"""Track 5: Bilateral Reflection Equivariance & Normal-Curvature Consistency Supervision.

Tests on FULL 5-fold subject-disjoint RDF-232 CV:
  - T5_0_Base: standard zero-mean Stage 2 (no symmetry split, no normal loss)
  - T5_1_BilateralSym: exact sagittal mirror map Pi_sym with observability-gated Delta_X_asym
  - T5_2_Sym_NormalCurv: adds training-only face-normal cosine + cotangent Laplacian consistency

Output: artifacts/v5_campaign/track_5_sym_surf.json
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
    build_sagittal_mirror_map,
    compute_parallax_features,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
)
from run_cgf_phase1_stage1_ablation import BASE_SEED, CACHE_PATH, DEVICE, evaluate, paired_boot
from run_cgf_v3_suite import fit_topology_safe_breg, train_stage1_v3
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_5_sym_surf.json"


def normal_cosine_loss(pred: torch.Tensor, tgt: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    np_ = torch.cross(pred[:, faces[:, 1]] - pred[:, faces[:, 0]], pred[:, faces[:, 2]] - pred[:, faces[:, 0]], dim=-1)
    nt_ = torch.cross(tgt[:, faces[:, 1]] - tgt[:, faces[:, 0]], tgt[:, faces[:, 2]] - tgt[:, faces[:, 0]], dim=-1)
    np_h = F.normalize(np_, dim=-1); nt_h = F.normalize(nt_, dim=-1)
    return (1.0 - (np_h * nt_h).sum(dim=-1)).mean()


class T5Refiner(nn.Module):
    def __init__(self, basis, scales, L_cot, aperture, b_reg, mirror_idx, p_mean, p_std, use_sym=False):
        super().__init__()
        self.use_sym = use_sym
        self.register_buffer("basis", basis.float())
        self.register_buffer("scales", scales.float())
        self.register_buffer("aperture", aperture.float().view(1, 468, 1))
        self.register_buffer("b_reg", b_reg.float().view(1, 468, 3))
        self.register_buffer("mirror_idx", torch.from_numpy(mirror_idx).long())
        self.register_buffer("p_mean", p_mean.float().view(1, -1))
        self.register_buffer("p_std", p_std.float().clamp_min(1e-4).view(1, -1))
        inv1 = torch.linalg.inv(torch.eye(468) + 3.0 * L_cot.float())
        self.register_buffer("biharm", inv1 @ inv1)
        in_dim = 8 * 33 + 468 * 3 + len(p_mean)
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 64), nn.GELU())
        self.pca_h = nn.Linear(64, basis.shape[1])
        self.loc_h = nn.Linear(64, 468 * 3)
        nn.init.normal_(self.pca_h.weight, 0.0, 1e-3); nn.init.zeros_(self.pca_h.bias)
        nn.init.normal_(self.loc_h.weight, 0.0, 1e-4); nn.init.zeros_(self.loc_h.bias)

    def forward(self, xa, h, u, p, lmin_lr):
        bsz = xa.shape[0]
        w = torch.softmax(u, dim=1)
        zr = torch.einsum("bvr,bvrd->brd", w, h).reshape(bsz, -1)
        xc = (xa - xa.mean(dim=1, keepdim=True)).reshape(bsz, -1)
        g = self.net(torch.cat([zr, u.mean(dim=1), xc, (p - self.p_mean) / self.p_std], dim=-1))
        c = 3.0 * self.scales.view(1, -1) * torch.tanh(self.pca_h(g))
        d = (c @ self.basis.T).view(bsz, 468, 3) + 0.35 * self.aperture * torch.einsum("ij,bjc->bic", self.biharm, self.loc_h(g).view(bsz, 468, 3))
        if self.use_sym:
            d_mir = d[:, self.mirror_idx, :].clone()
            d_mir[..., 0] = -d_mir[..., 0]
            d_sym = 0.5 * (d + d_mir)
            d_asym = 0.5 * (d - d_mir)
            # Bilateral stereo observability gate [B, 1, 1]
            ll, lr = lmin_lr[:, 0:1], lmin_lr[:, 1:2]
            g_bi = (2.0 * ll * lr) / (ll ** 2 + lr ** 2 + 1e-6)
            d = d_sym + g_bi.unsqueeze(-1) * d_asym
        return self.b_reg + d, d


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces_np).to(DEVICE); edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE); adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    mirror_idx = build_sagittal_mirror_map(template)
    left_c = region_indices[4]; right_c = region_indices[5]

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = sb("tr"); tr_c = sc("tr")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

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
                h, u = enc(tX); xa, _, xst, lm = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)
                p = compute_parallax_features(xa, xst, lm, tdr, alpha_t)
                lr = torch.stack([lm[:, left_c].mean(dim=1), lm[:, right_c].mean(dim=1)], dim=-1)
            return h, u, xa, p, lr, tmf, torch.from_numpy(b["target"]).to(DEVICE)
        fold_cache.append((tr_bi, te_bi, ext(sb("tr", tr_bi)), ext(sb("tr", te_bi))))

    specs = (("T5_0_Base", False, False), ("T5_1_BilateralSym", True, False), ("T5_2_Sym_NormalCurv", True, True))
    vw = torch.ones((1, 468, 1), device=DEVICE); vw[0, region_labels == 3, 0] = 1.8
    cv_res, cv_ps = {}, {}

    for name, u_sym, u_norm in specs:
        oof = np.zeros_like(tr_b["m_full"]); oof_rt = np.zeros(len(tr_b["X"])); oof_fl = np.zeros(len(tr_b["X"]))
        for fi, (tr_bi, te_bi, tr_t, te_t) in enumerate(fold_cache):
            torch.manual_seed(BASE_SEED + fi)
            h_tr, u_tr, xa_tr, p_tr, lr_tr, tmf_tr, tgt_tr = tr_t
            h_te, u_te, xa_te, p_te, lr_te, tmf_te, _ = te_t
            res_np = (tgt_tr - xa_tr).cpu().numpy()
            b_reg_np = fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xa_tr, tmf_tr, tgt_tr, faces_t, edges_t, 120)
            bp, sp = fit_zero_mean_pca_k(res_np - b_reg_np[None], 40)
            ref = T5Refiner(torch.from_numpy(bp), torch.from_numpy(sp), L_cot_t.cpu(), aperture_t.cpu(),
                            torch.from_numpy(b_reg_np), mirror_idx, p_tr.mean(0).cpu(), p_tr.std(0).clamp_min(1e-4).cpu(), use_sym=u_sym).to(DEVICE)
            opt = torch.optim.AdamW(ref.parameters(), lr=2.5e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=130)
            ref.train()
            for _ in range(130):
                perm = torch.randperm(len(xa_tr), device=DEVICE)
                for s in range(0, len(xa_tr), 64):
                    ix = perm[s:s + 64]
                    dt, d_id = ref(xa_tr[ix], h_tr[ix], u_tr[ix], p_tr[ix], lr_tr[ix])
                    pred = xa_tr[ix] + dt
                    loss = (((pred - tgt_tr[ix]) ** 2) * vw).mean() + 0.08 * jacobian_barrier_loss(pred, tmf_tr[ix], faces_t, edges_t, 0.22, 0.04, 0.5) + 0.005 * (d_id ** 2).mean()
                    if u_norm:
                        loss = loss + 0.15 * normal_cosine_loss(pred, tgt_tr[ix], faces_t)
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0); opt.step()
                sched.step()
            ref.eval()
            with torch.no_grad():
                dt_te, _ = ref(xa_te, h_te, u_te, p_te, lr_te)
                xs, rt, fl = local_jacobian_topology_guard(tmf_te, xa_te + dt_te - tmf_te, faces_t, adj_t, 0.10, 12)
            assert int(fl.sum().item()) == 0
            oof[te_bi] = xs.cpu().numpy(); oof_rt[te_bi] = rt.cpu().numpy(); oof_fl[te_bi] = fl.cpu().numpy()

        ev = evaluate(oof, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
        cv_res[name] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[name] = ev["_perSubject"]
        print(f"[T5 {name:20s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm tip={ev['tipProjSlope']:.3f} alar={ev['alarSlope']:.3f} ref={ev['refRatioMapePercent']:.3f}% flips={ev['totalTopologyFlips']}")

    comps = {f"{n}_minus_base": {m: paired_boot(cv_ps[n][m], cv_ps["T5_0_Base"][m]) for m in ("whole", "nose")} for n, *_ in specs[1:]}
    OUT_JSON.write_text(json.dumps({"track": "Track 5 — Bilateral Reflection Equivariance & Normal-Curvature Consistency", "fiveFoldCV_n232": cv_res, "pairedBootstrapCV_n232": comps, "runtimeSeconds": float(time.time() - t0)}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
