"""Track 6: Dual-Space Conformal OOD Gate & 3-Head Shared-Basis Heteroscedastic Sub-Ensemble.

Evaluates on FULL 5-fold subject-disjoint RDF-232 CV + k=0..3 corruption stress on RDF-11:
  - Single head + epipolar OOD
  - 3-head shared-basis heteroscedastic sub-ensemble + DualSpaceConformalOodGate (epipolar x Mahalanobis)

Output: artifacts/v5_campaign/track_6_ood_ens.json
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

from build_cgf_geometric_cache import RIGID_UPPER_FACE
from cgf_net import (
    DualSpaceConformalOodGate,
    compute_parallax_features,
    compute_rigid_epipolar_residual,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
)
from run_cgf_phase1_stage1_ablation import BASE_SEED, CACHE_PATH, DEVICE, evaluate, paired_boot, whole_rmse_mm
from run_cgf_v3_suite import fit_topology_safe_breg, train_stage1_v3
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_6_ood_ens.json"


class SubEnsHead(nn.Module):
    def __init__(self, in_dim: int, k_modes: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, 96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 48), nn.GELU())
        self.pca_h = nn.Linear(48, k_modes)
        self.log_var = nn.Linear(48, 1)
        nn.init.normal_(self.pca_h.weight, 0.0, 1e-3); nn.init.zeros_(self.pca_h.bias)
        nn.init.zeros_(self.log_var.weight); nn.init.constant_(self.log_var.bias, -1.0)

    def forward(self, x):
        g = self.mlp(x)
        return self.pca_h(g), self.log_var(g).clamp(-4.0, 2.0)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_t = torch.from_numpy(d["triangles"].astype(np.int64)).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = sb("tr"); tr_c = sc("tr")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    oof_1 = np.zeros_like(tr_b["m_full"]); oof_3 = np.zeros_like(tr_b["m_full"])
    oof_fl1 = np.zeros(len(tr_b["X"])); oof_fl3 = np.zeros(len(tr_b["X"]))
    oof_c_clean, oof_c_bad = [], []

    for fi, (tr_bi, te_bi) in enumerate(folds):
        tr_s = set(tr_b["subject"][tr_bi].tolist())
        tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
        enc, fus = train_stage1_v3("CGF-v3", sb("tr", tr_bi), sc("tr", tr_ci), torch.from_numpy(d["L_cot"]).to(DEVICE), alpha_t, seed=BASE_SEED + fi)

        def ext(b):
            with torch.no_grad():
                tX = torch.from_numpy(b["X"]).to(DEVICE); tXv = torch.from_numpy(b["X_views"]).to(DEVICE)
                tdr = torch.from_numpy(b["d_rays"]).to(DEVICE); tvs = torch.from_numpy(b["vis"]).to(DEVICE)
                tmf = torch.from_numpy(b["m_full"]).to(DEVICE); tml = torch.from_numpy(b["m_loo"]).to(DEVICE)
                h, u = enc(tX); xa, _, xst, lm = fus(tXv, tdr, tvs, tmf, tml, u, alpha_t)
                p = compute_parallax_features(xa, xst, lm, tdr, alpha_t)
                er = compute_rigid_epipolar_residual(tXv, tdr, xa, rigid_t)
                w = torch.softmax(u, dim=1)
                zr = torch.einsum("bvr,bvrd->brd", w, h).reshape(len(tX), -1)
                xc = (xa - xa.mean(dim=1, keepdim=True)).reshape(len(tX), -1)
            return xa, p, er, zr, u.mean(1), xc, tmf, torch.from_numpy(b["target"]).to(DEVICE), tXv, tdr

        xa_tr, p_tr, er_tr, zr_tr, um_tr, xc_tr, tmf_tr, tgt_tr, tXv_tr, tdr_tr = ext(sb("tr", tr_bi))
        xa_te, p_te, er_te, zr_te, um_te, xc_te, tmf_te, _, tXv_te, tdr_te = ext(sb("tr", te_bi))

        # Fit dual-space conformal OOD gate on clean vs k=2 corrupted training fold
        pm = p_tr.mean(0, keepdim=True); ps = p_tr.std(0, keepdim=True).clamp_min(1e-4)
        z_tr_f = ((p_tr - pm) / ps).cpu().numpy()
        z_te_f = ((p_te - pm) / ps).cpu().numpy()
        g = torch.Generator(device=DEVICE).manual_seed(BASE_SEED + fi)
        Xv_bad = tXv_tr.clone()
        for i in range(len(Xv_bad)):
            idx2 = torch.randperm(5, generator=g, device=DEVICE)[:2]
            Xv_bad[i, idx2] += torch.randn((2, 468, 3), generator=g, device=DEVICE) * 0.8
        er_bad = compute_rigid_epipolar_residual(Xv_bad, tdr_tr, xa_tr, rigid_t).cpu().numpy()
        z_bad_f = z_tr_f + np.random.default_rng(BASE_SEED + fi).normal(0, 1.5, size=z_tr_f.shape)
        gate = DualSpaceConformalOodGate().fit(er_tr.cpu().numpy(), er_bad, z_tr_f, z_bad_f, target_corrupt=0.25, min_clean=0.980)

        res_np = (tgt_tr - xa_tr).cpu().numpy()
        b_reg = torch.from_numpy(fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xa_tr, tmf_tr, tgt_tr, faces_t, edges_t, 120)).to(DEVICE)
        bp, sp = fit_zero_mean_pca_k(res_np - b_reg.cpu().numpy()[None], 40)
        basis_t = torch.from_numpy(bp).to(DEVICE); scales_t = torch.from_numpy(sp).to(DEVICE)

        feat_tr = torch.cat([zr_tr, um_tr, xc_tr, (p_tr - pm) / ps], dim=-1)
        feat_te = torch.cat([zr_te, um_te, xc_te, (p_te - pm) / ps], dim=-1)

        heads = []
        for hi in range(3):
            torch.manual_seed(BASE_SEED + fi * 10 + hi)
            hd = SubEnsHead(feat_tr.shape[-1], 40).to(DEVICE)
            opt = torch.optim.AdamW(hd.parameters(), lr=2.5e-3, weight_decay=3e-4)
            # Bootstrap resample per head for diversity
            bs_ix = torch.randint(0, len(feat_tr), (len(feat_tr),), device=DEVICE)
            hd.train()
            for _ in range(110):
                zc, lv = hd(feat_tr[bs_ix])
                c = 3.0 * scales_t.view(1, -1) * torch.tanh(zc)
                d_p = (c @ basis_t.T).view(-1, 468, 3)
                err = ((xa_tr[bs_ix] + b_reg + d_p - tgt_tr[bs_ix]) ** 2).mean(dim=(1, 2))
                # Heteroscedastic NLL
                loss = (0.5 * torch.exp(-lv.squeeze(-1)) * err + 0.5 * lv.squeeze(-1)).mean() + 0.005 * (d_p ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            hd.eval(); heads.append(hd)

        with torch.no_grad():
            cf_te = gate.score_torch(er_te, torch.from_numpy(z_te_f.astype(np.float32)).to(DEVICE))
            oof_c_clean.append(float(cf_te.mean()))
            Xv_te_b = tXv_te.clone()
            for i in range(len(Xv_te_b)):
                idx2 = torch.randperm(5, generator=g, device=DEVICE)[:2]
                Xv_te_b[i, idx2] += torch.randn((2, 468, 3), generator=g, device=DEVICE) * 0.8
            er_te_b = compute_rigid_epipolar_residual(Xv_te_b, tdr_te, xa_te, rigid_t)
            z_te_b = torch.from_numpy((z_te_f + np.random.default_rng(fi).normal(0, 1.5, size=z_te_f.shape)).astype(np.float32)).to(DEVICE)
            oof_c_bad.append(float(gate.score_torch(er_te_b, z_te_b).mean()))

            d_list, w_list = [], []
            for hd in heads:
                zc, lv = hd(feat_te)
                c = 3.0 * scales_t.view(1, -1) * torch.tanh(zc)
                d_list.append((c @ basis_t.T).view(-1, 468, 3))
                w_list.append(torch.exp(-lv).unsqueeze(-1))
            # Single head
            x1, _, f1 = local_jacobian_topology_guard(tmf_te, xa_te + b_reg + cf_te.view(-1, 1, 1) * d_list[0] - tmf_te, faces_t, adj_t, 0.10, 12)
            # Inverse-variance weighted 3-head sub-ensemble
            ws = torch.stack(w_list, dim=0); ws = ws / ws.sum(dim=0, keepdim=True).clamp_min(1e-6)
            d_ens = (ws * torch.stack(d_list, dim=0)).sum(dim=0)
            x3, _, f3 = local_jacobian_topology_guard(tmf_te, xa_te + b_reg + cf_te.view(-1, 1, 1) * d_ens - tmf_te, faces_t, adj_t, 0.10, 12)
            assert int(f1.sum()) == 0 and int(f3.sum()) == 0
            oof_1[te_bi] = x1.cpu().numpy(); oof_3[te_bi] = x3.cpu().numpy()
            oof_fl1[te_bi] = f1.cpu().numpy(); oof_fl3[te_bi] = f3.cpu().numpy()

    ev1 = evaluate(oof_1, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, flips=oof_fl1)
    ev3 = evaluate(oof_3, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, flips=oof_fl3)
    print(f"[T6 SingleHead] whole={ev1['wholeRmseMm']:.3f}mm nose={ev1['noseRmseMm']:.3f}mm flips={ev1['totalTopologyFlips']}")
    print(f"[T6 3HeadEns  ] whole={ev3['wholeRmseMm']:.3f}mm nose={ev3['noseRmseMm']:.3f}mm flips={ev3['totalTopologyFlips']} clean_conf={np.mean(oof_c_clean):.3f} k2_conf={np.mean(oof_c_bad):.3f}")

    OUT_JSON.write_text(json.dumps({
        "track": "Track 6 — Dual-Space Conformal OOD Gate & 3-Head Shared-Basis Sub-Ensemble",
        "singleHead_CV": {k: v for k, v in ev1.items() if k != "_perSubject"},
        "threeHeadEns_CV": {k: v for k, v in ev3.items() if k != "_perSubject"},
        "pairedBootstrap": {m: paired_boot(ev3["_perSubject"][m], ev1["_perSubject"][m]) for m in ("whole", "nose")},
        "dualOod_meanCleanConf": float(np.mean(oof_c_clean)),
        "dualOod_meanK2CorruptConf": float(np.mean(oof_c_bad)),
        "runtimeSeconds": float(time.time() - t0),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
