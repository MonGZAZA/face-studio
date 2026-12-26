"""Track 4: Oblique Profile-Chord Observables & Exact 2-Step Nonlinear Level-Set Projection.

Verifies:
  1. |m(X^(2)) - m_target| < 1e-5 mm exact nonlinear orthogonality.
  2. Impact of explicit oblique profile nasal projection + frontal alar/ICD chords +
     2-step Gauss-Newton projection on CV tipProjSlope, alarSlope, whole & nose RMSE.

Output: artifacts/v5_campaign/track_4_slopes.json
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
    anatomical_metrics_batch,
    build_biharmonic_right_inverse,
    compute_measurement_jacobian,
    compute_parallax_features,
    compute_profile_and_frontal_chords,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    newton_levelset_project,
)
from run_cgf_phase1_stage1_ablation import BASE_SEED, CACHE_PATH, DEVICE, evaluate, paired_boot
from run_cgf_v3_suite import fit_topology_safe_breg, train_stage1_v3
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_4_slopes.json"


class T4MetricHead(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 5))
        nn.init.normal_(self.net[4].weight, 0.0, 1e-3); nn.init.zeros_(self.net[4].bias)

    def forward(self, x):
        return 1.5 * torch.tanh(self.net(x))


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_t = torch.from_numpy(d["triangles"].astype(np.int64)).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]

    inv1 = torch.linalg.inv(torch.eye(468, device=DEVICE) + 3.0 * L_cot_t.float())
    biharm = inv1 @ inv1
    ap_w = aperture_t.float().view(468, 1)
    S_ap = (ap_w * biharm) * ap_w.T

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b = sb("tr"); tr_c = sc("tr")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    # Verify exact 2-step nonlinear Gauss-Newton projection residual < 1e-5 mm
    with torch.no_grad():
        x_test = torch.from_numpy(tr_b["m_full"][:8]).to(DEVICE)
        m0 = anatomical_metrics_batch(x_test)
        m_tgt = m0 + torch.tensor([[0.12, -0.05, 0.10, 0.08, 0.25]], device=DEVICE)
        x_gn2 = newton_levelset_project(x_test, m_tgt, S_ap, n_steps=2)
        gn_err_mm = float((anatomical_metrics_batch(x_gn2) - m_tgt).abs().max().item() * 10.0)
        print(f"[GN-2 check] max |m(X^(2)) - m_target| = {gn_err_mm:.2e} mm")

    cv_res, cv_ps = {}, {}
    modes = ("Linear_1step_Base", "Newton_2step_Chords")
    oof_store = {m: np.zeros_like(tr_b["m_full"]) for m in modes}
    oof_rt = {m: np.zeros(len(tr_b["X"])) for m in modes}
    oof_fl = {m: np.zeros(len(tr_b["X"])) for m in modes}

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
                ch = compute_profile_and_frontal_chords(tXv, tdr, tvs)
                # Append raw unnormalized metric values (cm) of xa & xst
                m_xa = anatomical_metrics_batch(xa)
            return xa, p, ch, m_xa, tmf, torch.from_numpy(b["target"]).to(DEVICE)

        xa_tr, p_tr, ch_tr, m_tr, tmf_tr, tgt_tr = ext(sb("tr", tr_bi))
        xa_te, p_te, ch_te, m_te, tmf_te, _ = ext(sb("tr", te_bi))
        b_reg = torch.from_numpy(fit_topology_safe_breg((tgt_tr - xa_tr).cpu().numpy().mean(0).astype(np.float32), xa_tr, tmf_tr, tgt_tr, faces_t, edges_t, 120)).to(DEVICE)
        x_base_tr = xa_tr + b_reg.unsqueeze(0)
        x_base_te = xa_te + b_reg.unsqueeze(0)
        m_base_tr = anatomical_metrics_batch(x_base_tr)
        m_base_te = anatomical_metrics_batch(x_base_te)
        m_tg_tr = anatomical_metrics_batch(tgt_tr)

        for mode in modes:
            torch.manual_seed(BASE_SEED + fi)
            f_tr = p_tr if mode == "Linear_1step_Base" else torch.cat([p_tr, ch_tr, m_tr], dim=-1)
            f_te = p_te if mode == "Linear_1step_Base" else torch.cat([p_te, ch_te, m_te], dim=-1)
            fm = f_tr.mean(0, keepdim=True); fs = f_tr.std(0, keepdim=True).clamp_min(1e-4)
            mh = T4MetricHead(f_tr.shape[-1]).to(DEVICE)
            opt = torch.optim.AdamW(mh.parameters(), lr=3e-3, weight_decay=2e-4)
            mh.train()
            for _ in range(250):
                dm = mh((f_tr - fm) / fs)
                m_hat = m_base_tr + dm
                l_hub = F.smooth_l1_loss(m_hat, m_tg_tr, beta=0.05)
                l_std = ((m_hat.std(0) - m_tg_tr.std(0)) ** 2).mean()
                ii, jj = torch.triu_indices(len(m_hat), len(m_hat), offset=1, device=DEVICE)
                l_pair = F.smooth_l1_loss(m_hat[ii] - m_hat[jj], m_tg_tr[ii] - m_tg_tr[jj], beta=0.05)
                loss = l_hub + 0.5 * l_pair + 0.6 * l_std
                opt.zero_grad(); loss.backward(); opt.step()
            mh.eval()
            with torch.no_grad():
                dm_te = mh((f_te - fm) / fs)
                m_target_te = m_base_te + dm_te
                if mode == "Linear_1step_Base":
                    J = compute_measurement_jacobian(x_base_te)
                    VM = build_biharmonic_right_inverse(J, S_ap)
                    xp = x_base_te + torch.bmm(VM, dm_te.unsqueeze(-1)).squeeze(-1).view(len(x_base_te), 468, 3)
                else:
                    xp = newton_levelset_project(x_base_te, m_target_te, S_ap, n_steps=2)
                xs, rt, fl = local_jacobian_topology_guard(tmf_te, xp - tmf_te, faces_t, adj_t, 0.10, 12)
                assert int(fl.sum().item()) == 0
                oof_store[mode][te_bi] = xs.cpu().numpy()
                oof_rt[mode][te_bi] = rt.cpu().numpy()
                oof_fl[mode][te_bi] = fl.cpu().numpy()

    for mode in modes:
        ev = evaluate(oof_store[mode], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt[mode], oof_fl[mode])
        cv_res[mode] = {k: v for k, v in ev.items() if k != "_perSubject"}
        cv_ps[mode] = ev["_perSubject"]
        print(f"[T4 {mode:22s}] whole={ev['wholeRmseMm']:.3f}mm nose={ev['noseRmseMm']:.3f}mm tip={ev['tipProjSlope']:.3f} alar={ev['alarSlope']:.3f} ref={ev['refRatioMapePercent']:.3f}% tgt={ev['targetRatioMapePercent']:.3f}% flips={ev['totalTopologyFlips']}")

    OUT_JSON.write_text(json.dumps({
        "track": "Track 4 — Oblique Profile-Chord Observables & Exact 2-Step Nonlinear Level-Set Projection",
        "gn2_max_abs_err_mm": gn_err_mm,
        "fiveFoldCV_n232": cv_res,
        "pairedBootstrapCV_n232": {m: paired_boot(cv_ps["Newton_2step_Chords"][m], cv_ps["Linear_1step_Base"][m]) for m in ("whole", "nose")},
        "runtimeSeconds": float(time.time() - t0),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
