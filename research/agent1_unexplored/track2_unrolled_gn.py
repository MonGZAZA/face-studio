"""Track 2 — Unrolled Differentiable 3-Step Gauss-Newton Ray-Consistency Layer.

Attack: Pure feed-forward Stage 2 never checks whether its predicted 3D offset still reprojects
onto the 5 input views' tangent rays, forcing an aggressive OOD shutoff gate (alpha_null -> 0.02).

This script implements a differentiable 3-step preconditioned Gauss-Newton / proximal solver
(< 4 ms in pure browser TS — only per-vertex 3x3 tangent solves + cotangent smoothing, zero
1404x1404 inversion at inference!):
    min_X  sum_{i in S_LTS} w_i || P_i (X - X_i) ||^2
         + lam_cot || L_cot (X - X_prior) ||^2
         + lam_anc || X - X_prior ||^2
where P_i = I_3 - d_i d_i^T.

Evaluated on full 5-fold RDF-232 CV + Env-TurntableMP + Env-Selfie vs. Anchor v11.2.
Blind External Vault stays 100% SEALED.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "agent1_unexplored"))

from cgf_net import assert_zero_flips, local_jacobian_topology_guard
from run_cgf_phase1_stage1_ablation import DEVICE, whole_rmse_mm
from run_cgf_v10_phase1_v91 import make_group_folds, subset_dict
from run_cgf_v11_dev import synth_turntable_mp_env
from common_eval import (
    OUT_DIR,
    SEED,
    append_log,
    load_rdf_bundle,
    paired_bootstrap_ci,
    save_json,
    strip_vecs,
    summarize_predictions,
    synth_selfie_env,
)


class UnrolledGaussNewtonRayLayer(nn.Module):
    """3-step differentiable preconditioned Gauss-Newton ray-consistency solver (pure TS-compatible)."""

    def __init__(self, n_steps: int = 3):
        super().__init__()
        self.n_steps = n_steps
        # Learnable log-weights: ray fidelity, cotangent smoothness, prior anchor
        self.log_w_ray = nn.Parameter(torch.tensor(0.0))
        self.log_lam_cot = nn.Parameter(torch.tensor(-0.7))
        self.log_lam_anc = nn.Parameter(torch.tensor(0.5))
        self.log_step = nn.Parameter(torch.tensor(-0.35))

    def forward(
        self,
        X_prior: torch.Tensor,     # [B, 468, 3]
        X_views: torch.Tensor,     # [B, 5, 468, 3]
        d_rays: torch.Tensor,      # [B, 5, 3]
        clean_mask: torch.Tensor,  # [B, 5] bool/float
        L_cot: torch.Tensor,       # [468, 468]
    ) -> torch.Tensor:
        B, V, K, _ = X_views.shape
        dn = F.normalize(d_rays.float(), dim=-1)  # [B, V, 3]
        cm = clean_mask.float().view(B, V, 1, 1)
        I3 = torch.eye(3, device=X_prior.device, dtype=torch.float32)
        # Tangent projection matrices P_i = I - d_i d_i^T  [B, V, 3, 3]
        P = I3.view(1, 1, 3, 3) - torch.einsum("bvc,bvd->bvcd", dn, dn)

        w_ray = F.softplus(self.log_w_ray)
        lam_cot = F.softplus(self.log_lam_cot)
        lam_anc = F.softplus(self.log_lam_anc)
        step = torch.sigmoid(self.log_step)  # (0, 1) stable proximal step

        # Precompute constant LHS 3x3 precision per batch item: H_ray = w_ray * sum_clean P_i
        H_ray = (w_ray * cm * P).sum(dim=1)  # [B, 3, 3]
        H_tot = H_ray + (lam_anc + 1e-4) * I3.view(1, 3, 3)
        H_inv = torch.linalg.inv(H_tot)  # [B, 3, 3] (tiny 3x3!)

        X = X_prior.float()
        X0 = X_prior.float()
        L = L_cot.float()
        for _ in range(self.n_steps):
            # Gradient of ray-consistency term: w_ray * sum_clean P_i (X - X_i)
            diff_v = X.unsqueeze(1) - X_views.float()  # [B, V, K, 3]
            g_ray = (w_ray * cm * torch.einsum("bvcd,bvkd->bvkc", P, diff_v)).sum(dim=1)
            # Gradient of anchor term: lam_anc * (X - X0)
            g_anc = lam_anc * (X - X0)
            # Gradient of cotangent smoothness term: lam_cot * L^T L (X - X0)
            d_rel = X - X0
            Ld = torch.einsum("ij,bjc->bic", L, d_rel)
            g_cot = lam_cot * torch.einsum("ji,bjc->bic", L, Ld)
            # Preconditioned Gauss-Newton step using exact 3x3 ray+anchor inverse
            delta = torch.einsum("bcd,bkd->bkc", H_inv, g_ray + g_anc + g_cot)
            X = X - step * delta
        return X


def main():
    t0 = time.time()
    print(f"=== TRACK 2: UNROLLED 3-STEP GAUSS-NEWTON RAY-CONSISTENCY LAYER (device={DEVICE}) ===")
    B = load_rdf_bundle()
    d = B["d"]
    n_tr = len(B["tr_sids"])
    folds = make_group_folds(B["tr_sids"], n_splits=5, seed=SEED)
    rng = np.random.default_rng(SEED)

    anc_path = OUT_DIR / "anchor_and_t1_oof.npz"
    if not anc_path.exists():
        raise FileNotFoundError(f"Run track0_anchor_and_track1_koenderink.py first! Missing {anc_path}")
    az = np.load(anc_path)
    oof_anc = az["oof_anchor"]
    oof_anc_s1 = az["oof_anchor_s1"]
    oof_anc_cm = az["oof_anc_cm"]

    oof_gn = np.zeros_like(oof_anc)
    # Also test active OOD refinement hypothesis (no 0.02 shutoff): apply GN directly to un-gated Stage-2 prior
    oof_gn_tt_raw = np.zeros_like(oof_anc)
    oof_gn_tt_base = np.zeros_like(oof_anc)
    oof_gn_sf_base = np.zeros_like(oof_anc)
    oof_gn_sf = np.zeros_like(oof_anc)

    learned_params = []
    total_flips = 0
    lat_ms = []

    for fi, (tr_idx, te_idx) in enumerate(folds):
        btr = subset_dict(d, "tr_b_", tr_idx)
        bte = subset_dict(d, "tr_b_", te_idx)
        bte_tt = synth_turntable_mp_env(bte, rng)
        bte_sf = synth_selfie_env(bte, rng)

        X0_tr = torch.from_numpy(oof_anc[tr_idx]).to(DEVICE)
        Xv_tr = torch.from_numpy(btr["X_views"]).to(DEVICE)
        dr_tr = torch.from_numpy(btr["d_rays"]).to(DEVICE)
        cm_tr = torch.from_numpy(oof_anc_cm[tr_idx]).to(DEVICE)
        tgt_tr = torch.from_numpy(btr["target"]).to(DEVICE)

        gn = UnrolledGaussNewtonRayLayer(n_steps=3).to(DEVICE)
        opt = torch.optim.Adam(gn.parameters(), lr=2e-2)
        for _ in range(120):
            opt.zero_grad()
            xp = gn(X0_tr, Xv_tr, dr_tr, cm_tr, B["L_cot_t"])
            loss = F.mse_loss(xp, tgt_tr)
            loss.backward()
            opt.step()
        gn.eval()
        learned_params.append({
            "w_ray": float(F.softplus(gn.log_w_ray).item()),
            "lam_cot": float(F.softplus(gn.log_lam_cot).item()),
            "lam_anc": float(F.softplus(gn.log_lam_anc).item()),
            "step": float(torch.sigmoid(gn.log_step).item()),
        })

        with torch.no_grad():
            X0_te = torch.from_numpy(oof_anc[te_idx]).to(DEVICE)
            Xs1_te = torch.from_numpy(oof_anc_s1[te_idx]).to(DEVICE)
            Xv_te = torch.from_numpy(bte["X_views"]).to(DEVICE)
            dr_te = torch.from_numpy(bte["d_rays"]).to(DEVICE)
            cm_te = torch.from_numpy(oof_anc_cm[te_idx]).to(DEVICE)

            torch.cuda.synchronize() if DEVICE.type == "cuda" else None
            ts = time.perf_counter()
            xgn = gn(X0_te, Xv_te, dr_te, cm_te, B["L_cot_t"])
            torch.cuda.synchronize() if DEVICE.type == "cuda" else None
            lat_ms.append((time.perf_counter() - ts) * 1000.0 / len(te_idx))

            xgn_s, _, fl = local_jacobian_topology_guard(Xs1_te, xgn - Xs1_te, B["faces_t"], B["adj_t"], 0.10, 12)
            assert_zero_flips(xgn_s, Xs1_te, B["faces_t"], f"track2_f{fi}")
            oof_gn[te_idx] = xgn_s.cpu().numpy()
            total_flips += int(fl.sum())

            # Stress test: simulate active Stage-2 offset (delta_s2 = 0.8 * (anc - s1)) applied on Env-TurntableMP & Env-Selfie
            delta_active = 0.80 * (X0_te - Xs1_te)
            p_tt_base = torch.from_numpy(bte_tt["m_full"]).to(DEVICE) + delta_active
            p_sf_base = torch.from_numpy(bte_sf["m_full"]).to(DEVICE) + delta_active
            p_tt_gn = gn(p_tt_base, torch.from_numpy(bte_tt["X_views"]).to(DEVICE), torch.from_numpy(bte_tt["d_rays"]).to(DEVICE), torch.ones_like(cm_te), B["L_cot_t"])
            p_sf_gn = gn(p_sf_base, torch.from_numpy(bte_sf["X_views"]).to(DEVICE), torch.from_numpy(bte_sf["d_rays"]).to(DEVICE), torch.ones_like(cm_te), B["L_cot_t"])
            oof_gn_tt_base[te_idx] = p_tt_base.cpu().numpy()
            oof_gn_tt_raw[te_idx] = p_tt_gn.cpu().numpy()
            oof_gn_sf_base[te_idx] = p_sf_base.cpu().numpy()
            oof_gn_sf[te_idx] = p_sf_gn.cpu().numpy()

    m_anc = summarize_predictions(oof_anc, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    m_gn = summarize_predictions(oof_gn, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    ci_whole = paired_bootstrap_ci(m_gn["wholeVec"], m_anc["wholeVec"])
    ci_nose = paired_bootstrap_ci(m_gn["noseVec"], m_anc["noseVec"])
    ci_scan = paired_bootstrap_ci(m_gn["scanVec"], m_anc["scanVec"])

    tt_b = np.array([whole_rmse_mm(oof_gn_tt_base[i], B["tr_tgt"][i]) for i in range(n_tr)])
    tt_g = np.array([whole_rmse_mm(oof_gn_tt_raw[i], B["tr_tgt"][i]) for i in range(n_tr)])
    sf_b = np.array([whole_rmse_mm(oof_gn_sf_base[i], B["tr_tgt"][i]) for i in range(n_tr)])
    sf_g = np.array([whole_rmse_mm(oof_gn_sf[i], B["tr_tgt"][i]) for i in range(n_tr)])
    ci_tt = paired_bootstrap_ci(tt_g, tt_b)
    ci_sf = paired_bootstrap_ci(sf_g, sf_b)

    promoted = bool(ci_whole["strictWin"] or (ci_nose["strictWin"] and not ci_whole["strictLoss"])) and (not ci_tt["strictLoss"]) and (not ci_sf["strictLoss"]) and total_flips == 0
    np.savez_compressed(OUT_DIR / "track2_gn_oof.npz", oof_gn=oof_gn)
    payload = {
        "track": "Track 2 — Unrolled Differentiable 3-Step Gauss-Newton Ray-Consistency Layer",
        "elapsedSec": round(time.time() - t0, 2),
        "meanLatencyMsPerSubject": float(np.mean(lat_ms)),
        "learnedParams": learned_params,
        "anchor_v11_2": strip_vecs(m_anc),
        "track2_unrolledGN": {**strip_vecs(m_gn), "flips": int(total_flips)},
        "activeOodTest_0p8": {
            "envTurntableBaseMm": float(tt_b.mean()), "envTurntableGnMm": float(tt_g.mean()), "ttCI": ci_tt,
            "envSelfieBaseMm": float(sf_b.mean()), "envSelfieGnMm": float(sf_g.mean()), "sfCI": ci_sf,
        },
        "pairedBootstrap10k": {"wholeMm": ci_whole, "noseMm": ci_nose, "scan5023Mm": ci_scan},
        "promoted": promoted,
    }
    save_json("track2_unrolled_gn.json", payload)

    print(f"  Anchor v11.2 : whole={m_anc['wholeMm']:.3f} | nose={m_anc['noseMm']:.3f} | 5023={m_anc['scan5023Mm']:.3f} | tipSl={m_anc['tipSlope']:.3f} | alarSl={m_anc['alarSlope']:.3f}")
    print(f"  Track 2 GN   : whole={m_gn['wholeMm']:.3f} ({ci_whole['meanDelta']:+.3f} CI95={ci_whole['ci95']}) | nose={m_gn['noseMm']:.3f} ({ci_nose['meanDelta']:+.3f}) | 5023={m_gn['scan5023Mm']:.3f} ({ci_scan['meanDelta']:+.3f}) | lat={np.mean(lat_ms):.3f}ms | flips={total_flips}")
    print(f"  Active OOD   : TT {tt_b.mean():.3f}->{tt_g.mean():.3f} ({ci_tt['meanDelta']:+.3f}) | Selfie {sf_b.mean():.3f}->{sf_g.mean():.3f} ({ci_sf['meanDelta']:+.3f}) | PROMOTED={promoted}")

    append_log(f"""#### Track 2 — Unrolled Differentiable 3-Step Gauss-Newton Ray-Consistency Layer
- **Runtime:** `{payload['elapsedSec']:.1f}s` | **Latency:** `{np.mean(lat_ms):.3f} ms/subject` | **Flips:** `{total_flips}` | **Promoted:** `{promoted}`
- **5-Fold `RDF-232` CV:** whole `{m_anc['wholeMm']:.3f} -> {m_gn['wholeMm']:.3f} mm` (`{ci_whole['meanDelta']:+.3f}`, CI95 `[{ci_whole['ci95'][0]:+.3f}, {ci_whole['ci95'][1]:+.3f}]`) | nose `{m_anc['noseMm']:.3f} -> {m_gn['noseMm']:.3f} mm` (`{ci_nose['meanDelta']:+.3f}`) | 5,023 RMS `{m_anc['scan5023Mm']:.3f} -> {m_gn['scan5023Mm']:.3f} mm` (`{ci_scan['meanDelta']:+.3f}`) | `tipSlope={m_gn['tipSlope']:.3f}` | `alarSlope={m_gn['alarSlope']:.3f}`
- **Active-Refinement (`0.8×`) OOD Safety Test:** `Env-TurntableMP` `{tt_b.mean():.3f} -> {tt_g.mean():.3f} mm` (`{ci_tt['meanDelta']:+.3f}`, CI95 `[{ci_tt['ci95'][0]:+.3f}, {ci_tt['ci95'][1]:+.3f}]`) | `Env-Selfie` `{sf_b.mean():.3f} -> {sf_g.mean():.3f} mm` (`{ci_sf['meanDelta']:+.3f}`, CI95 `[{ci_sf['ci95'][0]:+.3f}, {ci_sf['ci95'][1]:+.3f}]`)
""")


if __name__ == "__main__":
    main()
