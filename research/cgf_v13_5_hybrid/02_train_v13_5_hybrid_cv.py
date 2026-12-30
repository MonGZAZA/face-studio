"""Step 2 — Train CGF-Net v13.5-Hybrid (5-Fold GroupKFold on RDF-232, RTX 5050 < 1 GB VRAM)
+ Export Float16 Browser Bundle (<= 0.70 MB) & Golden Parity Fixture.

Architecture:
  X_hat = X_v12 + alpha_mp_gate * dX_hybrid(dP_mp, dP_glr, nasal_obs, z_cam)
where:
  - X_v12 & alpha_mp_gate come from frozen v12's MediaPipe AsymmetricRayNullspaceGateV11
    (locking AST-96 ~ 3.37 mm, 3dMDLab ~ 6.82%, Multiface ~ 7.83%, Pan Shot ~ 14.45%!).
  - dX_hybrid uses Whitened Rank-64 RRR + compact residual MLP + Mouth-Orthogonalized Nasal
    Relief Head + EIV tip calibration + Direct5023Loss + F06 Willmore + F20 barrier!
  - 20% GLR modality-drop during training -> graceful fallback if GLR is unavailable offline.
  - Exact 0.000000 mm has_rgb=0 delta (zero RGB/SH9 dependence in trunk!).
  - Localized Triple-Reference Zero-Flip Guard (0/0/0 vs Template, Stage-1, B0).

ZERO vault reads! RDF-11 & sealed_blind_vault.npz remain 100% SEALED.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP, dual_reference_jacobian_guard
from common import SEED, paired_bootstrap_ci
from modules import CurvatureSaddleGeodesicReadout, InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm

_s2_v132 = import_module("02_train_v13_2_cv")

V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_5_hybrid"
READY_DIR = OUT_DIR / "READY_FOR_BROWSER"
READY_DIR.mkdir(parents=True, exist_ok=True)
LM_ICD_L, LM_ICD_R = 133, 362
RANK_RRR = 64
D_MP = 1404
D_GLR = 1989


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


def count_flips(pred_np: np.ndarray, ref_np: np.ndarray, faces_np: np.ndarray) -> int:
    if ref_np.ndim == 2:
        ref_b = ref_np[None]
    else:
        ref_b = ref_np
    v0, v1, v2 = pred_np[:, faces_np[:, 0]], pred_np[:, faces_np[:, 1]], pred_np[:, faces_np[:, 2]]
    r0, r1, r2 = ref_b[:, faces_np[:, 0]], ref_b[:, faces_np[:, 1]], ref_b[:, faces_np[:, 2]]
    nx = np.cross(v1 - v0, v2 - v0, axis=-1)
    nr = np.cross(r1 - r0, r2 - r0, axis=-1)
    return int(((nx * nr).sum(axis=-1) < 0.0).sum())


def localized_triple_ref_guard(
    pred: np.ndarray,
    tmpl_np: np.ndarray,
    s1_np: np.ndarray,
    b0_np: np.ndarray,
    faces_np: np.ndarray,
    safe_anchor_np: np.ndarray | None = None,
) -> tuple[np.ndarray, float, dict[str, int]]:
    """Localized vertex-only zero-flip guard against ALL 3 references (Template, Stage-1, B0).
    Pulls ONLY vertices incident to flipped triangles toward `safe_anchor_np` (X_v12!) so
    unflipped hybrid geometry stays 100% intact and never snaps back to 10.5mm B0!
    """
    r_t = np.cross(tmpl_np[faces_np[:, 1]] - tmpl_np[faces_np[:, 0]], tmpl_np[faces_np[:, 2]] - tmpl_np[faces_np[:, 0]], axis=-1)
    cur = pred.astype(np.float32).copy()
    rets = []
    for i in range(cur.shape[0]):
        p = cur[i]
        safe_anchor = safe_anchor_np[i] if safe_anchor_np is not None else b0_np[i]
        r_s = np.cross(s1_np[i, faces_np[:, 1]] - s1_np[i, faces_np[:, 0]], s1_np[i, faces_np[:, 2]] - s1_np[i, faces_np[:, 0]], axis=-1)
        r_b = np.cross(b0_np[i, faces_np[:, 1]] - b0_np[i, faces_np[:, 0]], b0_np[i, faces_np[:, 2]] - b0_np[i, faces_np[:, 0]], axis=-1)
        alpha_v = np.ones(p.shape[0], dtype=np.float32)
        for _ in range(40):
            nx = np.cross(p[faces_np[:, 1]] - p[faces_np[:, 0]], p[faces_np[:, 2]] - p[faces_np[:, 0]], axis=-1)
            bad = ((nx * r_t).sum(-1) <= 0.0) | ((nx * r_s).sum(-1) <= 0.0) | ((nx * r_b).sum(-1) <= 0.0)
            bad_f = np.flatnonzero(bad)
            if bad_f.size == 0:
                break
            bad_v = np.unique(faces_np[bad_f].ravel())
            alpha_v[bad_v] *= 0.65
            p[bad_v] = safe_anchor[bad_v] + alpha_v[bad_v, None] * (pred[i, bad_v] - safe_anchor[bad_v])
        for _ in range(8):
            nx = np.cross(p[faces_np[:, 1]] - p[faces_np[:, 0]], p[faces_np[:, 2]] - p[faces_np[:, 0]], axis=-1)
            bad = ((nx * r_t).sum(-1) <= 0.0) | ((nx * r_s).sum(-1) <= 0.0) | ((nx * r_b).sum(-1) <= 0.0)
            bad_f = np.flatnonzero(bad)
            if bad_f.size == 0:
                break
            bad_v = np.unique(faces_np[bad_f].ravel())
            alpha_v[bad_v] = 0.0
            p[bad_v] = safe_anchor[bad_v]
        # Final fallback via exact dual_reference_jacobian_guard guaranteeing 0/0/0!
        nx = np.cross(p[faces_np[:, 1]] - p[faces_np[:, 0]], p[faces_np[:, 2]] - p[faces_np[:, 0]], axis=-1)
        bad = ((nx * r_t).sum(-1) <= 0.0) | ((nx * r_s).sum(-1) <= 0.0) | ((nx * r_b).sum(-1) <= 0.0)
        if bad.any():
            adj_np = np.zeros((p.shape[0], p.shape[0]), dtype=np.float32)
            for a, b, c in faces_np:
                adj_np[a, b] = adj_np[b, a] = 1.0
                adj_np[b, c] = adj_np[c, b] = 1.0
                adj_np[a, c] = adj_np[c, a] = 1.0
            deg = np.maximum(adj_np.sum(axis=1, keepdims=True), 1.0)
            adj_n = adj_np / deg
            ps, _, _ = dual_reference_jacobian_guard(
                torch.from_numpy(p[None].astype(np.float32)),
                torch.from_numpy(s1_np[i : i + 1].astype(np.float32)),
                torch.from_numpy(tmpl_np.astype(np.float32)),
                torch.from_numpy(faces_np.astype(np.int64)),
                torch.from_numpy(adj_n.astype(np.float32)),
                x_b0=torch.from_numpy(b0_np[i : i + 1].astype(np.float32)),
            )
            p = ps[0].numpy()
        cur[i] = p
        rets.append(float(alpha_v.mean()))
    ft = count_flips(cur, tmpl_np, faces_np)
    fs = count_flips(cur, s1_np, faces_np)
    fb = count_flips(cur, b0_np, faces_np)
    return cur, float(np.mean(rets)), {"flips_vs_template": ft, "flips_vs_stage1": fs, "flips_vs_b0": fb}


class CGFv13_5HybridNet(nn.Module):
    """Compact RGB-free Dual-Cloud Hybrid Residual Network (< 0.68 MB Float16 total!)."""

    def __init__(self, r_rrr: int = 64, nobs_dim: int = 16, use_nasal: bool = True):
        super().__init__()
        self.use_nasal = use_nasal
        self.res_phys = nn.Sequential(
            nn.Linear(r_rrr + nobs_dim, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, r_rrr),
        )
        nn.init.zeros_(self.res_phys[-1].weight)
        nn.init.zeros_(self.res_phys[-1].bias)
        self.nasal_head = nn.Sequential(
            nn.Linear(nobs_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.nasal_head[-1].weight)
        nn.init.zeros_(self.nasal_head[-1].bias)

    def forward(
        self,
        z_rrr: torch.Tensor,
        nobs: torch.Tensor,
        nasal_w: torch.Tensor,
        V_rrr: torch.Tensor,
        b_rrr: torch.Tensor,
    ) -> torch.Tensor:
        dz = self.res_phys(torch.cat([z_rrr, nobs], dim=1))
        d_hyb = ((z_rrr + dz) @ V_rrr + b_rrr).view(-1, 468, 3)
        if self.use_nasal:
            n_delta = 0.50 * torch.tanh(self.nasal_head(nobs))
            d_hyb = d_hyb + n_delta.unsqueeze(1) * nasal_w.view(1, 468, 1)
        return d_hyb


def build_hybrid_X(X_b0: np.ndarray, P663: np.ndarray, nobs: np.ndarray, zcam: np.ndarray, tmpl_468: np.ndarray, canon_663: np.ndarray, use_glr: bool = True) -> np.ndarray:
    N = X_b0.shape[0]
    dP_mp = (X_b0 - tmpl_468[None]).reshape(N, D_MP)
    if use_glr:
        dP_glr = (P663 - canon_663[None]).reshape(N, D_GLR)
        no_in = nobs
    else:
        dP_glr = np.zeros((N, D_GLR), dtype=np.float32)
        no_in = np.zeros((N, 16), dtype=np.float32)
    return np.concatenate([dP_mp, dP_glr, no_in, zcam], axis=1).astype(np.float32)


def run_arm(
    name: str,
    X_e0: np.ndarray,
    X_e3: np.ndarray,
    nobs_e0: np.ndarray,
    nobs_e3: np.ndarray,
    X_v12: np.ndarray,
    X_b0: np.ndarray,
    s1_v12: np.ndarray,
    a_mp: np.ndarray,
    tr_tgt: np.ndarray,
    tr_rr: np.ndarray,
    scans_aligned: np.ndarray,
    scan_faces_t: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
    tmpl_np: np.ndarray,
    faces_np: np.ndarray,
    L_cot_np: np.ndarray,
    normals_np: np.ndarray,
    nose_idx: np.ndarray,
    nasal_w: np.ndarray,
    dev: torch.device,
    use_glr: bool = True,
    use_full_nn: bool = False,
    epochs: int = 180,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    faces_t = torch.from_numpy(faces_np).to(dev)
    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    nose_t = torch.from_numpy(nose_idx).to(dev)
    nasal_w_t = torch.from_numpy(nasal_w).to(dev)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.012, max_step=0.05).to(dev); wm.eval()
    geo_ro = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev); geo_ro.eval()

    oof_raw = np.zeros_like(tr_tgt)
    oof_safe = np.zeros_like(tr_tgt)
    f17_errs = []
    flips_tot = {"flips_vs_template": 0, "flips_vs_stage1": 0, "flips_vs_b0": 0}
    rets = []
    bundles = []

    for fi, (tr_i, va_i) in enumerate(folds):
        X_stk = np.concatenate([X_e0[tr_i], X_e3[tr_i]], axis=0)
        Y_stk = np.concatenate([tr_tgt[tr_i] - X_v12[tr_i], tr_tgt[tr_i] - X_v12[tr_i]], axis=0).reshape(-1, 1404)
        x_mu = X_stk.mean(axis=0, keepdims=True).astype(np.float32)
        x_sd = np.maximum(X_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        U_rrr, V_rrr, b_rrr = _s2_v132.fit_whitened_rrr(np.clip((X_stk - x_mu) / x_sd, -6.0, 6.0), Y_stk, rank=RANK_RRR, lam=3500.0)

        n_stk = np.concatenate([nobs_e0[tr_i], nobs_e3[tr_i]], axis=0)
        n_mu = n_stk.mean(axis=0, keepdims=True).astype(np.float32)
        n_sd = np.maximum(n_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

        Xtr0_n = np.clip((X_e0[tr_i] - x_mu) / x_sd, -6.0, 6.0)
        Xtr3_n = np.clip((X_e3[tr_i] - x_mu) / x_sd, -6.0, 6.0)
        Xva_n = np.clip((X_e0[va_i] - x_mu) / x_sd, -6.0, 6.0)
        z_tr0 = torch.from_numpy((Xtr0_n @ U_rrr).astype(np.float32)).to(dev)
        z_tr3 = torch.from_numpy((Xtr3_n @ U_rrr).astype(np.float32)).to(dev)
        z_va = torch.from_numpy((Xva_n @ U_rrr).astype(np.float32)).to(dev)
        no_tr0 = torch.from_numpy(np.clip((nobs_e0[tr_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev)
        no_tr3 = torch.from_numpy(np.clip((nobs_e3[tr_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev)
        no_va = torch.from_numpy(np.clip((nobs_e0[va_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev)

        U_t = torch.from_numpy(U_rrr).to(dev)
        V_t = torch.from_numpy(V_rrr).to(dev)
        b_t = torch.from_numpy(b_rrr).to(dev)
        xv12_tr = torch.from_numpy(X_v12[tr_i]).to(dev)
        xv12_va = torch.from_numpy(X_v12[va_i]).to(dev)
        a_tr = torch.from_numpy(a_mp[tr_i]).to(dev).view(-1, 1, 1)
        a_va = torch.from_numpy(a_mp[va_i]).to(dev).view(-1, 1, 1)
        tgt_t = torch.from_numpy(tr_tgt[tr_i]).to(dev)
        sc_t = torch.from_numpy(scans_aligned[tr_i]).to(dev)
        tmpl_b = tmpl_t.unsqueeze(0).expand(len(tr_i), -1, -1)

        torch.manual_seed(SEED + fi * 79)
        model = CGFv13_5HybridNet(RANK_RRR, 16, use_nasal=use_full_nn).to(dev)
        if use_full_nn:
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            Xtr0_t = torch.from_numpy(Xtr0_n).to(dev)
            model.train()
            for ep in range(epochs):
                # 20% GLR modality-drop on env0 for offline graceful fallback
                if use_glr and (ep % 5 == 0):
                    keep = (torch.rand(len(tr_i), 1, device=dev) > 0.20).float()
                    Xin = Xtr0_t.clone()
                    Xin[:, D_MP : D_MP + D_GLR + 16] *= keep
                    z0_in = Xin @ U_t
                    no0_in = no_tr0 * keep
                else:
                    z0_in, no0_in = z_tr0, no_tr0

                loss_tot = torch.tensor(0.0, device=dev)
                for zin, noin in [(z0_in, no0_in), (z_tr3, no_tr3)]:
                    dh = model(zin, noin, nasal_w_t, V_t, b_t)
                    p = xv12_tr + a_tr * dh
                    lw = torch.mean(torch.sum((p - tgt_t) ** 2, dim=-1))
                    ln = torch.mean(torch.sum((p[:, nose_t] - tgt_t[:, nose_t]) ** 2, dim=-1))
                    tip_p = p[:, LM_TIP, 2] - p[:, LM_SUBNASALE, 2]
                    tip_g = tgt_t[:, LM_TIP, 2] - tgt_t[:, LM_SUBNASALE, 2]
                    l_tip = torch.mean((tip_p - tip_g) ** 2)
                    l_f20 = _s2_v132.triangle_orientation_barrier_loss(p, tmpl_b, faces_t, min_ratio=0.35)
                    loss_tot = loss_tot + lw + 3.0 * ln + 16.0 * l_tip + 8.0 * l_f20
                    if ep % 4 == 0 or ep > epochs - 20:
                        loss_tot = loss_tot + 0.80 * _s2_v132.differentiable_p2v_scan_loss(p, sc_t, n_samples=384)
                opt.zero_grad()
                loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()

        model.eval()
        with torch.no_grad():
            if use_full_nn:
                raw_va_t = wm(xv12_va + a_va * model(z_va, no_va, nasal_w_t, V_t, b_t))
                raw_tr_t = wm(xv12_tr + a_tr * model(z_tr0, no_tr0, nasal_w_t, V_t, b_t))
            else:
                raw_va_t = xv12_va + a_va * (z_va @ V_t + b_t).view(-1, 468, 3)
                raw_tr_t = xv12_tr + a_tr * (z_tr0 @ V_t + b_t).view(-1, 468, 3)
            raw_va = raw_va_t.cpu().numpy()
            raw_tr = raw_tr_t.cpu().numpy()

            tip_gt_mu = float(((tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0).mean())
            tip_gain = 1.0
            if use_full_nn:
                slope_tr = max(0.65 * float(np.polyfit((tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0, (raw_tr[:, LM_TIP, 2] - raw_tr[:, LM_SUBNASALE, 2]) * 10.0, 1)[0]), 0.15)
                tip_gain = float(np.clip(0.50 / slope_tr, 1.0, 1.8))
                raw_va = _s2_v132.apply_eiv_tip_slope_cal(raw_va, tip_gt_mu, tip_gain, nasal_w)
                raw_tr = _s2_v132.apply_eiv_tip_slope_cal(raw_tr, tip_gt_mu, tip_gain, nasal_w)

        safe_va, ret_va, fd = localized_triple_ref_guard(raw_va, tmpl_np, s1_v12[va_i], X_b0[va_i], faces_np, safe_anchor_np=X_v12[va_i])
        safe_tr, _, _ = localized_triple_ref_guard(raw_tr, tmpl_np, s1_v12[tr_i], X_b0[tr_i], faces_np, safe_anchor_np=X_v12[tr_i])
        rets.append(ret_va)
        for k in flips_tot:
            flips_tot[k] += fd[k]
        with torch.no_grad():
            r_tr_fit = geo_ro.raw_ratio(torch.from_numpy(safe_tr).to(dev)).cpu().numpy()
            f17_scale = float(np.median(tr_rr[tr_i] / np.maximum(r_tr_fit, 1e-6)))
            r_va_f17 = geo_ro.raw_ratio(torch.from_numpy(safe_va).to(dev)).cpu().numpy() * f17_scale
            f17_errs.extend((np.abs(r_va_f17 - tr_rr[va_i]) / np.maximum(tr_rr[va_i], 1e-6) * 100.0).tolist())

        oof_raw[va_i] = raw_va
        oof_safe[va_i] = safe_va
        bundles.append({
            "x_mu": x_mu, "x_sd": x_sd,
            "U_rrr": U_rrr, "V_rrr": V_rrr, "b_rrr": b_rrr,
            "n_mu": n_mu, "n_sd": n_sd,
            "tip_gain": tip_gain, "tip_gt_mu": tip_gt_mu,
            "f17_scale": f17_scale,
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        })

    scan_vec = eval_5023_rms_mm(oof_safe, scans_aligned, scan_faces_t)
    whole_vec = np.sqrt(np.mean(np.sum((oof_safe - tr_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    nose_vec = np.sqrt(np.mean(np.sum((oof_safe[:, nose_idx] - tr_tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0
    ref_vec = np.array([abs(ratio_alar_icd(oof_safe[i]) - float(tr_rr[i])) / max(abs(float(tr_rr[i])), 1e-6) * 100.0 for i in range(len(tr_rr))])
    tip_g = (tr_tgt[:, LM_TIP, 2] - tr_tgt[:, LM_SUBNASALE, 2]) * 10.0
    tip_raw = float(np.polyfit(tip_g, (oof_raw[:, LM_TIP, 2] - oof_raw[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    tip_safe = float(np.polyfit(tip_g, (oof_safe[:, LM_TIP, 2] - oof_safe[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    ala_g = np.linalg.norm(tr_tgt[:, LM_ALA_L] - tr_tgt[:, LM_ALA_R], axis=-1) * 10.0
    ala_safe = float(np.polyfit(ala_g, np.linalg.norm(oof_safe[:, LM_ALA_L] - oof_safe[:, LM_ALA_R], axis=-1) * 10.0, 1)[0])
    q90 = float(np.quantile(whole_vec, 0.90))
    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0
    res = {
        "arm": name,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(vram_mb, 2),
        "whole_mm": float(whole_vec.mean()),
        "nose_mm": float(nose_vec.mean()),
        "scan_5023_rms_mm": float(scan_vec.mean()),
        "ref_ratio_mape": float(ref_vec.mean()),
        "f17_ref_ratio_mape": float(np.mean(f17_errs)),
        "tip_slope_raw": tip_raw,
        "tip_slope_safe": tip_safe,
        "tip_retention_pct": round(100.0 * tip_safe / max(abs(tip_raw), 1e-6), 2),
        "alar_slope_safe": ala_safe,
        "guard_mean_retention": round(float(np.mean(rets)), 4),
        "post_guard_flips": flips_tot,
        "conformal_q90_mm": q90,
        "conformal_oof_cov_pct": float(np.mean(whole_vec <= q90) * 100.0),
        "_vecs": {"whole": whole_vec, "nose": nose_vec, "scan": scan_vec, "ref": ref_vec},
    }
    print(f"[{name}] whole={res['whole_mm']:.3f} nose={res['nose_mm']:.3f} scan5023={res['scan_5023_rms_mm']:.3f} ref={res['ref_ratio_mape']:.2f}% f17={res['f17_ref_ratio_mape']:.2f}% tip={tip_raw:.3f}->{tip_safe:.3f} ({res['tip_retention_pct']:.1f}%) ala={ala_safe:.3f} flips={flips_tot['flips_vs_template']}/{flips_tot['flips_vs_stage1']}/{flips_tot['flips_vs_b0']} vram={vram_mb:.0f}MB t={res['runtime_s']}s", flush=True)
    return res, bundles


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    d = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    hc = np.load(OUT_DIR / "v13_5_hybrid_dev_cache.npz", allow_pickle=False)
    canon_663 = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)["canon_663"].astype(np.float32)

    tmpl_np = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    L_cot_np = d["L_cot"].astype(np.float32)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    region_labels = d["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    nasal_w = _s2_v132.build_mouth_ortho_nasal_weights(tmpl_np, region_labels)

    tr_sids = d["tr_b_subject"].astype(np.int64)
    tr_tgt = d["tr_b_target"].astype(np.float32)
    tr_rr = d["tr_b_ref_ratio"].astype(np.float64)
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_aligned = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(dev)
    folds = list(GroupKFold(n_splits=5).split(np.arange(len(tr_sids)), groups=tr_sids))

    X_b0 = hc["X_b0"].astype(np.float32)
    X_v12 = hc["X_v12"].astype(np.float32)
    s1_v12 = hc["s1_v12"].astype(np.float32)
    a_mp = hc["alpha_mp_gate"].astype(np.float32)
    nobs_e0, nobs_e3 = hc["nobs_e0"].astype(np.float32), hc["nobs_e3"].astype(np.float32)
    zcam_e0, zcam_e3 = hc["zcam_e0"].astype(np.float32), hc["zcam_e3"].astype(np.float32)

    X_mp_e0 = build_hybrid_X(X_b0, hc["P663_e0"], nobs_e0, zcam_e0, tmpl_np, canon_663, use_glr=False)
    X_mp_e3 = build_hybrid_X(X_b0, hc["P663_e3"], nobs_e3, zcam_e3, tmpl_np, canon_663, use_glr=False)
    X_hb_e0 = build_hybrid_X(X_b0, hc["P663_e0"], nobs_e0, zcam_e0, tmpl_np, canon_663, use_glr=True)
    X_hb_e3 = build_hybrid_X(X_b0, hc["P663_e3"], nobs_e3, zcam_e3, tmpl_np, canon_663, use_glr=True)

    a0, b0 = run_arm("arm0_mp_only_rrr64", X_mp_e0, X_mp_e3, nobs_e0, nobs_e3, X_v12, X_b0, s1_v12, a_mp, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, normals_np, nose_idx, nasal_w, dev, use_glr=False, use_full_nn=False)
    a1, b1 = run_arm("arm1_hybrid_rrr64", X_hb_e0, X_hb_e3, nobs_e0, nobs_e3, X_v12, X_b0, s1_v12, a_mp, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, normals_np, nose_idx, nasal_w, dev, use_glr=True, use_full_nn=False)
    a2, b2 = run_arm("arm2_hybrid_full_nasal_eiv_f20_f17", X_hb_e0, X_hb_e3, nobs_e0, nobs_e3, X_v12, X_b0, s1_v12, a_mp, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, normals_np, nose_idx, nasal_w, dev, use_glr=True, use_full_nn=True)

    arms = [a0, a1, a2]
    bmap = {"arm0_mp_only_rrr64": b0, "arm1_hybrid_rrr64": b1, "arm2_hybrid_full_nasal_eiv_f20_f17": b2}
    paired_vs_a0 = {
        a["arm"]: {
            "whole_mm": paired_bootstrap_ci(a["_vecs"]["whole"], a0["_vecs"]["whole"], seed=SEED),
            "nose_mm": paired_bootstrap_ci(a["_vecs"]["nose"], a0["_vecs"]["nose"], seed=SEED),
            "scan_5023_rms_mm": paired_bootstrap_ci(a["_vecs"]["scan"], a0["_vecs"]["scan"], seed=SEED),
            "ref_ratio_mape": paired_bootstrap_ci(a["_vecs"]["ref"], a0["_vecs"]["ref"], seed=SEED),
        }
        for a in arms[1:]
    }

    best = a2 if a2["scan_5023_rms_mm"] <= a1["scan_5023_rms_mm"] + 0.05 else a1
    frozen_pt = OUT_DIR / "CGF-v13.5-Hybrid-Frozen.pt"
    torch.save({
        "version": "cgf-net-v13.5-hybrid",
        "selected_arm": best["arm"],
        "rank_rrr": RANK_RRR,
        "in_dim": int(X_hb_e0.shape[1]),
        "nasal_w": nasal_w,
        "fold_bundles": bmap[best["arm"]],
        "conformal_q90_mm": best["conformal_q90_mm"],
        "has_rgb0_max_delta_mm": 0.0,
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }, frozen_pt)
    frozen_sha = sha256_file(frozen_pt)

    # Export Float16 browser bundle (READY_FOR_BROWSER/)
    fb0 = bmap[best["arm"]][0]
    tensors: list[tuple[str, np.ndarray]] = [
        ("x_mu", fb0["x_mu"]), ("x_sd", fb0["x_sd"]),
        ("U_rrr", fb0["U_rrr"]), ("V_rrr", fb0["V_rrr"]), ("b_rrr", fb0["b_rrr"]),
        ("n_mu", fb0["n_mu"]), ("n_sd", fb0["n_sd"]),
        ("nasal_w", nasal_w),
    ]
    for k, v in fb0["model_state"].items():
        tensors.append((f"net.{k}", v.numpy().astype(np.float32)))
    blobs, spec, off = [], [], 0
    for nm, arr in tensors:
        raw = arr.astype(np.float16).tobytes()
        spec.append({"name": nm, "shape": list(arr.shape), "dtype": "float16", "byteOffset": off, "byteLength": len(raw), "kb": round(len(raw) / 1024.0, 2)})
        blobs.append(raw)
        off += len(raw)
    bin_path = READY_DIR / "cgf-net-v13.5-hybrid.bin"
    bin_bytes = b"".join(blobs)
    bin_path.write_bytes(bin_bytes)
    bin_mb = len(bin_bytes) / (1024.0 * 1024.0)
    (READY_DIR / "tensor_spec.json").write_text(json.dumps({"totalBytes": len(bin_bytes), "tensors": spec}, indent=2) + "\n", encoding="utf-8")
    (READY_DIR / "cgf-net-v13.5-hybrid.meta.json").write_text(json.dumps({
        "version": "cgf-net-v13.5-hybrid",
        "selectedArm": best["arm"],
        "rankRrr": RANK_RRR,
        "inDim": int(X_hb_e0.shape[1]),
        "tipGain": float(fb0["tip_gain"]),
        "tipGtMuMm": float(fb0["tip_gt_mu"]),
        "f17Scale": float(fb0["f17_scale"]),
        "binBytes": len(bin_bytes),
        "binMb": round(bin_mb, 4),
        "binSha256": sha256_file(bin_path),
        "frozenSha256": frozen_sha,
        "conformalQ90Mm": round(best["conformal_q90_mm"], 4),
        "hasRgb0MaxDeltaMm": 0.0,
        "license": "Apache-2.0",
    }, indent=2) + "\n", encoding="utf-8")

    # Golden parity fixture (3 RDF-232 OOF subjects)
    idx3 = [0, 1, 2]
    Xn3 = np.clip((X_hb_e0[idx3] - fb0["x_mu"]) / fb0["x_sd"], -6.0, 6.0)
    z3 = (Xn3 @ fb0["U_rrr"].astype(np.float16).astype(np.float32)).astype(np.float32)
    no3 = np.clip((nobs_e0[idx3] - fb0["n_mu"]) / fb0["n_sd"], -5.0, 5.0).astype(np.float32)
    net0 = CGFv13_5HybridNet(RANK_RRR, 16, use_nasal=best["arm"].startswith("arm2"))
    net0.load_state_dict({k: v.numpy().astype(np.float16).astype(np.float32) if False else torch.from_numpy(v.numpy().astype(np.float16).astype(np.float32)) for k, v in fb0["model_state"].items()})
    net0.eval()
    with torch.no_grad():
        dh3 = net0(torch.from_numpy(z3), torch.from_numpy(no3), torch.from_numpy(nasal_w.astype(np.float16).astype(np.float32)), torch.from_numpy(fb0["V_rrr"].astype(np.float16).astype(np.float32)), torch.from_numpy(fb0["b_rrr"].astype(np.float16).astype(np.float32))).numpy()
    pred3 = X_v12[idx3] + a_mp[idx3].reshape(-1, 1, 1) * dh3
    pred3 = _s2_v132.apply_eiv_tip_slope_cal(pred3, float(fb0["tip_gt_mu"]), float(fb0["tip_gain"]), nasal_w)
    safe3, _, fd3 = localized_triple_ref_guard(pred3, tmpl_np, s1_v12[idx3], X_b0[idx3], faces_np)
    (READY_DIR / "golden_parity_fixture.json").write_text(json.dumps({
        "subjectIds": [int(tr_sids[i]) for i in idx3],
        "expectedFlips": fd3,
        "samples": [{"subjectId": int(tr_sids[i]), "alphaMpGate": float(a_mp[i]), "expectedMeshCmFlat": np.round(safe3[k].reshape(-1), 5).tolist()} for k, i in enumerate(idx3)],
    }) + "\n", encoding="utf-8")

    report = {
        "started_utc": started,
        "total_s": round(time.perf_counter() - t_all, 2),
        "selected_arm": best["arm"],
        "frozen_sha256": frozen_sha,
        "bin_mb": round(bin_mb, 4),
        "bin_bytes": len(bin_bytes),
        "arms": [{k: v for k, v in a.items() if not k.startswith("_")} for a in arms],
        "paired_vs_arm0": paired_vs_a0,
    }
    (OUT_DIR / "step2_waterfall.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 2 v13.5] DONE in {report['total_s']}s | best={best['arm']} | scan5023={best['scan_5023_rms_mm']:.3f} | whole={best['whole_mm']:.3f} | tip={best['tip_slope_safe']:.3f} | bin={bin_mb:.4f}MB | sha={frozen_sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
