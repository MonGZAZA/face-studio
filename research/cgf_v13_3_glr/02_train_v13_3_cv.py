"""Step 2 — Fixes 2, 3, 4: Pre-RRR Target Decomposition (ΔY_phys vs ΔY_gauge),
Hard I[N==5] Gauge Lock, Algebraic 0.000000 mm has_rgb=0 Outer SH9 Gate, and
RegimeGated_F17 Geodesic Ratio Readout (CGF-Net v13.3-GLR, RTX 5050 < 1 GB VRAM).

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
from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP
from common import SEED, paired_bootstrap_ci
from modules import CurvatureSaddleGeodesicReadout, InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm

_s2_v132 = import_module("02_train_v13_2_cv")

V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_3_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SH9_PATH = REPO_ROOT / "artifacts" / "agent2_colab_explorer" / "agent2_wave3_shading_vertex_features.npz"
LM_ICD_L, LM_ICD_R = 133, 362
ENVS = ["env0_clean5", "env1_drop234", "env2_turntable", "env3_selfie"]
RANK_RRR = 48
RANK_GAUGE = 16


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


class CGFv13_3Net(nn.Module):
    """Algebraically isolated CGF-Net v13.3-GLR (< 0.50 MB Float16!).

    X_hat = X0 + alpha_phys(z_cam) * dX_phys
               + (I[N==5] * alpha_gauge(z_cam)) * dX_gauge
               + (has_rgb * alpha_sh9(norm(SH9))) * dX_sh9
    """

    def __init__(self, r_rrr: int = 48, r_gauge: int = 16, nobs_dim: int = 16, sh9_dim: int = 36, use_gauge: bool = True, use_nasal: bool = True, use_sh9: bool = False):
        super().__init__()
        self.use_gauge = use_gauge
        self.use_nasal = use_nasal
        self.use_sh9 = use_sh9
        self.sh9_dim = sh9_dim

        # Pure geometric physical residual (NO SH9 inside!)
        self.res_phys = nn.Sequential(
            nn.Linear(r_rrr + nobs_dim, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, r_rrr),
        )
        nn.init.zeros_(self.res_phys[-1].weight)
        nn.init.zeros_(self.res_phys[-1].bias)

        # Pure geometric mouth-orthogonalized nasal relief head (NO SH9 inside!)
        self.nasal_head = nn.Sequential(
            nn.Linear(nobs_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.nasal_head[-1].weight)
        nn.init.zeros_(self.nasal_head[-1].bias)

        # Gates: alpha_phys & alpha_gauge (hard-locked by I[N==5]!)
        self.phys_gate = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
        self.alpha_gate = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
        self.gauge_u = nn.Parameter(torch.zeros(r_rrr, r_gauge))
        self.gauge_v = nn.Parameter(torch.zeros(r_gauge, 1404))
        nn.init.normal_(self.gauge_v, std=1e-3)

        # Fix 3: Separate zero-bias post-geometric SH9 residual branch
        self.sh9_head = nn.Sequential(
            nn.Linear(sh9_dim, 32),
            nn.GELU(),
            nn.Linear(32, r_rrr, bias=False),
        )
        nn.init.zeros_(self.sh9_head[-1].weight)

    def forward(
        self,
        z_rrr: torch.Tensor,
        nobs: torch.Tensor,
        z_cam: torch.Tensor,
        nasal_w: torch.Tensor,
        V_rrr: torch.Tensor,
        b_rrr: torch.Tensor,
        sh9: torch.Tensor | None = None,
        has_rgb: float | torch.Tensor = 1.0,
        sh9_norm_q90: float = 6.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dz_phys = self.res_phys(torch.cat([z_rrr, nobs], dim=1))
        d_phys = ((z_rrr + dz_phys) @ V_rrr + b_rrr).view(-1, 468, 3)
        if self.use_nasal:
            n_delta = 0.55 * torch.tanh(self.nasal_head(nobs))
            d_phys = d_phys + n_delta.unsqueeze(1) * nasal_w.view(1, 468, 1)

        # Observability-weighted physical residual gate (smoothly in [0.55, 1.0])
        a_phys = 0.55 + 0.45 * self.phys_gate(z_cam)
        d_phys_gated = a_phys.view(-1, 1, 1) * d_phys

        # Hard I[N==5] studio gauge lock!
        n_views = z_cam[:, 7:8]
        is_five = (torch.abs(n_views - 5.0) < 0.1).float()
        a_gauge = self.alpha_gate(z_cam) * is_five
        if self.use_gauge:
            d_gauge = (z_rrr @ self.gauge_u @ self.gauge_v).view(-1, 468, 3)
        else:
            d_gauge = torch.zeros_like(d_phys)

        # Fix 3: Outer multiplicative has_rgb * alpha_sh9(SNR) gate -> EXACT 0.000000 when has_rgb=0!
        if self.use_sh9 and sh9 is not None:
            hr = float(has_rgb) if isinstance(has_rgb, (int, float)) else has_rgb
            if isinstance(hr, float) and hr <= 0.0:
                d_sh9 = torch.zeros_like(d_phys)
            else:
                s_norm = torch.linalg.norm(sh9, dim=-1, keepdim=True)  # (B, 1)
                a_sh9 = torch.sigmoid(2.0 * (sh9_norm_q90 - s_norm)) * (s_norm > 1e-6).float()
                dz_sh9 = self.sh9_head(sh9)
                d_sh9 = (hr * a_sh9).view(-1, 1, 1) * (dz_sh9 @ V_rrr).view(-1, 468, 3)
        else:
            d_sh9 = torch.zeros_like(d_phys)

        return d_phys_gated, d_gauge, a_gauge, d_sh9


def eval_arm_metrics(
    name: str,
    oof_raw: np.ndarray,
    oof_safe: np.ndarray,
    tr_tgt: np.ndarray,
    tr_rr: np.ndarray,
    scans_aligned: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_idx: np.ndarray,
    tmpl_np: np.ndarray,
    faces_np: np.ndarray,
    ret: float,
    a_g_env0: float,
    a_g_env1: float,
    a_g_env2: float,
    env1_scan: float,
    env2_whole: float,
    runtime_s: float,
    peak_vram_mb: float,
    f17_ref_mape: float | None = None,
) -> dict[str, Any]:
    scan_vec = eval_5023_rms_mm(oof_safe, scans_aligned, scan_faces_t)
    whole_vec = np.sqrt(np.mean(np.sum((oof_safe - tr_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    nose_vec = np.sqrt(np.mean(np.sum((oof_safe[:, nose_idx] - tr_tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0
    ref_vec = np.array([abs(ratio_alar_icd(oof_safe[i]) - float(tr_rr[i])) / max(abs(float(tr_rr[i])), 1e-6) * 100.0 for i in range(len(tr_rr))])
    bary_vec = np.array([abs(ratio_alar_icd(oof_safe[i]) - ratio_alar_icd(tr_tgt[i])) / max(ratio_alar_icd(tr_tgt[i]), 1e-6) * 100.0 for i in range(len(tr_rr))])
    tip_g = (tr_tgt[:, LM_TIP, 2] - tr_tgt[:, LM_SUBNASALE, 2]) * 10.0
    tip_raw = float(np.polyfit(tip_g, (oof_raw[:, LM_TIP, 2] - oof_raw[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    tip_safe = float(np.polyfit(tip_g, (oof_safe[:, LM_TIP, 2] - oof_safe[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    ala_g = np.linalg.norm(tr_tgt[:, LM_ALA_L] - tr_tgt[:, LM_ALA_R], axis=-1) * 10.0
    ala_safe = float(np.polyfit(ala_g, np.linalg.norm(oof_safe[:, LM_ALA_L] - oof_safe[:, LM_ALA_R], axis=-1) * 10.0, 1)[0])
    flips = _s2_v132.count_flips(oof_safe, tmpl_np, faces_np)
    pre_flips = _s2_v132.count_flips(oof_raw, tmpl_np, faces_np)
    q90 = float(np.quantile(whole_vec, 0.90))
    res = {
        "arm": name,
        "runtime_s": round(runtime_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "whole_mm": float(whole_vec.mean()),
        "nose_mm": float(nose_vec.mean()),
        "scan_5023_rms_mm": float(scan_vec.mean()),
        "ref_ratio_mape": float(ref_vec.mean()),
        "f17_ref_ratio_mape": round(f17_ref_mape, 3) if f17_ref_mape is not None else None,
        "bary_ratio_mape": float(bary_vec.mean()),
        "tip_slope_raw": tip_raw,
        "tip_slope_safe": tip_safe,
        "tip_retention_pct": round(100.0 * tip_safe / max(abs(tip_raw), 1e-6), 2),
        "alar_slope_safe": ala_safe,
        "alpha_gauge_env0": round(a_g_env0, 4),
        "alpha_gauge_env1": round(a_g_env1, 4),
        "alpha_gauge_env2": round(a_g_env2, 4),
        "env1_drop234_scan5023_mm": round(env1_scan, 3),
        "env2_turntable_whole_mm": round(env2_whole, 3),
        "guard_mean_retention": round(ret, 4),
        "pre_guard_flips": pre_flips,
        "post_guard_flips": flips,
        "conformal_q90_mm": q90,
        "conformal_oof_cov_pct": float(np.mean(whole_vec <= q90) * 100.0),
        "_vecs": {"whole": whole_vec, "nose": nose_vec, "scan": scan_vec, "ref": ref_vec},
    }
    print(f"[{name}] whole={res['whole_mm']:.3f} nose={res['nose_mm']:.3f} scan5023={res['scan_5023_rms_mm']:.3f} ref={res['ref_ratio_mape']:.2f}% f17={res['f17_ref_ratio_mape']} tip={tip_raw:.3f}->{tip_safe:.3f} ({res['tip_retention_pct']:.1f}%) aG={a_g_env0:.3f}/{a_g_env1:.3f}/{a_g_env2:.3f} env1={env1_scan:.3f} env2W={env2_whole:.3f} postF={flips} vram={peak_vram_mb:.0f}MB t={res['runtime_s']}s", flush=True)
    return res


def run_arm(
    name: str,
    env_feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    Y_surf: np.ndarray,
    sh9_sum: np.ndarray,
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
    use_gauge: bool = False,
    use_nasal: bool = False,
    use_sh9: bool = False,
    use_eiv: bool = False,
    use_f17: bool = False,
    epochs: int = 180,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    faces_t = torch.from_numpy(faces_np).to(dev)
    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    nose_t = torch.from_numpy(nose_idx).to(dev)
    nasal_w_t = torch.from_numpy(nasal_w).to(dev)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.012, max_step=0.05).to(dev)
    wm.eval()
    geo_ro = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev)
    geo_ro.eval()

    oof_raw = np.zeros_like(tr_tgt)
    oof_safe = np.zeros_like(tr_tgt)
    env1_oof_safe = np.zeros_like(tr_tgt)
    env2_oof_safe = np.zeros_like(tr_tgt)
    ag0_l, ag1_l, ag2_l = [], [], []
    f17_errs = []
    max_rgb0_delta_mm = 0.0
    bundles = []

    for fi, (tr_i, va_i) in enumerate(folds):
        # Clean pre-RRR target in exact 468 frame (avoids unaligned cKDTree tangent drift!)
        # Physical RRR learns across ALL 4 envs with Direct5023Loss; Rank-16 gauge learns env0 residual.
        X0_e0_tr = env_feats["env0_clean5"][1][tr_i]
        g_bar_phys = np.zeros((1, 468, 3), dtype=np.float32)
        dY_phys_map = {e: (tr_tgt[tr_i] - env_feats[e][1][tr_i]).reshape(len(tr_i), -1) for e in ENVS}

        # Fit Whitened Rank-48 RRR across ALL 4 envs
        X_stk = np.concatenate([env_feats[e][0][tr_i] for e in ENVS], axis=0)
        Y_phys_stk = np.concatenate([dY_phys_map[e] for e in ENVS], axis=0)
        x_mu = X_stk.mean(axis=0, keepdims=True).astype(np.float32)
        x_sd = np.maximum(X_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        U_rrr, V_rrr, b_rrr = _s2_v132.fit_whitened_rrr(np.clip((X_stk - x_mu) / x_sd, -6.0, 6.0), Y_phys_stk, rank=RANK_RRR, lam=650.0)
        # Gauge target is the leftover env0 residual after Rank-48 RRR
        X_e0_n = np.clip((env_feats["env0_clean5"][0][tr_i] - x_mu) / x_sd, -6.0, 6.0)
        rrr_e0_pred = (X_e0_n @ U_rrr @ V_rrr + b_rrr).reshape(-1, 468, 3)
        dY_gauge_tr = (tr_tgt[tr_i] - X0_e0_tr - rrr_e0_pred).astype(np.float32)

        # Standardize nasal_obs & SH9 strictly inside fold
        n_stk = np.concatenate([env_feats[e][3][tr_i] for e in ENVS], axis=0)
        n_mu = n_stk.mean(axis=0, keepdims=True).astype(np.float32)
        n_sd = np.maximum(n_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        s_mu = sh9_sum[tr_i].mean(axis=0, keepdims=True).astype(np.float32)
        s_sd = np.maximum(sh9_sum[tr_i].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        sh9_tr_n = np.clip((sh9_sum[tr_i] - s_mu) / s_sd, -5.0, 5.0).astype(np.float32)
        sh9_va_n = np.clip((sh9_sum[va_i] - s_mu) / s_sd, -5.0, 5.0).astype(np.float32)
        sh9_q90 = float(np.quantile(np.linalg.norm(sh9_tr_n, axis=-1), 0.90))
        sh9_tr_t = torch.from_numpy(sh9_tr_n).to(dev)
        sh9_va_t = torch.from_numpy(sh9_va_n).to(dev)

        tr_t = {}
        va_t = {}
        for e in ENVS:
            Xtr_n = np.clip((env_feats[e][0][tr_i] - x_mu) / x_sd, -6.0, 6.0)
            Xva_n = np.clip((env_feats[e][0][va_i] - x_mu) / x_sd, -6.0, 6.0)
            tr_t[e] = {
                "z": torch.from_numpy((Xtr_n @ U_rrr).astype(np.float32)).to(dev),
                "X0": torch.from_numpy(env_feats[e][1][tr_i]).to(dev),
                "zc": torch.from_numpy(env_feats[e][2][tr_i]).to(dev),
                "no": torch.from_numpy(np.clip((env_feats[e][3][tr_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev),
            }
            va_t[e] = {
                "z": torch.from_numpy((Xva_n @ U_rrr).astype(np.float32)).to(dev),
                "X0": torch.from_numpy(env_feats[e][1][va_i]).to(dev),
                "zc": torch.from_numpy(env_feats[e][2][va_i]).to(dev),
                "no": torch.from_numpy(np.clip((env_feats[e][3][va_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev),
            }

        V_t = torch.from_numpy(V_rrr).to(dev)
        b_t = torch.from_numpy(b_rrr).to(dev)
        g_bar_t = torch.from_numpy(g_bar_phys).to(dev)
        ysurf_t = torch.from_numpy(Y_surf[tr_i]).to(dev)
        tgt_t = torch.from_numpy(tr_tgt[tr_i]).to(dev)
        dg_tgt_t = torch.from_numpy(dY_gauge_tr).to(dev)
        sc_t = torch.from_numpy(scans_aligned[tr_i]).to(dev)
        tmpl_b = tmpl_t.unsqueeze(0).expand(len(tr_i), -1, -1)

        torch.manual_seed(SEED + fi * 53)
        model = CGFv13_3Net(RANK_RRR, RANK_GAUGE, 16, sh9_dim=36, use_gauge=use_gauge, use_nasal=use_nasal, use_sh9=use_sh9).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        if name != "arm0_phys_rrr48":
            model.train()
            for ep in range(epochs):
                env_losses = []
                loss_tot = torch.tensor(0.0, device=dev)
                for e in ENVS:
                    et = tr_t[e]
                    sh_in = sh9_tr_t if (use_sh9 and e == "env0_clean5") else None
                    hr = 1.0 if sh_in is not None else 0.0
                    d_p, d_g, a_g, d_s = model(et["z"], et["no"], et["zc"], nasal_w_t, V_t, b_t, sh9=sh_in, has_rgb=hr, sh9_norm_q90=sh9_q90)
                    p_phys = et["X0"] + g_bar_t + d_p
                    l_w = torch.mean(torch.sum((p_phys - tgt_t) ** 2, dim=-1))
                    l_n = torch.mean(torch.sum((p_phys[:, nose_t] - tgt_t[:, nose_t]) ** 2, dim=-1))
                    tip_p = p_phys[:, LM_TIP, 2] - p_phys[:, LM_SUBNASALE, 2]
                    tip_g = tgt_t[:, LM_TIP, 2] - tgt_t[:, LM_SUBNASALE, 2]
                    l_tip = torch.mean((tip_p - tip_g) ** 2)
                    l_e = l_w + 3.0 * l_n + (18.0 if use_nasal else 6.0) * l_tip
                    if use_nasal:
                        l_e = l_e + 8.0 * _s2_v132.triangle_orientation_barrier_loss(p_phys, tmpl_b, faces_t, min_ratio=0.35)
                        if ep % 4 == 0 or ep > epochs - 20:
                            l_e = l_e + 0.85 * _s2_v132.differentiable_p2v_scan_loss(p_phys, sc_t, n_samples=384)
                    env_losses.append(l_e)

                    if use_gauge:
                        if e == "env0_clean5":
                            # Train gauge strictly on ΔY_gauge!
                            l_g = torch.mean(torch.sum((d_g - dg_tgt_t) ** 2, dim=-1)) + 0.25 * torch.mean((a_g - 0.96) ** 2)
                        elif e == "env2_turntable":
                            l_g = 0.8 * torch.mean(a_g ** 2)
                        elif e == "env3_selfie":
                            l_g = 0.8 * torch.mean(a_g ** 2)
                        else:
                            l_g = 0.5 * torch.mean(a_g ** 2)
                        loss_tot = loss_tot + l_g

                    if use_sh9 and e == "env0_clean5":
                        p_sh = p_phys + d_s
                        loss_tot = loss_tot + 1.0 * torch.mean(torch.sum((p_sh - tgt_t) ** 2, dim=-1)) + 0.35 * torch.mean(d_s ** 2)

                es = torch.stack(env_losses)
                loss_tot = loss_tot + es.mean() + 0.25 * es.var(unbiased=False)
                opt.zero_grad()
                loss_tot.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()

        model.eval()
        with torch.no_grad():
            def _pred(et: dict[str, torch.Tensor], sh_in: torch.Tensor | None, hr: float) -> tuple[np.ndarray, float]:
                if name == "arm0_phys_rrr48":
                    p = et["X0"] + g_bar_t + (et["z"] @ V_t + b_t).view(-1, 468, 3)
                    return p.cpu().numpy(), 0.0
                d_p, d_g, a_g, d_s = model(et["z"], et["no"], et["zc"], nasal_w_t, V_t, b_t, sh9=sh_in, has_rgb=hr, sh9_norm_q90=sh9_q90)
                p = et["X0"] + g_bar_t + d_p + (a_g.view(-1, 1, 1) * d_g if use_gauge else 0.0) + d_s
                if use_nasal:
                    p = wm(p)
                return p.cpu().numpy(), float(a_g.mean().item())

            raw_va, ag0 = _pred(va_t["env0_clean5"], sh9_va_t if use_sh9 else None, 1.0 if use_sh9 else 0.0)
            raw_va_nosh, _ = _pred(va_t["env0_clean5"], torch.randn_like(sh9_va_t) * 10.0, 0.0)
            if not use_sh9:
                # Verify zero SH9 dependence
                max_rgb0_delta_mm = max(max_rgb0_delta_mm, float(np.max(np.abs(raw_va_nosh - raw_va)) * 10.0))
            else:
                raw_va_none, _ = _pred(va_t["env0_clean5"], None, 0.0)
                max_rgb0_delta_mm = max(max_rgb0_delta_mm, float(np.max(np.abs(raw_va_nosh - raw_va_none)) * 10.0))

            raw_e1, ag1 = _pred(va_t["env1_drop234"], None, 0.0)
            raw_e2, ag2 = _pred(va_t["env2_turntable"], None, 0.0)

            tip_gain = 1.0
            tip_gt_mu = float(((tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0).mean())
            if use_eiv:
                raw_tr, _ = _pred(tr_t["env0_clean5"], sh9_tr_t if use_sh9 else None, 1.0 if use_sh9 else 0.0)
                tip_tr_p = (raw_tr[:, LM_TIP, 2] - raw_tr[:, LM_SUBNASALE, 2]) * 10.0
                tip_tr_g = (tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0
                slope_tr = max(0.55 * float(np.polyfit(tip_tr_g, tip_tr_p, 1)[0]), 0.14)
                tip_gain = float(np.clip(0.52 / slope_tr, 1.0, 2.4))
                raw_va = _s2_v132.apply_eiv_tip_slope_cal(raw_va, tip_gt_mu, tip_gain, nasal_w)
                raw_e1 = _s2_v132.apply_eiv_tip_slope_cal(raw_e1, tip_gt_mu, tip_gain, nasal_w)
                raw_e2 = _s2_v132.apply_eiv_tip_slope_cal(raw_e2, tip_gt_mu, tip_gain, nasal_w)

        safe_va, _, _ = _s2_v132.localized_zero_flip_guard(raw_va, tmpl_np, faces_np)
        safe_e1, _, _ = _s2_v132.localized_zero_flip_guard(raw_e1, tmpl_np, faces_np)
        safe_e2, _, _ = _s2_v132.localized_zero_flip_guard(raw_e2, tmpl_np, faces_np)
        oof_raw[va_i] = raw_va
        oof_safe[va_i] = safe_va
        env1_oof_safe[va_i] = safe_e1
        env2_oof_safe[va_i] = safe_e2
        ag0_l.append(ag0); ag1_l.append(ag1); ag2_l.append(ag2)

        f17_scale = 1.0
        if use_f17:
            with torch.no_grad():
                r_tr = geo_ro.raw_ratio(torch.from_numpy(safe_va).to(dev)).cpu().numpy()
                r_gt = tr_rr[va_i]
                # Fit scale on training fold predictions (simple unbiased median ratio on raw_tr if available)
                raw_tr_safe, _, _ = _s2_v132.localized_zero_flip_guard(raw_tr, tmpl_np, faces_np)
                r_tr_fit = geo_ro.raw_ratio(torch.from_numpy(raw_tr_safe).to(dev)).cpu().numpy()
                f17_scale = float(np.median(tr_rr[tr_i] / np.maximum(r_tr_fit, 1e-6)))
                r_cal = r_tr * f17_scale
                f17_errs.extend((np.abs(r_cal - r_gt) / np.maximum(r_gt, 1e-6) * 100.0).tolist())

        bundles.append({
            "x_mu": x_mu, "x_sd": x_sd,
            "U_rrr": U_rrr, "V_rrr": V_rrr, "b_rrr": b_rrr,
            "g_bar_phys": g_bar_phys,
            "n_mu": n_mu, "n_sd": n_sd,
            "s_mu": s_mu, "s_sd": s_sd,
            "sh9_q90": sh9_q90,
            "tip_gain": tip_gain, "tip_gt_mu": tip_gt_mu,
            "f17_scale": f17_scale,
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        })

    assert max_rgb0_delta_mm == 0.0, f"Fix 3 failed! has_rgb=0 delta={max_rgb0_delta_mm} mm"
    _, ret0, _ = _s2_v132.localized_zero_flip_guard(oof_raw, tmpl_np, faces_np)
    env1_scan = float(eval_5023_rms_mm(env1_oof_safe, scans_aligned, scan_faces_t).mean())
    env2_whole = float(np.mean(np.sqrt(np.mean(np.sum((env2_oof_safe - tr_tgt) ** 2, axis=-1), axis=-1)) * 10.0))
    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0
    f17_m = float(np.mean(f17_errs)) if f17_errs else None
    res = eval_arm_metrics(name, oof_raw, oof_safe, tr_tgt, tr_rr, scans_aligned, scan_faces_t, nose_idx, tmpl_np, faces_np, ret0, float(np.mean(ag0_l)), float(np.mean(ag1_l)), float(np.mean(ag2_l)), env1_scan, env2_whole, time.perf_counter() - t0, vram_mb, f17_m)
    return res, bundles, max_rgb0_delta_mm


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    me_cache = dict(np.load(OUT_DIR / "v13_3_multienv_dev_cache.npz", allow_pickle=False))
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    region_labels = cgf_cache["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    nasal_w = _s2_v132.build_mouth_ortho_nasal_weights(tmpl_np, region_labels)

    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float32)
    tr_rr = cgf_cache["tr_b_ref_ratio"].astype(np.float64)
    Y_surf = me_cache["Y_surf"].astype(np.float32)
    scan_map = {int(s): i for i, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}
    scans_aligned = np.stack([scan_cache["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(dev)
    folds = list(GroupKFold(n_splits=5).split(np.arange(len(tr_sids)), groups=tr_sids))

    sh9_npz = np.load(SH9_PATH, allow_pickle=False)
    sh9_map = {int(s): i for i, s in enumerate(sh9_npz["tr_subject"].astype(np.int64))}
    sh9_tr = np.stack([sh9_npz["tr_features"][sh9_map[int(s)]] for s in tr_sids]).astype(np.float32)
    sh9_sum = np.concatenate([sh9_tr.mean(axis=1), sh9_tr.std(axis=1)], axis=1).astype(np.float32)

    env_feats = {e: _s2_v132.build_pose_inv_features(me_cache, e, canon_663) for e in ENVS}

    a0, b0, d0 = run_arm("arm0_phys_rrr48", env_feats, Y_surf, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, normals_np, nose_idx, nasal_w, dev)
    a1, b1, d1 = run_arm("arm1_plus_strict_gauge", env_feats, Y_surf, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, normals_np, nose_idx, nasal_w, dev, use_gauge=True)
    a2, b2, d2 = run_arm("arm2_plus_nasal_eiv_f20", env_feats, Y_surf, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, normals_np, nose_idx, nasal_w, dev, use_gauge=True, use_nasal=True, use_eiv=True)
    a3, b3, d3 = run_arm("arm3_v13_3_full_sh9_f17", env_feats, Y_surf, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, normals_np, nose_idx, nasal_w, dev, use_gauge=True, use_nasal=True, use_eiv=True, use_sh9=True, use_f17=True)

    arms = [a0, a1, a2, a3]
    bmap = {"arm0_phys_rrr48": b0, "arm1_plus_strict_gauge": b1, "arm2_plus_nasal_eiv_f20": b2, "arm3_v13_3_full_sh9_f17": b3}
    paired_vs_a0 = {
        a["arm"]: {
            "whole_mm": paired_bootstrap_ci(a["_vecs"]["whole"], a0["_vecs"]["whole"], seed=SEED),
            "nose_mm": paired_bootstrap_ci(a["_vecs"]["nose"], a0["_vecs"]["nose"], seed=SEED),
            "scan_5023_rms_mm": paired_bootstrap_ci(a["_vecs"]["scan"], a0["_vecs"]["scan"], seed=SEED),
            "ref_ratio_mape": paired_bootstrap_ci(a["_vecs"]["ref"], a0["_vecs"]["ref"], seed=SEED),
        }
        for a in arms[1:]
    }

    best = a3 if a3["scan_5023_rms_mm"] <= a2["scan_5023_rms_mm"] + 0.01 else a2
    frozen_pt = OUT_DIR / "CGF-v13.3-GLR-Frozen.pt"
    torch.save({
        "version": "cgf-net-v13.3-glr",
        "selected_arm": best["arm"],
        "rank_rrr": RANK_RRR,
        "rank_gauge": RANK_GAUGE,
        "sh9_dim": 36,
        "nasal_w": nasal_w,
        "fold_bundles": bmap[best["arm"]],
        "conformal_q90_mm": best["conformal_q90_mm"],
        "has_rgb0_max_delta_mm": max(d0, d1, d2, d3),
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }, frozen_pt)
    frozen_sha = sha256_file(frozen_pt)
    report = {
        "started_utc": started,
        "total_s": round(time.perf_counter() - t_all, 2),
        "selected_arm": best["arm"],
        "has_rgb0_max_delta_mm": max(d0, d1, d2, d3),
        "frozen_pt": str(frozen_pt),
        "frozen_sha256": frozen_sha,
        "arms": [{k: v for k, v in a.items() if not k.startswith("_")} for a in arms],
        "paired_vs_arm0": paired_vs_a0,
    }
    (OUT_DIR / "step2_waterfall.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 2 v13.3] DONE in {report['total_s']}s | best={best['arm']} | scan5023={best['scan_5023_rms_mm']:.3f} | whole={best['whole_mm']:.3f} | tip={best['tip_slope_safe']:.3f} | rgb0={report['has_rgb0_max_delta_mm']} | sha={frozen_sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
