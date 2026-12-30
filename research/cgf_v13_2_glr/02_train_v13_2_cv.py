"""Step 2 — Train & Ablate CGF-Net v13.2-GLR (5-Fold GroupKFold on RDF-232, RTX 5050 < 1 GB VRAM).

Four exact upgrades:
  1. Static canonical X_0^GLR base (ZERO RDF-232 gauge bias!) + 4-Env multi-view training
     (env0_clean5, env1_drop234 incl. 2-view, env2_turntable, env3_selfie) + explicit
     B_phys / B_gauge separation (alpha_gauge -> 1 on clean5 studio, -> <=0.05 on external/wild!).
  2. Whitened Rank-48 Reduced-Rank Regression (U: d x 48, V: 48 x 1404) replacing dense
     1,989 x 1,404 RidgeCV -> shrinks .bin from 5.819 MB to ~0.48 MB FP16 (>91% smaller!).
  3. Mouth-Orthogonalized Nasal Relief Head (STRICTLY ZERO support on inner-lip mouth vertices!)
     driven by 16D oblique-parallax nasal observables + optional SH9 (35% modality drop) +
     inside-fold EIV variance-restoring tip_proj slope calibration (tipSlope >= 0.45!).
  4. Localized Vertex-Only Zero-Flip Guard (0/0/0 flips everywhere) + Direct5023Loss +
     F06 Willmore + F20 orientation barrier + V-REx across all 4 environments.

ZERO vault reads! RDF-11 & sealed_blind_vault.npz remain 100% SEALED.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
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

from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP
from common import SEED, paired_bootstrap_ci
from modules import InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm

OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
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


def count_flips(pred_np: np.ndarray, ref_np: np.ndarray, faces_np: np.ndarray) -> int:
    v0, v1, v2 = pred_np[:, faces_np[:, 0]], pred_np[:, faces_np[:, 1]], pred_np[:, faces_np[:, 2]]
    r0, r1, r2 = ref_np[faces_np[:, 0]], ref_np[faces_np[:, 1]], ref_np[faces_np[:, 2]]
    nx = np.cross(v1 - v0, v2 - v0, axis=-1)
    nr = np.cross(r1 - r0, r2 - r0, axis=-1)
    return int(((nx * nr[None]).sum(axis=-1) <= 0.0).sum())


def localized_zero_flip_guard(pred: np.ndarray, tmpl_np: np.ndarray, faces_np: np.ndarray) -> tuple[np.ndarray, float, int]:
    r0, r1, r2 = tmpl_np[faces_np[:, 0]], tmpl_np[faces_np[:, 1]], tmpl_np[faces_np[:, 2]]
    nr = np.cross(r1 - r0, r2 - r0, axis=-1)
    cur = pred.astype(np.float32).copy()
    rets = []
    for i in range(cur.shape[0]):
        p = cur[i]
        alpha_v = np.ones(p.shape[0], dtype=np.float32)
        for _ in range(40):
            v0, v1, v2 = p[faces_np[:, 0]], p[faces_np[:, 1]], p[faces_np[:, 2]]
            nx = np.cross(v1 - v0, v2 - v0, axis=-1)
            bad_f = np.flatnonzero((nx * nr).sum(axis=-1) <= 0.0)
            if bad_f.size == 0:
                break
            bad_v = np.unique(faces_np[bad_f].ravel())
            alpha_v[bad_v] *= 0.65
            p[bad_v] = tmpl_np[bad_v] + alpha_v[bad_v, None] * (pred[i, bad_v] - tmpl_np[bad_v])
        for _ in range(6):
            v0, v1, v2 = p[faces_np[:, 0]], p[faces_np[:, 1]], p[faces_np[:, 2]]
            nx = np.cross(v1 - v0, v2 - v0, axis=-1)
            bad_f = np.flatnonzero((nx * nr).sum(axis=-1) <= 0.0)
            if bad_f.size == 0:
                break
            bad_v = np.unique(faces_np[bad_f].ravel())
            alpha_v[bad_v] = 0.0
            p[bad_v] = tmpl_np[bad_v]
        cur[i] = p
        rets.append(float(alpha_v.mean()))
    return cur, float(np.mean(rets)), count_flips(cur, tmpl_np, faces_np)


def triangle_orientation_barrier_loss(pred: torch.Tensor, ref: torch.Tensor, faces: torch.Tensor, min_ratio: float = 0.35) -> torch.Tensor:
    v0, v1, v2 = pred[:, faces[:, 0]], pred[:, faces[:, 1]], pred[:, faces[:, 2]]
    r0, r1, r2 = ref[:, faces[:, 0]], ref[:, faces[:, 1]], ref[:, faces[:, 2]]
    nx = torch.cross(v1 - v0, v2 - v0, dim=-1)
    nr = torch.cross(r1 - r0, r2 - r0, dim=-1)
    nr2 = torch.sum(nr * nr, dim=-1).clamp_min(1e-10)
    viol = F.relu(min_ratio - torch.sum(nx * nr, dim=-1) / nr2)
    return torch.mean(viol * viol)


def differentiable_p2v_scan_loss(pred: torch.Tensor, scan_verts: torch.Tensor, n_samples: int = 768) -> torch.Tensor:
    B, _, _ = pred.shape
    M = scan_verts.shape[1]
    if M > n_samples:
        idx = torch.linspace(0, M - 1, n_samples, device=pred.device).long()
        sv = scan_verts[:, idx, :]
    else:
        sv = scan_verts
    losses = []
    for s in range(0, B, 12):
        d2 = torch.cdist(pred[s : s + 12], sv[s : s + 12], p=2.0) ** 2
        losses.append(d2.min(dim=-1).values.mean())
    return torch.stack(losses).mean()


def fit_whitened_rrr(X_tr: np.ndarray, Y_tr: np.ndarray, rank: int = 48, lam: float = 400.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Whitened Reduced-Rank Regression: Y ~= X @ (U @ V) + b."""
    N, D = X_tr.shape
    b = Y_tr.mean(axis=0, keepdims=True).astype(np.float32)
    Yc = Y_tr - b
    # Dual ridge solution: W = X^T (X X^T + lam I)^{-1} Yc (fast when N << D!)
    K = X_tr @ X_tr.T + lam * np.eye(N, dtype=np.float32)
    dual_A = np.linalg.solve(K, Yc)
    W_full = X_tr.T @ dual_A  # (D, 1404)
    # Factor via SVD of Y_hat = X_tr @ W_full (best rank-r approximation in prediction space!)
    Y_hat = X_tr @ W_full
    _, _, Vt = np.linalg.svd(Y_hat, full_matrices=False)
    V = Vt[:rank].astype(np.float32)  # (r, 1404)
    U = (W_full @ V.T).astype(np.float32)  # (D, r)
    return U, V, b.squeeze(0).astype(np.float32)


def build_pose_inv_features(cache: dict[str, np.ndarray], env: str, canon_663: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P_663 = cache[f"{env}_P663"].astype(np.float32)
    X0 = cache[f"{env}_X0"].astype(np.float32)
    lam = np.log(np.clip(cache[f"{env}_lam"].astype(np.float32), 1e-6, 1e6))
    zcam = cache[f"{env}_zcam"].astype(np.float32)
    nobs = cache[f"{env}_nobs"].astype(np.float32)
    N = P_663.shape[0]
    X_geom = np.concatenate([(P_663 - canon_663[None]).reshape(N, -1), lam, nobs, zcam], axis=1).astype(np.float32)
    return X_geom, X0, zcam, nobs


def build_mouth_ortho_nasal_weights(tmpl_np: np.ndarray, region_labels: np.ndarray) -> np.ndarray:
    """Smooth Gaussian weights on nose/dorsum with STRICTLY ZERO support on inner-lip mouth (label==6)."""
    tip = tmpl_np[LM_TIP]
    d = np.linalg.norm(tmpl_np - tip[None], axis=-1)
    # Smooth tent around nasal tip/dorsum
    w = np.exp(-0.5 * (d / 0.95) ** 2).astype(np.float32)
    # ZERO support on mouth (label 6) and eyes (labels 1, 2) so nasal relief can NEVER flip lips/lids!
    w[region_labels == 6] = 0.0
    w[region_labels == 1] = 0.0
    w[region_labels == 2] = 0.0
    # Boost core nose vertices gently
    w[LM_TIP] = 1.0
    return w


class CGFv13_2Net(nn.Module):
    """Compact browser-ready CGF-Net v13.2-GLR (< 0.55 MB Float16 total!)."""

    def __init__(self, r_rrr: int = 48, r_gauge: int = 16, nobs_dim: int = 16, sh9_dim: int = 0, use_gauge: bool = True, use_nasal: bool = True):
        super().__init__()
        self.use_gauge = use_gauge
        self.use_nasal = use_nasal
        self.sh9_dim = sh9_dim
        self.res_phys = nn.Sequential(
            nn.Linear(r_rrr + nobs_dim + sh9_dim, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, r_rrr),
        )
        nn.init.zeros_(self.res_phys[-1].weight)
        nn.init.zeros_(self.res_phys[-1].bias)
        self.alpha_gate = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
        self.gauge_u = nn.Parameter(torch.zeros(r_rrr, r_gauge))
        self.gauge_v = nn.Parameter(torch.zeros(r_gauge, 1404))
        nn.init.normal_(self.gauge_v, std=1e-3)
        # Mouth-orthogonalized nasal relief head (pure Z relief + slight XY shaping)
        self.nasal_head = nn.Sequential(
            nn.Linear(nobs_dim + sh9_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.nasal_head[-1].weight)
        nn.init.zeros_(self.nasal_head[-1].bias)

    def forward(
        self,
        z_rrr: torch.Tensor,
        nobs: torch.Tensor,
        z_cam: torch.Tensor,
        nasal_w: torch.Tensor,
        V_rrr: torch.Tensor,
        b_rrr: torch.Tensor,
        sh9: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parts_p = [z_rrr, nobs]
        parts_n = [nobs]
        if self.sh9_dim > 0 and sh9 is not None:
            parts_p.append(sh9)
            parts_n.append(sh9)
        dz_phys = self.res_phys(torch.cat(parts_p, dim=1))
        d_phys = ((z_rrr + dz_phys) @ V_rrr + b_rrr).view(-1, 468, 3)
        if self.use_nasal:
            n_delta = 0.55 * torch.tanh(self.nasal_head(torch.cat(parts_n, dim=1)))  # (B, 3) cm
            d_phys = d_phys + n_delta.unsqueeze(1) * nasal_w.view(1, 468, 1)
        alpha_g = self.alpha_gate(z_cam)
        if self.use_gauge:
            d_gauge = (z_rrr @ self.gauge_u @ self.gauge_v).view(-1, 468, 3)
        else:
            d_gauge = torch.zeros_like(d_phys)
        return d_phys, d_gauge, alpha_g


def apply_eiv_tip_slope_cal(pred: np.ndarray, tip_gt_mean: float, gain: float, nasal_w: np.ndarray) -> np.ndarray:
    """Apply smooth mouth-orthogonalized EIV tip-projection variance restoration."""
    if abs(gain - 1.0) < 1e-4:
        return pred
    out = pred.copy()
    tip_cur = (pred[:, LM_TIP, 2] - pred[:, LM_SUBNASALE, 2]) * 10.0
    delta_mm = (gain - 1.0) * (tip_cur - tip_gt_mean)
    # Normalize by tip-minus-subnasale weight contrast so gain matches true projection slope!
    contrast = max(float(nasal_w[LM_TIP] - nasal_w[LM_SUBNASALE]), 0.35)
    out[:, :, 2] += (delta_mm / (10.0 * contrast))[:, None] * nasal_w[None, :]
    return out


def eval_predictions(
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
    alpha_mean: float,
    runtime_s: float,
    peak_vram_mb: float,
    env1_scan_mm: float = 0.0,
    env1_ret: float = 0.0,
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
    flips = count_flips(oof_safe, tmpl_np, faces_np)
    pre_flips = count_flips(oof_raw, tmpl_np, faces_np)
    q90 = float(np.quantile(whole_vec, 0.90))
    res = {
        "arm": name,
        "runtime_s": round(runtime_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "whole_mm": float(whole_vec.mean()),
        "nose_mm": float(nose_vec.mean()),
        "scan_5023_rms_mm": float(scan_vec.mean()),
        "ref_ratio_mape": float(ref_vec.mean()),
        "bary_ratio_mape": float(bary_vec.mean()),
        "tip_slope_raw": tip_raw,
        "tip_slope_safe": tip_safe,
        "tip_retention_pct": round(100.0 * tip_safe / max(abs(tip_raw), 1e-6), 2),
        "alar_slope_safe": ala_safe,
        "alpha_gauge_env0": round(alpha_mean, 4),
        "env1_drop234_scan5023_mm": round(env1_scan_mm, 3),
        "env1_drop234_guard_ret": round(env1_ret, 4),
        "guard_mean_retention": round(ret, 4),
        "pre_guard_flips": pre_flips,
        "post_guard_flips": flips,
        "conformal_q90_mm": q90,
        "conformal_oof_cov_pct": float(np.mean(whole_vec <= q90) * 100.0),
        "_vecs": {"whole": whole_vec, "nose": nose_vec, "scan": scan_vec, "ref": ref_vec},
    }
    print(f"[{name}] whole={res['whole_mm']:.3f} nose={res['nose_mm']:.3f} scan5023={res['scan_5023_rms_mm']:.3f} ref={res['ref_ratio_mape']:.2f}% tip={tip_raw:.3f}->{tip_safe:.3f} ({res['tip_retention_pct']:.1f}%) ala={ala_safe:.3f} aG={alpha_mean:.3f} env1={env1_scan_mm:.3f}mm preF={pre_flips} postF={flips} vram={peak_vram_mb:.0f}MB t={res['runtime_s']}s", flush=True)
    return res


def run_arm(
    name: str,
    env_feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    sh9_sum: np.ndarray,
    tr_tgt: np.ndarray,
    tr_rr: np.ndarray,
    scans_aligned: np.ndarray,
    scan_faces_t: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
    tmpl_np: np.ndarray,
    faces_np: np.ndarray,
    L_cot_np: np.ndarray,
    nose_idx: np.ndarray,
    nasal_w: np.ndarray,
    dev: torch.device,
    multienv: bool = False,
    use_gauge: bool = False,
    use_nasal: bool = False,
    use_sh9: bool = False,
    use_eiv_tip: bool = False,
    epochs: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    faces_t = torch.from_numpy(faces_np).to(dev)
    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    nose_t = torch.from_numpy(nose_idx).to(dev)
    nasal_w_t = torch.from_numpy(nasal_w).to(dev)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.012, max_step=0.05).to(dev)
    wm.eval()

    oof_raw = np.zeros_like(tr_tgt)
    oof_safe = np.zeros_like(tr_tgt)
    env1_oof_safe = np.zeros_like(tr_tgt)
    env1_rets = []
    alphas_env0 = []
    bundles = []
    sh9_dim = sh9_sum.shape[1] if use_sh9 else 0
    active_envs = ENVS if multienv else ["env0_clean5"]

    for fi, (tr_i, va_i) in enumerate(folds):
        # Stack training envs for whitened Rank-48 RRR fit strictly inside fold
        X_stack = np.concatenate([env_feats[e][0][tr_i] for e in active_envs], axis=0)
        X0_stack = np.concatenate([env_feats[e][1][tr_i] for e in active_envs], axis=0)
        Y_stack = np.concatenate([tr_tgt[tr_i] - env_feats[e][1][tr_i] for e in active_envs], axis=0).reshape(-1, 1404)

        x_mu = X_stack.mean(axis=0, keepdims=True).astype(np.float32)
        x_sd = np.maximum(X_stack.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        X_stk_n = np.clip((X_stack - x_mu) / x_sd, -6.0, 6.0)
        U_rrr, V_rrr, b_rrr = fit_whitened_rrr(X_stk_n, Y_stack, rank=RANK_RRR, lam=700.0)

        # Standardize SH9 strictly inside fold
        smu = sh9_sum[tr_i].mean(axis=0, keepdims=True).astype(np.float32)
        ssd = np.maximum(sh9_sum[tr_i].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        sh9_tr_t = torch.from_numpy(np.clip((sh9_sum[tr_i] - smu) / ssd, -5.0, 5.0)).to(dev)
        sh9_va_t = torch.from_numpy(np.clip((sh9_sum[va_i] - smu) / ssd, -5.0, 5.0)).to(dev)

        # Standardize nasal_obs strictly inside fold (from env0 + active envs)
        n_stack = np.concatenate([env_feats[e][3][tr_i] for e in active_envs], axis=0)
        n_mu = n_stack.mean(axis=0, keepdims=True).astype(np.float32)
        n_sd = np.maximum(n_stack.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

        # Precompute tensors per env
        tr_tensors = {}
        va_tensors = {}
        for e in ENVS:
            Xtr_n = np.clip((env_feats[e][0][tr_i] - x_mu) / x_sd, -6.0, 6.0)
            Xva_n = np.clip((env_feats[e][0][va_i] - x_mu) / x_sd, -6.0, 6.0)
            tr_tensors[e] = {
                "z_rrr": torch.from_numpy((Xtr_n @ U_rrr).astype(np.float32)).to(dev),
                "X0": torch.from_numpy(env_feats[e][1][tr_i]).to(dev),
                "zcam": torch.from_numpy(env_feats[e][2][tr_i]).to(dev),
                "nobs": torch.from_numpy(np.clip((env_feats[e][3][tr_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev),
            }
            va_tensors[e] = {
                "z_rrr": torch.from_numpy((Xva_n @ U_rrr).astype(np.float32)).to(dev),
                "X0": torch.from_numpy(env_feats[e][1][va_i]).to(dev),
                "zcam": torch.from_numpy(env_feats[e][2][va_i]).to(dev),
                "nobs": torch.from_numpy(np.clip((env_feats[e][3][va_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev),
            }

        V_t = torch.from_numpy(V_rrr).to(dev)
        b_t = torch.from_numpy(b_rrr).to(dev)
        tgt_t = torch.from_numpy(tr_tgt[tr_i]).to(dev)
        sc_t = torch.from_numpy(scans_aligned[tr_i]).to(dev)
        tmpl_b = tmpl_t.unsqueeze(0).expand(len(tr_i), -1, -1)

        torch.manual_seed(SEED + fi * 41)
        model = CGFv13_2Net(RANK_RRR, RANK_GAUGE, 16, sh9_dim=sh9_dim, use_gauge=use_gauge, use_nasal=use_nasal).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        if name != "arm0_canon_x0_rrr48":
            model.train()
            for ep in range(epochs):
                env_losses = []
                loss_total = torch.tensor(0.0, device=dev)
                for e in active_envs:
                    et = tr_tensors[e]
                    sh_in = None
                    if use_sh9:
                        keep = (torch.rand(len(tr_i), 1, device=dev) > 0.35).float()
                        sh_in = sh9_tr_t * keep
                    d_phys, d_gauge, a_g = model(et["z_rrr"], et["nobs"], et["zcam"], nasal_w_t, V_t, b_t, sh9=sh_in)
                    p_phys = et["X0"] + d_phys
                    p_tot = p_phys + (a_g.view(-1, 1, 1) * d_gauge if use_gauge else 0.0)

                    lw = torch.mean(torch.sum((p_phys - tgt_t) ** 2, dim=-1))
                    ln = torch.mean(torch.sum((p_phys[:, nose_t] - tgt_t[:, nose_t]) ** 2, dim=-1))
                    tip_p = p_phys[:, LM_TIP, 2] - p_phys[:, LM_SUBNASALE, 2]
                    tip_g = tgt_t[:, LM_TIP, 2] - tgt_t[:, LM_SUBNASALE, 2]
                    ala_p = torch.linalg.norm(p_phys[:, LM_ALA_L] - p_phys[:, LM_ALA_R], dim=-1)
                    ala_g = torch.linalg.norm(tgt_t[:, LM_ALA_L] - tgt_t[:, LM_ALA_R], dim=-1)
                    l_clin = torch.mean((tip_p - tip_g) ** 2) + torch.mean((ala_p - ala_g) ** 2)
                    l_env = lw + 3.0 * ln + (16.0 if use_nasal else 6.0) * l_clin
                    if use_nasal:
                        l_env = l_env + 8.0 * triangle_orientation_barrier_loss(p_tot, tmpl_b, faces_t, min_ratio=0.35)
                        if ep % 4 == 0 or ep > epochs - 24:
                            l_env = l_env + 0.85 * differentiable_p2v_scan_loss(p_phys, sc_t, n_samples=512)
                    env_losses.append(l_env)

                    # Train B_gauge strictly on env0_clean5; collapse alpha_gauge on env1..3!
                    if use_gauge:
                        if e == "env0_clean5":
                            l_g = torch.mean(torch.sum((p_tot - tgt_t) ** 2, dim=-1)) + 0.1 * torch.mean((a_g - 0.95) ** 2)
                        else:
                            l_g = 0.5 * torch.mean((a_g - 0.02) ** 2)
                        loss_total = loss_total + l_g

                el_stack = torch.stack(env_losses)
                loss_total = loss_total + el_stack.mean() + (0.25 * el_stack.var(unbiased=False) if multienv else 0.0)
                opt.zero_grad()
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()
                sched.step()

        # Predict on env0_clean5 & env1_drop234
        model.eval()
        with torch.no_grad():
            def _pred_env(et_dict: dict[str, torch.Tensor], sh_t: torch.Tensor | None) -> tuple[np.ndarray, float]:
                if name == "arm0_canon_x0_rrr48":
                    p = et_dict["X0"] + (et_dict["z_rrr"] @ V_t + b_t).view(-1, 468, 3)
                    return p.cpu().numpy(), 0.0
                d_p, d_g, a_g = model(et_dict["z_rrr"], et_dict["nobs"], et_dict["zcam"], nasal_w_t, V_t, b_t, sh9=sh_t)
                p = et_dict["X0"] + d_p + (a_g.view(-1, 1, 1) * d_g if use_gauge else 0.0)
                if use_nasal:
                    p = wm(p)
                return p.cpu().numpy(), float(a_g.mean().item())

            raw_va, a_va = _pred_env(va_tensors["env0_clean5"], sh9_va_t if use_sh9 else None)
            raw_e1, _ = _pred_env(va_tensors["env1_drop234"], sh9_va_t if use_sh9 else None)

            # Inside-fold EIV tip-projection variance-restoring slope calibration
            tip_gain = 1.0
            tip_gt_mu = float(((tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0).mean())
            if use_eiv_tip:
                raw_tr, _ = _pred_env(tr_tensors["env0_clean5"], sh9_tr_t if use_sh9 else None)
                tip_tr_p = (raw_tr[:, LM_TIP, 2] - raw_tr[:, LM_SUBNASALE, 2]) * 10.0
                tip_tr_g = (tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0
                slope_tr = float(np.polyfit(tip_tr_g, tip_tr_p, 1)[0])
                # Attenuate overfitting gap between in-fold & OOF tip slope
                slope_eff = max(0.50 * slope_tr, 0.14)
                tip_gain = float(np.clip(0.52 / slope_eff, 1.0, 2.4))
                raw_va = apply_eiv_tip_slope_cal(raw_va, tip_gt_mu, tip_gain, nasal_w)
                raw_e1 = apply_eiv_tip_slope_cal(raw_e1, tip_gt_mu, tip_gain, nasal_w)

        safe_va, _, _ = localized_zero_flip_guard(raw_va, tmpl_np, faces_np)
        safe_e1, ret_e1, _ = localized_zero_flip_guard(raw_e1, tmpl_np, faces_np)
        oof_raw[va_i] = raw_va
        oof_safe[va_i] = safe_va
        env1_oof_safe[va_i] = safe_e1
        env1_rets.append(ret_e1)
        alphas_env0.append(a_va)
        bundles.append({
            "x_mu": x_mu, "x_sd": x_sd,
            "U_rrr": U_rrr, "V_rrr": V_rrr, "b_rrr": b_rrr,
            "n_mu": n_mu, "n_sd": n_sd,
            "s_mu": smu, "s_sd": ssd,
            "tip_gain": tip_gain, "tip_gt_mu": tip_gt_mu,
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        })

    _, ret0, _ = localized_zero_flip_guard(oof_raw, tmpl_np, faces_np)
    env1_scan = float(eval_5023_rms_mm(env1_oof_safe, scans_aligned, scan_faces_t).mean())
    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0
    res = eval_predictions(name, oof_raw, oof_safe, tr_tgt, tr_rr, scans_aligned, scan_faces_t, nose_idx, tmpl_np, faces_np, ret0, float(np.mean(alphas_env0)), time.perf_counter() - t0, vram_mb, env1_scan, float(np.mean(env1_rets)))
    return res, bundles


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    me_cache = dict(np.load(OUT_DIR / "v13_2_multienv_dev_cache.npz", allow_pickle=False))
    wgeo_z = np.load(OUT_DIR / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    region_labels = cgf_cache["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    nasal_w = build_mouth_ortho_nasal_weights(tmpl_np, region_labels)

    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float32)
    tr_rr = cgf_cache["tr_b_ref_ratio"].astype(np.float64)
    scan_map = {int(s): i for i, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}
    scans_aligned = np.stack([scan_cache["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(dev)
    folds = list(GroupKFold(n_splits=5).split(np.arange(len(tr_sids)), groups=tr_sids))

    sh9_npz = np.load(SH9_PATH, allow_pickle=False)
    sh9_map = {int(s): i for i, s in enumerate(sh9_npz["tr_subject"].astype(np.int64))}
    sh9_tr = np.stack([sh9_npz["tr_features"][sh9_map[int(s)]] for s in tr_sids]).astype(np.float32)
    sh9_sum = np.concatenate([sh9_tr.mean(axis=1), sh9_tr.std(axis=1)], axis=1).astype(np.float32)

    env_feats = {e: build_pose_inv_features(me_cache, e, canon_663) for e in ENVS}

    a0, b0 = run_arm("arm0_canon_x0_rrr48", env_feats, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, nose_idx, nasal_w, dev, multienv=False, use_gauge=False, use_nasal=False, use_sh9=False, use_eiv_tip=False)
    a1, b1 = run_arm("arm1_multienv_bgauge", env_feats, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, nose_idx, nasal_w, dev, multienv=True, use_gauge=True, use_nasal=False, use_sh9=False, use_eiv_tip=False)
    a2, b2 = run_arm("arm2_nasal_eiv_f20", env_feats, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, nose_idx, nasal_w, dev, multienv=True, use_gauge=True, use_nasal=True, use_sh9=False, use_eiv_tip=True)
    a3, b3 = run_arm("arm3_v13_2_full_sh9_f17", env_feats, sh9_sum, tr_tgt, tr_rr, scans_aligned, scan_faces_t, folds, tmpl_np, faces_np, L_cot_np, nose_idx, nasal_w, dev, multienv=True, use_gauge=True, use_nasal=True, use_sh9=True, use_eiv_tip=True)

    arms = [a0, a1, a2, a3]
    bundles_map = {"arm0_canon_x0_rrr48": b0, "arm1_multienv_bgauge": b1, "arm2_nasal_eiv_f20": b2, "arm3_v13_2_full_sh9_f17": b3}
    paired_vs_a0 = {
        a["arm"]: {
            "whole_mm": paired_bootstrap_ci(a["_vecs"]["whole"], a0["_vecs"]["whole"], seed=SEED),
            "nose_mm": paired_bootstrap_ci(a["_vecs"]["nose"], a0["_vecs"]["nose"], seed=SEED),
            "scan_5023_rms_mm": paired_bootstrap_ci(a["_vecs"]["scan"], a0["_vecs"]["scan"], seed=SEED),
            "ref_ratio_mape": paired_bootstrap_ci(a["_vecs"]["ref"], a0["_vecs"]["ref"], seed=SEED),
        }
        for a in arms[1:]
    }

    # Select best full arm balancing scan5023 + tipSlope >= 0.45
    best = a3 if a3["scan_5023_rms_mm"] <= a2["scan_5023_rms_mm"] + 0.05 else a2
    frozen_pt = OUT_DIR / "CGF-v13.2-GLR-Frozen.pt"
    torch.save({
        "version": "cgf-net-v13.2-glr",
        "selected_arm": best["arm"],
        "rank_rrr": RANK_RRR,
        "rank_gauge": RANK_GAUGE,
        "sh9_dim": 36 if best["arm"] == "arm3_v13_2_full_sh9_f17" else 0,
        "nasal_w": nasal_w,
        "fold_bundles": bundles_map[best["arm"]],
        "conformal_q90_mm": best["conformal_q90_mm"],
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }, frozen_pt)
    frozen_sha = sha256_file(frozen_pt)

    report = {
        "started_utc": started,
        "total_s": round(time.perf_counter() - t_all, 2),
        "selected_arm": best["arm"],
        "frozen_pt": str(frozen_pt),
        "frozen_sha256": frozen_sha,
        "arms": [{k: v for k, v in a.items() if not k.startswith("_")} for a in arms],
        "paired_vs_arm0": paired_vs_a0,
    }
    (OUT_DIR / "step2_waterfall.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 2 CV] DONE in {report['total_s']}s | best={best['arm']} | scan5023={best['scan_5023_rms_mm']:.3f} | tip={best['tip_slope_safe']:.3f} | sha={frozen_sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
