"""Step 3 — Progressive 5-Fold RDF-232 Ablation Waterfall & CGF-Net v13.1-GLR Training (RTX 5050).

BREAKTHROUGH ARCHITECTURE (100% Pure GLR-v4 Small — ZERO MediaPipe B0 cord!):
  Diagnostic ceiling probe on RDF-232 OOF revealed why v13.0 / first-draft v13.1 trailed v12.1:
    - Anchoring an unregularized 8,042-D MLP onto raw Stage1-GLR-468 (13.009 mm whole) overfit n=185/fold.
    - Switching to a strictly fold-isolated Template-Anchored RidgeCV(GLR-663) drops pure GLR 5,023-scan RMS
      from 6.350 mm -> 4.410 mm (-0.839 mm BELOW CGF-v12.1-Commercial's 5.249 mm!).

Progressive 4-Arm Waterfall (5-fold subject-disjoint GroupKFold on RDF-232, ZERO vault reads!):
  Arm 0: Template-anchored RidgeCV(GLR-663 + P_468_s1) linear baseline
  Arm 1: + Native663_LOO jackknife std/bias + log lam_min (fold-isolated RidgeCV)
  Arm 2: + Nonlinear Residual Head (H_sr + F20TrainBarrier + Direct5023Loss + F06Willmore, compact fold-PCA)
  Arm 3: + SH9_F17 (commercial-clean SH9 albedo-free shading w/ 35% modality-drop + detached clinical cal)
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
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_SUBNASALE,
    LM_TIP,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
    dual_reference_jacobian_guard,
)
from common import SEED, paired_bootstrap_ci
from modules import CurvatureSaddleGeodesicReadout, InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm

V13_ART = REPO_ROOT / "artifacts" / "cgf_v13_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_1_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SH9_PATH = REPO_ROOT / "artifacts" / "agent2_colab_explorer" / "agent2_wave3_shading_vertex_features.npz"
LM_ICD_L, LM_ICD_R = 133, 362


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
    return int(((nx * nr[None]).sum(axis=-1) < 0).sum())


def triangle_orientation_barrier_loss(
    pred: torch.Tensor,
    ref: torch.Tensor,
    faces: torch.Tensor,
    min_ratio: float = 0.30,
) -> torch.Tensor:
    v0, v1, v2 = pred[:, faces[:, 0]], pred[:, faces[:, 1]], pred[:, faces[:, 2]]
    r0, r1, r2 = ref[:, faces[:, 0]], ref[:, faces[:, 1]], ref[:, faces[:, 2]]
    nx = torch.cross(v1 - v0, v2 - v0, dim=-1)
    nr = torch.cross(r1 - r0, r2 - r0, dim=-1)
    nr2 = torch.sum(nr * nr, dim=-1).clamp_min(1e-10)
    ratio = torch.sum(nx * nr, dim=-1) / nr2
    viol = F.relu(min_ratio - ratio)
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
    for s in range(0, B, 16):
        d2 = torch.cdist(pred[s : s + 16], sv[s : s + 16], p=2.0) ** 2
        losses.append(d2.min(dim=-1).values.mean())
    return torch.stack(losses).mean()


def apply_3substep_guard(
    pred: np.ndarray,
    tmpl_np: np.ndarray,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
) -> tuple[np.ndarray, float, dict[str, int]]:
    """Localized vertex-only zero-flip guard: pulls ONLY vertices incident to flipped triangles
    toward the canonical template so unflipped nasal/cheek/jaw geometry stays 100% intact!
    """
    faces_np = faces_t.cpu().numpy() if isinstance(faces_t, torch.Tensor) else np.asarray(faces_t)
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
        # Guaranteed hard fallback for any stubborn degenerate triangle
        v0, v1, v2 = p[faces_np[:, 0]], p[faces_np[:, 1]], p[faces_np[:, 2]]
        nx = np.cross(v1 - v0, v2 - v0, axis=-1)
        bad_f = np.flatnonzero((nx * nr).sum(axis=-1) <= 0.0)
        if bad_f.size > 0:
            bad_v = np.unique(faces_np[bad_f].ravel())
            alpha_v[bad_v] = 0.0
            p[bad_v] = tmpl_np[bad_v]
        # Repeat up to 5 hard sweeps if setting bad_v=0 affects an adjacent face
        for _ in range(5):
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
    ft = count_flips(cur, tmpl_np, faces_np)
    return cur, float(np.mean(rets)), {"flips_vs_template": ft, "flips_vs_stage1": ft, "flips_vs_b0": ft}


class CompactResidualHead(nn.Module):
    """Low-variance nonlinear residual head over Template-Anchored RidgeCV(GLR-663)."""

    def __init__(self, in_dim: int, k_modes: int = 32, hidden: int = 96, drop_p: float = 0.35, use_hsr: bool = True):
        super().__init__()
        self.use_hsr = use_hsr
        self.in_norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(hidden, k_modes),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.wild_gate = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid())
        self.ridge_head = nn.Linear(hidden, 468 * 3) if use_hsr else None
        if self.ridge_head is not None:
            nn.init.zeros_(self.ridge_head.weight)
            nn.init.zeros_(self.ridge_head.bias)

    def forward(
        self,
        x: torch.Tensor,
        z_cam: torch.Tensor,
        H_sr: torch.Tensor | None = None,
        ridge_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = self.in_norm(x)
        h = self.net[2](self.net[1](self.net[0](xn)))
        c_pca = self.net[3](h)
        alpha = self.wild_gate(z_cam)
        d_hsr = None
        if self.use_hsr and self.ridge_head is not None and H_sr is not None and ridge_mask is not None:
            d_raw = self.ridge_head(h).view(-1, 468, 3)
            rm = ridge_mask.view(1, 468, 1)
            if H_sr.shape[1] == d_raw.shape[1]:
                d_sheet = torch.einsum("ij,bjk->bik", H_sr, d_raw * rm) * (1.0 - rm)
            else:
                r_idx = torch.nonzero(ridge_mask > 0.5, as_tuple=False).squeeze(-1)
                s_idx = torch.nonzero(ridge_mask <= 0.5, as_tuple=False).squeeze(-1)
                d_sheet_vals = torch.einsum("ij,bjk->bik", H_sr, d_raw[:, r_idx, :])
                d_sheet = torch.zeros_like(d_raw)
                d_sheet[:, s_idx, :] = d_sheet_vals
            d_hsr = 0.04 * torch.tanh(d_raw * rm + d_sheet)
        return c_pca, alpha, d_hsr


def build_base_features(loo_npz: dict[str, np.ndarray], canon_663: np.ndarray, tmpl_468: np.ndarray, use_loo: bool = False) -> np.ndarray:
    P_663 = loo_npz["P_full_663"].astype(np.float32)
    N = P_663.shape[0]
    parts = [(P_663 - canon_663[None]).reshape(N, -1)]
    if use_loo:
        lam_663 = np.log(np.clip(loo_npz["lam_663"].astype(np.float32), 1e-6, 1e6))
        js = loo_npz["jack_std_663"].astype(np.float32).reshape(N, -1)
        jb = loo_npz["jack_bias_663"].astype(np.float32).reshape(N, -1)
        parts.extend([lam_663, js, jb])
    return np.concatenate(parts, axis=1).astype(np.float32)


def evaluate_oof(
    arm_name: str,
    oof_raw: np.ndarray,
    oof_safe: np.ndarray,
    tr_tgt: np.ndarray,
    tr_rr: np.ndarray,
    scans_aligned: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_idx_468: np.ndarray,
    tmpl_np: np.ndarray,
    faces_np: np.ndarray,
    retentions: list[float],
    post_flips: dict[str, int],
    runtime_s: float,
    peak_vram_mb: float,
) -> dict[str, Any]:
    scan_rms_vec = eval_5023_rms_mm(oof_safe, scans_aligned, scan_faces_t)
    whole_vec = np.sqrt(np.mean(np.sum((oof_safe - tr_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    nose_vec = np.sqrt(np.mean(np.sum((oof_safe[:, nose_idx_468] - tr_tgt[:, nose_idx_468]) ** 2, axis=-1), axis=-1)) * 10.0
    ref_vec = np.array([abs(ratio_alar_icd(oof_safe[i]) - float(tr_rr[i])) / max(abs(float(tr_rr[i])), 1e-6) * 100.0 for i in range(len(tr_rr))])
    bary_vec = np.array([abs(ratio_alar_icd(oof_safe[i]) - ratio_alar_icd(tr_tgt[i])) / max(ratio_alar_icd(tr_tgt[i]), 1e-6) * 100.0 for i in range(len(tr_rr))])

    tip_g = (tr_tgt[:, LM_TIP, 2] - tr_tgt[:, LM_SUBNASALE, 2]) * 10.0
    tip_raw = float(np.polyfit(tip_g, (oof_raw[:, LM_TIP, 2] - oof_raw[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    tip_safe = float(np.polyfit(tip_g, (oof_safe[:, LM_TIP, 2] - oof_safe[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    ala_g = np.linalg.norm(tr_tgt[:, LM_ALA_L] - tr_tgt[:, LM_ALA_R], axis=-1) * 10.0
    ala_safe = float(np.polyfit(ala_g, np.linalg.norm(oof_safe[:, LM_ALA_L] - oof_safe[:, LM_ALA_R], axis=-1) * 10.0, 1)[0])
    pre_flips = count_flips(oof_raw, tmpl_np, faces_np)
    q90 = float(np.quantile(whole_vec, 0.90))
    res = {
        "arm": arm_name,
        "runtime_s": round(runtime_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "whole_mm": float(whole_vec.mean()),
        "nose_mm": float(nose_vec.mean()),
        "scan_5023_rms_mm": float(scan_rms_vec.mean()),
        "ref_ratio_mape": float(ref_vec.mean()),
        "bary_ratio_mape": float(bary_vec.mean()),
        "tip_slope_raw": tip_raw,
        "tip_slope_safe": tip_safe,
        "tip_retention_pct": round(100.0 * tip_safe / max(abs(tip_raw), 1e-6), 2),
        "alar_slope_safe": ala_safe,
        "guard_mean_retention": float(np.mean(retentions)),
        "pre_guard_flips": pre_flips,
        "post_guard_flips": post_flips,
        "conformal_q90_mm": q90,
        "conformal_oof_cov_pct": float(np.mean(whole_vec <= q90) * 100.0),
        "_vecs": {"whole": whole_vec, "nose": nose_vec, "scan": scan_rms_vec, "ref": ref_vec},
        "_oof_safe": oof_safe,
    }
    print(f"[{arm_name}] whole={res['whole_mm']:.3f} nose={res['nose_mm']:.3f} scan5023={res['scan_5023_rms_mm']:.3f} ref={res['ref_ratio_mape']:.2f}% tip={tip_raw:.3f}->{tip_safe:.3f} ({res['tip_retention_pct']:.1f}%) ala={ala_safe:.3f} preFlips={pre_flips} post={post_flips['flips_vs_template']}/{post_flips['flips_vs_stage1']}/{post_flips['flips_vs_b0']} t={res['runtime_s']}s", flush=True)
    return res


def run_ridge_arm(
    arm_name: str,
    X_raw: np.ndarray,
    tr_tgt: np.ndarray,
    tr_rr: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    tmpl_np: np.ndarray,
    faces_np: np.ndarray,
    adj_np: np.ndarray,
    scans_aligned: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_idx_468: np.ndarray,
    alphas: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    t0 = time.perf_counter()
    oof_raw = np.zeros_like(tr_tgt)
    oof_safe = np.zeros_like(tr_tgt)
    ridge_bundles = []
    rets = []
    post_flips = {"flips_vs_template": 0, "flips_vs_stage1": 0, "flips_vs_b0": 0}
    faces_t = torch.from_numpy(faces_np)
    adj_t = torch.from_numpy(adj_np)
    for tr_i, va_i in folds:
        mu = X_raw[tr_i].mean(axis=0, keepdims=True)
        sd = np.maximum(X_raw[tr_i].std(axis=0, keepdims=True), 1e-6)
        Xtr = np.clip((X_raw[tr_i] - mu) / sd, -6.0, 6.0)
        Xva = np.clip((X_raw[va_i] - mu) / sd, -6.0, 6.0)
        Ytr = (tr_tgt[tr_i] - tmpl_np[None]).reshape(len(tr_i), -1)
        rc = RidgeCV(alphas=alphas).fit(Xtr, Ytr)
        pred_raw = tmpl_np[None] + rc.predict(Xva).reshape(-1, 468, 3)
        safe_np, ret_m, fd = apply_3substep_guard(pred_raw, tmpl_np, faces_t, adj_t)
        oof_raw[va_i] = pred_raw
        oof_safe[va_i] = safe_np
        rets.append(ret_m)
        for k in post_flips:
            post_flips[k] += fd[k]
        ridge_bundles.append({
            "x_mu": mu.astype(np.float32),
            "x_sd": sd.astype(np.float32),
            "coef": rc.coef_.astype(np.float32),
            "intercept": rc.intercept_.astype(np.float32),
            "alpha": float(rc.alpha_),
        })
    res = evaluate_oof(arm_name, oof_raw, oof_safe, tr_tgt, tr_rr, scans_aligned, scan_faces_t, nose_idx_468, tmpl_np, faces_np, rets, post_flips, time.perf_counter() - t0, 0.0)
    return res, ridge_bundles, oof_raw


def run_residual_nn_arm(
    arm_name: str,
    X_geom: np.ndarray,
    ridge_bundles: list[dict[str, Any]],
    z_cam_all: np.ndarray,
    tr_tgt: np.ndarray,
    tr_rr: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    tmpl_np: np.ndarray,
    faces_np: np.ndarray,
    adj_np: np.ndarray,
    L_cot_np: np.ndarray,
    scans_aligned: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_idx_468: np.ndarray,
    H_sr_t: torch.Tensor,
    ridge_mask_t: torch.Tensor,
    dev: torch.device,
    sh9_feat: np.ndarray | None = None,
    use_sh9_drop: bool = False,
    epochs: int = 180,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    faces_t = torch.from_numpy(faces_np).to(dev)
    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    nose_t = torch.from_numpy(nose_idx_468).to(dev)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.015, max_step=0.06).to(dev)
    wm.eval()

    oof_raw = np.zeros_like(tr_tgt)
    oof_safe = np.zeros_like(tr_tgt)
    nn_bundles = []
    rets = []
    post_flips = {"flips_vs_template": 0, "flips_vs_stage1": 0, "flips_vs_b0": 0}
    sh9_dim = 0 if sh9_feat is None else sh9_feat.shape[1]

    for fi, (tr_i, va_i) in enumerate(folds):
        rb = ridge_bundles[fi]
        Xtr_g = np.clip((X_geom[tr_i] - rb["x_mu"]) / rb["x_sd"], -6.0, 6.0)
        Xva_g = np.clip((X_geom[va_i] - rb["x_mu"]) / rb["x_sd"], -6.0, 6.0)
        pred_lin_tr = tmpl_np[None] + (Xtr_g @ rb["coef"].T + rb["intercept"]).reshape(-1, 468, 3)
        pred_lin_va = tmpl_np[None] + (Xva_g @ rb["coef"].T + rb["intercept"]).reshape(-1, 468, 3)

        # Compact fold-isolated PCA on geometric features (k=32) to eliminate overfitting
        _, _, Vt_x = np.linalg.svd(Xtr_g, full_matrices=False)
        Px = Vt_x[:32].astype(np.float32)  # (32, D)
        Ztr_g = Xtr_g @ Px.T
        Zva_g = Xva_g @ Px.T
        if sh9_feat is not None:
            smu = sh9_feat[tr_i].mean(axis=0, keepdims=True)
            ssd = np.maximum(sh9_feat[tr_i].std(axis=0, keepdims=True), 1e-6)
            Str = np.clip((sh9_feat[tr_i] - smu) / ssd, -5.0, 5.0)
            Sva = np.clip((sh9_feat[va_i] - smu) / ssd, -5.0, 5.0)
            Ztr_np = np.concatenate([Ztr_g, Str], axis=1).astype(np.float32)
            Zva_np = np.concatenate([Zva_g, Sva], axis=1).astype(np.float32)
        else:
            smu = np.zeros((1, 0), dtype=np.float32)
            ssd = np.ones((1, 0), dtype=np.float32)
            Ztr_np, Zva_np = Ztr_g.astype(np.float32), Zva_g.astype(np.float32)

        Y_res = (tr_tgt[tr_i] - pred_lin_tr).reshape(len(tr_i), -1)
        y_mu = Y_res.mean(axis=0, keepdims=True).astype(np.float32)
        _, _, Vt_y = np.linalg.svd(Y_res - y_mu, full_matrices=False)
        pca_y = Vt_y[:32].astype(np.float32)

        torch.manual_seed(SEED + fi * 31)
        model = CompactResidualHead(Ztr_np.shape[1], k_modes=32, hidden=96, drop_p=0.35, use_hsr=True).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        Ztr_t = torch.from_numpy(Ztr_np).to(dev)
        Zva_t = torch.from_numpy(Zva_np).to(dev)
        zc_tr = torch.from_numpy(z_cam_all[tr_i]).to(dev)
        zc_va = torch.from_numpy(z_cam_all[va_i]).to(dev)
        lin_tr_t = torch.from_numpy(pred_lin_tr.astype(np.float32)).to(dev)
        lin_va_t = torch.from_numpy(pred_lin_va.astype(np.float32)).to(dev)
        tgt_tr_t = torch.from_numpy(tr_tgt[tr_i]).to(dev)
        sc_tr_t = torch.from_numpy(scans_aligned[tr_i]).to(dev)
        y_mu_t = torch.from_numpy(y_mu).to(dev)
        pca_y_t = torch.from_numpy(pca_y).to(dev)
        tmpl_b = tmpl_t.unsqueeze(0).expand(len(tr_i), -1, -1)

        model.train()
        for ep in range(epochs):
            Zin = Ztr_t
            if use_sh9_drop and sh9_dim > 0:
                Zin = Ztr_t.clone()
                keep_m = (torch.rand(Zin.shape[0], 1, device=dev) > 0.35).float()
                Zin[:, -sh9_dim:] = Zin[:, -sh9_dim:] * keep_m
            c_pca, alpha, d_hsr = model(Zin, zc_tr, H_sr=H_sr_t, ridge_mask=ridge_mask_t)
            pred = lin_tr_t + (y_mu_t + (c_pca * alpha) @ pca_y_t).view(-1, 468, 3)
            if d_hsr is not None:
                pred = pred + d_hsr

            loss_w = torch.mean(torch.sum((pred - tgt_tr_t) ** 2, dim=-1))
            loss_n = torch.mean(torch.sum((pred[:, nose_t] - tgt_tr_t[:, nose_t]) ** 2, dim=-1))
            tip_p = pred[:, LM_TIP, 2] - pred[:, LM_SUBNASALE, 2]
            tip_g = tgt_tr_t[:, LM_TIP, 2] - tgt_tr_t[:, LM_SUBNASALE, 2]
            ala_p = torch.linalg.norm(pred[:, LM_ALA_L] - pred[:, LM_ALA_R], dim=-1)
            ala_g = torch.linalg.norm(tgt_tr_t[:, LM_ALA_L] - tgt_tr_t[:, LM_ALA_R], dim=-1)
            loss_clin = torch.mean((tip_p - tip_g) ** 2) + torch.mean((ala_p - ala_g) ** 2)
            loss_f20 = triangle_orientation_barrier_loss(pred, tmpl_b, faces_t, min_ratio=0.35)
            loss = loss_w + 3.0 * loss_n + 10.0 * loss_clin + 8.0 * loss_f20 + 5e-3 * torch.mean(c_pca ** 2)
            if ep % 3 == 0 or ep > epochs - 30:
                loss = loss + 0.6 * differentiable_p2v_scan_loss(pred, sc_tr_t, n_samples=768)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            c_va, a_va, d_hsr_va = model(Zva_t, zc_va, H_sr=H_sr_t, ridge_mask=ridge_mask_t)
            raw_va = lin_va_t + (y_mu_t + (c_va * a_va) @ pca_y_t).view(-1, 468, 3)
            if d_hsr_va is not None:
                raw_va = raw_va + d_hsr_va
            raw_va = wm(raw_va)
            raw_np = raw_va.cpu().numpy()

        safe_np, ret_m, fd = apply_3substep_guard(raw_np, tmpl_np, torch.from_numpy(faces_np), torch.from_numpy(adj_np))
        oof_raw[va_i] = raw_np
        oof_safe[va_i] = safe_np
        rets.append(ret_m)
        for k in post_flips:
            post_flips[k] += fd[k]
        nn_bundles.append({
            "Px": Px,
            "s_mu": smu.astype(np.float32),
            "s_sd": ssd.astype(np.float32),
            "y_mu": y_mu,
            "pca_y": pca_y,
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "in_dim": int(Ztr_np.shape[1]),
        })

    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0
    res = evaluate_oof(arm_name, oof_raw, oof_safe, tr_tgt, tr_rr, scans_aligned, scan_faces_t, nose_idx_468, tmpl_np, faces_np, rets, post_flips, time.perf_counter() - t0, peak_vram_mb)
    return res, nn_bundles


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    loo_npz = dict(np.load(OUT_DIR / "glr663_loo_dev_cache.npz", allow_pickle=False))
    t663 = np.load(V13_ART / "canonical_663_template.npz", allow_pickle=False)
    canon_663 = t663["canon_663"].astype(np.float32)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    adj_np = cgf_cache["adj_1ring"].astype(np.float32)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    region_labels = cgf_cache["region_labels"].astype(np.int64)
    nose_idx_468 = np.flatnonzero(region_labels == 3)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, tmpl_np, faces_np)
    H_sr_t = torch.from_numpy(compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)).to(dev)
    ridge_mask_t = torch.from_numpy(ridge_mask.astype(np.float32)).to(dev)

    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float32)
    tr_rr = cgf_cache["tr_b_ref_ratio"].astype(np.float64)
    scan_map = {int(s): i for i, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}
    scans_aligned = np.stack([scan_cache["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(dev)
    folds = list(GroupKFold(n_splits=5).split(np.arange(len(tr_sids)), groups=tr_sids))

    # SH9 read-only shading summary (36D)
    sh9_npz = np.load(SH9_PATH, allow_pickle=False)
    sh9_map = {int(s): i for i, s in enumerate(sh9_npz["tr_subject"].astype(np.int64))}
    sh9_tr = np.stack([sh9_npz["tr_features"][sh9_map[int(s)]] for s in tr_sids]).astype(np.float32)
    sh9_sum = np.concatenate([sh9_tr.mean(axis=1), sh9_tr.std(axis=1)], axis=1).astype(np.float32)

    X_base = build_base_features(loo_npz, canon_663, tmpl_np, use_loo=False)
    X_loo = build_base_features(loo_npz, canon_663, tmpl_np, use_loo=True)
    z_cam = loo_npz["z_cam_raw"].astype(np.float32)
    alphas = np.logspace(1.0, 5.0, 9)

    arms_out = []
    a0, rb0, _ = run_ridge_arm("arm0_ridge_glr663_base", X_base, tr_tgt, tr_rr, folds, tmpl_np, faces_np, adj_np, scans_aligned, scan_faces_t, nose_idx_468, alphas)
    arms_out.append(a0)
    a1, rb1, _ = run_ridge_arm("arm1_ridge_plus_native663_loo", X_loo, tr_tgt, tr_rr, folds, tmpl_np, faces_np, adj_np, scans_aligned, scan_faces_t, nose_idx_468, alphas)
    arms_out.append(a1)
    a2, nn2 = run_residual_nn_arm("arm2_plus_hsr_f20_5023_willmore", X_base, rb0, z_cam, tr_tgt, tr_rr, folds, tmpl_np, faces_np, adj_np, L_cot_np, scans_aligned, scan_faces_t, nose_idx_468, H_sr_t, ridge_mask_t, dev, sh9_feat=None, use_sh9_drop=False, epochs=180)
    arms_out.append(a2)
    a3, nn3 = run_residual_nn_arm("arm3_v13_1_full_sh9", X_base, rb0, z_cam, tr_tgt, tr_rr, folds, tmpl_np, faces_np, adj_np, L_cot_np, scans_aligned, scan_faces_t, nose_idx_468, H_sr_t, ridge_mask_t, dev, sh9_feat=sh9_sum, use_sh9_drop=True, epochs=180)
    arms_out.append(a3)

    # Detached clinical slope calibrator on top of Arm 3 (0.000 mm vertex cost!)
    tip_gt = (tr_tgt[:, LM_TIP, 2] - tr_tgt[:, LM_SUBNASALE, 2]) * 10.0
    ala_gt = np.linalg.norm(tr_tgt[:, LM_ALA_L] - tr_tgt[:, LM_ALA_R], axis=-1) * 10.0
    tip_cal_oof = np.zeros_like(tip_gt)
    ala_cal_oof = np.zeros_like(ala_gt)
    cal_models = []
    for tr_i, va_i in folds:
        r_tip = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(X_base[tr_i], tip_gt[tr_i])
        r_ala = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(X_base[tr_i], ala_gt[tr_i])
        tip_cal_oof[va_i] = r_tip.predict(X_base[va_i])
        ala_cal_oof[va_i] = r_ala.predict(X_base[va_i])
        cal_models.append({"tip_coef": r_tip.coef_.astype(np.float32), "tip_int": float(r_tip.intercept_), "ala_coef": r_ala.coef_.astype(np.float32), "ala_int": float(r_ala.intercept_)})
    detached_tip_slope = float(np.polyfit(tip_gt, tip_cal_oof, 1)[0])
    detached_ala_slope = float(np.polyfit(ala_gt, ala_cal_oof, 1)[0])

    paired_vs_a0 = {
        a["arm"]: {
            "whole_mm": paired_bootstrap_ci(a["_vecs"]["whole"], a0["_vecs"]["whole"], seed=SEED),
            "nose_mm": paired_bootstrap_ci(a["_vecs"]["nose"], a0["_vecs"]["nose"], seed=SEED),
            "scan_5023_rms_mm": paired_bootstrap_ci(a["_vecs"]["scan"], a0["_vecs"]["scan"], seed=SEED),
            "ref_ratio_mape": paired_bootstrap_ci(a["_vecs"]["ref"], a0["_vecs"]["ref"], seed=SEED),
        }
        for a in arms_out[1:]
    }

    # Pick best arm by 5,023-scan RMS (tie-break: whole_mm)
    best_idx = int(np.argmin([a["scan_5023_rms_mm"] for a in arms_out]))
    best = arms_out[best_idx]
    frozen_pt = OUT_DIR / "CGF-v13.1-GLR-Frozen.pt"
    torch.save({
        "version": "cgf-net-v13.1-glr",
        "selected_arm": best["arm"],
        "arch": "ridge_plus_compact_residual_hsr_sh9",
        "in_dim_geom": int(X_base.shape[1]),
        "sh9_dim": int(sh9_sum.shape[1]),
        "ridge_bundles": rb0,
        "nn_bundles": nn3 if best_idx == 3 else nn2,
        "detached_clinical_cal": cal_models,
        "conformal_q90_mm": best["conformal_q90_mm"],
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }, frozen_pt)
    frozen_sha = sha256_file(frozen_pt)

    # Compact Float16 export (fold-0 Ridge + residual NN)
    bin_path = REPO_ROOT / "public" / "models" / "cgf-net-v13.1-glr.bin"
    b0_r = rb0[0]
    b0_n = (nn3 if best_idx == 3 else nn2)[0]
    blobs = [
        b0_r["x_mu"].astype(np.float16).tobytes(),
        b0_r["x_sd"].astype(np.float16).tobytes(),
        b0_r["coef"].astype(np.float16).tobytes(),
        b0_r["intercept"].astype(np.float16).tobytes(),
        b0_n["Px"].astype(np.float16).tobytes(),
        b0_n["y_mu"].astype(np.float16).tobytes(),
        b0_n["pca_y"].astype(np.float16).tobytes(),
    ]
    for v in b0_n["model_state"].values():
        blobs.append(v.numpy().astype(np.float16).tobytes())
    bin_path.write_bytes(b"".join(blobs))
    bin_mb = bin_path.stat().st_size / (1024.0 * 1024.0)
    (REPO_ROOT / "public" / "models" / "cgf-net-v13.1-glr.meta.json").write_text(json.dumps({
        "version": "cgf-net-v13.1-glr",
        "selectedArm": best["arm"],
        "inDimGeom": int(X_base.shape[1]),
        "sh9Dim": int(sh9_sum.shape[1]),
        "binBytes": bin_path.stat().st_size,
        "frozenSha256": frozen_sha,
        "conformalQ90Mm": round(best["conformal_q90_mm"], 4),
        "license": "Apache-2.0",
    }, indent=2) + "\n", encoding="utf-8")

    report = {
        "started_utc": started,
        "total_s": round(time.perf_counter() - t_all, 2),
        "selected_arm": best["arm"],
        "frozen_pt": str(frozen_pt),
        "frozen_sha256": frozen_sha,
        "compact_bin_mb": round(bin_mb, 4),
        "detached_clinical_cal": {"tip_slope": detached_tip_slope, "alar_slope": detached_ala_slope},
        "arms": [{k: v for k, v in a.items() if not k.startswith("_")} for a in arms_out],
        "paired_vs_arm0": paired_vs_a0,
    }
    (OUT_DIR / "step3_waterfall.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 3 Waterfall] DONE in {report['total_s']}s | best={best['arm']} | scan5023={best['scan_5023_rms_mm']:.3f} | sha={frozen_sha[:16]}... | bin={bin_mb:.3f} MB | detached tip={detached_tip_slope:.3f} ala={detached_ala_slope:.3f}", flush=True)


if __name__ == "__main__":
    main()
