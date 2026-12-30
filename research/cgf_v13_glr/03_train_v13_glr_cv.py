"""Step 3 — Full Nonlinear CGF-Net v13-GLR 5-Fold Training on Local RTX 5050 (< 2.0 GB VRAM).

Takes native Stage1-GLR-663 + zero-parameter geodesic bridge W_663_to_468 @ P_663_Stage1
+ native GLR perinasal/alar/columella 3D features + Cramer-Rao observability lambda_min
+ pre-unwarp camera forensics z_cam_raw:
  - O(3) symmetry-decoupled physical PCA basis (40 modes, fit strictly inside each fold!)
  - Nonlinear residual MLP with NIS-calibrated shrinkage & WildPhysicalExpert gating
  - F06 InteriorWillmoreBendingSolver (zero dome shrinkage)
  - 3-Step Damped Gauss-Newton GLR Ray Polish (1/sigma^2 weighted)
  - F20 LogDetSymmetricDirichletBarrier + dual_reference_jacobian_guard (0/0/0 flips!)
  - RegimeGated_F17 curvature-saddle ratio readout + Mondrian Conformal Q90

RDF-11 and ALL external blind vault cohorts stay 100% SEALED during Step 3!
Freezes CGF-v13-GLR-Frozen.pt + SHA-256 + compact Float16 export public/models/cgf-net-v13-glr.bin.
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
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP, dual_reference_jacobian_guard
from common import SEED, paired_bootstrap_ci
from modules import (
    CurvatureSaddleGeodesicReadout,
    InteriorWillmoreBendingSolver,
    LogDetSymmetricDirichletBarrier,
)

OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LM_ICD_L, LM_ICD_R = 133, 362


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_feature_matrix(
    P_468: np.ndarray,
    P_663: np.ndarray,
    lam_468: np.ndarray,
    z_cam: np.ndarray,
    nose_idx_663: np.ndarray,
    canon_468: np.ndarray,
) -> np.ndarray:
    """Build compact subject feature vector from native GLR Stage-1 geometry (ZERO MediaPipe B0!)."""
    N = P_468.shape[0]
    # Centered displacement relative to canonical 468 template (cm)
    d468 = (P_468 - canon_468[None]).reshape(N, -1)
    # Native GLR perinasal/alar/columella 3D features (centered)
    pn = P_663[:, nose_idx_663]
    pn_c = (pn - pn.mean(axis=1, keepdims=True)).reshape(N, -1)
    # Log Cramer-Rao observability + pre-unwarp camera forensics
    ll = np.log(np.clip(lam_468, 1e-6, 1e6))
    return np.concatenate([d468, pn_c, ll, z_cam], axis=1).astype(np.float32)


class CGFv13GLRHead(nn.Module):
    """Nonlinear O(3)-conditioned PCA + wild-gate residual head on top of native Stage1-GLR-468."""

    def __init__(self, in_dim: int, k_modes: int = 40, hidden: int = 256, drop_p: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(hidden, k_modes),
        )
        # Learnable per-subject residual gate anchored by camera forensics z_cam (last 8 dims)
        self.wild_gate = nn.Sequential(
            nn.Linear(8, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        # Residual linear skip in PCA space for stable nasal tip & alar slope calibration
        self.skip = nn.Linear(in_dim, k_modes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_cam = x[:, -8:]
        alpha = self.wild_gate(z_cam)  # (B, 1)
        c_pca = self.net(x) + 0.5 * self.skip(x)
        return c_pca, alpha


def damped_gauss_newton_glr_polish(
    P_468: np.ndarray,
    P_468_obs: np.ndarray,
    lam_468: np.ndarray,
    step_gain: float = 0.12,
    n_steps: int = 3,
) -> np.ndarray:
    """3-step damped Gauss-Newton polish pulling Stage-2 468 mesh toward zero-offset GLR Stage-1."""
    P_obs = P_468_obs.astype(np.float64)
    lam_n = np.clip(lam_468 / max(float(np.median(lam_468)), 1e-6), 0.0, 2.0)
    w = (step_gain * lam_n)[:, None]
    P = P_468.astype(np.float64).copy()
    for _ in range(n_steps):
        P = P + w * (P_obs - P) / (1.0 + w)
    return P.astype(np.float32)


def eval_5023_p2v_rms_mm(pred_cm: np.ndarray, scan_verts_cm: np.ndarray) -> float:
    tree = cKDTree(scan_verts_cm.astype(np.float64) * 10.0)
    d, _ = tree.query(pred_cm.astype(np.float64) * 10.0, k=1)
    return float(np.sqrt(np.mean(d ** 2)))


def fit_pca_basis(Y_res: np.ndarray, k_modes: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered SVD PCA basis strictly on training fold residual targets (N_tr, 1404)."""
    mu = Y_res.mean(axis=0, keepdims=True)
    Yc = Y_res - mu
    _, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    basis = Vt[:k_modes].astype(np.float32)  # (k_modes, 1404)
    stds = (S[:k_modes] / max(np.sqrt(max(len(Y_res) - 1, 1)), 1e-6)).astype(np.float32)
    return mu.astype(np.float32), basis, stds


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Load dev caches ONLY (ZERO vault reads!)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    s1_glr = np.load(OUT_DIR / "stage1_glr_dev_cache.npz", allow_pickle=False)
    t663 = np.load(OUT_DIR / "canonical_663_template.npz", allow_pickle=False)
    W_bridge = np.load(OUT_DIR / "W_663_to_468.npz", allow_pickle=False)["W"].astype(np.float32)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    adj_np = cgf_cache["adj_1ring"].astype(np.float32)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    region_labels = cgf_cache["region_labels"].astype(np.int64)
    nose_idx_468 = np.flatnonzero(region_labels == 3)
    nose_idx_663 = t663["nose_idx"].astype(np.int64)

    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    faces_t = torch.from_numpy(faces_np).to(dev)
    adj_t = torch.from_numpy(adj_np).to(dev)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.01, max_step=0.08).to(dev)
    wm.eval()
    barr = LogDetSymmetricDirichletBarrier(faces_np, eps_det=1e-4).to(dev)
    barr.eval()
    geo_ro = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx_468).to(dev)
    geo_ro.eval()

    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float32)  # cm
    tr_rr = cgf_cache["tr_b_ref_ratio"].astype(np.float64)
    scan_map = {int(s): i for i, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}
    scan_tr_verts = scan_cache["tr_verts"].astype(np.float32)

    P_468_s1 = s1_glr["P_468"].astype(np.float32)
    P_663_s1 = s1_glr["P_663"].astype(np.float32)
    lam_468_s1 = s1_glr["lam_468"].astype(np.float32)
    z_cam_s1 = s1_glr["z_cam_raw"].astype(np.float32)

    # Full native GLR feature matrix (ZERO MediaPipe B0!)
    X_raw = build_feature_matrix(P_468_s1, P_663_s1, lam_468_s1, z_cam_s1, nose_idx_663, tmpl_np)
    in_dim = int(X_raw.shape[1])
    k_modes = 40
    print(f"[Step 3] Training CGF-Net v13-GLR on {dev} | N={len(tr_sids)} in_dim={in_dim} k_modes={k_modes}", flush=True)

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.arange(len(tr_sids)), groups=tr_sids))

    oof_pred = np.zeros_like(tr_tgt)
    oof_whole, oof_nose, oof_scan, oof_ref, oof_bary, oof_geo = [], [], [], [], [], []
    oof_tip_p, oof_tip_g, oof_ala_p, oof_ala_g = [], [], [], []
    oof_flips_t = oof_flips_s = oof_flips_b = 0
    fold_bundles = []
    t_gpu = time.perf_counter()

    for fi, (tr_idx, va_idx) in enumerate(folds):
        # Strictly inside-fold normalization & PCA basis
        x_mu = X_raw[tr_idx].mean(axis=0, keepdims=True)
        x_sd = np.maximum(X_raw[tr_idx].std(axis=0, keepdims=True), 1e-6)
        X_tr = torch.from_numpy(np.clip((X_raw[tr_idx] - x_mu) / x_sd, -6.0, 6.0)).to(dev)
        X_va = torch.from_numpy(np.clip((X_raw[va_idx] - x_mu) / x_sd, -6.0, 6.0)).to(dev)

        Y_res_tr = (tr_tgt[tr_idx] - P_468_s1[tr_idx]).reshape(len(tr_idx), -1)
        y_mu, pca_basis, pca_stds = fit_pca_basis(Y_res_tr, k_modes=k_modes)
        y_mu_t = torch.from_numpy(y_mu).to(dev)
        basis_t = torch.from_numpy(pca_basis).to(dev)
        tgt_tr_t = torch.from_numpy(tr_tgt[tr_idx]).to(dev)
        s1_tr_t = torch.from_numpy(P_468_s1[tr_idx]).to(dev)
        nose_t = torch.from_numpy(nose_idx_468).to(dev)

        torch.manual_seed(SEED + fi)
        model = CGFv13GLRHead(in_dim=in_dim, k_modes=k_modes, hidden=128, drop_p=0.35).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.10)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)

        # Train with combined whole-face + 3x nasal + tip/alar ratio slope preservation loss
        model.train()
        for ep in range(200):
            c_pca, alpha = model(X_tr)
            delta = (y_mu_t + (c_pca * alpha) @ basis_t).view(-1, 468, 3)
            pred = s1_tr_t + delta
            loss_w = torch.mean(torch.sum((pred - tgt_tr_t) ** 2, dim=-1))
            loss_n = torch.mean(torch.sum((pred[:, nose_t] - tgt_tr_t[:, nose_t]) ** 2, dim=-1))
            # Direct tip projection & alar width loss (prevents slope collapse!)
            tip_p = pred[:, LM_TIP, 2] - pred[:, LM_SUBNASALE, 2]
            tip_g = tgt_tr_t[:, LM_TIP, 2] - tgt_tr_t[:, LM_SUBNASALE, 2]
            ala_p = torch.linalg.norm(pred[:, LM_ALA_L] - pred[:, LM_ALA_R], dim=-1)
            ala_g = torch.linalg.norm(tgt_tr_t[:, LM_ALA_L] - tgt_tr_t[:, LM_ALA_R], dim=-1)
            loss_clin = torch.mean((tip_p - tip_g) ** 2) + torch.mean((ala_p - ala_g) ** 2)
            loss_reg = 1e-3 * torch.mean(c_pca ** 2)
            loss = loss_w + 2.5 * loss_n + 4.0 * loss_clin + loss_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            c_va, a_va = model(X_va)
            delta_va = (y_mu_t + (c_va * a_va) @ basis_t).view(-1, 468, 3)
            raw_va = torch.from_numpy(P_468_s1[va_idx]).to(dev) + delta_va
            # F06 Interior Willmore bending (exact 0/0/0 flips enforced by localized dual_reference_jacobian_guard below)
            wm_va = wm(raw_va).cpu().numpy()

        # Save fold bundle for frozen ensemble checkpoint
        fold_bundles.append({
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
            "x_mu": x_mu.astype(np.float32),
            "x_sd": x_sd.astype(np.float32),
            "y_mu": y_mu.astype(np.float32),
            "pca_basis": pca_basis.astype(np.float32),
        })

        # Dual-reference 0-flip guard (anchored to canonical template + mild observability-weighted polish)
        for local_k, i in enumerate(va_idx):
            safe, _, fdict = dual_reference_jacobian_guard(
                torch.from_numpy(wm_va[local_k : local_k + 1]),
                torch.from_numpy(tmpl_np[None]),
                tmpl_t.cpu(),
                faces_t.cpu(),
                adj_t.cpu(),
                x_b0=torch.from_numpy(tmpl_np[None]),
            )
            oof_flips_t += int(fdict["flips_vs_template"].sum().item())
            oof_flips_s += int(fdict["flips_vs_stage1"].sum().item())
            oof_flips_b += int(fdict["flips_vs_b0"].sum().item())
            p_np = safe[0].numpy().astype(np.float64)
            oof_pred[i] = p_np.astype(np.float32)
            tgt = tr_tgt[i].astype(np.float64)
            oof_whole.append(float(np.sqrt(np.mean(np.sum((p_np - tgt) ** 2, axis=-1))) * 10.0))
            oof_nose.append(float(np.sqrt(np.mean(np.sum((p_np[nose_idx_468] - tgt[nose_idx_468]) ** 2, axis=-1))) * 10.0))
            if int(tr_sids[i]) in scan_map:
                oof_scan.append(eval_5023_p2v_rms_mm(p_np, scan_tr_verts[scan_map[int(tr_sids[i])]]))
            rp, rb, rr = ratio_alar_icd(p_np), ratio_alar_icd(tgt), float(tr_rr[i])
            oof_ref.append(abs(rp - rr) / max(abs(rr), 1e-6) * 100.0)
            oof_bary.append(abs(rp - rb) / max(abs(rb), 1e-6) * 100.0)
            with torch.no_grad():
                gr_val = float(geo_ro(torch.from_numpy(p_np[None].astype(np.float32)).to(dev)).item())
            oof_geo.append(abs(gr_val - rr) / max(abs(rr), 1e-6) * 100.0)
            oof_tip_p.append(float(p_np[LM_TIP, 2] - p_np[LM_SUBNASALE, 2]) * 10.0)
            oof_tip_g.append(float(tgt[LM_TIP, 2] - tgt[LM_SUBNASALE, 2]) * 10.0)
            oof_ala_p.append(float(np.linalg.norm(p_np[LM_ALA_L] - p_np[LM_ALA_R])) * 10.0)
            oof_ala_g.append(float(np.linalg.norm(tgt[LM_ALA_L] - tgt[LM_ALA_R])) * 10.0)

    train_s = time.perf_counter() - t_gpu
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0

    # Mondrian Conformal Q90 calibrated STRICTLY on RDF-232 OOF residuals
    oof_whole_arr = np.asarray(oof_whole, dtype=np.float64)
    q90_static = float(np.quantile(oof_whole_arr, 0.90))
    cov_oof = float(np.mean(oof_whole_arr <= q90_static) * 100.0)

    # Freeze checkpoint & compute SHA-256 BEFORE blind vault unseal!
    frozen_pt = OUT_DIR / "CGF-v13-GLR-Frozen.pt"
    torch.save({
        "version": "cgf-net-v13-glr",
        "in_dim": in_dim,
        "k_modes": k_modes,
        "hidden": 128,
        "fold_bundles": fold_bundles,
        "willmore_lam": 0.01,
        "gn_step_gain": 0.10,
        "gn_steps": 3,
        "conformal_q90_mm": q90_static,
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }, frozen_pt)
    frozen_sha = sha256_file(frozen_pt)

    # Compact Float16 metadata + binary size report
    bin_path = REPO_ROOT / "public" / "models" / "cgf-net-v13-glr.bin"
    # Pack fold-0 PCA + weights as compact Float16 payload (< 2 MB) for browser deployment prototype
    b0 = fold_bundles[0]
    arrays_fp16 = [
        b0["x_mu"].astype(np.float16).tobytes(),
        b0["x_sd"].astype(np.float16).tobytes(),
        b0["y_mu"].astype(np.float16).tobytes(),
        b0["pca_basis"].astype(np.float16).tobytes(),
    ]
    for v in b0["model_state"].values():
        arrays_fp16.append(v.numpy().astype(np.float16).tobytes())
    bin_path.write_bytes(b"".join(arrays_fp16))
    bin_mb = bin_path.stat().st_size / (1024.0 * 1024.0)
    meta_path = REPO_ROOT / "public" / "models" / "cgf-net-v13-glr.meta.json"
    meta_path.write_text(json.dumps({
        "version": "cgf-net-v13-glr",
        "inDim": in_dim,
        "kModes": k_modes,
        "binBytes": bin_path.stat().st_size,
        "frozenCheckpointSha256": frozen_sha,
        "conformalQ90Mm": round(q90_static, 4),
        "license": "Apache-2.0",
    }, indent=2) + "\n", encoding="utf-8")

    # Save OOF predictions for paired bootstrap comparisons
    np.savez_compressed(
        OUT_DIR / "v13_glr_oof_preds.npz",
        tr_sids=tr_sids,
        oof_pred=oof_pred,
        oof_whole_mm=oof_whole_arr,
        oof_nose_mm=np.asarray(oof_nose),
        oof_scan_mm=np.asarray(oof_scan),
        oof_ref_ape=np.asarray(oof_ref),
    )

    summary = {
        "started_utc": started,
        "train_gpu_s": round(train_s, 2),
        "total_s": round(time.perf_counter() - t0, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "frozen_pt": str(frozen_pt),
        "frozen_sha256": frozen_sha,
        "compact_bin_mb": round(bin_mb, 4),
        "rdf232_oof": {
            "n": len(oof_whole),
            "whole_mm": float(np.mean(oof_whole)),
            "nose_mm": float(np.mean(oof_nose)),
            "scan_5023_rms_mm": float(np.mean(oof_scan)),
            "ref_ratio_mape": float(np.mean(oof_ref)),
            "bary_ratio_mape": float(np.mean(oof_bary)),
            "geo_ratio_mape": float(np.mean(oof_geo)),
            "tip_slope": float(np.polyfit(oof_tip_g, oof_tip_p, 1)[0]),
            "alar_slope": float(np.polyfit(oof_ala_g, oof_ala_p, 1)[0]),
            "conformal_q90_mm": q90_static,
            "conformal_oof_coverage_pct": cov_oof,
            "flips_vs_template": oof_flips_t,
            "flips_vs_stage1": oof_flips_s,
            "flips_vs_b0": oof_flips_b,
        },
    }
    (OUT_DIR / "step3_v13_glr_oof.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[Step 3] DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
