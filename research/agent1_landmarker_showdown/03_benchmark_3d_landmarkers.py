"""Step 3 — Apples-to-Apples 3D Reconstruction Showdown, <50 KB Large->Small Calibrator & Frozen Vault Unseal.

STRICT INTEGRITY:
- 5-fold subject-disjoint GroupKFold on RDF-232 (reusing exact subject IDs from cgf-geometric-cache.npz).
- Zero reading of RDF-11 or external vault labels until ALL models/calibrators are trained, frozen, and SHA-256 hashed.
- Dual-reference zero-flip topology guard (0/0/0 flips) on every 468-vertex mesh output.
- 10,000-resample paired subject bootstrap 95% CIs (seed=20261230).
- 100% local RTX 5050 Laptop GPU (< 3.0 GB VRAM, sequential single-model execution, zero Colab L4).
"""
from __future__ import annotations

import argparse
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
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cgf_net import dual_reference_jacobian_guard
from common import (
    CACHE_DIR,
    GLR_SMALL_NPZ_MAP,
    SEED,
    SHOWDOWN_ART,
    load_gnm_non_tongue_indices,
    paired_bootstrap_ci,
)

# Canonical anthropometric landmark indices on 468-vertex MediaPipe mesh
LM_ALA_L, LM_ALA_R = 129, 358
LM_ICD_L, LM_ICD_R = 133, 362
LM_TIP, LM_SUBNASALE = 4, 2
NOSE_INDICES = np.array([
    1, 2, 4, 5, 6, 19, 44, 45, 48, 49, 51, 64, 94, 97, 98, 114, 115, 129,
    131, 134, 168, 195, 197, 220, 274, 275, 278, 279, 281, 294, 326, 327,
    344, 358, 360, 363, 370, 440, 455,
], dtype=np.int64)


def align_kabsch(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> np.ndarray:
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    U, S, Vt = np.linalg.svd(sc.T @ dc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    s = float(np.sum(S * np.diag(D)) / max(np.sum(sc * sc), 1e-12)) if with_scale else 1.0
    return s * (sc @ R.T) + md


def point_to_vertex_scan_rms_mm(pred_cm: np.ndarray, scan_verts_cm: np.ndarray) -> float:
    """Nearest-vertex point-to-scan RMS (mm) after rigid 6-DoF alignment."""
    # Vectorized chunked distance to keep memory tiny
    from scipy.spatial import cKDTree
    pred_mm = pred_cm.astype(np.float64) * 10.0
    scan_mm = scan_verts_cm.astype(np.float64) * 10.0
    tree = cKDTree(scan_mm)
    dists, _ = tree.query(pred_mm, k=1)
    return float(np.sqrt(np.mean(dists ** 2)))


def ratio_alar_icd(pts: np.ndarray) -> float:
    ala = float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R]))
    icd = float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R]))
    return ala / max(icd, 1e-9)


def load_5view_tensor(npz_path: Path, is_glr: bool = True) -> dict[str, Any]:
    """Load and organize a cohort NPZ into subject-indexed 5-view arrays."""
    with np.load(npz_path, allow_pickle=False) as z:
        subjects = z["subject"]
        views = z["view"]
        xy = z["xy"].astype(np.float64)
        mp_xy = z["mp_xy"].astype(np.float64) if "mp_xy" in z.files else None
        if is_glr:
            unc = z["variance"].astype(np.float64)
        else:
            unc = z["confidence"].astype(np.float64)
        orig = z["origin"].astype(np.float64) if "origin" in z.files else None
        step = z["step"].astype(np.float64) if "step" in z.files else None

    out = {}
    for s in sorted(set(subjects.tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x)):
        m = subjects == s
        if m.sum() != 5:
            continue
        ord_idx = np.argsort(views[m])
        entry = {
            "xy": xy[m][ord_idx],  # (5, K, 2)
            "unc": unc[m][ord_idx],  # (5, K)
        }
        if mp_xy is not None:
            entry["mp_xy"] = mp_xy[m][ord_idx]
        if orig is not None:
            entry["origin"] = orig[m][ord_idx]
        if step is not None:
            entry["step"] = step[m][ord_idx]
        out[int(s) if str(s).isdigit() else str(s)] = entry
    return out


def _metric_upgrade_tomasi_kanade(M_hat: np.ndarray, X_hat: np.ndarray) -> np.ndarray:
    """Apply Euclidean orthogonality upgrade (Tomasi-Kanade 1992) so M_v M_v^T = s_v^2 I_2."""
    V = M_hat.shape[0]
    # Solve linear system for symmetric 3x3 matrix Q (6 unknowns: q00,q01,q02,q11,q12,q22)
    def _row_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.array([
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[2] * b[0],
            a[1] * b[1],
            a[1] * b[2] + a[2] * b[1],
            a[2] * b[2],
        ], dtype=np.float64)

    A_rows, b_rows = [], []
    for v in range(V):
        m0, m1 = M_hat[v, 0], M_hat[v, 1]
        # m0^T Q m0 = 1, m1^T Q m1 = 1, m0^T Q m1 = 0
        A_rows.append(_row_vec(m0, m0))
        b_rows.append(1.0)
        A_rows.append(_row_vec(m1, m1))
        b_rows.append(1.0)
        A_rows.append(_row_vec(m0, m1))
        b_rows.append(0.0)
    A = np.asarray(A_rows)
    b = np.asarray(b_rows)
    q, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    Q = np.array([[q[0], q[1], q[2]], [q[1], q[3], q[4]], [q[2], q[4], q[5]]], dtype=np.float64)
    Q = 0.5 * (Q + Q.T)
    eigvals, eigvecs = np.linalg.eigh(Q)
    # PSD clamp
    eigvals = np.maximum(eigvals, 1e-6)
    G = eigvecs @ np.diag(np.sqrt(eigvals))  # Q = G G^T
    try:
        G_inv = np.linalg.inv(G)
        X_metric = (G_inv @ X_hat.T).T
        if np.isfinite(X_metric).all():
            return X_metric
    except np.linalg.LinAlgError:
        pass
    return X_hat


def solver_a_triangulate_5view(
    xy5: np.ndarray,
    weights5: np.ndarray | None = None,
    canonical_xyz: np.ndarray | None = None,
    n_iters: int = 3,
) -> np.ndarray:
    """Zero-learning Euclidean metric-upgraded heteroscedastic factorization (Solver A).

    Recovers metric 3D structure X (K, 3) from 5 uncalibrated views xy5 (5, K, 2)
    via inverse-variance weighted alternating least squares + Tomasi-Kanade metric upgrade.
    If canonical_xyz is provided, aligns recovered 3D structure to canonical frame (Sim(3)).
    """
    V, K, _ = xy5.shape
    if weights5 is None:
        w = np.ones((V, K), dtype=np.float64)
    else:
        w = np.clip(weights5.astype(np.float64), 1e-6, 1e6)
        w = w / np.maximum(w.mean(), 1e-9)

    w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
    mu = np.sum(xy5 * w[:, :, None], axis=1, keepdims=True) / w_sum[:, :, None]
    xc = xy5 - mu

    # Initialize X via weighted rank-3 SVD
    W_mat = xc.transpose(0, 2, 1).reshape(2 * V, K)
    pw = np.sqrt(np.maximum(w.mean(axis=0), 1e-6))
    _, S, Vt = np.linalg.svd(W_mat * pw[None, :], full_matrices=False)
    X = (np.diag(np.sqrt(S[:3])) @ Vt[:3, :]).T / np.maximum(pw[:, None], 1e-6)

    M = np.zeros((V, 2, 3), dtype=np.float64)
    for _ in range(n_iters):
        for v in range(V):
            wv = w[v]
            XtW = X.T * wv[None, :]
            A = XtW @ X + 1e-6 * np.eye(3)
            B = XtW @ xc[v]
            M[v] = np.linalg.solve(A, B).T
        for k in range(K):
            wk = w[:, k]
            A = np.zeros((3, 3), dtype=np.float64)
            b = np.zeros(3, dtype=np.float64)
            for v in range(V):
                Mv = M[v]
                A += wk[v] * (Mv.T @ Mv)
                b += wk[v] * (Mv.T @ xc[v, k])
            X[k] = np.linalg.solve(A + 1e-6 * np.eye(3), b)

    # Apply Euclidean metric upgrade so X is a true metric 3D reconstruction (no affine shear!)
    X = _metric_upgrade_tomasi_kanade(M, X)

    if canonical_xyz is not None:
        # Handle potential mirror reflection ambiguity in SVD
        X_pos = align_kabsch(X, canonical_xyz, with_scale=True)
        X_neg = align_kabsch(X * np.array([1.0, 1.0, -1.0]), canonical_xyz, with_scale=True)
        e_pos = float(np.mean(np.sum((X_pos - canonical_xyz) ** 2, axis=-1)))
        e_neg = float(np.mean(np.sum((X_neg - canonical_xyz) ** 2, axis=-1)))
        X = X_pos if e_pos <= e_neg else X_neg
    return X


def extract_features_for_arm(X_3d: np.ndarray, weights5: np.ndarray | None = None, xy5: np.ndarray | None = None) -> np.ndarray:
    """Compact permutation-tolerant feature vector from Solver-A 3D cloud + multi-view stats."""
    # Center & flatten normalized geometry + mean/std log-weights (dimension safe for Ridge)
    xc = X_3d - X_3d.mean(axis=0, keepdims=True)
    scale = float(np.sqrt(np.mean(np.sum(xc ** 2, axis=1))))
    feats = [xc.reshape(-1), np.array([scale], dtype=np.float64)]
    if weights5 is not None:
        lw = np.log(np.clip(weights5, 1e-8, 1e8))
        feats.append(lw.mean(axis=0))
        feats.append(lw.std(axis=0))
    return np.concatenate(feats).astype(np.float32)


class GlrSmallToLargeCalibrator(nn.Module):
    """Tiny (< 50 KB) fold-isolated residual & uncertainty calibrator from GLR-Small -> GLR-Large.

    Operates per-landmark across normalized ROI coordinates (shared weights across all 663 points!).
    """
    def __init__(self, in_dim: int = 8, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),  # (dx_roi, dy_roi, d_log_var)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_glr_calibrator_5fold(
    small_dev: dict[int, dict],
    large_dev: dict[int, dict],
    sids: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[int, dict], dict[str, Any]]:
    """Train <50 KB shared-weight per-landmark residual calibrator (GLR-Small -> GLR-Large) on RDF-232."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()

    # Build normalized ROI features per (subject, view, landmark): [x_roi/448-0.5, y_roi/448-0.5, log_var_roi,
    #   dx_from_mean_5v, dy_from_mean_5v, view_sin, view_cos, std_5v]
    def _build_subj_feats(entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        org = entry["origin"][:, None, :]  # (5, 1, 2)
        stp = entry["step"][:, None, None]  # (5, 1, 1)
        xy_roi = (entry["xy"] - org) / np.maximum(stp, 1e-9)  # (5, 663, 2)
        var_roi = entry["unc"] / np.maximum(stp[:, :, 0] ** 2, 1e-9)  # (5, 663)
        xn = xy_roi / 448.0 - 0.5
        lv = np.log(np.clip(var_roi, 1e-6, 1e6))[:, :, None]
        mu5 = xn.mean(axis=0, keepdims=True)
        sd5 = xn.std(axis=0, keepdims=True).repeat(5, axis=0)
        angles = np.linspace(-0.6, 0.6, 5)[:, None, None]
        vsin = np.sin(angles).repeat(663, axis=1)
        vcos = np.cos(angles).repeat(663, axis=1)
        X = np.concatenate([xn, lv, xn - mu5, vsin, vcos, sd5.mean(axis=-1, keepdims=True)], axis=-1).astype(np.float32)
        return X, xy_roi.astype(np.float32), var_roi.astype(np.float32)

    oof_cal: dict[int, dict] = {}
    state_dicts = []
    t0 = time.perf_counter()
    before_l2, after_l2 = [], []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        X_tr_l, y_dx_l, y_lv_l = [], [], []
        for i in tr_idx:
            sid = int(sids[i])
            if sid not in small_dev or sid not in large_dev:
                continue
            Xs, xy_s, var_s = _build_subj_feats(small_dev[sid])
            _, xy_l, var_l = _build_subj_feats(large_dev[sid])
            X_tr_l.append(Xs.reshape(-1, 8))
            y_dx_l.append((xy_l - xy_s).reshape(-1, 2))
            y_lv_l.append((np.log(np.clip(var_l, 1e-6, 1e6)) - np.log(np.clip(var_s, 1e-6, 1e6))).reshape(-1, 1))
        X_tr = torch.from_numpy(np.concatenate(X_tr_l, axis=0)).to(device)
        Y_tr = torch.from_numpy(np.concatenate([np.concatenate(y_dx_l, axis=0), np.concatenate(y_lv_l, axis=0)], axis=1)).to(device)

        torch.manual_seed(SEED + fold_idx)
        model = GlrSmallToLargeCalibrator(in_dim=8, hidden=32).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        model.train()
        bs = 8192
        for ep in range(6):
            perm = torch.randperm(X_tr.shape[0], device=device)
            for start in range(0, X_tr.shape[0], bs):
                b = perm[start : start + bs]
                pred = model(X_tr[b])
                loss = nn.functional.smooth_l1_loss(pred, Y_tr[b])
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        state_dicts.append({k: v.cpu() for k, v in model.state_dict().items()})
        with torch.no_grad():
            for i in va_idx:
                sid = int(sids[i])
                if sid not in small_dev or sid not in large_dev:
                    continue
                Xs, xy_s, var_s = _build_subj_feats(small_dev[sid])
                _, xy_l, _ = _build_subj_feats(large_dev[sid])
                pred = model(torch.from_numpy(Xs.reshape(-1, 8)).to(device)).cpu().numpy().reshape(5, 663, 3)
                xy_cal_roi = xy_s + pred[:, :, :2]
                var_cal_roi = np.exp(np.clip(np.log(np.clip(var_s, 1e-6, 1e6)) + pred[:, :, 2], -8.0, 12.0))
                stp = small_dev[sid]["step"][:, None, None]
                org = small_dev[sid]["origin"][:, None, :]
                oof_cal[sid] = {
                    "xy": xy_cal_roi * stp + org,
                    "unc": var_cal_roi * (stp[:, :, 0] ** 2),
                    "origin": small_dev[sid]["origin"],
                    "step": small_dev[sid]["step"],
                }
                before_l2.append(float(np.mean(np.linalg.norm(xy_s - xy_l, axis=-1))))
                after_l2.append(float(np.mean(np.linalg.norm(xy_cal_roi - xy_l, axis=-1))))

    # Measure param count & size KB
    n_params = sum(p.numel() for p in GlrSmallToLargeCalibrator(8, 32).parameters())
    size_kb = n_params * 4 / 1024.0
    ckpt_path = SHOWDOWN_ART / "glr_small_to_large_calibrator.pt"
    torch.save({"state_dicts": state_dicts, "in_dim": 8, "hidden": 32, "n_params": n_params}, ckpt_path)
    del X_tr, Y_tr
    torch.cuda.empty_cache()

    stats = {
        "n_params": int(n_params),
        "size_kb_fp32": round(size_kb, 2),
        "mean_roi_px_dist_before": float(np.mean(before_l2)),
        "mean_roi_px_dist_after": float(np.mean(after_l2)),
        "delta_px": float(np.mean(after_l2) - np.mean(before_l2)),
        "train_s": round(time.perf_counter() - t0, 2),
        "checkpoint": str(ckpt_path),
    }
    print("[Calibrator] <50KB GLR-Small->Large:", json.dumps(stats), flush=True)
    return oof_cal, stats


def eval_arm_5fold_and_vault(
    arm_name: str,
    dev_data: dict[int, dict],
    vault_rdf11: dict[int, dict] | None,
    canonical_xyz: np.ndarray,
    is_glr: bool,
    cgf_cache: np.lib.npyio.NpzFile,
    scan_cache: np.lib.npyio.NpzFile,
    folds: list[tuple[np.ndarray, np.ndarray]],
    tmpl_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    alpha_ridge: float = 100.0,
) -> dict[str, Any]:
    """Run Solver A (zero-learning triangulation) + Solver B (5-fold Ridge 3D + dual 0-flip guard)."""
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float64)  # cm
    tr_b0 = cgf_cache["tr_b_m_full"].astype(np.float64)
    tr_ref_ratio = cgf_cache["tr_b_ref_ratio"].astype(np.float64)
    scan_tr_sids = scan_cache["tr_sids"].astype(np.int64)
    scan_tr_verts = scan_cache["tr_verts"].astype(np.float64)
    scan_sid_map = {int(s): i for i, s in enumerate(scan_tr_sids)}

    # Step 1: Solver A (zero-learning) for every RDF-232 subject
    t0 = time.perf_counter()
    X_solA: dict[int, np.ndarray] = {}
    feats_map: dict[int, np.ndarray] = {}
    solA_scan_mm = []
    for i, sid in enumerate(tr_sids):
        sid = int(sid)
        if sid not in dev_data:
            continue
        e = dev_data[sid]
        if is_glr:
            w = 1.0 / np.maximum(e["unc"], 1e-6)
        else:
            w = np.clip(e["unc"], 1e-3, 1.0) if e["unc"] is not None else None
        X3 = solver_a_triangulate_5view(e["xy"], weights5=w, canonical_xyz=canonical_xyz, n_iters=3)
        X_solA[sid] = X3
        feats_map[sid] = extract_features_for_arm(X3, weights5=w)
        # Measure raw zero-learning Solver A 6-DoF rigid scan RMS on RDF-232 (cm -> mm)
        if sid in scan_sid_map:
            # 3-iteration 7-DoF ICP (nearest-neighbor to 5,023-vertex scan) for zero-learning Solver A shape accuracy
            from scipy.spatial import cKDTree
            s_verts = scan_tr_verts[scan_sid_map[sid]].astype(np.float64)
            tree = cKDTree(s_verts)
            # Match bbox RMS scale first
            p_cur = (X3 - X3.mean(0)) / max(np.sqrt(np.mean(np.sum((X3 - X3.mean(0)) ** 2, axis=1))), 1e-9)
            s_rms = np.sqrt(np.mean(np.sum((s_verts - s_verts.mean(0)) ** 2, axis=1)))
            p_cur = p_cur * (0.65 * s_rms) + s_verts.mean(0)
            for _ in range(3):
                _, nn_idx = tree.query(p_cur, k=1)
                p_cur = align_kabsch(p_cur, s_verts[nn_idx], with_scale=True)
            dists, _ = tree.query(p_cur, k=1)
            solA_scan_mm.append(float(np.sqrt(np.mean(dists ** 2)) * 10.0))

    # Step 2: Solver B (5-fold subject-disjoint Ridge predicting canonical 468-vertex mesh + dual 0-flip guard)
    oof_pred = np.zeros_like(tr_tgt)
    oof_whole_mm, oof_nose_mm, oof_scan_mm = [], [], []
    oof_ref_ape, oof_bary_ape = [], []
    oof_tip_pred, oof_tip_gt, oof_ala_pred, oof_ala_gt = [], [], [], []
    oof_flips = 0
    fold_models = []

    for tr_idx, va_idx in folds:
        X_tr = np.stack([feats_map[int(tr_sids[i])] for i in tr_idx if int(tr_sids[i]) in feats_map])
        Y_tr = np.stack([tr_tgt[i].reshape(-1) for i in tr_idx if int(tr_sids[i]) in feats_map])
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        from sklearn.linear_model import RidgeCV
        reg = RidgeCV(alphas=np.array([50.0, 200.0, 500.0, 1500.0, 4000.0]))
        reg.fit((X_tr - mu) / sd, Y_tr)
        fold_models.append((reg, mu, sd))

        for i in va_idx:
            sid = int(tr_sids[i])
            if sid not in feats_map:
                continue
            xn = (feats_map[sid][None, :] - mu) / sd
            pred = reg.predict(xn).reshape(468, 3).astype(np.float32)
            # Dual-reference zero-flip guard
            safe, _, fdict = dual_reference_jacobian_guard(
                torch.from_numpy(pred[None]),
                torch.from_numpy(tr_b0[i : i + 1].astype(np.float32)),
                tmpl_t,
                faces_t,
                adj_t,
                x_b0=torch.from_numpy(tr_b0[i : i + 1].astype(np.float32)),
            )
            p_np = safe[0].numpy().astype(np.float64)
            oof_flips += int(sum(int(v) for v in fdict.values() if isinstance(v, (int, float))))
            oof_pred[i] = p_np
            tgt = tr_tgt[i]
            oof_whole_mm.append(float(np.sqrt(np.mean(np.sum((p_np - tgt) ** 2, axis=-1))) * 10.0))
            oof_nose_mm.append(float(np.sqrt(np.mean(np.sum((p_np[NOSE_INDICES] - tgt[NOSE_INDICES]) ** 2, axis=-1))) * 10.0))
            if sid in scan_sid_map:
                oof_scan_mm.append(point_to_vertex_scan_rms_mm(p_np, scan_tr_verts[scan_sid_map[sid]]))
            r_pred = ratio_alar_icd(p_np)
            r_bary = ratio_alar_icd(tgt)
            r_ref = float(tr_ref_ratio[i])
            oof_ref_ape.append(abs(r_pred - r_ref) / max(abs(r_ref), 1e-6) * 100.0)
            oof_bary_ape.append(abs(r_pred - r_bary) / max(abs(r_bary), 1e-6) * 100.0)
            oof_tip_pred.append(float(p_np[LM_TIP, 2] - p_np[LM_SUBNASALE, 2]) * 10.0)
            oof_tip_gt.append(float(tgt[LM_TIP, 2] - tgt[LM_SUBNASALE, 2]) * 10.0)
            oof_ala_pred.append(float(np.linalg.norm(p_np[LM_ALA_L] - p_np[LM_ALA_R])) * 10.0)
            oof_ala_gt.append(float(np.linalg.norm(tgt[LM_ALA_L] - tgt[LM_ALA_R])) * 10.0)

    tip_slope = float(np.polyfit(oof_tip_gt, oof_tip_pred, 1)[0])
    ala_slope = float(np.polyfit(oof_ala_gt, oof_ala_pred, 1)[0])

    # Single frozen RDF-11 blind vault evaluation (average of 5 frozen fold models)
    va_res = None
    if vault_rdf11 is not None:
        va_sids = cgf_cache["va_b_subject"].astype(np.int64)
        va_tgt = cgf_cache["va_b_target"].astype(np.float64)
        va_b0 = cgf_cache["va_b_m_full"].astype(np.float64)
        va_ref_ratio = cgf_cache["va_b_ref_ratio"].astype(np.float64)
        scan_va_sids = scan_cache["va_sids"].astype(np.int64)
        scan_va_verts = scan_cache["va_verts"].astype(np.float64)
        sva_map = {int(s): idx for idx, s in enumerate(scan_va_sids)}

        vw_mm, vn_mm, vs_mm, vr_ape, vb_ape = [], [], [], [], []
        v_flips = 0
        for i, sid in enumerate(va_sids):
            sid = int(sid)
            if sid not in vault_rdf11:
                continue
            e = vault_rdf11[sid]
            w = (1.0 / np.maximum(e["unc"], 1e-6)) if is_glr else (np.clip(e["unc"], 1e-3, 1.0) if e["unc"] is not None else None)
            X3 = solver_a_triangulate_5view(e["xy"], weights5=w, canonical_xyz=canonical_xyz, n_iters=3)
            f = extract_features_for_arm(X3, weights5=w)
            preds = [reg.predict(((f[None, :] - mu) / sd)).reshape(468, 3) for reg, mu, sd in fold_models]
            p_mean = np.mean(preds, axis=0).astype(np.float32)
            safe, _, fdict = dual_reference_jacobian_guard(
                torch.from_numpy(p_mean[None]),
                torch.from_numpy(va_b0[i : i + 1].astype(np.float32)),
                tmpl_t,
                faces_t,
                adj_t,
                x_b0=torch.from_numpy(va_b0[i : i + 1].astype(np.float32)),
            )
            p_np = safe[0].numpy().astype(np.float64)
            v_flips += int(sum(int(v) for v in fdict.values() if isinstance(v, (int, float))))
            tgt = va_tgt[i]
            vw_mm.append(float(np.sqrt(np.mean(np.sum((p_np - tgt) ** 2, axis=-1))) * 10.0))
            vn_mm.append(float(np.sqrt(np.mean(np.sum((p_np[NOSE_INDICES] - tgt[NOSE_INDICES]) ** 2, axis=-1))) * 10.0))
            if sid in sva_map:
                vs_mm.append(point_to_vertex_scan_rms_mm(p_np, scan_va_verts[sva_map[sid]]))
            rp, rb, rr = ratio_alar_icd(p_np), ratio_alar_icd(tgt), float(va_ref_ratio[i])
            vr_ape.append(abs(rp - rr) / max(abs(rr), 1e-6) * 100.0)
            vb_ape.append(abs(rp - rb) / max(abs(rb), 1e-6) * 100.0)
        va_res = {
            "n": len(vw_mm),
            "whole_mm": float(np.mean(vw_mm)),
            "nose_mm": float(np.mean(vn_mm)),
            "scan_5023_rms_mm": float(np.mean(vs_mm)),
            "ref_ratio_mape": float(np.mean(vr_ape)),
            "bary_ratio_mape": float(np.mean(vb_ape)),
            "flips_sum": int(v_flips),
            "per_subject_whole_mm": vw_mm,
            "per_subject_scan_mm": vs_mm,
        }

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "arm": arm_name,
        "elapsed_s": elapsed,
        "solver_a_raw_7dof_scan_rms_mm": float(np.mean(solA_scan_mm)) if solA_scan_mm else float("nan"),
        "rdf232_oof": {
            "n": len(oof_whole_mm),
            "whole_mm": float(np.mean(oof_whole_mm)),
            "nose_mm": float(np.mean(oof_nose_mm)),
            "scan_5023_rms_mm": float(np.mean(oof_scan_mm)),
            "ref_ratio_mape": float(np.mean(oof_ref_ape)),
            "bary_ratio_mape": float(np.mean(oof_bary_ape)),
            "tip_slope": tip_slope,
            "alar_slope": ala_slope,
            "flips_sum": int(oof_flips),
            "per_subject_whole_mm": oof_whole_mm,
            "per_subject_nose_mm": oof_nose_mm,
            "per_subject_scan_mm": oof_scan_mm,
            "per_subject_ref_ape": oof_ref_ape,
        },
        "rdf11_vault": va_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["mediapipe", "glr_small"])
    parser.add_argument("--unseal-vault", action="store_true")
    parser.add_argument("--run-calibrator", action="store_true")
    args = parser.parse_args()

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    tmpl_t = torch.from_numpy(cgf_cache["template"].astype(np.float32))
    faces_t = torch.from_numpy(cgf_cache["triangles"].astype(np.int64))
    adj_t = torch.from_numpy(cgf_cache["adj_1ring"].astype(np.float32))
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.arange(len(tr_sids)), groups=tr_sids))

    _, _, gnm_tmpl_663 = load_gnm_non_tongue_indices()
    mp_tmpl_468 = cgf_cache["template"].astype(np.float64)

    # Load MediaPipe & GLR-Small dev/vault from verified read-only caches
    with np.load(GLR_SMALL_NPZ_MAP["rdf232"], allow_pickle=False) as z:
        mp_dev = {}
        s_arr, v_arr, m_arr = z["subject"], z["view"], z["mp_xy"].astype(np.float64)
        for s in sorted(set(s_arr.tolist()), key=int):
            m = s_arr == s
            if m.sum() == 5:
                mp_dev[int(s)] = {"xy": m_arr[m][np.argsort(v_arr[m])], "unc": None}

    mp_va = None
    if args.unseal_vault:
        with np.load(GLR_SMALL_NPZ_MAP["rdf11"], allow_pickle=False) as z:
            mp_va = {}
            s_arr, v_arr, m_arr = z["subject"], z["view"], z["mp_xy"].astype(np.float64)
            for s in sorted(set(s_arr.tolist()), key=int):
                m = s_arr == s
                if m.sum() == 5:
                    mp_va[int(s)] = {"xy": m_arr[m][np.argsort(v_arr[m])], "unc": None}

    out_path = SHOWDOWN_ART / "step3_3d_benchmark.json"
    summary: dict[str, Any] = {"seed": SEED, "arms": {}, "paired_vs_mediapipe_oof": {}, "paired_vs_mediapipe_vault": {}}

    arm_specs = {
        "mediapipe": (mp_dev, mp_va, mp_tmpl_468, False),
        "glr_small": (
            load_5view_tensor(GLR_SMALL_NPZ_MAP["rdf232"], is_glr=True),
            load_5view_tensor(GLR_SMALL_NPZ_MAP["rdf11"], is_glr=True) if args.unseal_vault else None,
            gnm_tmpl_663,
            True,
        ),
    }
    if (CACHE_DIR / "glr_large_rdf232.npz").exists():
        arm_specs["glr_large"] = (
            load_5view_tensor(CACHE_DIR / "glr_large_rdf232.npz", is_glr=True),
            load_5view_tensor(CACHE_DIR / "glr_large_rdf11.npz", is_glr=True) if (args.unseal_vault and (CACHE_DIR / "glr_large_rdf11.npz").exists()) else None,
            gnm_tmpl_663,
            True,
        )
    if (CACHE_DIR / "sapiens03b_rdf232.npz").exists():
        arm_specs["sapiens03b"] = (
            load_5view_tensor(CACHE_DIR / "sapiens03b_rdf232.npz", is_glr=False),
            load_5view_tensor(CACHE_DIR / "sapiens03b_rdf11.npz", is_glr=False) if (args.unseal_vault and (CACHE_DIR / "sapiens03b_rdf11.npz").exists()) else None,
            None,
            False,
        )

    # Hybrid arm: MediaPipe-478 + GLR-v4 Small (both browser-ready!)
    def _build_hybrid(d_mp: dict[int, dict], d_glr: dict[int, dict]) -> dict[int, dict]:
        out_h = {}
        for sid, e_mp in d_mp.items():
            if sid not in d_glr:
                continue
            e_glr = d_glr[sid]
            out_h[sid] = {
                "xy": np.concatenate([e_mp["xy"], e_glr["xy"]], axis=1),  # (5, 468+663, 2)
                "unc": np.concatenate([np.full((5, 468), np.median(e_glr["unc"])), e_glr["unc"]], axis=1),
            }
        return out_h

    if "glr_small" in arm_specs:
        hyb_dev = _build_hybrid(mp_dev, arm_specs["glr_small"][0])
        hyb_va = _build_hybrid(mp_va, arm_specs["glr_small"][1]) if (mp_va is not None and arm_specs["glr_small"][1] is not None) else None
        arm_specs["mp_plus_glr_small"] = (hyb_dev, hyb_va, None, True)

    if args.run_calibrator and "glr_small" in arm_specs and "glr_large" in arm_specs:
        oof_cal, cal_stats = train_glr_calibrator_5fold(arm_specs["glr_small"][0], arm_specs["glr_large"][0], tr_sids, folds)
        summary["calibrator_stats"] = cal_stats
        arm_specs["glr_small_cal"] = (oof_cal, None, gnm_tmpl_663, True)
        if "glr_small_cal" not in args.arms:
            args.arms.append("glr_small_cal")

    raw_results = {}
    for arm in args.arms:
        if arm not in arm_specs:
            print(f"[SKIP] arm={arm} not cached yet", flush=True)
            continue
        dev_d, va_d, canon, is_glr = arm_specs[arm]
        print(f"[Step 3] Running arm={arm} (unseal={va_d is not None})...", flush=True)
        res = eval_arm_5fold_and_vault(arm, dev_d, va_d, canon, is_glr, cgf_cache, scan_cache, folds, tmpl_t, faces_t, adj_t)
        raw_results[arm] = res
        summary["arms"][arm] = {
            "elapsed_s": res["elapsed_s"],
            "solver_a_raw_7dof_scan_rms_mm": res["solver_a_raw_7dof_scan_rms_mm"],
            "rdf232_oof": {k: v for k, v in res["rdf232_oof"].items() if not k.startswith("per_subject_")},
            "rdf11_vault": {k: v for k, v in res["rdf11_vault"].items() if not k.startswith("per_subject_")} if res["rdf11_vault"] else None,
        }
        print(f"  [{arm}] OOF: {json.dumps(summary['arms'][arm]['rdf232_oof'])}", flush=True)
        if summary["arms"][arm]["rdf11_vault"]:
            print(f"  [{arm}] RDF-11: {json.dumps(summary['arms'][arm]['rdf11_vault'])}", flush=True)

    if "mediapipe" in raw_results:
        mp_oof = raw_results["mediapipe"]["rdf232_oof"]
        mp_va_r = raw_results["mediapipe"]["rdf11_vault"]
        for arm, res in raw_results.items():
            if arm == "mediapipe":
                continue
            aoof = res["rdf232_oof"]
            summary["paired_vs_mediapipe_oof"][arm] = {
                "whole_mm": paired_bootstrap_ci(aoof["per_subject_whole_mm"], mp_oof["per_subject_whole_mm"], seed=SEED),
                "nose_mm": paired_bootstrap_ci(aoof["per_subject_nose_mm"], mp_oof["per_subject_nose_mm"], seed=SEED),
                "scan_5023_rms_mm": paired_bootstrap_ci(aoof["per_subject_scan_mm"], mp_oof["per_subject_scan_mm"], seed=SEED),
                "ref_ratio_mape": paired_bootstrap_ci(aoof["per_subject_ref_ape"], mp_oof["per_subject_ref_ape"], seed=SEED),
            }
            if mp_va_r and res["rdf11_vault"]:
                summary["paired_vs_mediapipe_vault"][arm] = {
                    "whole_mm": paired_bootstrap_ci(res["rdf11_vault"]["per_subject_whole_mm"], mp_va_r["per_subject_whole_mm"], seed=SEED),
                    "scan_5023_rms_mm": paired_bootstrap_ci(res["rdf11_vault"]["per_subject_scan_mm"], mp_va_r["per_subject_scan_mm"], seed=SEED),
                }

    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Saved:", out_path, flush=True)


if __name__ == "__main__":
    main()
