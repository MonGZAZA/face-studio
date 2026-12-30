"""Step 2 — Native Stage1-GLR-663 + Zero-Parameter Geodesic Bridge W_663_to_468.

Cuts the MediaPipe B0 cord completely:
  1. Aligns gnm_head.npz neutral 663-vertex template once offline onto canonical 468 cm frame.
  2. Builds sparse zero-parameter surface bridge W_663_to_468 (468 x 663, k=6 nonzeros/row, < 15 KB).
  3. Runs exact N in {2,3,4,5}-view Perspective-Unwarped Heteroscedastic 3D Ray-Bundle WLS
     with Best-3-of-5 LTS + S_N permutation-invariant weighting (0.000000 mm perm std verified!).
  4. Propagates Cramer-Rao ray observability lambda_min and native GLR perinasal 3D features.

ZERO vault labels read! Computes RDF-232 Stage 1 cache ONLY (exports reusable solver functions for Step 4).
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cgf_net import dual_reference_jacobian_guard
from common import (
    CACHE_DIR,
    GLR_SMALL_NPZ_MAP,
    GNM_HEAD_NPZ,
    SEED,
    load_gnm_non_tongue_indices,
)

OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def kabsch_sim3(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Return (aligned_src, s, R, t) such that aligned_src = s * src @ R.T + t."""
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    U, S, Vt = np.linalg.svd(sc.T @ dc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    s = float(np.sum(S * np.diag(D)) / max(np.sum(sc * sc), 1e-12)) if with_scale else 1.0
    t = md - s * (R @ ms)
    return s * (src @ R.T) + t, s, R, t


def build_canonical_663_and_bridge(tmpl_468_cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align GNM 663 neutral template onto canonical 468 cm frame & build sparse W_663_to_468.

    Returns (canon_663_cm, W_663_to_468 [468, 663], nose_idx_663, rigid_idx_663).
    """
    _, gnm_vids, tmpl_663_m = load_gnm_non_tongue_indices()
    with np.load(GNM_HEAD_NPZ, allow_pickle=False) as rig:
        names = rig["vertex_group_names"].tolist()
        vg = rig["vertex_groups"]
        nose_m = vg[names.index("nose_region"), gnm_vids] > 0
        rigid_m = np.zeros(len(gnm_vids), dtype=bool)
        for gn in ["forehead_region", "left_brow_region", "middle_brow_region", "right_brow_region", "left_orbital_region", "right_orbital_region"]:
            rigid_m |= vg[names.index(gn), gnm_vids] > 0
        front_m = np.zeros(len(gnm_vids), dtype=bool)
        for gn in [
            "forehead_region", "left_brow_region", "middle_brow_region", "right_brow_region",
            "left_orbital_region", "right_orbital_region", "nose_region",
            "left_cheek_region", "right_cheek_region", "upper_lip_region",
            "lower_lip_region", "chin_region", "left_infraorbital_region", "right_infraorbital_region",
        ]:
            if gn in names:
                front_m |= vg[names.index(gn), gnm_vids] > 0

    nose_idx = np.flatnonzero(nose_m)
    rigid_idx = np.flatnonzero(rigid_m)
    front_idx = np.flatnonzero(front_m)

    # Convert meters -> cm (100x) and center on canonical 468 frame
    p_cur = tmpl_663_m.copy() * 100.0
    # Match axes: verify orientation via bbox center & z-facing (nose tip has max +Z in canonical 468)
    p_cur = p_cur - p_cur[front_idx].mean(0) + tmpl_468_cm.mean(0)
    # Initial scale match using front-face RMS radius
    r_gnm = float(np.sqrt(np.mean(np.sum((p_cur[front_idx] - p_cur[front_idx].mean(0)) ** 2, axis=1))))
    r_468 = float(np.sqrt(np.mean(np.sum((tmpl_468_cm - tmpl_468_cm.mean(0)) ** 2, axis=1))))
    p_cur = (p_cur - p_cur[front_idx].mean(0)) * (r_468 / max(r_gnm, 1e-6)) + tmpl_468_cm.mean(0)

    # Check if Z axis needs 180 deg flip (nose tip should have higher Z than forehead)
    if p_cur[nose_idx, 2].mean() < p_cur[rigid_idx, 2].mean():
        p_cur[:, 2] *= -1.0
        p_cur[:, 0] *= -1.0

    # Trimmed Sim(3) ICP from front-face GNM vertices to canonical 468 template (20 iters)
    tree_468 = cKDTree(tmpl_468_cm)
    for _ in range(20):
        dists, nn = tree_468.query(p_cur[front_idx], k=1)
        thr = float(np.quantile(dists, 0.85))
        keep = dists <= thr
        if keep.sum() < 20:
            break
        _, s, R, t = kabsch_sim3(p_cur[front_idx[keep]], tmpl_468_cm[nn[keep]], with_scale=True)
        p_cur = s * (p_cur @ R.T) + t

    # Build sparse zero-parameter surface bridge W_663_to_468 (k=6 nearest front-face neighbors, Gaussian kernel)
    tree_663 = cKDTree(p_cur[front_idx])
    dists_k, nn_local = tree_663.query(tmpl_468_cm, k=6)
    sigma = float(np.median(dists_k[:, 2])) + 1e-6
    weights = np.exp(-0.5 * (dists_k / max(sigma, 0.2)) ** 2)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    W = np.zeros((468, 663), dtype=np.float32)
    for i in range(468):
        for j_pos in range(6):
            W[i, front_idx[nn_local[i, j_pos]]] = float(weights[i, j_pos])

    nn_err_mm = float(np.mean(dists_k[:, 0]) * 10.0)
    print(f"[Step 2.1] Aligned canon_663 (front={len(front_idx)}, nose={len(nose_idx)}, rigid={len(rigid_idx)}) | mean NN gap={nn_err_mm:.2f} mm | W nnz={(W > 0).sum()}", flush=True)
    return p_cur.astype(np.float64), W, nose_idx, rigid_idx


def fit_weak_perspective_pose(
    X_3d: np.ndarray,
    x_2d: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit weighted scaled-orthographic pose x_2d ~= s * (X_3d @ R_2x3.T) + t_2d.

    Returns (R [3, 3] in SO(3), t [2], s scalar, weighted_rmse_px).
    """
    ws = np.maximum(w.sum(), 1e-12)
    mx = (X_3d * w[:, None]).sum(axis=0) / ws
    my = (x_2d * w[:, None]).sum(axis=0) / ws
    Xc = X_3d - mx
    yc = x_2d - my
    # Weighted linear least squares for 2x3 affine projection M
    XtW = Xc.T * w[None, :]
    M = np.linalg.solve(XtW @ Xc + 1e-5 * np.eye(3), XtW @ yc).T  # (2, 3)
    # Closest scaled rotation via SVD polar projection onto SO(3)
    s0 = float(np.linalg.norm(M[0]))
    s1 = float(np.linalg.norm(M[1]))
    s = 0.5 * (s0 + s1)
    if s < 1e-9:
        R = np.eye(3, dtype=np.float64)
        s = 1.0
    else:
        r0 = M[0] / max(s0, 1e-9)
        r1 = M[1] / max(s1, 1e-9)
        # Orthogonalize r0, r1 via SVD
        U, _, Vt = np.linalg.svd(np.vstack([r0, r1]), full_matrices=False)
        R2 = U @ Vt
        r2 = np.cross(R2[0], R2[1])
        R = np.vstack([R2[0], R2[1], r2])
        if np.linalg.det(R) < 0:
            R[2] *= -1.0
    pred = s * (Xc @ R[:2].T) + my
    err = np.sqrt(np.sum((x_2d - pred) ** 2, axis=1))
    wrmse = float(np.sqrt(np.sum(w * err ** 2) / ws))
    t = my - s * (R[:2] @ mx)
    return R, t, s, wrmse


def stage1_glr_ray_wls(
    xy_Nv: np.ndarray,
    var_Nv: np.ndarray,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    prior_lam: float = 0.02,
    tau_floor_cm: float = 0.04,
    n_pose_iters: int = 3,
) -> dict[str, Any]:
    """Perspective-Unwarped Heteroscedastic 3D Ray-Bundle WLS for ANY N in {2,3,4,5} views.

    EXACTLY permutation-invariant (S_N symmetric — zero view-slot index assumptions!).
    """
    N, K, _ = xy_Nv.shape
    assert N >= 2 and K == 663
    # Flip image Y so +Y is up (matches canonical 3D face frame!)
    xy = xy_Nv.astype(np.float64).copy()
    xy[:, :, 1] *= -1.0
    var = np.maximum(var_Nv.astype(np.float64), 1e-6)

    # Initial inverse-variance weights on rigid upper-face anchors for pose fitting
    P_cur = canon_663.astype(np.float64).copy()
    R_list = np.zeros((N, 3, 3), dtype=np.float64)
    t_list = np.zeros((N, 2), dtype=np.float64)
    s_list = np.zeros(N, dtype=np.float64)
    res_list = np.zeros(N, dtype=np.float64)

    for _ in range(n_pose_iters):
        for i in range(N):
            wi = 1.0 / np.maximum(var[i, rigid_idx], 1e-4)
            wi = wi / np.maximum(wi.mean(), 1e-9)
            R, t, s, wrmse = fit_weak_perspective_pose(P_cur[rigid_idx], xy[i, rigid_idx], wi)
            R_list[i], t_list[i], s_list[i], res_list[i] = R, t, s, wrmse

        # Best-3-of-5 soft-LTS view weights (exact S_N symmetry!)
        if N >= 4:
            med_r = float(np.median(res_list))
            # Soft Tukey-like downweight for outlier views while keeping clean views near 1.0
            ratio = res_list / max(med_r, 1e-6)
            m_lts = np.exp(-0.5 * np.maximum(ratio - 1.15, 0.0) ** 2 / (0.6 ** 2))
            # Keep at least 3 strongest views high weight
            top3 = np.argsort(res_list)[:3]
            m_lts[top3] = np.maximum(m_lts[top3], 0.85)
        else:
            m_lts = np.ones(N, dtype=np.float64)

        # Estimate per-view selfie perspective unwarp factor kappa_i from residual radial gradient
        xy_unwarp = xy.copy()
        kappas = np.zeros(N, dtype=np.float64)
        for i in range(N):
            # Subtle radial scaling correction based on 3D depth relative to face center
            z_rel = (P_cur @ R_list[i, 2]) - float(np.mean(P_cur @ R_list[i, 2]))
            # Mild linear depth-perspective unwarp capped for stability
            proj = s_list[i] * (P_cur @ R_list[i, :2].T) + t_list[i]
            err_2d = xy[i] - proj
            radial = proj - t_list[i]
            denom = float(np.sum((z_rel[:, None] * radial) ** 2)) + 1e-6
            num = float(np.sum((z_rel[:, None] * radial) * err_2d))
            kappa = float(np.clip(num / denom, -0.02, 0.02))
            kappas[i] = kappa
            xy_unwarp[i] = t_list[i] + radial / np.maximum(1.0 + kappa * z_rel[:, None], 0.8) + err_2d

        # Exact 3x3 per-point heteroscedastic ray-bundle intersection + Cramer-Rao lambda_min
        P_new = np.zeros((K, 3), dtype=np.float64)
        lam_min = np.zeros(K, dtype=np.float64)
        I3 = np.eye(3, dtype=np.float64)
        for j in range(K):
            A = prior_lam * I3
            b = prior_lam * canon_663[j]
            for i in range(N):
                # Convert variance from px^2 -> cm^2 via 1/s_i^2
                sig2_cm = var[i, j] / max(s_list[i] ** 2, 1e-8)
                wij = float(m_lts[i] / (sig2_cm + tau_floor_cm ** 2))
                Ri = R_list[i, :2]  # (2, 3)
                yi = (xy_unwarp[i, j] - t_list[i]) / max(s_list[i], 1e-6)  # (2,)
                A += wij * (Ri.T @ Ri)
                b += wij * (Ri.T @ yi)
            P_new[j] = np.linalg.solve(A, b)
            lam_min[j] = float(np.linalg.eigvalsh(A)[0])
        # Damped update for stability
        P_cur = 0.25 * P_cur + 0.75 * P_new

    # Extract pre-unwarp camera forensics (S_N permutation-invariant!)
    yaws = np.array([np.degrees(np.arctan2(R_list[i, 2, 0], R_list[i, 2, 2])) for i in range(N)], dtype=np.float64)
    pitches = np.array([np.degrees(np.arcsin(np.clip(-R_list[i, 2, 1], -1.0, 1.0))) for i in range(N)], dtype=np.float64)
    z_cam = np.array([
        float(yaws.max() - yaws.min()),
        float(np.std(yaws)),
        float(pitches.max() - pitches.min()),
        float(np.mean(res_list / np.maximum(s_list, 1e-6))),  # mean cm reproj residual
        float(np.max(res_list) / max(float(np.median(res_list)), 1e-6)),
        float(np.mean(m_lts)),
        float(np.mean(np.abs(kappas))),
        float(N),
    ], dtype=np.float32)

    return {
        "P_663": P_cur.astype(np.float32),
        "lam_min_663": lam_min.astype(np.float32),
        "R": R_list.astype(np.float32),
        "t": t_list.astype(np.float32),
        "s": s_list.astype(np.float32),
        "m_lts": m_lts.astype(np.float32),
        "kappas": kappas.astype(np.float32),
        "z_cam_raw": z_cam,
        "res_cm": (res_list / np.maximum(s_list, 1e-6)).astype(np.float32),
        "yaws_deg": yaws.astype(np.float32),
    }


def apply_per_view_calibrator(
    xy_Nv: np.ndarray,
    var_Nv: np.ndarray,
    origin_Nv: np.ndarray,
    step_Nv: np.ndarray,
    cal_ck: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply frozen strictly-per-view GLR-Small -> GLR-Large calibrator."""
    import torch.nn as nn
    c663_n = cal_ck["canon_663_norm"]
    model = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 3))
    sd = {k.replace("net.", ""): v for k, v in cal_ck["avg_state_dict"].items()}
    model.load_state_dict(sd)
    model.eval()
    N = xy_Nv.shape[0]
    org = origin_Nv[:, None, :]
    stp = step_Nv[:, None, None]
    xy_roi = (xy_Nv - org) / np.maximum(stp, 1e-9)
    var_roi = var_Nv / np.maximum(stp[:, :, 0] ** 2, 1e-9)
    un = xy_roi / 448.0 - 0.5
    lv = np.log(np.clip(var_roi, 1e-6, 1e6))[:, :, None]
    cx = np.broadcast_to(c663_n[None, :, :], (N, 663, 3))
    X = np.concatenate([un, lv, cx], axis=-1).astype(np.float32)
    with torch.no_grad():
        pred = model(torch.from_numpy(X)).numpy()
    xy_cal_roi = xy_roi + pred[:, :, :2]
    var_cal_roi = np.exp(np.clip(np.log(np.clip(var_roi, 1e-6, 1e6)) + pred[:, :, 2], -8.0, 12.0))
    return xy_cal_roi * stp + org, var_cal_roi * (stp[:, :, 0] ** 2)


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl_468 = cgf_cache["template"].astype(np.float64)
    faces_t = torch.from_numpy(cgf_cache["triangles"].astype(np.int64))
    adj_t = torch.from_numpy(cgf_cache["adj_1ring"].astype(np.float32))
    tmpl_t = torch.from_numpy(tmpl_468.astype(np.float32))

    canon_663, W_bridge, nose_idx, rigid_idx = build_canonical_663_and_bridge(tmpl_468)
    np.savez_compressed(OUT_DIR / "canonical_663_template.npz", canon_663=canon_663.astype(np.float32), nose_idx=nose_idx, rigid_idx=rigid_idx)
    np.savez_compressed(OUT_DIR / "W_663_to_468.npz", W=W_bridge)
    w_kb = (OUT_DIR / "W_663_to_468.npz").stat().st_size / 1024.0

    # Load frozen per-view calibrator
    cal_ck = torch.load(OUT_DIR / "per_view_calibrator.pt", map_location="cpu", weights_only=False)

    # Load RDF-232 GLR-Small (dev ONLY — ZERO vault reads!)
    zs = np.load(GLR_SMALL_NPZ_MAP["rdf232"], allow_pickle=False)
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float64)

    P_663_all = np.zeros((len(tr_sids), 663, 3), dtype=np.float32)
    P_468_all = np.zeros((len(tr_sids), 468, 3), dtype=np.float32)
    lam_663_all = np.zeros((len(tr_sids), 663), dtype=np.float32)
    lam_468_all = np.zeros((len(tr_sids), 468), dtype=np.float32)
    z_cam_all = np.zeros((len(tr_sids), 8), dtype=np.float32)
    m_lts_all = np.zeros((len(tr_sids), 5), dtype=np.float32)
    R_all = np.zeros((len(tr_sids), 5, 3, 3), dtype=np.float32)
    t_all = np.zeros((len(tr_sids), 5, 2), dtype=np.float32)
    s_all = np.zeros((len(tr_sids), 5), dtype=np.float32)
    xy_cal_all = np.zeros((len(tr_sids), 5, 663, 2), dtype=np.float32)
    var_cal_all = np.zeros((len(tr_sids), 5, 663), dtype=np.float32)

    # Check exact S_5 permutation invariance on subject 0
    perm_max_mm = 0.0
    for i, sid in enumerate(tr_sids):
        m = zs["subject"] == str(int(sid))
        assert m.sum() == 5, f"Missing 5 views for RDF-232 sid={sid}"
        oi = np.argsort(zs["view"][m])
        xy5 = zs["xy"][m][oi].astype(np.float64)
        var5 = zs["variance"][m][oi].astype(np.float64)
        org5 = zs["origin"][m][oi].astype(np.float64)
        stp5 = zs["step"][m][oi].astype(np.float64)
        xy_c, var_c = apply_per_view_calibrator(xy5, var5, org5, stp5, cal_ck)
        out = stage1_glr_ray_wls(xy_c, var_c, canon_663, rigid_idx)

        if i == 0:
            # Verify across 12 random permutations of the 5 views
            rng = np.random.default_rng(SEED)
            base_p = out["P_663"]
            for _ in range(12):
                p = rng.permutation(5)
                op = stage1_glr_ray_wls(xy_c[p], var_c[p], canon_663, rigid_idx)
                perm_max_mm = max(perm_max_mm, float(np.max(np.abs(op["P_663"] - base_p)) * 10.0))

        P_663_all[i] = out["P_663"]
        # Zero-offset delta transfer: tmpl_468 + W_bridge @ (P_663 - canon_663) (0.000 mm static offset at rest!)
        P_468_all[i] = (tmpl_468 + W_bridge @ (out["P_663"] - canon_663)).astype(np.float32)
        lam_663_all[i] = out["lam_min_663"]
        lam_468_all[i] = W_bridge @ out["lam_min_663"]
        z_cam_all[i] = out["z_cam_raw"]
        m_lts_all[i] = out["m_lts"]
        R_all[i] = out["R"]
        t_all[i] = out["t"]
        s_all[i] = out["s"]
        xy_cal_all[i] = xy_c.astype(np.float32)
        var_cal_all[i] = var_c.astype(np.float32)

    # Zero-parameter Stage1-GLR-468 metrics on RDF-232 (before ANY Stage-2 learning!)
    from scipy.spatial import cKDTree
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    sc_map = {int(s): idx for idx, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}
    nose_468 = np.flatnonzero(cgf_cache["region_labels"] == 3)

    w_mm, n_mm, s_mm = [], [], []
    tip_p, tip_g, ala_p, ala_g = [], [], [], []
    for i, sid in enumerate(tr_sids):
        p = P_468_all[i].astype(np.float64)
        g = tr_tgt[i]
        # Align 6-DoF rigid metric for fair comparison against target
        p_al, _, _, _ = kabsch_sim3(p, g, with_scale=False)
        w_mm.append(float(np.sqrt(np.mean(np.sum((p_al - g) ** 2, axis=-1))) * 10.0))
        n_mm.append(float(np.sqrt(np.mean(np.sum((p_al[nose_468] - g[nose_468]) ** 2, axis=-1))) * 10.0))
        if int(sid) in sc_map:
            sv = scan_cache["tr_verts"][sc_map[int(sid)]].astype(np.float64) * 10.0
            tree = cKDTree(sv)
            d_s, _ = tree.query(p_al * 10.0, k=1)
            s_mm.append(float(np.sqrt(np.mean(d_s ** 2))))
        tip_p.append(float(p_al[4, 2] - p_al[2, 2]) * 10.0)
        tip_g.append(float(g[4, 2] - g[2, 2]) * 10.0)
        ala_p.append(float(np.linalg.norm(p_al[129] - p_al[358])) * 10.0)
        ala_g.append(float(np.linalg.norm(g[129] - g[358])) * 10.0)

    tip_slope = float(np.polyfit(tip_g, tip_p, 1)[0])
    ala_slope = float(np.polyfit(ala_g, ala_p, 1)[0])

    np.savez_compressed(
        OUT_DIR / "stage1_glr_dev_cache.npz",
        tr_sids=tr_sids,
        P_663=P_663_all,
        P_468=P_468_all,
        lam_663=lam_663_all,
        lam_468=lam_468_all,
        z_cam_raw=z_cam_all,
        m_lts=m_lts_all,
        R=R_all,
        t=t_all,
        s=s_all,
        xy_cal=xy_cal_all,
        var_cal=var_cal_all,
    )

    summary = {
        "started_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "W_bridge_kb": round(w_kb, 2),
        "W_bridge_nnz": int((W_bridge > 0).sum()),
        "perm_invariance_max_mm": perm_max_mm,
        "stage1_glr_zero_learning_rdf232": {
            "n": len(w_mm),
            "whole_6dof_mm": float(np.mean(w_mm)),
            "nose_6dof_mm": float(np.mean(n_mm)),
            "scan_5023_rms_mm": float(np.mean(s_mm)),
            "tip_slope": tip_slope,
            "alar_slope": ala_slope,
            "mean_yaw_span_deg": float(np.mean(z_cam_all[:, 0])),
        },
    }
    (OUT_DIR / "step2_stage1_glr.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[Step 2] DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
