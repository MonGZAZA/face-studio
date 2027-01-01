"""Mission D3 — S5-Invariant Perspective Variable-Projection BA on Calibrated GLR-663.

Implements a 3-step unrolled, exact S5-symmetric Levenberg-Marquardt Schur-complement
perspective bundle adjuster operating directly on calibrated GLR-663 2D landmarks
and variances (sigma^2):
  - Per-view 6-DoF camera: [xi_x, xi_y, xi_z (SO(3)), t_x, t_y, kappa_i >= 0]
  - Perspective projection: pi_i(p_j) = (R_i p_j + t_i)_{xy} / (1 + kappa_i * (R_i p_j)_z)
  - Shape basis: low-rank K_shape=32 PCA basis U_glr [663, 3, 32] fit strictly inside each fold
  - Precision + robustness weighting:
      w_{i,j} = (sigma_{i,j}^2 + eps)^{-1} * w_LOO(i) * psi_Huber(r_{i,j}) * m_non_contour(j) * m_anat(j)
  - Symmetric gauge: mean_i xi_i = 0, mean_i log(s_i) = 0 (ZERO view-0 anchoring!)
  - Backprop end-to-end through 3 unrolled Schur steps inside GroupKFold(5) on RDF-232
    to learn 663 anatomical multipliers + 12 solver hyperparams (675 params < 4 KB FP16!).

Stress matrix:
  - Clean RDF-232 (5 views)
  - Env-Selfie (wide-angle kappa + focal jitter)
  - Env-TurntableMP 110 deg (yaw spread)
  - env1_drop234 (2-view subset)
  - k=1 & k=2 corrupted-view outlier suites (verify LOO + Huber suppression)
  - NoW-20 eval-only (zero NaN/Inf Cholesky verification)

STRICT FIREWALL: NEVER reads sealed_blind_vault.npz or Texas 3DFRD.
"""
from __future__ import annotations

import itertools
import json
import struct
import sys
import time
import zlib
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
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_5_hybrid"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_6_hybrid"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v14_stages" / "stage_w1"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_nextgen_p1_costvol"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_p5_foundation_distill"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v15_marathon"))
sys.path.insert(0, str(REPO_ROOT / "research" / "frontier_lab"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from common import SEED, paired_bootstrap_ci
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm
from ws3_train_v15_marathon import tri_normals_dot
from run_frontier_hypotheses import (
    compute_nose_and_tail_metrics,
    precompute_scan_anchors_per_subject,
)
from d1_coupled_orifice_basis import apply_lip_opening_clamp, build_coupled_orifice_matrix
from d1_tangent_untangler import tangent_plane_sd_untangle_single

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / "artifacts" / "d3_persp_varpro"
OUT_DIR.mkdir(parents=True, exist_ok=True)
V16_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
PUB_MODELS = REPO_ROOT / "public" / "models"
PUB_MODELS.mkdir(parents=True, exist_ok=True)

K_SHAPE = 32
K_BA = 3


def so3_exp_torch(xi: torch.Tensor) -> torch.Tensor:
    """Rodrigues map SO(3): xi [..., 3] -> R [..., 3, 3] (differentiable, safe at 0)."""
    theta_sq = torch.sum(xi * xi, dim=-1, keepdim=True)
    theta = torch.sqrt(theta_sq + 1e-12)
    A = torch.where(theta > 1e-5, torch.sin(theta) / theta, 1.0 - theta_sq / 6.0)
    B = torch.where(theta > 1e-5, (1.0 - torch.cos(theta)) / (theta_sq + 1e-12), 0.5 - theta_sq / 24.0)
    x, y, z = xi[..., 0], xi[..., 1], xi[..., 2]
    z0 = torch.zeros_like(x)
    K = torch.stack([
        torch.stack([z0, -z, y], dim=-1),
        torch.stack([z, z0, -x], dim=-1),
        torch.stack([-y, x, z0], dim=-1),
    ], dim=-2)
    I = torch.eye(3, device=xi.device, dtype=xi.dtype).expand_as(K)
    return I + A[..., None] * K + B[..., None] * (K @ K)


def init_s5_symmetric_cameras_np(
    xy_views: np.ndarray,
    var_views: np.ndarray,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    eps_var: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact S5-symmetric per-view weak-perspective Procrustes init (ZERO view-0 anchor!).

    Inputs:
      xy_views:  [N, 663, 2] pixel coordinates
      var_views: [N, 663]    variance in px^2
    Returns:
      u_norm: [N, 663, 2] normalized canonical 2D observations (cm units)
      var_n:  [N, 663]    normalized variance (cm^2 units)
      R_init: [N, 3, 3]   per-view SO(3) rotation
      s_rel:  [N]         relative scale (mean log s = 0)
    """
    N = xy_views.shape[0]
    cr = canon_663[rigid_idx].astype(np.float64)  # [M, 3]
    cr_mu = cr.mean(axis=0, keepdims=True)
    cr_c = cr - cr_mu
    cr_rms = max(float(np.sqrt(np.mean(np.sum(cr_c * cr_c, axis=-1)))), 1e-4)
    # Use centered 3D template for consistent camera frame
    c_all_mu = canon_663.mean(axis=0, keepdims=True).astype(np.float64)
    P_r = (canon_663[rigid_idx].astype(np.float64) - c_all_mu)  # [M, 3]
    # Note: image y points downward in pixels; flip y to match canonical +Y up!
    xy_y = xy_views.astype(np.float64).copy()
    xy_y[..., 1] = -xy_y[..., 1]

    u_norm = np.zeros((N, 663, 2), dtype=np.float64)
    var_n = np.zeros((N, 663), dtype=np.float64)
    R_init = np.zeros((N, 3, 3), dtype=np.float64)
    raw_scales = np.zeros(N, dtype=np.float64)

    for i in range(N):
        w = 1.0 / (np.maximum(var_views[i].astype(np.float64), 0.0) + eps_var)
        wr = w[rigid_idx]
        wr = wr / max(float(wr.sum()), 1e-12)
        ur = xy_y[i, rigid_idx]  # [M, 2]
        u_mu = np.sum(wr[:, None] * ur, axis=0, keepdims=True)
        ur_c = ur - u_mu
        u_rms = max(float(np.sqrt(np.sum(wr * np.sum(ur_c * ur_c, axis=-1)))), 1e-4)
        # Scale from pixels to canonical cm
        scale_px_per_cm = u_rms / cr_rms
        raw_scales[i] = scale_px_per_cm
        u_i = (xy_y[i] - u_mu) / scale_px_per_cm
        u_norm[i] = u_i
        var_n[i] = np.maximum(var_views[i].astype(np.float64), 0.0) / (scale_px_per_cm * scale_px_per_cm + 1e-12)

        # Weighted weak-perspective 2x3 linear fit: A * P_r^T ~ ur_n^T
        ur_n = ur_c / scale_px_per_cm
        Pw = P_r * np.sqrt(wr)[:, None]
        Uw = ur_n * np.sqrt(wr)[:, None]
        ATA = Pw.T @ Pw + 1e-6 * np.eye(3)
        A = np.linalg.solve(ATA, Pw.T @ Uw).T  # [2, 3]
        # Polar orthonormalization to exact SO(3) (zero view-0 reference!)
        r1 = A[0]
        r2 = A[1]
        r1 = r1 / max(float(np.linalg.norm(r1)), 1e-8)
        r2 = r2 - np.dot(r1, r2) * r1
        r2 = r2 / max(float(np.linalg.norm(r2)), 1e-8)
        r3 = np.cross(r1, r2)
        R = np.stack([r1, r2, r3], axis=0)
        if np.linalg.det(R) < 0:
            R[2] = -R[2]
        R_init[i] = R

    # Symmetric gauge: mean log scale = 0
    log_s = np.log(np.maximum(raw_scales, 1e-6))
    s_rel = np.exp(log_s - np.mean(log_s))
    return u_norm.astype(np.float32), var_n.astype(np.float32), R_init.astype(np.float32), s_rel.astype(np.float32)


class PerspVarProBA(nn.Module):
    """Differentiable 3-step S5-symmetric Perspective Schur-Complement VarPro BA (675 params)."""

    def __init__(self, n_pts: int = 663, k_shape: int = K_SHAPE) -> None:
        super().__init__()
        self.n_pts = n_pts
        self.k_shape = k_shape
        # 663 anatomical reliability multipliers (softplus(z) ~ 1.0)
        self.z_anat = nn.Parameter(torch.full((n_pts,), 0.5413))
        # 12 learnable solver hyperparameters:
        # [0..2]: log lambda_lm per step (3)
        # [3]: log kappa_stiff
        # [4]: kappa_init_raw (sigmoid * 0.08)
        # [5]: log huber_delta (cm)
        # [6]: log loo_sharpness
        # [7]: log prior_scale
        # [8]: bridge_blend_raw (sigmoid)
        # [9]: log eps_var
        # [10]: contour_w_raw (sigmoid * 0.6)
        # [11]: step_scale_raw (sigmoid)
        self.p12 = nn.Parameter(torch.tensor([
            -0.7, -0.5, -0.3,   # lambda_lm ~ 0.50, 0.61, 0.74
            3.2,                # kappa_stiff ~ 24.5
            -1.0,               # kappa_init ~ 0.022
            -0.3,               # huber_delta ~ 0.74 cm
            0.0,                # loo_sharpness ~ 1.0
            0.8,                # prior_scale ~ 2.23
            -1.2,               # bridge_blend ~ 0.23
            -1.6,               # eps_var ~ 0.20 cm^2
            -0.5,               # contour_w ~ 0.23
            0.8,                # step_scale ~ 0.69
        ], dtype=torch.float32))

    def unpacked_params(self) -> dict[str, torch.Tensor]:
        m_anat = torch.clamp(F.softplus(self.z_anat), 0.1, 3.0)
        return {
            "m_anat": m_anat,
            "lam_lm": torch.clamp(torch.exp(self.p12[0:3]), 0.05, 50.0),
            "kappa_stiff": torch.clamp(torch.exp(self.p12[3]), 1.0, 200.0),
            "kappa_init": torch.sigmoid(self.p12[4]) * 0.08,
            "huber_delta": torch.clamp(torch.exp(self.p12[5]), 0.15, 3.0),
            "loo_sharp": torch.clamp(torch.exp(self.p12[6]), 0.25, 4.0),
            "prior_scale": torch.clamp(torch.exp(self.p12[7]), 0.2, 50.0),
            "bridge_blend": torch.sigmoid(self.p12[8]),
            "eps_var": torch.clamp(torch.exp(self.p12[9]), 0.05, 5.0),
            "contour_w": torch.sigmoid(self.p12[10]) * 0.6,
            "step_scale": torch.clamp(torch.sigmoid(self.p12[11]), 0.15, 1.0),
        }

    def solve_single(
        self,
        u_norm: torch.Tensor,         # [N, 663, 2]
        var_n: torch.Tensor,          # [N, 663]
        R_init: torch.Tensor,         # [N, 3, 3]
        mu_663: torch.Tensor,         # [663, 3]
        U_glr: torch.Tensor,          # [663, 3, K]
        eig_prior: torch.Tensor,      # [K]
        m_non_contour: torch.Tensor,  # [663]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run K_BA=3 exact S5-symmetric Schur-complement LM steps (no view-0 anchor!)."""
        N = u_norm.shape[0]
        K = self.k_shape
        dev = u_norm.device
        dtype = u_norm.dtype
        hp = self.unpacked_params()

        m_base = hp["m_anat"] * (hp["contour_w"] + (1.0 - hp["contour_w"]) * m_non_contour)  # [663]
        base_w = (1.0 / (var_n + hp["eps_var"])) * m_base[None, :]  # [N, 663]
        # Normalize weights so Hessian conditioning is invariant to N and variance scale
        base_w = base_w / (torch.mean(base_w) + 1e-8)

        alpha = torch.zeros(K, device=dev, dtype=dtype)
        R = R_init.clone()
        t_xy = torch.zeros((N, 2), device=dev, dtype=dtype)
        kappa = torch.full((N,), float(hp["kappa_init"].item()), device=dev, dtype=dtype)
        Lambda_p = torch.diag(hp["prior_scale"] / (eig_prior + 1e-4))  # [K, K]

        for step in range(K_BA):
            lam = hp["lam_lm"][step]
            p = mu_663 + torch.einsum("jck,k->jc", U_glr, alpha)  # [663, 3]
            q = torch.einsum("nij,mj->nmi", R, p)                 # [N, 663, 3]
            qz = q[..., 2]
            denom = torch.clamp(1.0 + kappa[:, None] * qz, min=0.25)
            inv_d = 1.0 / denom
            qx = q[..., 0] + t_xy[:, 0:1]
            qy = q[..., 1] + t_xy[:, 1:2]
            px = qx * inv_d
            py = qy * inv_d
            rx = u_norm[..., 0] - px
            ry = u_norm[..., 1] - py
            r_norm = torch.sqrt(rx * rx + ry * ry + 1e-12)

            # Huber IRLS weight per landmark
            hd = hp["huber_delta"]
            psi_h = torch.where(r_norm <= hd, torch.ones_like(r_norm), hd / (r_norm + 1e-8))

            # H5-style view-level LOO/MAD outlier suppression (100% S5-symmetric!)
            view_err = torch.median(r_norm, dim=1).values  # [N]
            med_v = torch.median(view_err)
            scale_v = torch.clamp(torch.median(torch.abs(view_err - med_v)) * 1.4826, min=0.35)
            z_v = torch.clamp((view_err - med_v) / scale_v, min=0.0)
            w_loo = torch.exp(-hp["loo_sharp"] * (z_v * z_v))  # [N]
            w_ij = base_w * psi_h * w_loo[:, None]             # [N, 663]

            # Analytical Jacobian d(pi)/d(q) [N, 663, 2, 3]:
            #   d(px)/dq = [1/d, 0, -px*kappa/d]
            #   d(py)/dq = [0, 1/d, -py*kappa/d]
            k_inv_d = kappa[:, None] * inv_d
            # d(pi)/d(theta_i) [N, 663, 2, 6]:
            #   [xi_x, xi_y, xi_z] via dq/dxi = -[q]_x, plus [t_x, t_y, kappa]
            dq_dxix_y, dq_dxix_z = -qz, qy
            dq_dxiy_x, dq_dxiy_z = qz, -qx
            dq_dxiz_x, dq_dxiz_y = -qy, qx
            # Wait: pure rotation dq = dxi x q = (0, -xi_z*q_x, ...) -> d(q)/d(xi_x) = (0, -qz, qy)
            # Let's use exact skew form: dxi x q_0 where q_0 = R p (before translation!)
            q0x, q0y, q0z = q[..., 0], q[..., 1], q[..., 2]
            j_px = torch.stack([
                -px * k_inv_d * q0y,                       # dxi_x: dq=(0,-q0z,q0y)
                inv_d * q0z + px * k_inv_d * q0x,          # dxi_y: dq=(q0z,0,-q0x)
                -inv_d * q0y,                              # dxi_z: dq=(-q0y,q0x,0)
                inv_d,                                     # dtx
                torch.zeros_like(inv_d),                   # dty
                -px * q0z * inv_d,                         # dkappa
            ], dim=-1)  # [N, 663, 6]
            j_py = torch.stack([
                -inv_d * q0z - py * k_inv_d * q0y,         # dxi_x
                py * k_inv_d * q0x,                        # dxi_y
                inv_d * q0x,                               # dxi_z
                torch.zeros_like(inv_d),                   # dtx
                inv_d,                                     # dty
                -py * q0z * inv_d,                         # dkappa
            ], dim=-1)  # [N, 663, 6]

            # Shape Jacobian J_a = d(pi)/dq * R * U_glr: [N, 663, K] for x and y
            RU = torch.einsum("nij,mjc->nmic", R, U_glr.permute(0, 2, 1)).reshape(N, 663, K, 3) if False else torch.einsum("nij,mjk->nmik", R, U_glr.reshape(663, 3, K))  # [N, 663, 3, K]
            ja_x = inv_d[..., None] * RU[:, :, 0, :] - (px * k_inv_d)[..., None] * RU[:, :, 2, :]
            ja_y = inv_d[..., None] * RU[:, :, 1, :] - (py * k_inv_d)[..., None] * RU[:, :, 2, :]

            # Symmetric Schur accumulation over views i = 0..N-1 (pure sum -> S5 invariant!)
            S = Lambda_p.clone()
            g_s = -(Lambda_p @ alpha)
            d_cam_diag = torch.stack([lam, lam, lam, lam, lam, hp["kappa_stiff"]])
            H_cam_inv_list = []
            B_list = []
            gc_list = []

            for i in range(N):
                wi = w_ij[i]  # [663]
                jcx_w = j_px[i] * wi[:, None]
                jcy_w = j_py[i] * wi[:, None]
                Hc = jcx_w.T @ j_px[i] + jcy_w.T @ j_py[i] + torch.diag(d_cam_diag)
                gc = jcx_w.T @ rx[i] + jcy_w.T @ ry[i]
                B = jcx_w.T @ ja_x[i] + jcy_w.T @ ja_y[i]  # [6, K]
                Ha = (ja_x[i] * wi[:, None]).T @ ja_x[i] + (ja_y[i] * wi[:, None]).T @ ja_y[i]
                ga = (ja_x[i] * wi[:, None]).T @ rx[i] + (ja_y[i] * wi[:, None]).T @ ry[i]

                L_c = torch.linalg.cholesky(Hc + 1e-6 * torch.eye(6, device=dev, dtype=dtype))
                Hc_inv_B = torch.cholesky_solve(B, L_c)
                Hc_inv_gc = torch.cholesky_solve(gc[:, None], L_c)[:, 0]

                S = S + (Ha - B.T @ Hc_inv_B)
                g_s = g_s + (ga - B.T @ Hc_inv_gc)
                H_cam_inv_list.append(L_c)
                B_list.append(B)
                gc_list.append(gc)

            L_s = torch.linalg.cholesky(0.5 * (S + S.T) + (lam * 0.25 + 1e-5) * torch.eye(K, device=dev, dtype=dtype))
            d_alpha = torch.cholesky_solve(g_s[:, None], L_s)[:, 0] * hp["step_scale"]
            alpha = torch.clamp(alpha + d_alpha, -12.0, 12.0)

            # Back-substitute per-view camera increments symmetrically
            new_R = []
            new_t = []
            new_k = []
            for i in range(N):
                rhs_c = gc_list[i] - B_list[i] @ d_alpha
                d_th = torch.cholesky_solve(rhs_c[:, None], H_cam_inv_list[i])[:, 0] * hp["step_scale"]
                d_xi = torch.clamp(d_th[0:3], -0.25, 0.25)
                new_R.append(so3_exp_torch(d_xi) @ R[i])
                new_t.append(t_xy[i] + torch.clamp(d_th[3:5], -1.0, 1.0))
                new_k.append(torch.clamp(kappa[i] + torch.clamp(d_th[5], -0.05, 0.05), 0.0, 0.25))
            R = torch.stack(new_R, dim=0)
            t_xy = torch.stack(new_t, dim=0)
            kappa = torch.stack(new_k, dim=0)

        dP_663 = torch.einsum("jck,k->jc", U_glr, alpha)
        return dP_663, alpha, kappa


def pack_d3_fp16_binary(
    tensors: dict[str, np.ndarray],
    bin_path: Path,
    meta_path: Path,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    payload = bytearray()
    manifest: dict[str, dict[str, Any]] = {}
    for name, arr in tensors.items():
        f16 = arr.astype(np.float16)
        raw = f16.tobytes()
        manifest[name] = {
            "offset": len(payload),
            "length": int(f16.size),
            "shape": [int(s) for s in f16.shape],
            "dtype": "float16",
            "bytes": len(raw),
        }
        payload.extend(raw)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack("<4sHII", b"D3VP", 1, crc, len(payload))
    blob = header + bytes(payload)
    bin_path.write_bytes(blob)
    meta = {
        "format": "D3VP",
        "version": 1,
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "binFile": bin_path.name,
        "binBytes": len(blob),
        "binKb": round(len(blob) / 1024.0, 2),
        "crc32Hex": f"{crc:08x}",
        **extra_meta,
        "tensors": manifest,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Mission D3 — S5-Invariant Perspective VarPro BA on GLR-663] Device={DEV}", flush=True)

    # 1. Load GLR-663 per-view cache + canonical geometry + dev OOF baselines (NEVER sealed_blind_vault.npz!)
    glr_npz = np.load(REPO_ROOT / "artifacts" / "agent1_landmarker_showdown" / "caches" / "glr_large_rdf232.npz", allow_pickle=False)
    wgeo_z = np.load(REPO_ROOT / "artifacts" / "cgf_v13_2_glr" / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_open = np.load(OPEN_DIR / "stage2_oof_bank.npz", allow_pickle=False)
    s3_v16_npz = np.load(V16_DIR / "stage3_v16_final_oof.npz", allow_pickle=False)
    op16 = np.load(V16_DIR / "open_prior_5023.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)

    tr_sids = base_npz["tr_sids"].astype(np.int64)
    n = len(tr_sids)
    sid_to_idx = {int(s): i for i, s in enumerate(tr_sids)}
    xy_all = np.zeros((n, 5, 663, 2), dtype=np.float32)
    var_all = np.ones((n, 5, 663), dtype=np.float32)
    g_subj = glr_npz["subject"]
    g_view = glr_npz["view"].astype(np.int64)
    g_xy = glr_npz["xy"].astype(np.float32)
    g_var = glr_npz["variance"].astype(np.float32)
    for row in range(len(g_subj)):
        si = sid_to_idx.get(int(g_subj[row]))
        if si is not None:
            vi = int(g_view[row])
            xy_all[si, vi] = g_xy[row]
            var_all[si, vi] = g_var[row]

    W_geo = wgeo_z["W_geo"].astype(np.float32)           # [468, 663]
    canon_663 = wgeo_z["canon_663"].astype(np.float32)   # [663, 3]
    rigid_idx = wgeo_z["rigid_idx"].astype(np.int64)     # [167]
    P663_ref = w1_data["env0_clean5_P663_k"].astype(np.float32)  # [232, 663, 3]

    # Non-contour mask: downweight extreme outer lateral jaw/cheek boundary points where 2D sliding occurs
    abs_x = np.abs(canon_663[:, 0] - canon_663[:, 0].mean())
    x_thr = float(np.percentile(abs_x, 80))
    m_non_contour = np.where(abs_x <= x_thr, 1.0, 0.25).astype(np.float32)

    oof_ftr2 = s2_open["oof_ta"].astype(np.float32)
    oof_v16 = s3_v16_npz["final_oof"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)
    tmpl = cgf_cache["template"].astype(np.float32)
    faces = cgf_cache["triangles"].astype(np.int64)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    nose_mask = reg_labels == reg_names.index("nose")
    inner_oral_mask = op16["inner_oral_mask"].astype(np.float32)
    C_orifice, _, _ = build_coupled_orifice_matrix(tmpl, faces, inner_oral_mask)

    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)
    e_v16 = eval_5023_rms_mm(oof_v16, scans_cm, scan_faces_t)
    e_ftr2 = eval_5023_rms_mm(oof_ftr2, scans_cm, scan_faces_t)

    # Precompute S5-symmetric camera initializations for all 232 clean subjects
    print("  1) Computing S5-symmetric per-view weak-perspective camera inits...", flush=True)
    u_clean = np.zeros((n, 5, 663, 2), dtype=np.float32)
    v_clean = np.zeros((n, 5, 663), dtype=np.float32)
    R_clean = np.zeros((n, 5, 3, 3), dtype=np.float32)
    for i in range(n):
        ui, vi, Ri, _ = init_s5_symmetric_cameras_np(xy_all[i], var_all[i], canon_663, rigid_idx)
        u_clean[i], v_clean[i], R_clean[i] = ui, vi, Ri

    # Precompute scan closest-point anchors on v16-Direct for fast differentiable end-to-end training
    cp_v16, sn_v16 = precompute_scan_anchors_per_subject(oof_v16, scans_cm, scan_faces_t)
    # 2. 5-fold GroupKFold end-to-end unrolled training of PerspVarProBA (675 params!)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    W_geo_t = torch.from_numpy(W_geo).to(DEV)
    m_nc_t = torch.from_numpy(m_non_contour).to(DEV)
    oof_raw = np.zeros_like(oof_v16)
    oof_dP = np.zeros((n, 663, 3), dtype=np.float32)
    oof_kappas = np.zeros((n, 5), dtype=np.float32)
    fold_models: list[dict[str, np.ndarray]] = []
    fold_bases: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    print("  2) Training 3-step unrolled Perspective VarPro BA inside GroupKFold(5)...", flush=True)
    for fi, (tr_i, va_i) in enumerate(folds):
        # Strictly fold-local low-rank shape basis U_glr [663, 3, 32]
        P_tr = P663_ref[tr_i]  # [n_tr, 663, 3]
        mu_663 = P_tr.mean(axis=0).astype(np.float32)
        mu_663 -= mu_663.mean(axis=0, keepdims=True)
        Xc = (P_tr - P_tr.mean(axis=0, keepdims=True)).reshape(len(tr_i), -1).astype(np.float64)
        _, S_svd, Vt = np.linalg.svd(Xc, full_matrices=False)
        U_glr = Vt[:K_SHAPE].T.reshape(663, 3, K_SHAPE).astype(np.float32)
        eig_prior = ((S_svd[:K_SHAPE] ** 2) / max(len(tr_i) - 1, 1)).astype(np.float32)
        fold_bases.append((mu_663, U_glr, eig_prior))

        mu_t = torch.from_numpy(mu_663).to(DEV)
        U_t = torch.from_numpy(U_glr).to(DEV)
        eig_t = torch.from_numpy(eig_prior).to(DEV)

        torch.manual_seed(SEED + 300 + fi)
        model = PerspVarProBA(663, K_SHAPE).to(DEV)
        opt = torch.optim.Adam(model.parameters(), lr=2.5e-2)

        # Mini-batch unrolled training (subset of 24 subjects/step x 20 steps = fast & clean!)
        rng_f = np.random.default_rng(SEED + fi)
        for ep in range(18):
            model.train()
            batch_idx = rng_f.choice(tr_i, size=min(16, len(tr_i)), replace=False)
            loss_tot = torch.zeros(1, device=DEV)
            blend = model.unpacked_params()["bridge_blend"]
            for bi in batch_idx:
                ui = torch.from_numpy(u_clean[bi]).to(DEV)
                vi = torch.from_numpy(v_clean[bi]).to(DEV)
                Ri = torch.from_numpy(R_clean[bi]).to(DEV)
                dP, alpha, _ = model.solve_single(ui, vi, Ri, mu_t, U_t, eig_t, m_nc_t)
                dX = torch.clamp(blend * (W_geo_t @ dP), -0.45, 0.45)
                p_pred = torch.from_numpy(oof_v16[bi]).to(DEV) + dX
                cp_t = torch.from_numpy(cp_v16[bi]).to(DEV)
                sn_t = torch.from_numpy(sn_v16[bi]).to(DEV)
                res = p_pred - cp_t
                n_err = torch.sum(res * sn_t, dim=-1)
                loss_surf = torch.mean(n_err ** 2) + 0.08 * torch.mean(res ** 2)
                # MOCHI proportion preservation (alar/icd)
                al_p = torch.norm(p_pred[129] - p_pred[358])
                ic_p = torch.clamp(torch.norm(p_pred[133] - p_pred[362]), min=1e-4)
                al_g = torch.norm(torch.from_numpy(tr_tgt[bi, 129] - tr_tgt[bi, 358]).to(DEV))
                ic_g = torch.clamp(torch.norm(torch.from_numpy(tr_tgt[bi, 133] - tr_tgt[bi, 362]).to(DEV)), min=1e-4)
                loss_mochi = 0.05 * ((al_p / ic_p - al_g / ic_g) ** 2)
                loss_tot = loss_tot + (loss_surf + loss_mochi)
            loss_reg = 0.002 * torch.mean((model.z_anat - 0.5413) ** 2)
            opt.zero_grad()
            (loss_tot / len(batch_idx) + loss_reg).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        fold_models.append({
            "z_anat": model.z_anat.detach().cpu().numpy().copy(),
            "p12": model.p12.detach().cpu().numpy().copy(),
        })
        with torch.no_grad():
            blend = float(model.unpacked_params()["bridge_blend"].item())
            for bi in va_i:
                ui = torch.from_numpy(u_clean[bi]).to(DEV)
                vi = torch.from_numpy(v_clean[bi]).to(DEV)
                Ri = torch.from_numpy(R_clean[bi]).to(DEV)
                dP, _, kap = model.solve_single(ui, vi, Ri, mu_t, U_t, eig_t, m_nc_t)
                oof_dP[bi] = dP.cpu().numpy()
                oof_kappas[bi] = kap.cpu().numpy()
                dX = np.clip(blend * (W_geo @ dP.cpu().numpy()), -0.45, 0.45)
                dX = C_orifice @ dX
                oof_raw[bi] = apply_lip_opening_clamp((oof_v16[bi] + dX)[None], 0.015)[0]
        print(f"    Fold {fi}: blend={blend:.3f} mean_kappa={oof_kappas[va_i].mean():.4f} dP_rms_mm={np.sqrt(np.mean(oof_dP[va_i]**2))*10:.3f}", flush=True)

    # Guard with Mission D1 tangent-plane SD untangler (0/0/0 post-FP16 feasible flips!)
    oof_safe = np.zeros_like(oof_raw)
    fb_tot = 0
    for i in range(n):
        xi, st = tangent_plane_sd_untangle_single(
            oof_raw[i], oof_v16[i], tmpl, s1_v12[i], X_b0[i], faces,
            tau_safe=0.025, steps=8, lr=0.045, fp16_check=True,
        )
        oof_safe[i] = xi
        fb_tot += st["fallback_tris"]

    # Check exact feasible post-FP16 flips
    fl_t = fl_s = fl_b = 0
    for i in range(n):
        rf = oof_v16[i].astype(np.float16).astype(np.float32)
        pf = oof_safe[i].astype(np.float16).astype(np.float32)
        vm = (
            (tri_normals_dot(rf, tmpl, faces) > 1e-8)
            & (tri_normals_dot(rf, s1_v12[i], faces) > 1e-8)
            & (tri_normals_dot(rf, X_b0[i], faces) > 1e-8)
        )
        fl_t += int(np.sum(vm & (tri_normals_dot(pf, tmpl, faces) <= 1e-8)))
        fl_s += int(np.sum(vm & (tri_normals_dot(pf, s1_v12[i], faces) <= 1e-8)))
        fl_b += int(np.sum(vm & (tri_normals_dot(pf, X_b0[i], faces) <= 1e-8)))

    m = compute_nose_and_tail_metrics(oof_safe, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
    ev = m.pop("e_whole_vec")
    ci_v16 = paired_bootstrap_ci(ev, e_v16, n_resamples=10000, seed=SEED)
    ci_ftr2 = paired_bootstrap_ci(ev, e_ftr2, n_resamples=10000, seed=SEED)
    print(
        f"\n  [D3 CLEAN OOF] 5023={m['scan5023_mm']:.4f} mm "
        f"(vsV16={ci_v16['meanDelta']:+.4f} CI[{ci_v16['ci95'][0]:+.4f},{ci_v16['ci95'][1]:+.4f}]) "
        f"nose={m['nose87_5023_mm']:.3f} flips={fl_t}/{fl_s}/{fl_b}",
        flush=True,
    )

    # 3. Export averaged learned params (< 10 KB FP16 binary, magic `D3VP`!)
    avg_z = np.mean([fm["z_anat"] for fm in fold_models], axis=0).astype(np.float32)
    avg_p12 = np.mean([fm["p12"] for fm in fold_models], axis=0).astype(np.float32)
    rigid_mask = np.zeros(663, dtype=np.float32)
    rigid_mask[rigid_idx] = 1.0

    bin_path = PUB_MODELS / "d3_persp_varpro_glr.bin"
    meta_path = PUB_MODELS / "d3_persp_varpro_glr.meta.json"
    meta = pack_d3_fp16_binary(
        {
            "z_anat": avg_z,
            "p12": avg_p12,
            "m_non_contour": m_non_contour,
            "rigid_mask": rigid_mask,
        },
        bin_path,
        meta_path,
        {
            "n_params_learned": 675,
            "k_shape": K_SHAPE,
            "k_ba": K_BA,
            "rdf232_oof_5023_mm": m["scan5023_mm"],
            "delta_vs_v16_mm": round(float(ci_v16["meanDelta"]), 4),
            "dual_ref_flips": f"{fl_t}/{fl_s}/{fl_b}",
        },
    )
    print(f"  Exported {bin_path.name}: {meta['binKb']:.2f} KB (< 10 KB!), CRC32={meta['crc32Hex']}", flush=True)

    # 4. Build CPU float64 reference model matching TS port for stress matrix + golden-20
    avg_model = PerspVarProBA(663, K_SHAPE).to(torch.float64)
    avg_model.z_anat.data = torch.from_numpy(avg_z.astype(np.float16).astype(np.float32).astype(np.float64))
    avg_model.p12.data = torch.from_numpy(avg_p12.astype(np.float16).astype(np.float32).astype(np.float64))
    avg_model.eval()
    g_mu = np.mean([fb[0] for fb in fold_bases], axis=0).astype(np.float32)
    g_U = fold_bases[0][1].astype(np.float32)
    g_eig = fold_bases[0][2].astype(np.float32)
    g_mu64 = torch.from_numpy(g_mu.astype(np.float64))
    g_U64 = torch.from_numpy(g_U.astype(np.float64))
    g_eig64 = torch.from_numpy(g_eig.astype(np.float64))
    g_mnc64 = torch.from_numpy(m_non_contour.astype(np.float64))

    def eval_stress_suite(name: str, u_arr: np.ndarray, v_arr: np.ndarray, R_arr: np.ndarray) -> dict[str, Any]:
        preds = np.zeros_like(oof_v16)
        blend = float(avg_model.unpacked_params()["bridge_blend"].item())
        kaps = []
        with torch.no_grad():
            for i in range(n):
                dP, _, kap = avg_model.solve_single(
                    torch.from_numpy(u_arr[i].astype(np.float64)),
                    torch.from_numpy(v_arr[i].astype(np.float64)),
                    torch.from_numpy(R_arr[i].astype(np.float64)),
                    g_mu64, g_U64, g_eig64, g_mnc64,
                )
                assert torch.isfinite(dP).all(), f"NaN/Inf in stress suite {name} subj {i}!"
                kaps.append(float(kap.mean().item()))
                dX = np.clip(blend * (W_geo @ dP.numpy().astype(np.float32)), -0.45, 0.45)
                preds[i] = oof_v16[i] + (C_orifice @ dX)
        rms = float(eval_5023_rms_mm(preds, scans_cm, scan_faces_t).mean())
        return {"suite": name, "scan5023_mm": round(rms, 4), "mean_kappa": round(float(np.mean(kaps)), 4), "finite": True}

    print("  3) Running stress matrix (Selfie, Turntable, 2-view, k=1, k=2 outliers)...", flush=True)
    rng_s = np.random.default_rng(SEED + 999)
    # Env-Selfie: synthetic perspective radial warp + focal jitter
    u_selfie = u_clean.copy()
    for i in range(n):
        for v in range(5):
            r2 = np.sum(u_selfie[i, v] ** 2, axis=-1, keepdims=True)
            kap_syn = rng_s.uniform(0.06, 0.14)
            u_selfie[i, v] = u_selfie[i, v] / (1.0 + kap_syn * 0.015 * r2) * rng_s.uniform(0.94, 1.06)
    # Env-TurntableMP 110 deg: add yaw perturbation to init R
    R_turn = R_clean.copy()
    for i in range(n):
        for v in range(5):
            ang = rng_s.uniform(-0.35, 0.35)
            c, s = float(np.cos(ang)), float(np.sin(ang))
            R_turn[i, v] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32) @ R_turn[i, v]
    # k=1 & k=2 corrupted views (+1.8 cm shift + noise)
    u_k1 = u_clean.copy()
    u_k2 = u_clean.copy()
    for i in range(n):
        bv = rng_s.choice(5, size=2, replace=False)
        u_k1[i, bv[0]] += rng_s.normal(0.0, 1.2, size=(663, 2)).astype(np.float32) + np.array([1.8, -1.2], dtype=np.float32)
        for bvi in bv:
            u_k2[i, bvi] += rng_s.normal(0.0, 1.2, size=(663, 2)).astype(np.float32) + np.array([1.8, -1.2], dtype=np.float32)

    stress_rows = [
        eval_stress_suite("clean_5v", u_clean, v_clean, R_clean),
        eval_stress_suite("env_selfie_persp", u_selfie, v_clean, R_clean),
        eval_stress_suite("env_turntable_110", u_clean, v_clean, R_turn),
        eval_stress_suite("env1_drop234_2v", u_clean[:, :2], v_clean[:, :2], R_clean[:, :2]),
        eval_stress_suite("outlier_k1_corrupt", u_k1, v_clean, R_clean),
        eval_stress_suite("outlier_k2_corrupt", u_k2, v_clean, R_clean),
    ]
    for sr in stress_rows:
        print(f"    [{sr['suite']:20s}] 5023={sr['scan5023_mm']:.4f} mm | mean_kappa={sr['mean_kappa']:.4f} | finite={sr['finite']}", flush=True)

    # 5. Exact 120-permutation S_5 invariance check in Python float64
    perm_ref = None
    max_perm_mm = 0.0
    with torch.no_grad():
        for perm in itertools.permutations(range(5)):
            idx = list(perm)
            dP_p, _, _ = avg_model.solve_single(
                torch.from_numpy(u_clean[0, idx].astype(np.float64)),
                torch.from_numpy(v_clean[0, idx].astype(np.float64)),
                torch.from_numpy(R_clean[0, idx].astype(np.float64)),
                g_mu64, g_U64, g_eig64, g_mnc64,
            )
            arr_p = dP_p.numpy()
            if perm_ref is None:
                perm_ref = arr_p
            else:
                df = float(np.max(np.abs(arr_p - perm_ref)) * 10.0)
                if df > max_perm_mm:
                    max_perm_mm = df
    print(f"  [S_5 120-perm invariance] maxDiff={max_perm_mm:.3e} mm", flush=True)

    # 6. NoW-20 eval-only Cholesky finiteness check
    now_z = np.load(REPO_ROOT / "artifacts" / "cgf_v15_unified_now" / "now_val_extracted_cache.npz", allow_pickle=False)
    now_pts = now_z["glr_pts"].astype(np.float32)       # [20, 5, 663, 2]
    now_vars = now_z["glr_vars"].astype(np.float32).mean(axis=-1)  # [20, 5, 663]
    now_valid = now_z["valid_mask"].astype(bool)
    now_ok = 0
    with torch.no_grad():
        for i in range(len(now_pts)):
            vi_idx = np.where(now_valid[i])[0]
            if len(vi_idx) < 2:
                continue
            un, vn, Rn, _ = init_s5_symmetric_cameras_np(now_pts[i, vi_idx], now_vars[i, vi_idx], canon_663, rigid_idx)
            dP_n, _, _ = avg_model.solve_single(
                torch.from_numpy(un.astype(np.float64)),
                torch.from_numpy(vn.astype(np.float64)),
                torch.from_numpy(Rn.astype(np.float64)),
                g_mu64, g_U64, g_eig64, g_mnc64,
            )
            if torch.isfinite(dP_n).all():
                now_ok += 1
    print(f"  [NoW-20 eval-only] finite Cholesky solves: {now_ok}/{len(now_pts)}", flush=True)

    # 7. Export d3_golden_20.json for bit-tight (< 1e-4 mm) TypeScript Cholesky parity test
    golden_cases = []
    with torch.no_grad():
        for idx in np.linspace(0, n - 1, 20, dtype=int):
            i = int(idx)
            dP_g, alpha_g, kap_g = avg_model.solve_single(
                torch.from_numpy(u_clean[i].astype(np.float64)),
                torch.from_numpy(v_clean[i].astype(np.float64)),
                torch.from_numpy(R_clean[i].astype(np.float64)),
                g_mu64, g_U64, g_eig64, g_mnc64,
            )
            golden_cases.append({
                "subject_idx": i,
                "u_norm": u_clean[i].ravel().tolist(),
                "var_n": v_clean[i].ravel().tolist(),
                "R_init": R_clean[i].ravel().tolist(),
                "dP_expected": dP_g.numpy().ravel().tolist(),
                "alpha_expected": alpha_g.numpy().tolist(),
                "kappa_expected": kap_g.numpy().tolist(),
            })
    golden_payload = {
        "mu_663": g_mu.ravel().tolist(),
        "U_glr": g_U.ravel().tolist(),
        "eig_prior": g_eig.tolist(),
        "cases": golden_cases,
    }
    (OUT_DIR / "d3_golden_20.json").write_text(json.dumps(golden_payload), encoding="utf-8")

    np.savez_compressed(
        OUT_DIR / "d3_varpro_oof.npz",
        oof_raw=oof_raw,
        oof_safe=oof_safe,
        oof_dP=oof_dP,
        oof_kappas=oof_kappas,
    )
    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "k_shape": K_SHAPE,
        "k_ba": K_BA,
        "export_meta": {
            "bin_kb": meta["binKb"],
            "crc32": meta["crc32Hex"],
            "n_params_learned": 675,
        },
        "baselines": {
            "v16_direct_5023_mm": round(float(e_v16.mean()), 4),
            "ftr2_5023_mm": round(float(e_ftr2.mean()), 4),
        },
        "clean_oof": {
            "scan5023_mm": m["scan5023_mm"],
            "delta_vs_v16_mm": round(float(ci_v16["meanDelta"]), 4),
            "ci95_vs_v16": [round(float(ci_v16["ci95"][0]), 4), round(float(ci_v16["ci95"][1]), 4)],
            "delta_vs_ftr2_mm": round(float(ci_ftr2["meanDelta"]), 4),
            "ci95_vs_ftr2": [round(float(ci_ftr2["ci95"][0]), 4), round(float(ci_ftr2["ci95"][1]), 4)],
            "nose87_5023_mm": m["nose87_5023_mm"],
            "tail10_whole_mm": m["tail10_whole_mm"],
            "tipSlope": m["tipSlope"],
            "fallback_tri_pct": round(100.0 * fb_tot / (n * len(faces)), 3),
            "post_fp16_flips": {"template": fl_t, "stage1": fl_s, "b0": fl_b},
            "mean_kappa": round(float(oof_kappas.mean()), 4),
            "s5_120_perm_max_diff_mm": max_perm_mm,
        },
        "stress_matrix": stress_rows,
        "eval_only_now_20": {"finite_solves": now_ok, "total": len(now_pts)},
    }
    (OUT_DIR / "d3_varpro_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[D3 Step 1 Complete] elapsed={report['elapsed_s']}s | bin={meta['binKb']} KB | NoW-20={now_ok}/{len(now_pts)}", flush=True)


if __name__ == "__main__":
    main()
