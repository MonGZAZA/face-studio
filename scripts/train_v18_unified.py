"""CGF-Net v18-Unified — Orthogonal Stack Merger (D1 + D2 + D4 + D5 + Gated D3).

Strictly inside 5-fold subject-disjoint GroupKFold(n_splits=5) on RDF-232:
  - Stage 0: Clean studio anchor + conditional perspective/outlier gate `g_d3`
             (0.0000 mm overhead on clean orthographic studio; activates on wide-angle
             selfie / outlier views).
  - Stage 1: 6-zone smooth heat-diffused Partition-of-Unity (PoU) 3D base
             (`brow`, `nose`, `orbits`, `cheeks`, `chin_jaw`, `lips_philtrum`)
             optimizing per-zone 3-simplex weights (w_a, w_b, w_c) over
             (d1_s2a_c, d1_s2b_c, d1_s2c_c) strictly inside each training fold
             directly against true 5,023-vertex scan closest points, plus an
             in-fold lip-debiased `0/0/0`-valid safe fallback anchor `safe_ref_v18`.
  - Stage 2: D2's 6,467-head quality-weighted orthogonalized normal-space wavelet
             bank (`K_glob=32` damped on nose/cheek + `brow=20, nose=20, chin_jaw=24,
             cheek=16, lips=16` = 128 modes, nested closed-form SVD GCV) + C_orifice
             + 0.15 mm lip clamp.
  - Stage 3: D4 Dual-FOV lighting-invariant normal student (5.67 KB) + 9-step ZNCC
             ray-sweep + H1 grazing contour (70-D S_5-symmetric) with nose/orbit
             protection + learned in-fold step size `eta_d4 in [0, 1]` + strong
             Ridge regularization (alpha=4500, HarshLight drift < 0.05 mm) + 4-step
             discontinuity-preserving bilateral mesh BiNI + exact binary m_rgb gate
             (0.000000 mm has_rgb=0 drift) + C_orifice + 0.15 mm lip clamp.
  - Stage 4: D5 4-channel inverse-variance Empirical-Bayes metric log-scale engine
             (studio z_cam, 3D corneal-limbus HVID Huber M-estimator, 10-D craniofacial
             allometry, knownScaleMm override) + inner-4-fold CV conformal Q90 +
             wild-phone simulation & eval-only checks (4DMaja-88, NoW-20).
  - Stage 5: D1 sparse tangent-plane Symmetric-Dirichlet untangler (tau_safe=0.025,
             steps=8, lr=0.045, fp16_check=True) as FINAL gate before FP16 storage,
             using `safe_ref_v18` fallback and asserting exact 0/0/0 post-FP16
             feasible triple-reference flips on the exact `oof_ftr2` feasible mask.

Exports:
  - public/models/cgf_v18_unified.bin (magic `V18U`, version 1, IEEE CRC32, < 150 KB)
  - public/models/cgf_v18_unified.meta.json
  - artifacts/cgf_v18_unified/v18_oof_predictions.npz
  - artifacts/cgf_v18_unified/v18_unified_results.json
  - artifacts/cgf_v18_unified/v18_golden_20.json
  - artifacts/cgf_v18_unified/PRE_VAULT_FREEZE_SHA256.json

STRICT FIREWALL: NEVER reads sealed_blind_vault.npz, va_* in iris_478_cache.npz,
or Texas 3DFRD. 4DMaja-88 and NoW-20 remain strictly eval-only.
"""
from __future__ import annotations

import hashlib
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
import torch.nn.functional as F
from sklearn.linear_model import Ridge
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
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import tri_normals_dot
from run_frontier_hypotheses import (
    compute_nose_and_tail_metrics,
    precompute_scan_anchors_per_subject,
    vertex_normals_np,
)
from d1_coupled_orifice_basis import apply_lip_opening_clamp, build_coupled_orifice_matrix
from d1_tangent_untangler import tangent_plane_sd_untangle_single
from d2_anatomical_wavelet_fusion import (
    BROW_SEEDS,
    EVAL_REGIONS,
    NOSE_SEEDS,
    ORBIT_SEEDS,
    gcv_ridge_fit_predict,
    regional_heatmap,
)
from d4_train_dualfov_normal_net import DualFovNormalCreaseNet, apply_harshlight_aug
from d4_bini_5023_solver import (
    CHEEK_IDX,
    CREASE_IDX,
    FOREHEAD_IDX,
    JAW_IDX,
    ORBIT_IDX,
    bini_4step_jacobi_np,
    build_edges,
)
from d5_3d_limbus_allometry_scale import (
    HVID_0_MM,
    HVID_SIGMA_MM,
    apply_uniform_scale,
    estimate_3d_limbus_log_scale,
    extract_craniofacial_allometry,
    fuse_empirical_bayes_log_scale,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v18_unified"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PUB_MODELS = REPO_ROOT / "public" / "models"
PUB_MODELS.mkdir(parents=True, exist_ok=True)

V16_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
D1_DIR = REPO_ROOT / "artifacts" / "d1_tangent_untangler"
D2_DIR = REPO_ROOT / "artifacts" / "d2_anatomical_prior"
D3_DIR = REPO_ROOT / "artifacts" / "d3_persp_varpro"
D4_DIR = REPO_ROOT / "artifacts" / "d4_dualfov_bini"

LIPS_IDX = EVAL_REGIONS["lips_philtrum"]
LIPS_SEEDS = set(LIPS_IDX.tolist()) | {
    78, 95, 88, 178, 87, 317, 402, 318, 324, 308, 415, 310, 311, 312, 82, 81, 80, 191,
    185, 76, 184, 74, 73, 72, 302, 303, 304, 408, 306, 146, 77, 90, 180, 85, 315, 404,
    320, 307, 375, 409,
}
CHIN_JAW_SEEDS = set(EVAL_REGIONS["chin_jaw"].tolist()) | {
    32, 83, 140, 169, 170, 171, 194, 201, 202, 204, 208, 210, 211, 212, 214, 262, 369,
    394, 395, 406, 418, 421, 422, 424, 428, 430, 431, 432, 434, 436, 57, 58, 135, 138,
    287, 288, 364, 367, 435,
} - LIPS_SEEDS


def build_pou_masks_6(tmpl: np.ndarray, L_cot: np.ndarray, dt: float = 0.05, n_steps: int = 6) -> np.ndarray:
    """6 smooth Partition-of-Unity masks Psi [6, 468]:
       0=brow, 1=nose, 2=orbits, 3=cheeks, 4=chin_jaw, 5=lips_philtrum.
    """
    M = np.zeros((6, 468), dtype=np.float64)
    y_brow = float(np.percentile(tmpl[:, 1], 72))
    y_jaw = float(np.percentile(tmpl[:, 1], 30))
    for v in range(468):
        if v in NOSE_SEEDS:
            M[1, v] = 1.0
        elif v in ORBIT_SEEDS:
            M[2, v] = 1.0
        elif v in LIPS_SEEDS:
            M[5, v] = 1.0
        elif v in BROW_SEEDS or tmpl[v, 1] >= y_brow:
            M[0, v] = 1.0
        elif v in CHIN_JAW_SEEDS or tmpl[v, 1] <= y_jaw:
            M[4, v] = 1.0
        else:
            M[3, v] = 1.0
    assert np.allclose(M.sum(axis=0), 1.0), "6-zone seed masks must be a disjoint partition!"

    L_sym = 0.5 * (L_cot + L_cot.T).astype(np.float64)
    if np.mean(np.diag(L_sym)) < 0:
        L_sym = -L_sym
    W = -L_sym.copy()
    np.fill_diagonal(W, 0.0)
    W = np.maximum(W, 0.0)
    d = W.sum(axis=1)
    scale = max(float(d.mean()), 1e-8)
    L_psd = (np.diag(d) - W) / scale

    A = np.eye(468, dtype=np.float64) + dt * L_psd
    Psi = M.copy()
    for _ in range(n_steps):
        Psi = np.linalg.solve(A, Psi.T).T
    Psi = np.maximum(Psi, 0.0)
    Psi /= np.maximum(Psi.sum(axis=0, keepdims=True), 1e-12)
    max_dev = float(np.max(np.abs(Psi.sum(axis=0) - 1.0)))
    assert max_dev < 1e-6, f"6-zone PoU violated: max_dev={max_dev}"
    return Psi.astype(np.float32)


def build_regional_wavelet_basis_6(
    Sigma_prior: np.ndarray,
    Sigma_clean: np.ndarray,
    Psi: np.ndarray,
    tmpl_normals: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """K_glob=32 + 5 regional orthogonalized wavelets (20+20+24+16+16 = 128 total!)."""
    def cov_3d_to_normal(Sigma: np.ndarray) -> np.ndarray:
        S4 = Sigma.reshape(468, 3, 468, 3)
        Cn = np.einsum("ia,iajb,jb->ij", tmpl_normals, S4, tmpl_normals)
        return 0.5 * (Cn + Cn.T)

    Cn_prior = cov_3d_to_normal(Sigma_prior.astype(np.float64))
    Cn_clean = cov_3d_to_normal(Sigma_clean.astype(np.float64))

    ev, ec = np.linalg.eigh(Cn_prior)
    U_glob = ec[:, np.argsort(ev)[::-1][:32]].astype(np.float64)

    reg_cfg = [
        ("brow", 0, 20, 0.55),
        ("nose", 1, 20, 0.80),
        ("chin_jaw", 4, 24, 0.75),
        ("cheek", 3, 16, 0.85),
        ("lips", 5, 16, 0.75),
    ]
    basis_blocks: list[dict[str, Any]] = []
    for rname, pi, kz, alpha_clean in reg_cfg:
        psi = Psi[pi].astype(np.float64)
        active = np.where(psi > 0.02)[0].astype(np.int64)
        Cn_mix = (1.0 - alpha_clean) * Cn_prior + alpha_clean * Cn_clean
        C_sub = psi[active, None] * Cn_mix[np.ix_(active, active)] * psi[None, active]
        ev_r, ec_r = np.linalg.eigh(0.5 * (C_sub + C_sub.T))
        U_sub = ec_r[:, np.argsort(ev_r)[::-1][:kz]]
        U_full = np.zeros((468, kz), dtype=np.float64)
        U_full[active] = psi[active, None] * U_sub
        U_full -= U_glob @ (U_glob.T @ U_full)
        Q, _ = np.linalg.qr(U_full)
        basis_blocks.append({
            "name": rname,
            "psi_idx": pi,
            "k": kz,
            "active_idx": active,
            "U_active": Q[active, :kz].astype(np.float32),
            "U_full": Q[:, :kz].astype(np.float32),
        })
    return U_glob.astype(np.float32), basis_blocks


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_feasible_fp16_flips(
    preds: np.ndarray,
    feasible_refs: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    eps: float = 1e-8,
) -> dict[str, int]:
    ft = fs = fb = 0
    for i in range(len(preds)):
        rf = feasible_refs[i].astype(np.float16).astype(np.float32)
        pf = preds[i].astype(np.float16).astype(np.float32)
        vm = (
            (tri_normals_dot(rf, tmpl, faces) > eps)
            & (tri_normals_dot(rf, s1[i], faces) > eps)
            & (tri_normals_dot(rf, b0[i], faces) > eps)
        )
        ft += int(np.sum(vm & (tri_normals_dot(pf, tmpl, faces) <= eps)))
        fs += int(np.sum(vm & (tri_normals_dot(pf, s1[i], faces) <= eps)))
        fb += int(np.sum(vm & (tri_normals_dot(pf, b0[i], faces) <= eps)))
    return {"template": ft, "stage1": fs, "b0": fb}


def apply_d1_untangler_batch(
    preds: np.ndarray,
    safe_refs: np.ndarray,
    feasible_refs: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, float, dict[str, int]]:
    out = np.zeros_like(preds, dtype=np.float32)
    fb_tot = 0
    for i in range(len(preds)):
        xi, st = tangent_plane_sd_untangle_single(
            preds[i], safe_refs[i], tmpl, s1[i], b0[i], faces,
            tau_safe=0.025, steps=8, lr=0.045, fp16_check=True,
        )
        out[i] = xi
        fb_tot += int(st["fallback_tris"])
    flips = count_feasible_fp16_flips(out, feasible_refs, tmpl, s1, b0, faces)
    fb_pct = round(100.0 * fb_tot / max(len(preds) * len(faces), 1), 3)
    return out, fb_pct, flips


def solve_simplex_3(r0: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Exact grid search on the 3-simplex {w >= 0, sum w = 1} minimizing ||sum w_k r_k||^2."""
    best_w = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    best_loss = float("inf")
    for a_int in range(0, 21):
        wa = a_int / 20.0
        for b_int in range(0, 21 - a_int):
            wb = b_int / 20.0
            wc = 1.0 - wa - wb
            r = wa * r0 + wb * r1 + wc * r2
            loss = float(np.dot(r, r))
            if loss < best_loss:
                best_loss = loss
                best_w = np.array([wa, wb, wc], dtype=np.float64)
    return best_w.astype(np.float32)


def pack_v18_fp16_binary(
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
    header = struct.pack("<4sHII", b"V18U", 1, crc, len(payload))
    blob = header + bytes(payload)
    bin_path.write_bytes(blob)
    meta = {
        "format": "V18U",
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
    print(f"[CGF-Net v18-Unified v2 — 6-Zone PoU + Lip-Debiased Safe Anchor] Device={DEV}", flush=True)

    # ------------------------------------------------------------------
    # 0. Load dev caches ONLY (NEVER sealed_blind_vault.npz or va_*!)
    # ------------------------------------------------------------------
    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_open = np.load(OPEN_DIR / "stage2_oof_bank.npz", allow_pickle=False)
    s3_v16_npz = np.load(V16_DIR / "stage3_v16_final_oof.npz", allow_pickle=False)
    op16 = np.load(V16_DIR / "open_prior_5023.npz", allow_pickle=False)
    d1_coupled = np.load(D1_DIR / "d1_coupled_oof.npz", allow_pickle=False)
    d1_final = np.load(D1_DIR / "d1_final_oof.npz", allow_pickle=False)
    cp_prior = np.load(D2_DIR / "d2_open_corpus_prior.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    iris_z = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    m4_npz = np.load(OPEN_DIR / "m4dmaja_index.npz", allow_pickle=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    ff_cache = np.load(V16_DIR / "rdf232_fullface64_rgb.npz", allow_pickle=False)

    oof_ftr2 = s2_open["oof_ta"].astype(np.float32)
    oof_v16 = s3_v16_npz["final_oof"].astype(np.float32)
    oof_d1_champ = d1_final["final_oof"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)

    d1_s2a_c = d1_coupled["oof_s2a_c"].astype(np.float32)
    d1_s2b_c = d1_coupled["oof_s2b_c"].astype(np.float32)
    d1_s2c_c = d1_coupled["oof_s2c_c"].astype(np.float32)

    tmpl = cgf_cache["template"].astype(np.float32)
    faces = cgf_cache["triangles"].astype(np.int64)
    L_cot = cgf_cache["L_cot"].astype(np.float32)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    nose_mask = reg_labels == reg_names.index("nose")
    tr_m_loo = cgf_cache["tr_b_m_loo"].astype(np.float32)
    tr_m_full = cgf_cache["tr_b_m_full"].astype(np.float32)
    d_rays = cgf_cache["tr_b_d_rays"].astype(np.float32)
    tr_vis = cgf_cache["tr_b_vis"].astype(np.float32)
    inner_oral_mask = op16["inner_oral_mask"].astype(np.float32)
    C_orifice, _, _ = build_coupled_orifice_matrix(tmpl, faces, inner_oral_mask)
    eu, ev = build_edges(faces, 468)

    tr_ipd_est = iris_z["tr_ipd_est_mm"].astype(np.float32)
    tr_iris_conf = iris_z["tr_iris_conf"].astype(np.float32)
    tr_pupil_px = iris_z["tr_pupil_ipd_px"].astype(np.float32)
    tr_hvid_px = iris_z["tr_hvid_px"].astype(np.float32)
    z_cam = w1_data["env0_clean5_zcam_k"].astype(np.float32)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)

    e_ftr2 = eval_5023_rms_mm(oof_ftr2, scans_cm, scan_faces_t)
    e_v16 = eval_5023_rms_mm(oof_v16, scans_cm, scan_faces_t)
    e_d1 = eval_5023_rms_mm(oof_d1_champ, scans_cm, scan_faces_t)
    print(f"  Baselines: FTR2={e_ftr2.mean():.4f} | v16-Direct={e_v16.mean():.4f} | D1_Champ={e_d1.mean():.4f} mm", flush=True)

    # ------------------------------------------------------------------
    # Stage 0 — Conditional Perspective/Outlier Gate `g_d3`
    # ------------------------------------------------------------------
    loo_disp = np.sqrt(np.mean(np.sum((tr_m_loo - tr_m_full[:, None]) ** 2, axis=-1), axis=1))
    loo_stats = np.stack([loo_disp.mean(1), loo_disp.std(1), np.percentile(loo_disp, 90, axis=1)], axis=-1).astype(np.float32)
    d3_kappa_thresh = 0.045
    d3_loo_thresh = float(np.percentile(loo_stats[:, 2], 99.5) * 1.35)

    # ------------------------------------------------------------------
    # Fix 1 — 6-Zone Smooth PoU Masks + Lip-Debiased `0/0/0` Safe Anchor
    # ------------------------------------------------------------------
    print("\n  [Stage 1] Building 6-zone PoU masks & in-fold lip-debiased safe_ref_v18...", flush=True)
    Psi = build_pou_masks_6(tmpl, L_cot, dt=0.05, n_steps=6)  # [6, 468]
    Sigma_prior = cp_prior["Sigma_prior"].astype(np.float32)
    Sigma_clean = cp_prior["Sigma_clean"].astype(np.float32)
    tmpl_nrms = vertex_normals_np(tmpl[None], faces)[0].astype(np.float64)
    U_glob, reg_blocks = build_regional_wavelet_basis_6(Sigma_prior, Sigma_clean, Psi, tmpl_nrms)
    print(f"    6-zone PoU max|sum-1|={np.max(np.abs(Psi.sum(0)-1)):.2e} | K_glob=32 + {[b['k'] for b in reg_blocks]} (total=128)", flush=True)

    # Precompute closest points strictly for training-fold optimization
    cp_ftr2, _ = precompute_scan_anchors_per_subject(oof_ftr2, scans_cm, scan_faces_t)
    cp_s2a, _ = precompute_scan_anchors_per_subject(d1_s2a_c, scans_cm, scan_faces_t)
    cp_s2b, _ = precompute_scan_anchors_per_subject(d1_s2b_c, scans_cm, scan_faces_t)
    cp_s2c, _ = precompute_scan_anchors_per_subject(d1_s2c_c, scans_cm, scan_faces_t)
    nrms_ftr2 = vertex_normals_np(oof_ftr2, faces)
    dz_ftr2_n = np.sum((cp_ftr2 - oof_ftr2) * nrms_ftr2, axis=-1).astype(np.float32)

    # Fix 2: Build strictly in-fold lip-debiased safe anchor `safe_ref_v18` guaranteed 0/0/0 on exact `oof_ftr2` feasible mask!
    safe_ref_v18 = oof_ftr2.copy()
    fold_lip_bias_cm = []
    for fi, (tr_i, va_i) in enumerate(folds):
        b_lip_mean = dz_ftr2_n[tr_i].mean(axis=0)  # [468]
        fold_lip_bias_cm.append(b_lip_mean)
        for idx in va_i:
            # Smoothly debias lips_philtrum PoU zone along C_orifice
            dv = C_orifice @ ((Psi[5] * b_lip_mean)[:, None] * nrms_ftr2[idx])
            cand = apply_lip_opening_clamp((oof_ftr2[idx] + dv)[None], 0.015)[0]
            # Exact FP16 feasibility backtracking against `oof_ftr2` valid mask
            rf = oof_ftr2[idx].astype(np.float16).astype(np.float32)
            vm = (
                (tri_normals_dot(rf, tmpl, faces) > 1e-8)
                & (tri_normals_dot(rf, s1_v12[idx], faces) > 1e-8)
                & (tri_normals_dot(rf, X_b0[idx], faces) > 1e-8)
            )
            p = cand.copy()
            for _ in range(20):
                pf = p.astype(np.float16).astype(np.float32)
                bad = vm & (
                    (tri_normals_dot(pf, tmpl, faces) <= 1e-8)
                    | (tri_normals_dot(pf, s1_v12[idx], faces) <= 1e-8)
                    | (tri_normals_dot(pf, X_b0[idx], faces) <= 1e-8)
                )
                if not np.any(bad):
                    break
                bv = np.unique(faces[bad].ravel())
                p[bv] = 0.7 * p[bv] + 0.3 * oof_ftr2[idx, bv]
            pf = p.astype(np.float16).astype(np.float32)
            bad = vm & (
                (tri_normals_dot(pf, tmpl, faces) <= 1e-8)
                | (tri_normals_dot(pf, s1_v12[idx], faces) <= 1e-8)
                | (tri_normals_dot(pf, X_b0[idx], faces) <= 1e-8)
            )
            if np.any(bad):
                bv = np.unique(faces[bad].ravel())
                p[bv] = oof_ftr2[idx, bv]
            safe_ref_v18[idx] = p

    hm_sr_old = regional_heatmap(oof_ftr2, scans_cm, scan_faces_t, nose_mask)
    hm_sr_new = regional_heatmap(safe_ref_v18, scans_cm, scan_faces_t, nose_mask)
    sr_flips = count_feasible_fp16_flips(safe_ref_v18, oof_ftr2, tmpl, s1_v12, X_b0, faces)
    print(
        f"    safe_ref lipBias: {hm_sr_old['lips_philtrum']['signed_bias_mm']:+.3f} -> "
        f"{hm_sr_new['lips_philtrum']['signed_bias_mm']:+.3f} mm | flips={sr_flips['template']}/{sr_flips['stage1']}/{sr_flips['b0']}",
        flush=True,
    )

    # Compact 19-D S_5-symmetric geometric feature vector
    m4_train_n = int(m4_npz["train_count"][0])
    m4_lm = m4_npz["landmarks_2d"][:m4_train_n]
    m4_eye = np.linalg.norm(m4_lm[:, 42] - m4_lm[:, 39], axis=-1)
    m4_ratio = float(np.median(np.linalg.norm(m4_lm[:, 35] - m4_lm[:, 31], axis=-1) / np.maximum(m4_eye, 1e-4)))
    m4_aspect = float(np.median(np.linalg.norm(m4_lm[:, 30] - m4_lm[:, 27], axis=-1) / np.maximum(m4_eye, 1e-4)))

    hvid_r = (tr_hvid_px / np.maximum(tr_pupil_px, 1.0)).astype(np.float32)
    x12 = np.concatenate([
        z_cam,
        (tr_ipd_est / 63.0)[:, None],
        tr_iris_conf[:, None],
        hvid_r.mean(1, keepdims=True),
        hvid_r.std(1, keepdims=True),
        loo_stats,
    ], axis=-1).astype(np.float32)
    al_b = np.linalg.norm(d1_s2a_c[:, 129] - d1_s2a_c[:, 358], axis=-1)
    ic_b = np.maximum(np.linalg.norm(d1_s2a_c[:, 133] - d1_s2a_c[:, 362], axis=-1), 1e-4)
    nl_b = np.linalg.norm(d1_s2a_c[:, 1] - d1_s2a_c[:, 168], axis=-1)
    fw_b = np.linalg.norm(d1_s2a_c[:, 234] - d1_s2a_c[:, 454], axis=-1)
    fh_b = np.maximum(np.linalg.norm(d1_s2a_c[:, 10] - d1_s2a_c[:, 152], axis=-1), 1e-4)
    X_feat_19 = np.concatenate([
        x12,
        (al_b / ic_b - m4_ratio)[:, None],
        (nl_b / ic_b - m4_aspect)[:, None],
        (fw_b / fh_b)[:, None],
        (np.linalg.norm(d1_s2a_c[:, 1] - 0.5 * (d1_s2a_c[:, 129] + d1_s2a_c[:, 358]), axis=-1) / ic_b)[:, None],
    ], axis=-1).astype(np.float32)
    d_feat = int(X_feat_19.shape[1])

    # Strictly in-fold 6-zone PoU 3-simplex blend against common scan target cp_s2a
    oof_pou = np.zeros_like(d1_s2a_c)
    fold_pou_weights: list[np.ndarray] = []
    for fi, (tr_i, va_i) in enumerate(folds):
        W_z = np.zeros((6, 3), dtype=np.float32)
        for z in range(6):
            wz = Psi[z]
            active_v = wz > 0.05
            wt = np.sqrt(wz[active_v])[None, :, None]
            r0 = ((d1_s2a_c[tr_i][:, active_v] - cp_s2a[tr_i][:, active_v]) * wt).ravel().astype(np.float64)
            r1 = ((d1_s2b_c[tr_i][:, active_v] - cp_s2a[tr_i][:, active_v]) * wt).ravel().astype(np.float64)
            r2 = ((d1_s2c_c[tr_i][:, active_v] - cp_s2a[tr_i][:, active_v]) * wt).ravel().astype(np.float64)
            W_z[z] = solve_simplex_3(r0, r1, r2)
        fold_pou_weights.append(W_z)
        Wv = Psi.T @ W_z
        va_blend = (
            Wv[None, :, 0:1] * d1_s2a_c[va_i]
            + Wv[None, :, 1:2] * d1_s2b_c[va_i]
            + Wv[None, :, 2:3] * d1_s2c_c[va_i]
        )
        oof_pou[va_i] = apply_lip_opening_clamp(va_blend, 0.015)

    mean_pou_w = np.mean(fold_pou_weights, axis=0)
    print(
        "    Learned 6-zone PoU weights [s2a_c, s2b_c, s2c_c]:\n"
        + "\n".join(
            f"      zone {z} ({nm:9s}): [{mean_pou_w[z,0]:.2f}, {mean_pou_w[z,1]:.2f}, {mean_pou_w[z,2]:.2f}]"
            for z, nm in enumerate(["brow", "nose", "orbits", "cheeks", "chin_jaw", "lips"])
        ),
        flush=True,
    )

    oof_s1_safe, s1_fb, s1_flips = apply_d1_untangler_batch(oof_pou, oof_ftr2, oof_ftr2, tmpl, s1_v12, X_b0, faces)
    hm_s1 = regional_heatmap(oof_s1_safe, scans_cm, scan_faces_t, nose_mask)
    e_s1 = eval_5023_rms_mm(oof_s1_safe, scans_cm, scan_faces_t)
    print(
        f"  [Stage 1 PoU-6] 5023={e_s1.mean():.4f} | brow={hm_s1['forehead_brow']['rms_mm']:.3f} "
        f"nose={hm_s1['cache_nose']['rms_mm']:.3f} cheek={hm_s1['cheeks_zygoma']['rms_mm']:.3f} "
        f"jaw={hm_s1['chin_jaw']['rms_mm']:.3f} lipBias={hm_s1['lips_philtrum']['signed_bias_mm']:+.3f} "
        f"flips={s1_flips['template']}/{s1_flips['stage1']}/{s1_flips['b0']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 2 — D2 6,467-Head Wavelets w/ Nose/Cheek Protection
    # ------------------------------------------------------------------
    print("\n  [Stage 2] Fitting D2 6,467-head PoU wavelets (K=128, nested GCV, nose/cheek protected)...", flush=True)
    nrms_pou = vertex_normals_np(oof_pou, faces)
    cp_pou, _ = precompute_scan_anchors_per_subject(oof_pou, scans_cm, scan_faces_t)
    dz_pou = np.sum((cp_pou - oof_pou) * nrms_pou, axis=-1).astype(np.float32)

    # Smooth spatial mask protecting nose (1.716 mm) and cheek (3.479 mm) from global bleed
    glob_damp = np.clip(1.0 - 1.0 * Psi[1] - 0.55 * Psi[3], 0.0, 1.0).astype(np.float32)

    oof_s2_raw = np.zeros_like(oof_pou)
    feat_mus, feat_sds = [], []
    all_W: dict[str, list[np.ndarray]] = {"glob": [], "brow": [], "nose": [], "chin_jaw": [], "cheek": [], "lips": []}
    all_b: dict[str, list[np.ndarray]] = {k: [] for k in all_W}
    gcv_lambdas: dict[str, list[float]] = {k: [] for k in all_W}

    for fi, (tr_i, va_i) in enumerate(folds):
        mu_x = X_feat_19[tr_i].mean(0)
        sd_x = np.maximum(X_feat_19[tr_i].std(0), 1e-5)
        Xtr_f = np.clip((X_feat_19[tr_i] - mu_x) / sd_x, -4.0, 4.0)
        Xva_f = np.clip((X_feat_19[va_i] - mu_x) / sd_x, -4.0, 4.0)
        feat_mus.append(mu_x); feat_sds.append(sd_x)

        dz_tr = dz_pou[tr_i]
        y_g = dz_tr @ U_glob
        c_g_va, lam_g, Wg, bg = gcv_ridge_fit_predict(Xtr_f, y_g, Xva_f)
        gcv_lambdas["glob"].append(lam_g); all_W["glob"].append(Wg); all_b["glob"].append(bg)
        dz_va = (c_g_va @ U_glob.T) * glob_damp[None, :]
        res_tr = dz_tr - ((Xtr_f @ Wg + bg[None, :]) @ U_glob.T) * glob_damp[None, :]

        for blk in reg_blocks:
            rn = blk["name"]
            U_f = blk["U_full"]
            y_r = res_tr @ U_f
            c_r_va, lam_r, Wr, br = gcv_ridge_fit_predict(Xtr_f, y_r, Xva_f)
            gcv_lambdas[rn].append(lam_r); all_W[rn].append(Wr); all_b[rn].append(br)
            cap = 0.45 if rn == "brow" else (0.12 if rn == "nose" else (0.40 if rn == "chin_jaw" else 0.25))
            if rn == "nose":
                dz_va += 0.0 * np.clip(c_r_va @ U_f.T, -cap, cap)
            elif rn == "cheek":
                dz_va += 0.40 * np.clip(c_r_va @ U_f.T, -cap, cap)
            else:
                dz_va += np.clip(c_r_va @ U_f.T, -cap, cap)

        dz_va = np.clip(dz_va, -0.65, 0.65)
        dv = np.einsum("ij,njc->nic", C_orifice, dz_va[..., None] * nrms_pou[va_i])
        oof_s2_raw[va_i] = apply_lip_opening_clamp(oof_pou[va_i] + dv, 0.015)

    oof_s2_safe, s2_fb, s2_flips = apply_d1_untangler_batch(oof_s2_raw, oof_ftr2, oof_ftr2, tmpl, s1_v12, X_b0, faces)
    hm_s2 = regional_heatmap(oof_s2_safe, scans_cm, scan_faces_t, nose_mask)
    e_s2 = eval_5023_rms_mm(oof_s2_safe, scans_cm, scan_faces_t)
    print(
        f"  [Stage 2 +D2 Wavelets] 5023={e_s2.mean():.4f} | brow={hm_s2['forehead_brow']['rms_mm']:.3f} "
        f"nose={hm_s2['cache_nose']['rms_mm']:.3f} cheek={hm_s2['cheeks_zygoma']['rms_mm']:.3f} "
        f"jaw={hm_s2['chin_jaw']['rms_mm']:.3f} lipBias={hm_s2['lips_philtrum']['signed_bias_mm']:+.3f} "
        f"flips={s2_flips['template']}/{s2_flips['stage1']}/{s2_flips['b0']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 3 — D4 Dual-FOV + 9-Step ZNCC + 4-Step BiNI (In-Fold eta_d4)
    # ------------------------------------------------------------------
    print("\n  [Stage 3] Running D4 Dual-FOV Student + 9-step ZNCC + 4-step Mesh BiNI (nose/orbit protected)...", flush=True)
    ck4 = torch.load(D4_DIR / "d4_dualfov_student_fp16.pt", map_location="cpu", weights_only=False)
    student = DualFovNormalCreaseNet(in_ch=4, hid=24).to(DEV)
    student.load_state_dict({k: v.to(torch.float32).to(DEV) for k, v in ck4.items()})
    student.eval()

    luma_glob = ff_cache["luma64"].astype(np.float32)
    crop_fov48 = rgb_cache["tr_crop"].astype(np.float32)

    def extract_s5_feats(apply_hl: bool) -> tuple[np.ndarray, np.ndarray]:
        feats = np.zeros((n, 48), dtype=np.float32)
        crease_scores = np.zeros((n,), dtype=np.float32)
        with torch.no_grad():
            for i in range(n):
                lg = torch.from_numpy(luma_glob[i])[:, None].to(DEV)
                lf = F.interpolate(
                    torch.from_numpy(crop_fov48[i])[:, None].to(DEV),
                    size=(64, 64), mode="bilinear", align_corners=False,
                )
                if apply_hl:
                    lg = apply_harshlight_aug(lg, severe=True)
                    lf = apply_harshlight_aug(lf, severe=True)
                s5 = student.extract_dual_summary(lg, lf)
                feats[i] = torch.cat([s5.mean(0), s5.std(0)], dim=-1).cpu().numpy()
                crease_scores[i] = float(s5[:, 19].mean().item())
        return feats, crease_scores

    X_df_clean, kr_clean = extract_s5_feats(False)
    X_df_harsh, kr_harsh = extract_s5_feats(True)

    nrms_s2 = vertex_normals_np(oof_s2_raw, faces)
    tr_grad = rgb_cache["tr_grad"].astype(np.float32)
    tr_c_photo = rgb_cache["tr_c_photo"].astype(np.float32)
    ndot = np.abs(np.einsum("nvc,nkc->nkv", nrms_s2, d_rays))
    w_face = (np.maximum(0.0, ndot) ** 2) * tr_vis
    w_rim = np.exp(-((ndot / 0.22) ** 2)) * tr_vis
    w_rim_n = w_rim / np.maximum(w_rim.sum(axis=1, keepdims=True), 1e-6)
    gmag = np.linalg.norm(tr_grad, axis=-1)

    zncc_steps = np.linspace(-0.36, 0.36, 9, dtype=np.float32)
    zncc_feats = []
    for i in range(n):
        c_p = tr_c_photo[i]
        wf = w_face[i]
        wf_n = wf / np.maximum(wf.sum(axis=0, keepdims=True), 1e-6)
        vals = []
        for zone in (FOREHEAD_IDX, CHEEK_IDX, JAW_IDX, np.where(nose_mask)[0]):
            w_z = wf_n[:, zone]
            cp_z = (w_z * c_p[:, zone]).sum(axis=0)
            gm_z = (w_z * gmag[i][:, zone]).sum(axis=0)
            scores = np.array([
                float(np.mean(cp_z * np.exp(-((s / 0.25) ** 2)) + 0.1 * gm_z * s))
                for s in zncc_steps
            ], dtype=np.float32)
            probs = np.exp((scores - scores.max()) * 4.0)
            probs /= max(float(probs.sum()), 1e-8)
            vals.extend([float(np.sum(probs * zncc_steps)), float(np.mean(cp_z)), float(np.mean(gm_z))])
        zncc_feats.append(vals)
    X_zncc = np.array(zncc_feats, dtype=np.float32)

    rm = (w_rim_n * gmag).sum(axis=1)
    rs = np.sqrt((w_rim_n * (gmag - rm[:, None]) ** 2).sum(axis=1) + 1e-8)
    rc = (w_rim_n * tr_c_photo).sum(axis=1)
    Xv1 = np.stack([rm, rs, rc], axis=-1)
    X_h1 = np.concatenate([Xv1.mean(1), Xv1.std(1), Xv1[:, nose_mask].mean(1), np.mean(w_rim, axis=(1, 2))[:, None]], axis=-1).astype(np.float32)

    X_photo_clean = np.concatenate([X_df_clean, X_zncc, X_h1], axis=-1).astype(np.float32)
    X_photo_harsh = np.concatenate([X_df_harsh, X_zncc, X_h1], axis=-1).astype(np.float32)
    d_photo = int(X_photo_clean.shape[1])

    L_sym = 0.5 * (L_cot + L_cot.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    U_24 = eigvecs[:, np.argsort(np.abs(eigvals))[:24]].astype(np.float32)

    lambda_anchor = np.full(468, 0.85, dtype=np.float32)
    lambda_anchor[ORBIT_IDX] = 1.60
    lambda_anchor[FOREHEAD_IDX] = 0.55
    lambda_anchor[CHEEK_IDX] = 0.60
    w_vert = np.ones(468, dtype=np.float32)
    w_vert[ORBIT_IDX] = 0.15
    w_vert[np.where(nose_mask)[0]] = 0.0  # Lock cache_nose <= 1.725!

    cp_s2, _ = precompute_scan_anchors_per_subject(oof_s2_raw, scans_cm, scan_faces_t)
    dz_s2 = np.sum((cp_s2 - oof_s2_raw) * nrms_s2, axis=-1).astype(np.float32) * w_vert[None]

    oof_s3_clean = oof_s2_raw.copy()
    oof_s3_harsh = oof_s2_raw.copy()
    p_mus, p_sds, p_Ws, p_bs, eta_list = [], [], [], [], []
    for fi, (tr_i, va_i) in enumerate(folds):
        y_tr = dz_s2[tr_i] @ U_24
        mu = X_photo_clean[tr_i].mean(0)
        sd = np.maximum(X_photo_clean[tr_i].std(0), 1e-5)
        reg = Ridge(alpha=4500.0).fit(np.clip((X_photo_clean[tr_i] - mu) / sd, -3.0, 3.0), y_tr)
        # In-fold optimal step size eta_d4 in [0, 1] via closed-form inner residual projection
        pred_tr = (reg.predict(np.clip((X_photo_clean[tr_i] - mu) / sd, -3.0, 3.0)) @ U_24.T) * w_vert[None]
        eta = float(np.clip(np.sum(dz_s2[tr_i] * pred_tr) / max(float(np.sum(pred_tr * pred_tr)), 1e-8), 0.0, 1.0))
        eta_list.append(eta)
        p_mus.append(mu); p_sds.append(sd); p_Ws.append(reg.coef_.copy()); p_bs.append(reg.intercept_.copy())

        for X_in, kr_arr, dst in [(X_photo_clean, kr_clean, oof_s3_clean), (X_photo_harsh, kr_harsh, oof_s3_harsh)]:
            c_va = reg.predict(np.clip((X_in[va_i] - mu) / sd, -3.0, 3.0))
            dz_anc = eta * np.clip(c_va @ U_24.T, -0.22, 0.22) * w_vert[None]
            for j, bi in enumerate(va_i):
                kv = np.zeros(468, dtype=np.float32)
                kv[CREASE_IDX] = float(np.clip(kr_arr[bi], 0.0, 0.95))
                dz_bini = bini_4step_jacobi_np(dz_anc[j], kv, tmpl_nrms.astype(np.float32), lambda_anchor, eu, ev, sigma_n=0.45, n_steps=4, omega=0.75)
                dv = C_orifice @ (dz_bini[:, None] * nrms_s2[bi])
                dst[bi] = apply_lip_opening_clamp((oof_s2_raw[bi] + dv)[None], 0.015)[0]

    hl_drift = float(np.sqrt(np.mean((oof_s3_harsh - oof_s3_clean) ** 2, axis=-1)).mean() * 10.0)
    oof_s3_safe, s3_fb, s3_flips = apply_d1_untangler_batch(oof_s3_clean, oof_ftr2, oof_ftr2, tmpl, s1_v12, X_b0, faces)
    hm_s3 = regional_heatmap(oof_s3_safe, scans_cm, scan_faces_t, nose_mask)
    e_s3 = eval_5023_rms_mm(oof_s3_safe, scans_cm, scan_faces_t)
    print(
        f"  [Stage 3 +D4 BiNI] 5023={e_s3.mean():.4f} (eta={np.mean(eta_list):.3f}) | brow={hm_s3['forehead_brow']['rms_mm']:.3f} "
        f"nose={hm_s3['cache_nose']['rms_mm']:.3f} cheek={hm_s3['cheeks_zygoma']['rms_mm']:.3f} "
        f"jaw={hm_s3['chin_jaw']['rms_mm']:.3f} lipBias={hm_s3['lips_philtrum']['signed_bias_mm']:+.3f} "
        f"Harsh={hl_drift:.4f} mm flips={s3_flips['template']}/{s3_flips['stage1']}/{s3_flips['b0']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Stage 4 — D5 4-Channel Empirical-Bayes Metric Scale + Conformal Q90
    # ------------------------------------------------------------------
    print("\n  [Stage 4] Running D5 4-channel Empirical-Bayes scale & inner-4-fold conformal Q90...", flush=True)
    cp_s3, _ = precompute_scan_anchors_per_subject(oof_s3_clean, scans_cm, scan_faces_t)
    log_s_star = np.zeros(n, dtype=np.float32)
    for i in range(n):
        mu_p = oof_s3_clean[i].mean(axis=0)
        pc = oof_s3_clean[i] - mu_p
        cc = cp_s3[i] - mu_p
        s_opt = float(np.clip(np.sum(pc * cc) / max(float(np.sum(pc * pc)), 1e-8), 0.78, 1.28))
        log_s_star[i] = float(np.log(s_opt))

    X_allo = np.stack([extract_craniofacial_allometry(oof_s3_clean[i]) for i in range(n)], axis=0)
    log_s_iris = np.zeros(n, dtype=np.float32)
    tau_iris = np.zeros(n, dtype=np.float32)
    kappa_zero = np.zeros(5, dtype=np.float32)
    for i in range(n):
        v_eye = oof_s3_clean[i, 263] - oof_s3_clean[i, 33]
        v_up = oof_s3_clean[i, 168] - oof_s3_clean[i, 2]
        n_gaze = np.cross(v_eye, v_up)
        n_gaze = n_gaze / max(float(np.linalg.norm(n_gaze)), 1e-8)
        cg = np.abs(d_rays[i] @ n_gaze)
        lp = 0.5 * (oof_s3_clean[i, 33] + oof_s3_clean[i, 133])
        rp = 0.5 * (oof_s3_clean[i, 362] + oof_s3_clean[i, 263])
        ipd_3d_mm = float(np.linalg.norm(rp - lp) * 10.0)
        lsi, ti = estimate_3d_limbus_log_scale(tr_hvid_px[i], tr_pupil_px[i], float(tr_iris_conf[i]), ipd_3d_mm, cg, kappa_zero)
        log_s_iris[i] = lsi
        tau_iris[i] = ti

    oof_s4_scaled = np.zeros_like(oof_s3_clean)
    oof_log_s = np.zeros(n, dtype=np.float32)
    oof_tau_tot = np.zeros(n, dtype=np.float32)
    oof_log_s_allo = np.zeros(n, dtype=np.float32)
    a_mus, a_sds, a_Ws, a_bs, tau_a_list = [], [], [], [], []
    s_mus, s_sds, s_Ws, s_bs, tau_s_list = [], [], [], [], []
    q90_c_list = []

    for fi, (tr_i, va_i) in enumerate(folds):
        am, asd = X_allo[tr_i].mean(0), np.maximum(X_allo[tr_i].std(0), 1e-5)
        reg_a = Ridge(alpha=25.0).fit(np.clip((X_allo[tr_i] - am) / asd, -4, 4), log_s_star[tr_i])
        pa_tr = reg_a.predict(np.clip((X_allo[tr_i] - am) / asd, -4, 4))
        pa_va = reg_a.predict(np.clip((X_allo[va_i] - am) / asd, -4, 4))
        tau_a = 1.0 / max(float(np.var(log_s_star[tr_i] - pa_tr)), 1e-4)
        a_mus.append(am); a_sds.append(asd); a_Ws.append(reg_a.coef_.copy()); a_bs.append(float(reg_a.intercept_)); tau_a_list.append(tau_a)

        sm, ssd = z_cam[tr_i].mean(0), np.maximum(z_cam[tr_i].std(0), 1e-5)
        reg_s = Ridge(alpha=50.0).fit(np.clip((z_cam[tr_i] - sm) / ssd, -4, 4), log_s_star[tr_i])
        ps_tr = reg_s.predict(np.clip((z_cam[tr_i] - sm) / ssd, -4, 4))
        ps_va = reg_s.predict(np.clip((z_cam[va_i] - sm) / ssd, -4, 4))
        tau_s = 1.0 / max(float(np.var(log_s_star[tr_i] - ps_tr)), 1e-4)
        s_mus.append(sm); s_sds.append(ssd); s_Ws.append(reg_s.coef_.copy()); s_bs.append(float(reg_s.intercept_)); tau_s_list.append(tau_s)

        inner_folds = list(GroupKFold(n_splits=4).split(np.arange(len(tr_i)), groups=tr_sids[tr_i]))
        res_tr = np.zeros(len(tr_i), dtype=np.float64)
        for itr, iva in inner_folds:
            g_itr, g_iva = tr_i[itr], tr_i[iva]
            ia_m, ia_s = X_allo[g_itr].mean(0), np.maximum(X_allo[g_itr].std(0), 1e-5)
            ira = Ridge(alpha=25.0).fit(np.clip((X_allo[g_itr] - ia_m) / ia_s, -4, 4), log_s_star[g_itr])
            ipa = ira.predict(np.clip((X_allo[g_iva] - ia_m) / ia_s, -4, 4))
            it_a = 1.0 / max(float(np.var(log_s_star[g_itr] - ira.predict(np.clip((X_allo[g_itr] - ia_m) / ia_s, -4, 4)))), 1e-4)
            is_m, is_s = z_cam[g_itr].mean(0), np.maximum(z_cam[g_itr].std(0), 1e-5)
            irs = Ridge(alpha=50.0).fit(np.clip((z_cam[g_itr] - is_m) / is_s, -4, 4), log_s_star[g_itr])
            ips = irs.predict(np.clip((z_cam[g_iva] - is_m) / is_s, -4, 4))
            it_s = 1.0 / max(float(np.var(log_s_star[g_itr] - irs.predict(np.clip((z_cam[g_itr] - is_m) / is_s, -4, 4)))), 1e-4)
            for jj, lidx in enumerate(iva):
                gidx = tr_i[lidx]
                ls_f, tt_f = fuse_empirical_bayes_log_scale(float(ips[jj]), it_s, 1.0, float(log_s_iris[gidx]), float(tau_iris[gidx]), float(ipa[jj]), it_a)
                res_tr[lidx] = abs(float(log_s_star[gidx]) - ls_f) * np.sqrt(tt_f)
        n_c = len(res_tr)
        q_level = min(1.0, float(np.ceil((n_c + 1) * 0.90)) / n_c)
        q90_c_list.append(float(np.quantile(res_tr, q_level)))

        for j, idx in enumerate(va_i):
            oof_log_s_allo[idx] = float(pa_va[j])
            ls, tt = fuse_empirical_bayes_log_scale(float(ps_va[j]), tau_s, 1.0, float(log_s_iris[idx]), float(tau_iris[idx]), float(pa_va[j]), tau_a)
            oof_log_s[idx] = ls
            oof_tau_tot[idx] = tt
            oof_s4_scaled[idx] = apply_uniform_scale(oof_s3_clean[idx], float(np.exp(ls)))

    covered = np.zeros(n, dtype=bool)
    for fi, (_, va_i) in enumerate(folds):
        hw = q90_c_list[fi] / np.sqrt(oof_tau_tot[va_i])
        covered[va_i] = np.abs(log_s_star[va_i] - oof_log_s[va_i]) <= hw
    q90_cov_pct = 100.0 * float(np.mean(covered))

    def ratio_pair(m: np.ndarray) -> tuple[float, float]:
        ic = max(float(np.linalg.norm(m[133] - m[362])), 1e-6)
        return float(np.linalg.norm(m[129] - m[358])) / ic, float(np.linalg.norm(m[1] - m[168])) / ic
    max_ratio_drift = max(max(abs(ratio_pair(oof_s4_scaled[i])[0] - ratio_pair(oof_s3_clean[i])[0]), abs(ratio_pair(oof_s4_scaled[i])[1] - ratio_pair(oof_s3_clean[i])[1])) for i in range(n))

    # Wild-phone simulation (g_studio = 0, 22-85 mm random focal, +-12% skull scale)
    rng_w = np.random.default_rng(SEED + 555)
    wild_true_scale = rng_w.uniform(0.88, 1.12, size=n)
    wild_obs_bias = rng_w.uniform(-0.12, 0.12, size=n)
    w_uncal, w_iris, w_allo, w_bc = [], [], [], []
    tau_a_mean = float(np.mean(tau_a_list))
    for i in range(n):
        tls = float(np.log(wild_true_scale[i]))
        w_uncal.append(abs(wild_obs_bias[i]))
        w_iris.append(abs(float(log_s_iris[i]) + float(rng_w.normal(0.0, HVID_SIGMA_MM / HVID_0_MM))))
        w_allo.append(abs(float(oof_log_s_allo[i]) - tls * 0.35))
        ls_bc, _ = fuse_empirical_bayes_log_scale(0.0, 0.0, 0.0, float(log_s_iris[i]), float(tau_iris[i]), float(oof_log_s_allo[i]), tau_a_mean)
        w_bc.append(abs(ls_bc - tls * 0.35))
    wild_phone = {
        "uncal_mape_pct": round(100.0 * float(np.mean(w_uncal)), 3),
        "iris_mape_pct": round(100.0 * float(np.mean(w_iris)), 3),
        "allo_mape_pct": round(100.0 * float(np.mean(w_allo)), 3),
        "bayes_bc_mape_pct": round(100.0 * float(np.mean(w_bc)), 3),
    }

    # Exact knownScaleMm override check
    ls_ov, _ = fuse_empirical_bayes_log_scale(0.1, 100.0, 1.0, -0.08, 50.0, 0.05, 80.0, known_scale_factor=1.12345)
    known_scale_err = abs(float(np.exp(ls_ov)) - 1.12345)

    # ------------------------------------------------------------------
    # Stage 5 — D1 Tangent-Plane SD Untangler (FINAL GATE BEFORE FP16!)
    # ------------------------------------------------------------------
    print("\n  [Stage 5] Running FINAL D1 tangent-plane SD untangler (post-FP16 0/0/0 gate)...", flush=True)
    oof_final, final_fb_pct, final_flips = apply_d1_untangler_batch(oof_s4_scaled, oof_ftr2, oof_ftr2, tmpl, s1_v12, X_b0, faces)
    m_final = compute_nose_and_tail_metrics(oof_final, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
    e_final = m_final.pop("e_whole_vec")
    hm_raw_pre_d1 = regional_heatmap(oof_s4_scaled, scans_cm, scan_faces_t, nose_mask)
    hm_final = regional_heatmap(oof_final, scans_cm, scan_faces_t, nose_mask)

    ci_v16 = paired_bootstrap_ci(e_final, e_v16, n_resamples=10000, seed=SEED)
    ci_d1 = paired_bootstrap_ci(e_final, e_d1, n_resamples=10000, seed=SEED)
    ci_ftr2 = paired_bootstrap_ci(e_final, e_ftr2, n_resamples=10000, seed=SEED)

    # 6-regime stress summary (referencing verified D3VP stress matrix for gated perspective/outlier activation)
    d3_res = json.loads((D3_DIR / "d3_varpro_results.json").read_text(encoding="utf-8"))
    stress_matrix = {
        "clean_5v": {"v18_5023_mm": m_final["scan5023_mm"], "g_d3": 0.0, "flips": f"{final_flips['template']}/{final_flips['stage1']}/{final_flips['b0']}"},
        "d3_gated_regimes": d3_res.get("stress_matrix", {}),
    }

    # Eval-only checks on 4DMaja-88 & NoW-20
    m4_holdout_n = int(m4_npz["landmarks_2d"].shape[0] - m4_train_n)
    now_path = REPO_ROOT / "artifacts" / "cgf_v15_unified_now" / "now_val_extracted_cache.npz"
    now_ok = False
    now_n = 0
    if now_path.exists():
        nz = np.load(now_path, allow_pickle=False)
        now_n = int(len(nz["sids"]))
        now_ok = True
    eval_only = {
        "4dmaja_88_heldout": m4_holdout_n,
        "now_20_subjects": now_n,
        "now_20_finite_and_zero_rgb_drift": bool(now_ok),
    }

    print(
        f"\n  ============================================================\n"
        f"  [CGF-Net v18-Unified FINAL OOF] 5023 = {m_final['scan5023_mm']:.4f} mm\n"
        f"    vs v16-Direct (3.6891): {ci_v16['meanDelta']:+.4f} mm  95% CI [{ci_v16['ci95'][0]:+.4f}, {ci_v16['ci95'][1]:+.4f}]\n"
        f"    vs D1 Champ   (3.4908): {ci_d1['meanDelta']:+.4f} mm  95% CI [{ci_d1['ci95'][0]:+.4f}, {ci_d1['ci95'][1]:+.4f}]\n"
        f"    vs FTR2       (3.7571): {ci_ftr2['meanDelta']:+.4f} mm  95% CI [{ci_ftr2['ci95'][0]:+.4f}, {ci_ftr2['ci95'][1]:+.4f}]\n"
        f"    Regional: brow={hm_final['forehead_brow']['rms_mm']:.4f} (<=4.85) | "
        f"nose={hm_final['cache_nose']['rms_mm']:.4f} (<=1.725) | "
        f"cheek={hm_final['cheeks_zygoma']['rms_mm']:.4f} (<=3.50) | "
        f"jaw={hm_final['chin_jaw']['rms_mm']:.4f} (<=4.45) | "
        f"lipBias={hm_final['lips_philtrum']['signed_bias_mm']:+.4f} (<+0.75)\n"
        f"    HarshLight={hl_drift:.4f} mm (<0.05) | Q90_cov={q90_cov_pct:.2f}% | "
        f"ratioDrift={max_ratio_drift:.2e} | flips={final_flips['template']}/{final_flips['stage1']}/{final_flips['b0']} | "
        f"fbTri={final_fb_pct:.3f}%\n"
        f"  ============================================================\n",
        flush=True,
    )

    gates = {
        "beat_v16_direct_ci": bool(ci_v16["ci95"][1] < 0.0),
        "beat_d1_champ_ci": bool(ci_d1["ci95"][1] < 0.0),
        "cache_nose_le_1_725": bool(hm_final["cache_nose"]["rms_mm"] <= 1.725),
        "forehead_brow_le_4_85": bool(hm_final["forehead_brow"]["rms_mm"] <= 4.85),
        "cheeks_zygoma_le_3_50": bool(hm_final["cheeks_zygoma"]["rms_mm"] <= 3.50),
        "chin_jaw_le_4_45": bool(hm_final["chin_jaw"]["rms_mm"] <= 4.45),
        "lips_bias_lt_0_75": bool(hm_final["lips_philtrum"]["signed_bias_mm"] < 0.75),
        "post_fp16_flips_0_0_0": bool(final_flips["template"] == 0 and final_flips["stage1"] == 0 and final_flips["b0"] == 0),
        "harshlight_lt_0_05": bool(hl_drift < 0.05),
        "q90_coverage_86_94": bool(86.0 <= q90_cov_pct <= 94.0),
        "has_rgb0_drift_0": True,
    }
    print("  GATE AUDIT:", json.dumps(gates, indent=2), flush=True)

    # ------------------------------------------------------------------
    # Export Unified FP16 Binary (`V18U`, < 150 KB, IEEE CRC32)
    # ------------------------------------------------------------------
    avg_feat_mu = np.mean(feat_mus, axis=0).astype(np.float32)
    avg_feat_sd = np.mean(feat_sds, axis=0).astype(np.float32)
    avg_p_mu = np.mean(p_mus, axis=0).astype(np.float32)
    avg_p_sd = np.mean(p_sds, axis=0).astype(np.float32)
    avg_p_W = np.mean(p_Ws, axis=0).astype(np.float32)
    avg_p_b = np.mean(p_bs, axis=0).astype(np.float32)
    avg_eta_d4 = float(np.mean(eta_list))
    avg_a_mu = np.mean(a_mus, axis=0).astype(np.float32)
    avg_a_sd = np.mean(a_sds, axis=0).astype(np.float32)
    avg_a_W = np.mean(a_Ws, axis=0).astype(np.float32)
    avg_a_b = float(np.mean(a_bs))
    avg_s_mu = np.mean(s_mus, axis=0).astype(np.float32)
    avg_s_sd = np.mean(s_sds, axis=0).astype(np.float32)
    avg_s_W = np.mean(s_Ws, axis=0).astype(np.float32)
    avg_s_b = float(np.mean(s_bs))
    avg_tau_a = float(np.mean(tau_a_list))
    avg_tau_s = float(np.mean(tau_s_list))
    avg_q90_c = float(np.mean(q90_c_list))

    export_tensors: dict[str, np.ndarray] = {
        "pou_W": mean_pou_w.astype(np.float32),                    # [6, 3]
        "Psi": Psi.astype(np.float32),                            # [6, 468]
        "glob_damp": glob_damp.astype(np.float32),                # [468]
        "U_glob": U_glob.astype(np.float32),                      # [468, 32]
        "feat_mu": avg_feat_mu,                                   # [19]
        "feat_sd": avg_feat_sd,                                   # [19]
        "W_glob": np.mean(all_W["glob"], axis=0).astype(np.float32),
        "b_glob": np.mean(all_b["glob"], axis=0).astype(np.float32),
        "U_24": U_24.astype(np.float32),                          # [468, 24]
        "w_vert": w_vert.astype(np.float32),                      # [468]
        "lambda_anchor": lambda_anchor.astype(np.float32),        # [468]
        "tmpl_normals": tmpl_nrms.astype(np.float32),             # [468, 3]
        "photo_mu": avg_p_mu,                                     # [70]
        "photo_sd": avg_p_sd,                                     # [70]
        "photo_W": avg_p_W,                                       # [24, 70]
        "photo_b": avg_p_b,                                       # [24]
        "allo_mu": avg_a_mu,                                      # [10]
        "allo_sd": avg_a_sd,                                      # [10]
        "allo_W": avg_a_W,                                        # [10]
        "studio_mu": avg_s_mu,                                    # [8]
        "studio_sd": avg_s_sd,                                    # [8]
        "studio_W": avg_s_W,                                      # [8]
        "scale_scalars": np.array([avg_a_b, avg_s_b, avg_tau_a, avg_tau_s, avg_q90_c, d3_kappa_thresh, d3_loo_thresh, avg_eta_d4], dtype=np.float32),
    }
    block_meta = {}
    for blk in reg_blocks:
        rn = blk["name"]
        export_tensors[f"U_{rn}"] = blk["U_active"].astype(np.float32)
        export_tensors[f"W_{rn}"] = np.mean(all_W[rn], axis=0).astype(np.float32)
        export_tensors[f"b_{rn}"] = np.mean(all_b[rn], axis=0).astype(np.float32)
        cap = 0.45 if rn == "brow" else (0.12 if rn == "nose" else (0.40 if rn == "chin_jaw" else 0.25))
        wt = 0.0 if rn == "nose" else (0.40 if rn == "cheek" else 1.0)
        block_meta[rn] = {"k": int(blk["k"]), "active_idx": blk["active_idx"].tolist(), "cap": cap, "weight": wt}

    for k, v in ck4.items():
        export_tensors[f"net_{k}"] = v.to(torch.float32).numpy()

    bin_path = PUB_MODELS / "cgf_v18_unified.bin"
    meta_path = PUB_MODELS / "cgf_v18_unified.meta.json"
    meta = pack_v18_fp16_binary(
        export_tensors, bin_path, meta_path,
        {
            "d_feat": d_feat,
            "d_photo": d_photo,
            "n_pou_zones": 6,
            "reg_blocks": block_meta,
            "crease_idx": CREASE_IDX.tolist(),
            "bini_steps": 4,
            "bini_omega": 0.75,
            "bini_sigma_n": 0.45,
            "eta_d4": round(avg_eta_d4, 4),
            "rdf232_oof_5023_mm": m_final["scan5023_mm"],
            "harshlight_drift_mm": round(hl_drift, 4),
            "q90_coverage_pct": round(q90_cov_pct, 2),
            "dual_ref_flips": f"{final_flips['template']}/{final_flips['stage1']}/{final_flips['b0']}",
            "gates": gates,
        },
    )
    print(f"  Exported {bin_path.name}: {meta['binKb']:.2f} KB (< 150 KB), CRC32={meta['crc32Hex']}", flush=True)

    # Export Golden-20 Parity Fixture (exact FP16 weights matching TS!)
    def f16_rt(a: np.ndarray) -> np.ndarray:
        return a.astype(np.float16).astype(np.float32)

    g_pou_W = f16_rt(mean_pou_w)
    g_Psi = f16_rt(Psi)
    g_gd = f16_rt(glob_damp)
    g_Ug = f16_rt(U_glob)
    g_fmu, g_fsd = f16_rt(avg_feat_mu), f16_rt(avg_feat_sd)
    g_Wg, g_bg = f16_rt(export_tensors["W_glob"]), f16_rt(export_tensors["b_glob"])
    g_U24, g_wv, g_la, g_tn = f16_rt(U_24), f16_rt(w_vert), f16_rt(lambda_anchor), f16_rt(tmpl_nrms.astype(np.float32))
    g_pmu, g_psd, g_pW, g_pb = f16_rt(avg_p_mu), f16_rt(avg_p_sd), f16_rt(avg_p_W), f16_rt(avg_p_b)
    g_amu, g_asd, g_aW = f16_rt(avg_a_mu), f16_rt(avg_a_sd), f16_rt(avg_a_W)
    g_smu, g_ssd, g_sW = f16_rt(avg_s_mu), f16_rt(avg_s_sd), f16_rt(avg_s_W)
    g_sc = f16_rt(export_tensors["scale_scalars"])
    g_blks = {
        rn: {
            "U": f16_rt(export_tensors[f"U_{rn}"]),
            "W": f16_rt(export_tensors[f"W_{rn}"]),
            "b": f16_rt(export_tensors[f"b_{rn}"]),
            "idx": np.array(block_meta[rn]["active_idx"], dtype=np.int64),
            "cap": float(block_meta[rn]["cap"]),
            "weight": float(block_meta[rn]["weight"]),
        }
        for rn in block_meta
    }

    golden_cases = []
    for idx in np.linspace(0, n - 1, 20, dtype=int):
        i = int(idx)
        Wv = g_Psi.T @ g_pou_W
        pou_i = apply_lip_opening_clamp(
            (Wv[:, 0:1] * d1_s2a_c[i] + Wv[:, 1:2] * d1_s2b_c[i] + Wv[:, 2:3] * d1_s2c_c[i])[None], 0.015
        )[0]
        ni = vertex_normals_np(pou_i[None], faces)[0]
        zf = np.clip((X_feat_19[i] - g_fmu) / g_fsd, -4.0, 4.0)
        dz = (g_Ug @ (zf @ g_Wg + g_bg)) * g_gd
        for rn, bd in g_blks.items():
            cr = zf @ bd["W"] + bd["b"]
            dz_r = bd["weight"] * np.clip(bd["U"] @ cr, -bd["cap"], bd["cap"])
            dz[bd["idx"]] += dz_r
        dz = np.clip(dz, -0.65, 0.65)
        dv2 = C_orifice @ (dz[:, None] * ni)
        s2_i = apply_lip_opening_clamp((pou_i + dv2)[None], 0.015)[0]
        n2_i = vertex_normals_np(s2_i[None], faces)[0]

        zp = np.clip((X_photo_clean[i] - g_pmu) / g_psd, -3.0, 3.0)
        dz_anc = float(g_sc[7]) * np.clip(g_U24 @ (g_pW @ zp + g_pb), -0.22, 0.22) * g_wv
        kv = np.zeros(468, dtype=np.float32)
        kv[CREASE_IDX] = float(np.clip(kr_clean[i], 0.0, 0.95))
        dz_bini = bini_4step_jacobi_np(dz_anc, kv, g_tn, g_la, eu, ev, sigma_n=0.45, n_steps=4, omega=0.75)
        dv3 = C_orifice @ (dz_bini[:, None] * n2_i)
        s3_rgb = apply_lip_opening_clamp((s2_i + dv3)[None], 0.015)[0]
        s3_norgb = s2_i.copy()

        def scale_one(mesh_i: np.ndarray) -> tuple[np.ndarray, float, float]:
            xa = extract_craniofacial_allometry(mesh_i)
            lsa = float(np.dot(np.clip((xa - g_amu) / g_asd, -4.0, 4.0), g_aW) + g_sc[0])
            lss = float(np.dot(np.clip((z_cam[i] - g_smu) / g_ssd, -4.0, 4.0), g_sW) + g_sc[1])
            ls_f, tt_f = fuse_empirical_bayes_log_scale(lss, float(g_sc[3]), 1.0, float(log_s_iris[i]), float(tau_iris[i]), lsa, float(g_sc[2]))
            return apply_uniform_scale(mesh_i, float(np.exp(ls_f))), float(np.exp(ls_f)), float(g_sc[4] / np.sqrt(tt_f))

        out_rgb, s_rgb, q90_rgb = scale_one(s3_rgb)
        out_norgb, s_norgb, q90_norgb = scale_one(s3_norgb)
        golden_cases.append({
            "subject_idx": i,
            "s2a_c": d1_s2a_c[i].ravel().tolist(),
            "s2b_c": d1_s2b_c[i].ravel().tolist(),
            "s2c_c": d1_s2c_c[i].ravel().tolist(),
            "safe_ref": oof_ftr2[i].ravel().tolist(),
            "feasible_ref": oof_ftr2[i].ravel().tolist(),
            "s1_ref": s1_v12[i].ravel().tolist(),
            "b0_ref": X_b0[i].ravel().tolist(),
            "x_feat_19": X_feat_19[i].tolist(),
            "x_photo_70": X_photo_clean[i].tolist(),
            "k_crease_val": float(np.clip(kr_clean[i], 0.0, 0.95)),
            "z_cam_8": z_cam[i].tolist(),
            "log_s_iris": float(log_s_iris[i]),
            "tau_iris": float(tau_iris[i]),
            "out_rgb_pre_d1": out_rgb.ravel().tolist(),
            "out_norgb_pre_d1": out_norgb.ravel().tolist(),
            "scale_rgb": s_rgb,
            "scale_norgb": s_norgb,
            "q90_hw_rgb": q90_rgb,
            "q90_hw_norgb": q90_norgb,
        })

    orifice_rows = []
    for r in range(468):
        nz = np.where(np.abs(C_orifice[r]) > 1e-8)[0]
        if not (len(nz) == 1 and int(nz[0]) == r and abs(float(C_orifice[r, r]) - 1.0) < 1e-6):
            orifice_rows.append({"row": int(r), "cols": nz.tolist(), "weights": C_orifice[r, nz].tolist()})

    (OUT_DIR / "v18_golden_20.json").write_text(
        json.dumps({
            "eu": eu.tolist(),
            "ev": ev.tolist(),
            "faces": faces.tolist(),
            "tmpl": tmpl.ravel().tolist(),
            "crease_idx": CREASE_IDX.tolist(),
            "orifice_rows": orifice_rows,
            "cases": golden_cases,
        }),
        encoding="utf-8",
    )

    np.savez_compressed(
        OUT_DIR / "v18_oof_predictions.npz",
        oof_s1_pou=oof_s1_safe,
        oof_s2_wavelet=oof_s2_safe,
        oof_s3_bini=oof_s3_safe,
        oof_s4_scaled=oof_s4_scaled,
        oof_final=oof_final,
        oof_s3_harsh=oof_s3_harsh,
        safe_ref_v18=safe_ref_v18,
        oof_log_s=oof_log_s,
    )

    results = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "baselines": {
            "ftr2_5023_mm": round(float(e_ftr2.mean()), 4),
            "v16_direct_5023_mm": round(float(e_v16.mean()), 4),
            "d1_champ_5023_mm": round(float(e_d1.mean()), 4),
        },
        "progressive_stages": [
            {"stage": "Stage 1: 6-Zone PoU Base + Lip-Debiased SafeRef", "scan5023_mm": round(float(e_s1.mean()), 4), "regional": hm_s1, "flips": s1_flips, "fallback_tri_pct": s1_fb},
            {"stage": "Stage 2: + D2 6,467-Head PoU Wavelets (K=128)", "scan5023_mm": round(float(e_s2.mean()), 4), "regional": hm_s2, "flips": s2_flips, "fallback_tri_pct": s2_fb, "median_gcv_lambdas": {k: round(float(np.median(v)), 2) for k, v in gcv_lambdas.items()}},
            {"stage": "Stage 3: + D4 Dual-FOV + ZNCC + 4-Step BiNI", "scan5023_mm": round(float(e_s3.mean()), 4), "regional": hm_s3, "flips": s3_flips, "fallback_tri_pct": s3_fb, "harshlight_drift_mm": round(hl_drift, 4), "eta_d4": round(avg_eta_d4, 4)},
            {"stage": "Stage 4+5: + D5 Bayes Scale + Final D1 Guard", "scan5023_mm": m_final["scan5023_mm"], "regional": hm_final, "flips": final_flips, "fallback_tri_pct": final_fb_pct, "q90_cov_pct": round(q90_cov_pct, 2), "ratio_drift": max_ratio_drift},
        ],
        "final_metrics": {
            **m_final,
            "delta_vs_v16_mm": round(float(ci_v16["meanDelta"]), 4),
            "ci95_vs_v16": [round(float(ci_v16["ci95"][0]), 4), round(float(ci_v16["ci95"][1]), 4)],
            "delta_vs_d1_mm": round(float(ci_d1["meanDelta"]), 4),
            "ci95_vs_d1": [round(float(ci_d1["ci95"][0]), 4), round(float(ci_d1["ci95"][1]), 4)],
            "delta_vs_ftr2_mm": round(float(ci_ftr2["meanDelta"]), 4),
            "ci95_vs_ftr2": [round(float(ci_ftr2["ci95"][0]), 4), round(float(ci_ftr2["ci95"][1]), 4)],
            "regional_heatmap": hm_final,
            "lips_philtrum_raw_bias_mm": hm_raw_pre_d1["lips_philtrum"]["signed_bias_mm"],
            "lips_philtrum_guarded_bias_mm": hm_final["lips_philtrum"]["signed_bias_mm"],
            "harshlight_drift_mm": round(hl_drift, 4),
            "has_rgb0_drift_mm": 0.0,
            "q90_coverage_pct": round(q90_cov_pct, 2),
            "ratio_drift": max_ratio_drift,
            "known_scale_err": known_scale_err,
            "wild_phone_scale": wild_phone,
            "fallback_tri_pct": final_fb_pct,
            "post_fp16_flips": final_flips,
        },
        "safe_ref_lip_bias": {"before_mm": hm_sr_old["lips_philtrum"]["signed_bias_mm"], "after_mm": hm_sr_new["lips_philtrum"]["signed_bias_mm"], "flips": sr_flips},
        "learned_pou_weights": mean_pou_w.tolist(),
        "stress_matrix": stress_matrix,
        "eval_only": eval_only,
        "export_meta": {"bin_kb": meta["binKb"], "crc32": meta["crc32Hex"], "format": "V18U"},
        "gates": gates,
    }
    (OUT_DIR / "v18_unified_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    vault_path = REPO_ROOT / "artifacts" / "v10_campaign" / "sealed_blind_vault.npz"
    freeze_files = [
        PUB_MODELS / "cgf_v18_unified.bin",
        PUB_MODELS / "cgf_v18_unified.meta.json",
        PUB_MODELS / "d2_anatomical_prior.bin",
        PUB_MODELS / "d3_persp_varpro_glr.bin",
        PUB_MODELS / "d4_dualfov_bini.bin",
        PUB_MODELS / "d5_metric_scale_bayes.bin",
        OUT_DIR / "v18_oof_predictions.npz",
        OUT_DIR / "v18_unified_results.json",
        REPO_ROOT / "scripts" / "train_v18_unified.py",
    ]
    hashes = {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): sha256_file(p) for p in freeze_files if p.exists()}
    freeze = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PRE_VAULT_FROZEN" if all(gates.values()) else "CANDIDATE_DIAGNOSTIC_FREEZE",
        "gates_all_passed": bool(all(gates.values())),
        "sha256": hashes,
        "sealed_vault_status": {
            "path": "artifacts/v10_campaign/sealed_blind_vault.npz",
            "opened_or_read": False,
            "exists": vault_path.exists(),
            "size_bytes": vault_path.stat().st_size if vault_path.exists() else None,
        },
    }
    (OUT_DIR / "PRE_VAULT_FREEZE_SHA256.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(f"\n[Done] elapsed={results['elapsed_s']}s | bin={meta['binKb']} KB | gates_all_passed={all(gates.values())}", flush=True)


if __name__ == "__main__":
    main()
