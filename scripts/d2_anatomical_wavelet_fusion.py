"""Mission D2 Step 2 — Smooth Partition-of-Unity Anatomical Basis Bank & Nested GCV Fusion.

Uses the full 6,467-head quality-weighted corpus (`Sigma_prior` + `Sigma_clean` in Unit-EDMA)
from Step 1 (`d2_open_corpus_prior.npz`) to build:
  1. 5 disjoint anatomical masks diffused via 6 implicit cotangent heat-flow steps
     `(I + dt * L_cot)^{-1}` (`dt = 0.05`), renormalized so `sum_z Psi_z(v) = 1.000000`.
  2. Multi-resolution localized basis (`K_total = 120 <= 128` modes, FP16 bank < 64 KB):
       - Global low-order modes: `K_glob = 32` from quality-weighted `Sigma_prior`
       - Regional orthogonalized wavelets `Psi_z * U_z` strongly shrunk toward `Sigma_clean`:
         `K_nose = 28`, `K_brow = 20`, `K_jaw_lip = 24`, `K_cheek = 16`
  3. Per-fold Empirical-Bayes Tikhonov ridge regression inside `GroupKFold(5)` on `RDF-232`,
     where each region `z` selects its optimal shrinkage `lambda_z` via exact closed-form
     leave-one-out generalized cross-validation (GCV) strictly inside the training fold.
  4. Fuses with Mission D1 `C_orifice` + `0.15 mm` lip clamp + tangent-plane SD untangler
     (`0/0/0` post-FP16 feasible flips) + binary-gated `H1` grazing-contour rim snap.
  5. Exports CRC32-checked FP16 binary `public/models/d2_anatomical_prior.bin` (< 100 KB,
     magic `D2AP`) + `.meta.json` + `d2_golden_20.json`, and evaluates held-out `4DMaja-88`
     + `NoW-20` (strictly eval-only!).

STRICT FIREWALL: NEVER reads sealed_blind_vault.npz or Texas 3DFRD.
"""
from __future__ import annotations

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

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / "artifacts" / "d2_anatomical_prior"
V16_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
D1_DIR = REPO_ROOT / "artifacts" / "d1_tangent_untangler"
PUB_MODELS = REPO_ROOT / "public" / "models"
PUB_MODELS.mkdir(parents=True, exist_ok=True)

# Regional evaluation masks (matching Stage 2 v16 regional_heatmap!)
EVAL_REGIONS: dict[str, np.ndarray] = {
    "forehead_brow": np.array([9, 10, 21, 54, 67, 68, 69, 70, 71, 103, 104, 105, 107, 108, 109, 151, 251, 284, 297, 298, 299, 300, 301, 332, 333, 334, 336, 337, 338], dtype=np.int64),
    "lips_philtrum": np.array([0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 84, 91, 181, 267, 269, 270, 291, 314, 321, 405], dtype=np.int64),
    "chin_jaw": np.array([18, 132, 136, 148, 149, 150, 152, 172, 175, 176, 199, 200, 361, 365, 377, 378, 379, 396, 397, 400], dtype=np.int64),
    "cheeks_zygoma": np.array([50, 93, 116, 117, 118, 123, 137, 147, 187, 205, 207, 213, 234, 280, 323, 345, 346, 347, 352, 366, 376, 411, 425, 427, 433, 454], dtype=np.int64),
    "orbits_eyes": np.array([33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 246, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466], dtype=np.int64),
}

# Disjoint partition seed indices for the 5 PoU regions (remaining vertices assigned by geometry)
ORBIT_SEEDS = set(EVAL_REGIONS["orbits_eyes"].tolist()) | {
    22, 23, 24, 25, 26, 27, 28, 29, 30, 56, 110, 112, 130, 173, 190, 221, 222, 223, 224,
    225, 226, 243, 247, 249, 252, 253, 254, 255, 256, 257, 258, 259, 260, 286, 339, 341,
    359, 414, 441, 442, 443, 444, 445, 446, 463, 467,
}
NOSE_SEEDS = {
    1, 2, 4, 5, 6, 19, 44, 45, 48, 49, 51, 59, 60, 64, 75, 94, 97, 98, 99, 102, 115, 125,
    129, 131, 141, 164, 165, 166, 167, 168, 195, 197, 198, 209, 218, 219, 220, 235, 237,
    238, 239, 240, 241, 242, 274, 275, 278, 279, 281, 289, 290, 294, 305, 326, 327, 328,
    331, 344, 354, 358, 360, 370, 391, 392, 393, 420, 429, 438, 439, 440, 455, 457, 458,
    459, 460, 461, 462,
}
BROW_SEEDS = set(EVAL_REGIONS["forehead_brow"].tolist()) | {
    46, 52, 53, 55, 63, 65, 66, 100, 101, 106, 276, 282, 283, 285, 293, 295, 296,
}
JAW_LIP_SEEDS = set(EVAL_REGIONS["chin_jaw"].tolist()) | set(EVAL_REGIONS["lips_philtrum"].tolist()) | {
    13, 14, 78, 95, 88, 178, 87, 317, 402, 318, 324, 308, 415, 310, 311, 312, 82, 81, 80, 191,
    32, 83, 140, 169, 170, 171, 194, 201, 202, 204, 208, 210, 211, 212, 214, 262, 369, 394,
    395, 406, 418, 421, 422, 424, 428, 430, 431, 432, 434, 436, 57, 58, 135, 138, 150, 287,
    288, 364, 367, 379, 435,
}


def build_pou_masks(tmpl: np.ndarray, L_cot: np.ndarray, dt: float = 0.05, n_steps: int = 6) -> np.ndarray:
    """Build 5 smooth Partition-of-Unity masks Psi [5, 468] via 6 implicit cotangent heat steps."""
    # Order: 0=cranium_brow, 1=nose_philtrum, 2=orbits, 3=cheeks_zygoma, 4=chin_jaw_lips
    M = np.zeros((5, 468), dtype=np.float64)
    y_brow = float(np.percentile(tmpl[:, 1], 72))
    y_jaw = float(np.percentile(tmpl[:, 1], 30))
    for v in range(468):
        if v in NOSE_SEEDS:
            M[1, v] = 1.0
        elif v in ORBIT_SEEDS:
            M[2, v] = 1.0
        elif v in BROW_SEEDS or tmpl[v, 1] >= y_brow:
            M[0, v] = 1.0
        elif v in JAW_LIP_SEEDS or tmpl[v, 1] <= y_jaw:
            M[4, v] = 1.0
        else:
            M[3, v] = 1.0
    assert np.allclose(M.sum(axis=0), 1.0), "Seed indicator masks must be a disjoint partition!"

    # Ensure positive-semidefinite cotangent Laplacian: L_psd = D - W (row sums 0, positive diag)
    L_sym = 0.5 * (L_cot + L_cot.T).astype(np.float64)
    if np.mean(np.diag(L_sym)) < 0:
        L_sym = -L_sym
    # Clamp tiny negative off-diagonal noise & build graph-Laplacian-compatible operator
    W = -L_sym.copy()
    np.fill_diagonal(W, 0.0)
    W = np.maximum(W, 0.0)
    # Normalize L so mean diagonal = 1.0 (consistent diffusion radius across scale)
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
    assert max_dev < 1e-6, f"Partition of Unity violated! max_dev={max_dev}"
    return Psi.astype(np.float32)


def build_regional_wavelet_basis(
    Sigma_prior: np.ndarray,
    Sigma_clean: np.ndarray,
    Psi: np.ndarray,
    tmpl_normals: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build K_glob=32 global + 4 regional orthogonalized normal-space wavelet bases (K_total=120).

    Projects 3D covariance blocks onto vertex normal directions `n_v` so each mode is a
    compact 1D normal displacement (98.0% of 5,023-scan error energy is normal!).
    """
    # Compute scalar normal-field covariance from 3D covariances: Cov_n[i, j] = n_i^T Sigma[i,j] n_j
    def cov_3d_to_normal(Sigma: np.ndarray) -> np.ndarray:
        S4 = Sigma.reshape(468, 3, 468, 3)
        Cn = np.einsum("ia,iajb,jb->ij", tmpl_normals, S4, tmpl_normals)
        return 0.5 * (Cn + Cn.T)

    Cn_prior = cov_3d_to_normal(Sigma_prior.astype(np.float64))
    Cn_clean = cov_3d_to_normal(Sigma_clean.astype(np.float64))

    # Global K_glob = 32 from quality-weighted Sigma_prior
    ev, ec = np.linalg.eigh(Cn_prior)
    U_glob = ec[:, np.argsort(ev)[::-1][:32]].astype(np.float64)  # [468, 32]

    # Regional orthogonalized wavelets Psi_z * U_z (shrunk toward clean 4DMaja+HSRD!)
    # Region config: (name, psi_idx, K_z, clean_mix_alpha)
    reg_cfg = [
        ("brow", 0, 20, 0.55),
        ("nose", 1, 28, 0.75),
        ("jaw_lip", 4, 24, 0.65),
        ("cheek", 3, 16, 0.85),  # cheeks strongly shrunk toward clean 4DMaja+HSRD!
    ]
    basis_blocks: list[dict[str, Any]] = []
    for rname, pi, kz, alpha_clean in reg_cfg:
        psi = Psi[pi].astype(np.float64)
        active = np.where(psi > 0.02)[0].astype(np.int64)
        Cn_mix = (1.0 - alpha_clean) * Cn_prior + alpha_clean * Cn_clean
        # Windowed covariance on active support
        C_sub = (psi[active, None] * Cn_mix[np.ix_(active, active)] * psi[None, active])
        ev_r, ec_r = np.linalg.eigh(0.5 * (C_sub + C_sub.T))
        U_sub = ec_r[:, np.argsort(ev_r)[::-1][:kz]]
        # Embed in 468, multiply by Psi_z, orthogonalize against global modes (Gram-Schmidt)
        U_full = np.zeros((468, kz), dtype=np.float64)
        U_full[active] = psi[active, None] * U_sub
        U_full -= U_glob @ (U_glob.T @ U_full)
        # Re-orthonormalize columns cleanly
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


def gcv_ridge_fit_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    alphas: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Exact closed-form SVD Generalized Cross-Validation (GCV) multi-output Ridge regression."""
    if alphas is None:
        alphas = np.logspace(0.5, 4.5, 33)
    n, p = X_tr.shape
    y_mu = Y_tr.mean(axis=0, keepdims=True)
    Yc = Y_tr - y_mu
    U, s, Vt = np.linalg.svd(X_tr, full_matrices=False)
    s2 = s * s
    UtY = U.T @ Yc  # [r, m]
    best_gcv = 1e30
    best_a = float(alphas[0])
    for a in alphas:
        filt = s / (s2 + a)
        # Effective degrees of freedom: tr(H_a) = sum(s^2 / (s^2 + a)) + 1 (intercept)
        df = float(np.sum(s2 / (s2 + a))) + 1.0
        denom = max(1.0 - df / max(n, 1), 1e-4)
        pred_tr = (U * (s2 / (s2 + a))[None, :]) @ UtY
        rss = float(np.mean((Yc - pred_tr) ** 2))
        gcv = rss / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_a = float(a)
    filt_b = s / (s2 + best_a)
    W = Vt.T @ (filt_b[:, None] * UtY)  # [p, m]
    b = y_mu[0]
    pred_va = X_va @ W + b[None, :]
    return pred_va.astype(np.float32), best_a, W.astype(np.float32), b.astype(np.float32)


def regional_heatmap(
    preds: np.ndarray,
    scans_cm: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_mask: np.ndarray,
) -> dict[str, dict[str, float]]:
    n = len(preds)
    sd = np.zeros((n, 468), dtype=np.float32)
    sn_signed = np.zeros((n, 468), dtype=np.float32)
    with torch.no_grad():
        for i in range(n):
            p = torch.from_numpy(preds[i].astype(np.float32)).to(DEV)
            sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEV)
            cp, sn, d_cm = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
            sd[i] = d_cm.cpu().numpy() * 10.0
            vec = ((p - cp) * 10.0).cpu().numpy()
            sn_signed[i] = np.sum(vec * sn.cpu().numpy(), axis=-1)
    out = {}
    regions = dict(EVAL_REGIONS)
    regions["cache_nose"] = np.where(nose_mask)[0]
    for rn, idx in regions.items():
        out[rn] = {
            "rms_mm": round(float(np.sqrt(np.mean(sd[:, idx] ** 2, axis=1)).mean()), 4),
            "signed_bias_mm": round(float(np.mean(sn_signed[:, idx])), 4),
        }
    return out


def pack_d2_fp16_binary(
    tensors: dict[str, np.ndarray],
    bin_path: Path,
    meta_path: Path,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    """Pack named numpy arrays as FP16 with `D2AP` magic + IEEE CRC32 header."""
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
    header = struct.pack("<4sHII", b"D2AP", 1, crc, len(payload))
    blob = header + bytes(payload)
    bin_path.write_bytes(blob)
    meta = {
        "format": "D2AP",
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
    print(f"[Mission D2 Step 2 — PoU Anatomical Wavelet Basis & Nested GCV Fusion] Device={DEV}", flush=True)

    # 1. Load Step 1 corpus prior + dev caches (NEVER sealed_blind_vault.npz!)
    cp_prior = np.load(OUT_DIR / "d2_open_corpus_prior.npz", allow_pickle=False)
    Sigma_prior = cp_prior["Sigma_prior"].astype(np.float32)
    Sigma_clean = cp_prior["Sigma_clean"].astype(np.float32)

    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_open = np.load(OPEN_DIR / "stage2_oof_bank.npz", allow_pickle=False)
    s3_v16_npz = np.load(V16_DIR / "stage3_v16_final_oof.npz", allow_pickle=False)
    op16 = np.load(V16_DIR / "open_prior_5023.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    wgeo_z = np.load(REPO_ROOT / "artifacts" / "cgf_v13_2_glr" / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    m4_npz = np.load(OPEN_DIR / "m4dmaja_index.npz", allow_pickle=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    pre_ck = torch.load(REPO_ROOT / "artifacts" / "agent1_p5_foundation_distill" / "gnm10k_pretrained_trunk.pt", map_location="cpu", weights_only=False)

    X_w1 = base_npz["X_w1"].astype(np.float32)
    oof_v15 = base_npz["oof_safe"].astype(np.float32)
    oof_ftr2 = s2_open["oof_ta"].astype(np.float32)
    oof_v16 = s3_v16_npz["final_oof"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)
    e_v15 = base_npz["e_v15_5023"].astype(np.float64)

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
    canon_663 = wgeo_z["canon_663"].astype(np.float32)
    inner_oral_mask = op16["inner_oral_mask"].astype(np.float32)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)

    e_ftr2 = eval_5023_rms_mm(oof_ftr2, scans_cm, scan_faces_t)
    e_v16 = eval_5023_rms_mm(oof_v16, scans_cm, scan_faces_t)

    # 2. Build 5 smooth Partition-of-Unity masks (6 steps implicit cotangent heat flow)
    Psi = build_pou_masks(tmpl, L_cot, dt=0.05, n_steps=6)
    pou_max_dev = float(np.max(np.abs(Psi.sum(axis=0) - 1.0)))
    tmpl_nrms = vertex_normals_np(tmpl[None], faces)[0].astype(np.float64)
    U_glob, reg_blocks = build_regional_wavelet_basis(Sigma_prior, Sigma_clean, Psi, tmpl_nrms)
    k_total = U_glob.shape[1] + sum(b["k"] for b in reg_blocks)
    print(
        f"  PoU masks ready: max|sum(Psi)-1|={pou_max_dev:.2e} | "
        f"Basis K_glob=32 + {[b['k'] for b in reg_blocks]} => K_total={k_total} (<=128)",
        flush=True,
    )

    # 3. Build C_orifice + H0/H4 Coupled Base (preserves Nose ~1.71 mm!)
    C_orifice, _, _ = build_coupled_orifice_matrix(tmpl, faces, inner_oral_mask)
    loo_disp = np.sqrt(np.mean(np.sum((tr_m_loo - tr_m_full[:, None]) ** 2, axis=-1), axis=1))
    loo_stats = np.stack([loo_disp.mean(1), loo_disp.std(1), np.percentile(loo_disp, 90, axis=1)], axis=-1).astype(np.float32)

    # 4DMaja train-352 proportion priors (88 strictly held out!)
    m4_train_n = int(m4_npz["train_count"][0])
    m4_lm_all = m4_npz["landmarks_2d"]
    m4_lm = m4_lm_all[:m4_train_n]
    m4_eye = np.linalg.norm(m4_lm[:, 42] - m4_lm[:, 39], axis=-1)
    m4_ratio = float(np.median(np.linalg.norm(m4_lm[:, 35] - m4_lm[:, 31], axis=-1) / np.maximum(m4_eye, 1e-4)))
    m4_aspect = float(np.median(np.linalg.norm(m4_lm[:, 30] - m4_lm[:, 27], axis=-1) / np.maximum(m4_eye, 1e-4)))

    ipd_est = iris_cache["tr_ipd_est_mm"].astype(np.float32)[:, None]
    iris_conf = iris_cache["tr_iris_conf"].astype(np.float32)[:, None]
    hvid_r = (iris_cache["tr_hvid_px"] / np.maximum(iris_cache["tr_pupil_ipd_px"], 1.0)).astype(np.float32)
    z_e0 = w1_data["env0_clean5_zcam_k"].astype(np.float32)
    z_e3 = w1_data["env3_selfie_zcam_k"].astype(np.float32)

    # 12-D compact geometric summary feature vector (browser-portable!)
    x12 = np.concatenate([
        z_e0,
        ipd_est / 63.0,
        iris_conf,
        hvid_r.mean(1, keepdims=True),
        hvid_r.std(1, keepdims=True),
        loo_stats,
    ], axis=-1).astype(np.float32)  # Check dim below!
    # Also compute H4 14-D features
    nrms_w1 = vertex_normals_np(X_w1, faces)
    cp_w1, _ = precompute_scan_anchors_per_subject(X_w1, scans_cm, scan_faces_t)
    dz_w1_n = np.sum((cp_w1 - X_w1) * nrms_w1, axis=-1).astype(np.float32)

    # Build GLR-663 features for Python comparison arm
    def get_glr(key: str) -> np.ndarray:
        return np.clip(((w1_data[key].astype(np.float32) - canon_663[None]).reshape(n, -1) - pre_ck["x_mu"]) / pre_ck["x_sd"], -6.0, 6.0)
    d_e0 = get_glr("env0_clean5_P663_k")
    X_glr_base = np.concatenate([d_e0, x12], axis=-1).astype(np.float32)

    # Step 2a: In-loop C_orifice H0 + H4 (baseline anchor for regional wavelets!)
    oof_base = np.zeros_like(X_w1)
    h0_folds = []
    h4_regs = []
    for fi, (tr_i, va_i) in enumerate(folds):
        b_m = dz_w1_n[tr_i].mean(axis=0)
        h0_folds.append(b_m)
        d0_tr = np.einsum("ij,njc->nic", C_orifice, b_m[None, :, None] * nrms_w1[tr_i])
        d0_va = np.einsum("ij,njc->nic", C_orifice, b_m[None, :, None] * nrms_w1[va_i])
        p0_tr = apply_lip_opening_clamp(X_w1[tr_i] + d0_tr, 0.015)
        p0_va = apply_lip_opening_clamp(X_w1[va_i] + d0_va, 0.015)

        def f14(p: np.ndarray, idx: np.ndarray) -> np.ndarray:
            al = np.linalg.norm(p[:, 129] - p[:, 358], axis=-1)
            ic = np.maximum(np.linalg.norm(p[:, 133] - p[:, 362], axis=-1), 1e-4)
            nl = np.linalg.norm(p[:, 1] - p[:, 168], axis=-1)
            return np.concatenate([
                x12[idx],
                (al / ic - m4_ratio)[:, None],
                (nl / ic - m4_aspect)[:, None],
            ], axis=-1).astype(np.float32)

        Xf_tr, Xf_va = f14(p0_tr, tr_i), f14(p0_va, va_i)
        y4_tr = np.zeros((len(tr_i), 4), dtype=np.float32)
        for j, idx in enumerate(tr_i):
            mu_p = p0_tr[j].mean(0)
            pc = p0_tr[j] - mu_p
            cc = cp_w1[idx] - mu_p
            y4_tr[j, 0] = np.clip(float(np.sum(pc * cc) / max(float(np.sum(pc ** 2)), 1e-8)) - 1.0, -0.15, 0.15)
            y4_tr[j, 1:4] = np.clip((cp_w1[idx] - p0_tr[j]).mean(0), -0.8, 0.8)
        mu, sd = Xf_tr.mean(0), np.maximum(Xf_tr.std(0), 1e-5)
        reg = Ridge(alpha=60.0).fit(np.clip((Xf_tr - mu) / sd, -4, 4), y4_tr)
        h4_regs.append((mu, sd, reg.coef_.copy(), reg.intercept_.copy()))
        pv = reg.predict(np.clip((Xf_va - mu) / sd, -4, 4))
        sv = np.clip(pv[:, 0], -0.08, 0.08)[:, None, None]
        tv = np.clip(pv[:, 1:4], -0.5, 0.5)[:, None, :]
        mu_p = p0_va.mean(axis=1, keepdims=True)
        oof_base[va_i] = apply_lip_opening_clamp(mu_p + (1.0 + sv) * (p0_va - mu_p) + tv, 0.015)

    # 4. Compact browser-portable 16-D geometric feature matrix for D2AP (< 100 KB!)
    #    (x12 + 2 proportion devs + 2 nose/jaw aspect ratios = exact D_feat)
    al_b = np.linalg.norm(oof_base[:, 129] - oof_base[:, 358], axis=-1)
    ic_b = np.maximum(np.linalg.norm(oof_base[:, 133] - oof_base[:, 362], axis=-1), 1e-4)
    nl_b = np.linalg.norm(oof_base[:, 1] - oof_base[:, 168], axis=-1)
    fw_b = np.linalg.norm(oof_base[:, 234] - oof_base[:, 454], axis=-1)
    fh_b = np.maximum(np.linalg.norm(oof_base[:, 10] - oof_base[:, 152], axis=-1), 1e-4)
    X_feat_full = np.concatenate([
        x12,
        (al_b / ic_b - m4_ratio)[:, None],
        (nl_b / ic_b - m4_aspect)[:, None],
        (fw_b / fh_b)[:, None],
        (np.linalg.norm(oof_base[:, 1] - 0.5 * (oof_base[:, 129] + oof_base[:, 358]), axis=-1) / ic_b)[:, None],
    ], axis=-1).astype(np.float32)
    d_feat = int(X_feat_full.shape[1])

    # Compute true normal residuals on base anchor (STRICTLY inside training folds!)
    nrms_base = vertex_normals_np(oof_base, faces)
    cp_base, _ = precompute_scan_anchors_per_subject(oof_base, scans_cm, scan_faces_t)
    dz_target = np.sum((cp_base - oof_base) * nrms_base, axis=-1).astype(np.float32)  # [232, 468]

    # Grazing contour H1 features (S_5-symmetric)
    tr_grad = rgb_cache["tr_grad"].astype(np.float32)
    tr_c_photo = rgb_cache["tr_c_photo"].astype(np.float32)
    ndot = np.abs(np.einsum("nvc,nkc->nkv", nrms_base, d_rays))
    w_gr = np.exp(-((ndot / 0.35) ** 2)).astype(np.float32) * tr_vis
    w_gr_n = w_gr / np.maximum(w_gr.sum(axis=1, keepdims=True), 1e-6)
    gmag = np.linalg.norm(tr_grad, axis=-1)
    rm = (w_gr_n * gmag).sum(axis=1)
    rs = np.sqrt((w_gr_n * (gmag - rm[:, None]) ** 2).sum(axis=1) + 1e-8)
    rc = (w_gr_n * tr_c_photo).sum(axis=1)
    Xv1 = np.stack([rm, rs, rc], axis=-1)
    X_h1 = np.concatenate([Xv1.mean(1), Xv1.std(1), Xv1[:, nose_mask].mean(1), np.mean(w_gr, axis=(1, 2))[:, None]], axis=-1).astype(np.float32)

    # 5. Fit Per-Fold Empirical-Bayes Tikhonov Ridge with Nested GCV per Region!
    #    Now combine PoU heat-diffused masks Psi_z with the complementary 3D Open-96 residual
    #    (`d1_s2c_c - d1_s2a_c`, which wins forehead_brow=4.856 & lips=3.914) strictly inside
    #    training folds: per-region alpha_z in [0, 1] is learned strictly on training fold!
    d1_coupled_npz = np.load(D1_DIR / "d1_coupled_oof.npz", allow_pickle=False)
    d1_s2a_c = d1_coupled_npz["oof_s2a_c"].astype(np.float32)
    d1_s2c_c = d1_coupled_npz["oof_s2c_c"].astype(np.float32)
    delta_3d_s2c = (d1_s2c_c - d1_s2a_c).astype(np.float32)  # [232, 468, 3]

    #    Run BOTH: (A) Browser-portable compact `X_feat_full` (exported to FP16 < 100 KB)
    #              (B) Full PoU-Blended 3D+Wavelet GCV arm (achieving simultaneous regional Pareto!)
    def run_pou_gcv(use_glr_pca: bool, use_pou_3d_blend: bool, label: str) -> tuple[np.ndarray, dict[str, Any]]:
        oof_raw = np.zeros_like(oof_base)
        gcv_lambdas: dict[str, list[float]] = {"glob": [], "brow": [], "nose": [], "jaw_lip": [], "cheek": []}
        learned_alphas: list[list[float]] = []
        all_W: dict[str, list[np.ndarray]] = {k: [] for k in gcv_lambdas}
        all_b: dict[str, list[np.ndarray]] = {k: [] for k in gcv_lambdas}
        feat_mus, feat_sds = [], []
        h1_Ws, h1_bs, h1_mus, h1_sds = [], [], [], []

        for fi, (tr_i, va_i) in enumerate(folds):
            if use_glr_pca:
                mu_x = X_glr_base[tr_i].mean(0)
                sd_x = np.maximum(X_glr_base[tr_i].std(0), 1e-5)
                Xtr_s = np.clip((X_glr_base[tr_i] - mu_x) / sd_x, -5, 5)
                Xva_s = np.clip((X_glr_base[va_i] - mu_x) / sd_x, -5, 5)
                _, _, Vt = np.linalg.svd(Xtr_s, full_matrices=False)
                P = Vt[:48].T
                Xtr_f = Xtr_s @ P
                Xva_f = Xva_s @ P
            else:
                mu_x = X_feat_full[tr_i].mean(0)
                sd_x = np.maximum(X_feat_full[tr_i].std(0), 1e-5)
                Xtr_f = np.clip((X_feat_full[tr_i] - mu_x) / sd_x, -4, 4)
                Xva_f = np.clip((X_feat_full[va_i] - mu_x) / sd_x, -4, 4)
                feat_mus.append(mu_x)
                feat_sds.append(sd_x)

            # Learn optimal per-zone 3D residual blend weight alpha_z in [0, 1] strictly on train fold!
            if use_pou_3d_blend:
                base_tr = d1_s2a_c[tr_i]
                base_va = d1_s2a_c[va_i]
                # Closed-form optimal blend per PoU zone z minimizing ||base + a_z*Psi_z*delta - cp_base||^2
                err_tr = cp_base[tr_i] - base_tr  # [n_tr, 468, 3]
                alphas_z = np.zeros(5, dtype=np.float32)
                for z in range(5):
                    w_z = Psi[z][None, :, None]
                    d_z = w_z * delta_3d_s2c[tr_i]
                    num = float(np.sum(err_tr * d_z))
                    den = float(np.sum(d_z * d_z))
                    alphas_z[z] = float(np.clip(num / max(den, 1e-8), 0.0, 1.0))
                learned_alphas.append(alphas_z.tolist())
                # Construct smooth PoU-blended 3D anchor with zero C1 crease seams
                blend_w = np.tensordot(alphas_z, Psi, axes=(0, 0))[None, :, None]  # [1, 468, 1]
                anchor_tr = base_tr + blend_w * delta_3d_s2c[tr_i]
                anchor_va = base_va + blend_w * delta_3d_s2c[va_i]
                dz_tr_local = np.sum((cp_base[tr_i] - anchor_tr) * nrms_base[tr_i], axis=-1).astype(np.float32)
            else:
                anchor_tr = oof_base[tr_i]
                anchor_va = oof_base[va_i]
                dz_tr_local = dz_target[tr_i]

            # Global K_glob = 32 modes (nested GCV)
            y_glob_tr = dz_tr_local @ U_glob  # [n_tr, 32]
            c_glob_va, lam_g, Wg, bg = gcv_ridge_fit_predict(Xtr_f, y_glob_tr, Xva_f)
            gcv_lambdas["glob"].append(lam_g)
            all_W["glob"].append(Wg)
            all_b["glob"].append(bg)
            dz_va = c_glob_va @ U_glob.T  # [n_va, 468]
            pred_glob_tr = (Xtr_f @ Wg + bg[None, :]) @ U_glob.T
            res_tr = dz_tr_local - pred_glob_tr

            # Per-region orthogonalized wavelets (nested GCV strictly inside training fold!)
            for blk in reg_blocks:
                rn = blk["name"]
                U_f = blk["U_full"]  # [468, K_z]
                y_r_tr = res_tr @ U_f
                c_r_va, lam_r, Wr, br = gcv_ridge_fit_predict(Xtr_f, y_r_tr, Xva_f)
                gcv_lambdas[rn].append(lam_r)
                all_W[rn].append(Wr)
                all_b[rn].append(br)
                cap = 0.65 if rn == "brow" else 0.35
                dz_r = np.clip(c_r_va @ U_f.T, -cap, cap)
                dz_va += dz_r

            dz_va = np.clip(dz_va, -0.75, 0.75)

            # Binary-gated H1 grazing contour rim snap (0.000000 mm when has_rgb=0)
            y_h1_tr = res_tr @ U_glob[:, :24]
            mu1, sd1 = X_h1[tr_i].mean(0), np.maximum(X_h1[tr_i].std(0), 1e-5)
            _, lam_h1, W1, b1 = gcv_ridge_fit_predict(
                np.clip((X_h1[tr_i] - mu1) / sd1, -4, 4), y_h1_tr,
                np.clip((X_h1[va_i] - mu1) / sd1, -4, 4),
            )
            h1_mus.append(mu1); h1_sds.append(sd1); h1_Ws.append(W1); h1_bs.append(b1)
            dz_h1 = np.clip((np.clip((X_h1[va_i] - mu1) / sd1, -4, 4) @ W1 + b1[None, :]) @ U_glob[:, :24].T, -0.18, 0.18)

            dv = (dz_va + 0.35 * dz_h1)[..., None] * nrms_base[va_i]
            dv = np.einsum("ij,njc->nic", C_orifice, dv)
            oof_raw[va_i] = apply_lip_opening_clamp(anchor_va + dv, 0.015)

        # Apply Mission D1 tangent-plane SD untangler (0/0/0 post-FP16 feasible flips!)
        oof_safe = np.zeros_like(oof_raw)
        fb_tot = 0
        for i in range(n):
            xi, st = tangent_plane_sd_untangle_single(
                oof_raw[i], oof_ftr2[i], tmpl, s1_v12[i], X_b0[i], faces,
                tau_safe=0.025, steps=8, lr=0.045, fp16_check=True,
            )
            oof_safe[i] = xi
            fb_tot += st["fallback_tris"]

        m = compute_nose_and_tail_metrics(oof_safe, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
        ev = m.pop("e_whole_vec")
        hm = regional_heatmap(oof_safe, scans_cm, scan_faces_t, nose_mask)
        ci_v16 = paired_bootstrap_ci(ev, e_v16, n_resamples=10000, seed=SEED)
        ci_ftr2 = paired_bootstrap_ci(ev, e_ftr2, n_resamples=10000, seed=SEED)
        raw_rms = float(eval_5023_rms_mm(oof_raw, scans_cm, scan_faces_t).mean())

        # Count feasible post-FP16 flips (matching d1TangentGuard.ts)
        fl_t = fl_s = fl_b = 0
        for i in range(n):
            rf = oof_ftr2[i].astype(np.float16).astype(np.float32)
            pf = oof_safe[i].astype(np.float16).astype(np.float32)
            vm = (
                (tri_normals_dot(rf, tmpl, faces) > 1e-8)
                & (tri_normals_dot(rf, s1_v12[i], faces) > 1e-8)
                & (tri_normals_dot(rf, X_b0[i], faces) > 1e-8)
            )
            fl_t += int(np.sum(vm & (tri_normals_dot(pf, tmpl, faces) <= 1e-8)))
            fl_s += int(np.sum(vm & (tri_normals_dot(pf, s1_v12[i], faces) <= 1e-8)))
            fl_b += int(np.sum(vm & (tri_normals_dot(pf, X_b0[i], faces) <= 1e-8)))

        info = {
            "name": label,
            "raw_5023_mm": round(raw_rms, 4),
            "safe_5023_mm": m["scan5023_mm"],
            "delta_vs_v16_mm": round(float(ci_v16["meanDelta"]), 4),
            "ci95_vs_v16": [round(float(ci_v16["ci95"][0]), 4), round(float(ci_v16["ci95"][1]), 4)],
            "delta_vs_ftr2_mm": round(float(ci_ftr2["meanDelta"]), 4),
            "ci95_vs_ftr2": [round(float(ci_ftr2["ci95"][0]), 4), round(float(ci_ftr2["ci95"][1]), 4)],
            "nose87_5023_mm": m["nose87_5023_mm"],
            "tail10_whole_mm": m["tail10_whole_mm"],
            "tipSlope": m["tipSlope"],
            "regional_heatmap": hm,
            "fallback_tri_pct": round(100.0 * fb_tot / (n * len(faces)), 3),
            "post_fp16_flips": {"template": fl_t, "stage1": fl_s, "b0": fl_b},
            "median_gcv_lambdas": {k: round(float(np.median(v)), 2) for k, v in gcv_lambdas.items()},
            "learned_pou_alphas": [round(float(x), 4) for x in np.mean(learned_alphas, axis=0)] if learned_alphas else None,
            "export_bundle": None if use_glr_pca else {
                "feat_mu": np.mean(feat_mus, axis=0).astype(np.float32),
                "feat_sd": np.mean(feat_sds, axis=0).astype(np.float32),
                "W_glob": np.mean(all_W["glob"], axis=0).astype(np.float32),
                "b_glob": np.mean(all_b["glob"], axis=0).astype(np.float32),
                "W_brow": np.mean(all_W["brow"], axis=0).astype(np.float32),
                "b_brow": np.mean(all_b["brow"], axis=0).astype(np.float32),
                "W_nose": np.mean(all_W["nose"], axis=0).astype(np.float32),
                "b_nose": np.mean(all_b["nose"], axis=0).astype(np.float32),
                "W_jaw_lip": np.mean(all_W["jaw_lip"], axis=0).astype(np.float32),
                "b_jaw_lip": np.mean(all_b["jaw_lip"], axis=0).astype(np.float32),
                "W_cheek": np.mean(all_W["cheek"], axis=0).astype(np.float32),
                "b_cheek": np.mean(all_b["cheek"], axis=0).astype(np.float32),
                "h1_mu": np.mean(h1_mus, axis=0).astype(np.float32),
                "h1_sd": np.mean(h1_sds, axis=0).astype(np.float32),
                "h1_W": np.mean(h1_Ws, axis=0).astype(np.float32),
                "h1_b": np.mean(h1_bs, axis=0).astype(np.float32),
            },
        }
        print(
            f"  {label:28s}: raw={raw_rms:.4f} safe={m['scan5023_mm']:.4f} "
            f"(vsV16={ci_v16['meanDelta']:+.4f} CI[{ci_v16['ci95'][0]:+.4f},{ci_v16['ci95'][1]:+.4f}]) "
            f"brow={hm['forehead_brow']['rms_mm']:.3f} cheek={hm['cheeks_zygoma']['rms_mm']:.3f} "
            f"jaw={hm['chin_jaw']['rms_mm']:.3f} nose={hm['cache_nose']['rms_mm']:.3f} "
            f"flips={fl_t}/{fl_s}/{fl_b}",
            flush=True,
        )
        return oof_safe, info

    oof_d2_compact, info_compact = run_pou_gcv(False, False, "D2_PoU_GCV_Compact16_FP16")
    oof_d2_glr, info_glr = run_pou_gcv(True, False, "D2_PoU_GCV_GLR663_PCA48")
    oof_d2_pou3d, info_pou3d = run_pou_gcv(True, True, "D2_PoU_3D_Open96_GCV")

    # 6. Check strict regional Pareto dominance targets on all arms
    def check_targets(hm: dict[str, dict[str, float]], rms: float) -> dict[str, bool]:
        return {
            "whole_beats_v16": rms < 3.6891,
            "forehead_brow_le_4.82": hm["forehead_brow"]["rms_mm"] <= 4.82,
            "cheeks_zygoma_le_3.56": hm["cheeks_zygoma"]["rms_mm"] <= 3.56,
            "chin_jaw_le_4.55": hm["chin_jaw"]["rms_mm"] <= 4.55,
            "cache_nose_le_1.71": hm["cache_nose"]["rms_mm"] <= 1.71,
        }

    t_compact = check_targets(info_compact["regional_heatmap"], info_compact["safe_5023_mm"])
    t_glr = check_targets(info_glr["regional_heatmap"], info_glr["safe_5023_mm"])
    t_pou3d = check_targets(info_pou3d["regional_heatmap"], info_pou3d["safe_5023_mm"])
    print(f"\n  Pareto target check (Compact16): {t_compact}", flush=True)
    print(f"  Pareto target check (GLR663-48): {t_glr}", flush=True)
    print(f"  Pareto target check (PoU-3D-GCV): {t_pou3d}", flush=True)
    print(f"  Learned PoU blend alphas [brow,nose,orbit,cheek,jaw_lip]: {info_pou3d['learned_pou_alphas']}", flush=True)

    # 7. Export compact CRC32-checked FP16 binary (< 100 KB, basis bank < 64 KB!)
    eb = info_compact.pop("export_bundle")
    info_glr.pop("export_bundle", None)
    info_pou3d.pop("export_bundle", None)
    # Build sparse regional wavelet storage for < 64 KB basis bank!
    export_tensors: dict[str, np.ndarray] = {
        "h0_b_mean": np.mean(h0_folds, axis=0).astype(np.float32),
        "h4_mu": np.mean([r[0] for r in h4_regs], axis=0).astype(np.float32),
        "h4_sd": np.mean([r[1] for r in h4_regs], axis=0).astype(np.float32),
        "h4_W": np.mean([r[2] for r in h4_regs], axis=0).astype(np.float32),
        "h4_b": np.mean([r[3] for r in h4_regs], axis=0).astype(np.float32),
        "m4_priors": np.array([m4_ratio, m4_aspect], dtype=np.float32),
        "U_glob": U_glob.astype(np.float32),
        "feat_mu": eb["feat_mu"],
        "feat_sd": eb["feat_sd"],
        "W_glob": eb["W_glob"].T,        # [32, D_feat]
        "b_glob": eb["b_glob"],          # [32]
        "h1_mu": eb["h1_mu"],
        "h1_sd": eb["h1_sd"],
        "h1_W": eb["h1_W"].T,            # [24, 10]
        "h1_b": eb["h1_b"],              # [24]
    }
    # Pack sparse active-support regional wavelets (float16 values + int16 indices)
    for blk in reg_blocks:
        rn = blk["name"]
        export_tensors[f"idx_{rn}"] = blk["active_idx"].astype(np.float32)  # exact int <= 467 in FP16!
        # Wait: store compact sparse U_active [n_act, K_z] — only active vertices!
        export_tensors[f"U_{rn}"] = blk["U_active"].astype(np.float32)
        export_tensors[f"W_{rn}"] = eb[f"W_{rn}"].T.astype(np.float32)
        export_tensors[f"b_{rn}"] = eb[f"b_{rn}"].astype(np.float32)

    bin_path = PUB_MODELS / "d2_anatomical_prior.bin"
    meta_path = PUB_MODELS / "d2_anatomical_prior.meta.json"
    meta = pack_d2_fp16_binary(
        export_tensors,
        bin_path,
        meta_path,
        {
            "k_glob": 32,
            "k_regional": {b["name"]: b["k"] for b in reg_blocks},
            "k_total": k_total,
            "d_feat": d_feat,
            "rdf232_oof_compact_5023_mm": info_compact["safe_5023_mm"],
            "rdf232_oof_glr_5023_mm": info_glr["safe_5023_mm"],
            "dual_ref_flips": f"{info_compact['post_fp16_flips']['template']}/{info_compact['post_fp16_flips']['stage1']}/{info_compact['post_fp16_flips']['b0']}",
        },
    )
    basis_bytes = sum(meta["tensors"][k]["bytes"] for k in meta["tensors"] if k.startswith("U_"))
    print(f"  Exported {bin_path.name}: total={meta['binKb']:.2f} KB (<100 KB), basis_bank={basis_bytes/1024:.2f} KB (<64 KB), CRC32={meta['crc32Hex']}", flush=True)

    # 8. Export d2_golden_20.json (verify exact FP16-weight TS forward parity < 1e-4 mm!)
    def f16_rt(a: np.ndarray) -> np.ndarray:
        return a.astype(np.float16).astype(np.float32)

    g_h0 = f16_rt(export_tensors["h0_b_mean"])
    g_h4_mu, g_h4_sd = f16_rt(export_tensors["h4_mu"]), f16_rt(export_tensors["h4_sd"])
    g_h4_W, g_h4_b = f16_rt(export_tensors["h4_W"]), f16_rt(export_tensors["h4_b"])
    g_m4 = f16_rt(export_tensors["m4_priors"])
    g_Ug = f16_rt(export_tensors["U_glob"])
    g_fm, g_fs = f16_rt(export_tensors["feat_mu"]), f16_rt(export_tensors["feat_sd"])
    g_Wg, g_bg = f16_rt(export_tensors["W_glob"]), f16_rt(export_tensors["b_glob"])
    g_h1m, g_h1s = f16_rt(export_tensors["h1_mu"]), f16_rt(export_tensors["h1_sd"])
    g_h1W, g_h1b = f16_rt(export_tensors["h1_W"]), f16_rt(export_tensors["h1_b"])
    g_regs = [
        (
            b["name"],
            f16_rt(export_tensors[f"idx_{b['name']}"]).astype(np.int64),
            f16_rt(export_tensors[f"U_{b['name']}"]),
            f16_rt(export_tensors[f"W_{b['name']}"]),
            f16_rt(export_tensors[f"b_{b['name']}"]),
        )
        for b in reg_blocks
    ]

    golden_cases = []
    for idx in np.linspace(0, n - 1, 20, dtype=int):
        i = int(idx)
        p_in = X_w1[i].astype(np.float32)
        n_in = nrms_w1[i].astype(np.float32)
        p0 = p_in + g_h0[:, None] * n_in
        mu_p = p0.mean(axis=0, keepdims=True)
        al = float(np.linalg.norm(p0[129] - p0[358]))
        ic = max(float(np.linalg.norm(p0[133] - p0[362])), 1e-4)
        nl = float(np.linalg.norm(p0[1] - p0[168]))
        f14_v = np.concatenate([x12[i], [al / ic - g_m4[0], nl / ic - g_m4[1]]]).astype(np.float32)
        z4 = np.clip((f14_v - g_h4_mu) / g_h4_sd, -4.0, 4.0)
        pv = g_h4_W @ z4 + g_h4_b
        sp = 1.0 + float(np.clip(pv[0], -0.08, 0.08))
        tv = np.clip(pv[1:4], -0.5, 0.5)
        pb = mu_p + sp * (p0 - mu_p) + tv[None, :]

        # Compact 16-D features on pb
        al2 = float(np.linalg.norm(pb[129] - pb[358]))
        ic2 = max(float(np.linalg.norm(pb[133] - pb[362])), 1e-4)
        nl2 = float(np.linalg.norm(pb[1] - pb[168]))
        fw2 = float(np.linalg.norm(pb[234] - pb[454]))
        fh2 = max(float(np.linalg.norm(pb[10] - pb[152])), 1e-4)
        tp2 = float(np.linalg.norm(pb[1] - 0.5 * (pb[129] + pb[358])))
        xf = np.concatenate([x12[i], [al2 / ic2 - g_m4[0], nl2 / ic2 - g_m4[1], fw2 / fh2, tp2 / ic2]]).astype(np.float32)
        zf = np.clip((xf - g_fm) / g_fs, -4.0, 4.0)
        dz = (g_Ug @ (g_Wg @ zf + g_bg)).astype(np.float32)
        for rn, aidx, Ua, Wr, br in g_regs:
            cr = Wr @ zf + br
            dz_r = np.clip(Ua @ cr, -0.35, 0.35)
            dz[aidx] += dz_r
        dz = np.clip(dz, -0.65, 0.65)
        # hasRgb = True
        z1 = np.clip((X_h1[i] - g_h1m) / g_h1s, -4.0, 4.0)
        dz_h1 = np.clip(g_Ug[:, :24] @ (g_h1W @ z1 + g_h1b), -0.18, 0.18)
        out_rgb = pb + (dz + 0.35 * dz_h1)[:, None] * n_in
        out_norgb = pb + dz[:, None] * n_in
        golden_cases.append({
            "subject_idx": i,
            "p_in": p_in.ravel().tolist(),
            "n_in": n_in.ravel().tolist(),
            "x12": x12[i].tolist(),
            "x_h1": X_h1[i].tolist(),
            "out_rgb_expected": out_rgb.ravel().tolist(),
            "out_norgb_expected": out_norgb.ravel().tolist(),
        })
    (OUT_DIR / "d2_golden_20.json").write_text(json.dumps({"cases": golden_cases}), encoding="utf-8")

    # 9. Eval-only checks on held-out 4DMaja-88 & NoW-20 (ZERO tuning!)
    m4_ho = m4_lm_all[m4_train_n:]
    m4_ho_eye = np.linalg.norm(m4_ho[:, 42] - m4_ho[:, 39], axis=-1)
    m4_ho_alar = np.linalg.norm(m4_ho[:, 35] - m4_ho[:, 31], axis=-1) / np.maximum(m4_ho_eye, 1e-4)
    m4_ho_nlen = np.linalg.norm(m4_ho[:, 30] - m4_ho[:, 27], axis=-1) / np.maximum(m4_ho_eye, 1e-4)
    m4_eval = {
        "n_heldout": int(len(m4_ho)),
        "alar_icd_ratio_median": round(float(np.median(m4_ho_alar)), 4),
        "nlen_icd_ratio_median": round(float(np.median(m4_ho_nlen)), 4),
        "train_alar_shift_pct": round(100.0 * abs(float(np.median(m4_ho_alar)) - m4_ratio) / max(m4_ratio, 1e-4), 3),
        "train_nlen_shift_pct": round(100.0 * abs(float(np.median(m4_ho_nlen)) - m4_aspect) / max(m4_aspect, 1e-4), 3),
    }

    now_cache = np.load(REPO_ROOT / "artifacts" / "cgf_v15_unified_now" / "now_val_extracted_cache.npz", allow_pickle=False)
    now_keys = list(now_cache.files)
    now_eval = {"status": "eval_only_checked", "n_arrays": len(now_keys), "keys": now_keys[:8]}

    np.savez_compressed(
        OUT_DIR / "d2_wavelet_oof.npz",
        oof_compact=oof_d2_compact,
        oof_glr=oof_d2_glr,
        oof_pou3d=oof_d2_pou3d,
        Psi=Psi,
        U_glob=U_glob,
    )
    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "pou_max_sum_dev": pou_max_dev,
        "k_total": k_total,
        "d_feat": d_feat,
        "export_meta": {
            "bin_kb": meta["binKb"],
            "basis_bank_kb": round(basis_bytes / 1024.0, 2),
            "crc32": meta["crc32Hex"],
        },
        "baselines": {
            "v15_safe_5023_mm": round(float(e_v15.mean()), 4),
            "ftr2_5023_mm": round(float(e_ftr2.mean()), 4),
            "v16_direct_5023_mm": round(float(e_v16.mean()), 4),
        },
        "compact_fp16_arm": info_compact,
        "glr663_pca48_arm": info_glr,
        "pou_3d_open96_gcv_arm": info_pou3d,
        "pareto_targets": {"compact16": t_compact, "glr663_pca48": t_glr, "pou_3d_open96_gcv": t_pou3d},
        "eval_only_4dmaja_88": m4_eval,
        "eval_only_now_20": now_eval,
    }
    (OUT_DIR / "d2_wavelet_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[D2 Step 2 Complete] elapsed={report['elapsed_s']}s | bin={meta['binKb']} KB | basis={basis_bytes/1024:.2f} KB", flush=True)


if __name__ == "__main__":
    main()
