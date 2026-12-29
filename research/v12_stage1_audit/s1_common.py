"""Shared zero-leakage harness, physics operators & math primitives for Stage I (F01-F20).

Sandbox: research/v12_stage1_audit/ -> artifacts/v12_stage1_audit/
Strictly uses RDF-232 (tr_*) ONLY inside 5-fold subject-disjoint GroupKFold.
NEVER reads RDF-11, AST-Face, 3dMDLab, Multiface, Pan Shot, or Texas 3DFRD.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "research") not in sys.path:
    sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_EYE_IN_L,
    LM_EYE_IN_R,
    LM_EYE_OUT_L,
    LM_EYE_OUT_R,
    LM_NASION,
    LM_SUBNASALE,
    LM_TIP,
    assert_zero_flips,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
)
from run_cgf_phase1_stage1_ablation import DEVICE, mesh_ratio, whole_rmse_mm
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, make_group_folds, resolve_cache, subset_dict

# Standard MediaPipe 468 anatomical indices
LM_GLABELLA = 9
LM_BRIDGE_UPPER = 168
LM_BRIDGE_MID = 197
LM_BRIDGE_LOW = 195
LM_NASAL_BRIDGE = np.array([LM_NASION, LM_BRIDGE_MID, LM_BRIDGE_LOW, 5, LM_TIP], dtype=np.int64)
LM_UPPER_LIP = 0
LM_POGONION = 152

OUT_DIR = ROOT / "artifacts" / "v12_stage1_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261229


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Colorimetry: IEC 61966-2-1 sRGB <-> Linear Light & Double-Centered Log-Chroma
# ---------------------------------------------------------------------------
def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (np.maximum(x, 1e-12) ** (1.0 / 2.4)) - 0.055)


def valid_radiometric_mask(srgb: np.ndarray, lo: float = 0.03, hi: float = 0.96) -> np.ndarray:
    """Boolean mask keeping unsaturated, non-shadow-floor pixels."""
    x = np.asarray(srgb, dtype=np.float64)
    return (x.min(axis=-1) >= lo) & (x.max(axis=-1) <= hi)


def double_centered_log_chroma(lin_rgb: np.ndarray, valid_mask: np.ndarray | None = None, eps: float = 1e-4) -> np.ndarray:
    """Double-centered log-chromaticity across channels and vertices/pixels.

    Input: lin_rgb [..., N, 3]
    Output: [..., N, 3] with zero mean over channels (last axis) and over valid spatial sites (-2 axis).
    """
    log_c = np.log(np.maximum(np.asarray(lin_rgb, dtype=np.float64), eps))
    # Channel-center
    log_c = log_c - log_c.mean(axis=-1, keepdims=True)
    # Spatial-center over valid sites
    if valid_mask is None:
        m = np.ones(log_c.shape[:-1], dtype=np.float64)
    else:
        m = valid_mask.astype(np.float64)
    denom = np.maximum(m.sum(axis=-1, keepdims=True), 1.0)
    mu = (log_c * m[..., None]).sum(axis=-2, keepdims=True) / denom[..., None]
    out = (log_c - mu) * m[..., None]
    return out


# ---------------------------------------------------------------------------
# Bootstrap & Summary Metrics
# ---------------------------------------------------------------------------
def paired_bootstrap_ci(
    cand: np.ndarray,
    base: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = SEED,
) -> dict:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "meanDelta": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "pImproves": float(np.mean(means < 0.0)),
        "strictWin": bool(hi < 0.0),
        "strictLoss": bool(lo > 0.0),
        "n": int(n),
        "nResamples": int(n_resamples),
    }


def compute_slope(pred: np.ndarray, tgt: np.ndarray) -> float:
    pc = pred - pred.mean()
    tc = tgt - tgt.mean()
    return float(np.sum(pc * tc) / max(np.sum(tc * tc), 1e-8))


def nose_rmse_mm_vec(pred: np.ndarray, tgt: np.ndarray, nose_idx: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred[:, nose_idx] - tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0


def whole_rmse_mm_vec(pred: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred - tgt) ** 2, axis=-1), axis=-1)) * 10.0


# ---------------------------------------------------------------------------
# 3D Clinical Angles & Bilateral Symmetry
# ---------------------------------------------------------------------------
def _angle_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    n1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-8)
    n2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-8)
    cos_a = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)
    return np.degrees(np.arccos(cos_a))


def clinical_angles_3d(X: np.ndarray) -> dict[str, np.ndarray]:
    """Compute 3D clinical nasal angles (degrees) and perpendicular tip projection (mm).

    X: [N, 468, 3] in cm.
    """
    g = X[:, LM_GLABELLA]
    n = X[:, LM_NASION]
    prn = X[:, LM_TIP]
    sn = X[:, LM_SUBNASALE]
    ls = X[:, LM_UPPER_LIP]
    pg = X[:, LM_POGONION]

    nasofrontal = _angle_deg(g - n, prn - n)
    nasolabial = _angle_deg(prn - sn, ls - sn)
    nasofacial = _angle_deg(pg - g, prn - n)

    # Dorsal linearity: max perpendicular distance of mid-bridge from n->prn line (mm)
    axis = prn - n
    axis_len = np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-8)
    axis_u = axis / axis_len
    devs = []
    for k in (LM_BRIDGE_MID, LM_BRIDGE_LOW, 5):
        rel = X[:, k] - n
        proj = np.sum(rel * axis_u, axis=-1, keepdims=True) * axis_u
        perp = np.linalg.norm(rel - proj, axis=-1) * 10.0
        devs.append(perp)
    dorsal_dev_mm = np.max(np.stack(devs, axis=-1), axis=-1)
    dorsal_dev_deg = np.degrees(np.arctan2(dorsal_dev_mm, axis_len[:, 0] * 10.0))

    # Effective perpendicular projection of pronasale to nasion-subnasale axis (mm)
    ns_axis = sn - n
    ns_u = ns_axis / np.maximum(np.linalg.norm(ns_axis, axis=-1, keepdims=True), 1e-8)
    rel_tip = prn - n
    perp_tip_vec = rel_tip - np.sum(rel_tip * ns_u, axis=-1, keepdims=True) * ns_u
    perp_tip_mm = np.linalg.norm(perp_tip_vec, axis=-1) * 10.0

    alar_w_mm = np.linalg.norm(X[:, LM_ALA_L] - X[:, LM_ALA_R], axis=-1) * 10.0
    tip_proj_mm = np.linalg.norm(prn - sn, axis=-1) * 10.0
    icd_mm = np.linalg.norm(X[:, LM_EYE_IN_L] - X[:, LM_EYE_IN_R], axis=-1) * 10.0

    return {
        "nasofrontal_deg": nasofrontal,
        "nasolabial_deg": nasolabial,
        "nasofacial_deg": nasofacial,
        "dorsal_dev_mm": dorsal_dev_mm,
        "dorsal_dev_deg": dorsal_dev_deg,
        "perp_tip_mm": perp_tip_mm,
        "alar_w_mm": alar_w_mm,
        "tip_proj_mm": tip_proj_mm,
        "icd_mm": icd_mm,
    }


def build_bilateral_mirror_map(template: np.ndarray) -> np.ndarray:
    """Nearest x-mirror vertex permutation P on template [468, 3]."""
    mir = template.copy()
    mir[:, 0] = -mir[:, 0]
    dists = np.linalg.norm(mir[:, None, :] - template[None, :, :], axis=-1)
    return np.argmin(dists, axis=1).astype(np.int64)


def bilateral_even_odd(V: np.ndarray, mirror_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """O(3) reflection decomposition V = V_plus + V_minus with exact reflection across x=0."""
    Vm = V[..., mirror_idx, :].copy()
    Vm[..., 0] = -Vm[..., 0]
    v_plus = 0.5 * (V + Vm)
    v_minus = 0.5 * (V - Vm)
    return v_plus, v_minus


def nasal_asymmetry_metrics(X: np.ndarray) -> dict[str, np.ndarray]:
    """Signed nasal midline deviation (mm) and left-right alar asymmetry (mm)."""
    eye_mid = 0.5 * (X[:, LM_EYE_IN_L] + X[:, LM_EYE_IN_R])
    # Eye horizontal unit vector (left - right)
    ex = X[:, LM_EYE_IN_L] - X[:, LM_EYE_IN_R]
    ex = ex / np.maximum(np.linalg.norm(ex, axis=-1, keepdims=True), 1e-8)
    # Signed lateral deviation of nasal tip relative to inner-canthus midline
    midline_dev_mm = np.sum((X[:, LM_TIP] - eye_mid) * ex, axis=-1) * 10.0
    # Signed alar distance asymmetry
    d_l = np.linalg.norm(X[:, LM_ALA_L] - X[:, LM_SUBNASALE], axis=-1) * 10.0
    d_r = np.linalg.norm(X[:, LM_ALA_R] - X[:, LM_SUBNASALE], axis=-1) * 10.0
    alar_asym_mm = d_l - d_r
    return {"midline_dev_mm": midline_dev_mm, "alar_asym_mm": alar_asym_mm}


# ---------------------------------------------------------------------------
# Topology & Boundary Helpers (Interior-Only Willmore Safe Mask)
# ---------------------------------------------------------------------------
def build_interior_vertex_mask(n_verts: int, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (boundary_mask, interior_mask) where boundary vertices touch any open edge (count==1)."""
    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] += 1
    bnd = np.zeros(n_verts, dtype=bool)
    for (u, v), cnt in edge_counts.items():
        if cnt == 1:
            bnd[u] = True
            bnd[v] = True
    # Also exclude 1-ring neighbors of open boundary edges for safe Willmore stencil
    bnd_1ring = bnd.copy()
    for a, b, c in faces:
        if bnd[a] or bnd[b] or bnd[c]:
            bnd_1ring[a] = True
            bnd_1ring[b] = True
            bnd_1ring[c] = True
    return bnd, ~bnd_1ring


# ---------------------------------------------------------------------------
# LTS-Weighted Sim(3) Synchronization & S_5 Karcher Mean
# ---------------------------------------------------------------------------
def _kabsch_sim3(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Weighted Sim(3) fit: dst ≈ s * (src @ R^T) + t."""
    n = src.shape[0]
    w = np.ones(n, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w = w / np.maximum(w.sum(), 1e-12)
    mu_s = (w[:, None] * src).sum(axis=0)
    mu_d = (w[:, None] * dst).sum(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    H = (sc * w[:, None]).T @ dc
    U, S, Vt = np.linalg.svd(H)
    d_sign = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, 1.0 if d_sign >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    var_s = np.sum(w * np.sum(sc * sc, axis=1))
    s = float(np.sum(S * np.diag(D)) / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def sim3_karcher_sync(
    X_views: np.ndarray,
    ref_idx: np.ndarray,
    view_weights: np.ndarray | None = None,
    n_iters: int = 8,
    huber_delta: float = 0.08,
) -> tuple[np.ndarray, dict]:
    """Order-invariant S_5 Karcher mean Sim(3) sync with LTS log-scale lock (sum w_i log s_i = 0).

    X_views: [V, K, 3]
    Returns aligned X_aligned [V, K, 3] and sync diagnostics.
    """
    X = np.asarray(X_views, dtype=np.float64)
    v, k, _ = X.shape
    w = np.ones(v, dtype=np.float64) if view_weights is None else np.maximum(np.asarray(view_weights, dtype=np.float64), 1e-6)
    w = w / w.sum()

    # Initialize from weighted Euclidean mean of views (100% permutation invariant!)
    # First center each view independently so initial mean is well-conditioned
    X_cur = X.copy()
    for i in range(v):
        mu = X_cur[i, ref_idx].mean(axis=0)
        X_cur[i] = X_cur[i] - mu

    # Weighted mean reference shape (order invariant)
    M = np.tensordot(w, X_cur, axes=(0, 0))
    for _ in range(n_iters):
        log_scales = np.zeros(v, dtype=np.float64)
        Rs = np.zeros((v, 3, 3), dtype=np.float64)
        ts = np.zeros((v, 3), dtype=np.float64)
        res_norms = np.zeros(v, dtype=np.float64)
        for i in range(v):
            s_i, R_i, t_i = _kabsch_sim3(X_cur[i, ref_idx], M[ref_idx])
            log_scales[i] = np.log(max(s_i, 1e-6))
            Rs[i] = R_i
            ts[i] = t_i
            aligned_i = s_i * (X_cur[i, ref_idx] @ R_i.T) + t_i
            res_norms[i] = float(np.sqrt(np.mean(np.sum((aligned_i - M[ref_idx]) ** 2, axis=-1))))

        # Huber reweighting on SO(3)/Sim(3) residual
        h_w = w * np.where(res_norms <= huber_delta, 1.0, huber_delta / np.maximum(res_norms, 1e-8))
        h_w = h_w / np.maximum(h_w.sum(), 1e-12)

        # LTS/weighted log-scale gauge lock: sum_i h_w_i * log(s_i) = 0
        log_s_mean = float(np.sum(h_w * log_scales))
        log_scales_locked = log_scales - log_s_mean

        # Apply locked Sim(3) update symmetrically to every view
        X_next = np.zeros_like(X_cur)
        for i in range(v):
            s_lock = float(np.exp(log_scales_locked[i]))
            X_next[i] = s_lock * (X_cur[i] @ Rs[i].T) + ts[i]
        # Recenter reference centroid symmetrically
        M_new = np.tensordot(h_w, X_next, axes=(0, 0))
        c_new = M_new[ref_idx].mean(axis=0)
        X_cur = X_next - c_new[None, None, :]
        M = M_new - c_new[None, :]

    return X_cur, {
        "finalLogScaleGauge": float(np.sum(h_w * log_scales_locked)),
        "meanResidMm": float(np.sum(h_w * res_norms) * 10.0),
    }


# ---------------------------------------------------------------------------
# Strict RDF-232 Loader (Zero Vault Reads!)
# ---------------------------------------------------------------------------
def load_s1_rdf_bundle():
    """Load strictly tr_* (RDF-232) caches for Stage I audit."""
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")
    rgb_path = resolve_cache("artifacts/v7_campaign/rgb_patches_cache.npz", "rgb_patches_cache.npz")
    iris_path = resolve_cache("artifacts/v10_campaign/iris_478_cache.npz", "iris_478_cache.npz")
    dist_path = resolve_cache("artifacts/cgf_v10_checkpoints/scan_normal_distiller_v10.pt", "scan_normal_distiller_v10.pt")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)
    rgb = np.load(rgb_path, allow_pickle=False)
    iris = np.load(iris_path, allow_pickle=False)

    dev = get_device()
    template = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    L_cot_np = d["L_cot"].astype(np.float32)
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(8)]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    bnd_mask, int_mask = build_interior_vertex_mask(468, faces_np)
    mirror_idx = build_bilateral_mirror_map(template)

    L_cot_t = torch.from_numpy(L_cot_np).to(dev)
    inv_loc = torch.linalg.inv(torch.eye(468, device=dev) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(dev).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(dev).view(468, 1)

    # Only extract tr_* arrays into clean dict to guarantee zero va_* usage!
    tr_geo = {k: d[k] for k in d.files if not k.startswith("va_")}
    tr_rgb = {k: rgb[k] for k in rgb.files if k.startswith("tr_")}
    tr_iris = {k: iris[k] for k in iris.files if k.startswith("tr_")}

    return {
        "device": dev,
        "geo": tr_geo,
        "sc_faces": sc["faces"].astype(np.int64),
        "tr_scans": sc["tr_verts"].astype(np.float32),
        "wd": {k: wd[k] for k in wd.files if not k.startswith("va_")},
        "rgb": tr_rgb,
        "iris": tr_iris,
        "dist_path": dist_path,
        "template": template,
        "faces_np": faces_np,
        "faces_t": torch.from_numpy(faces_np).to(dev),
        "edges_t": torch.from_numpy(d["edges"].astype(np.int64)).to(dev),
        "normals_np": normals_np,
        "normals_t": torch.from_numpy(normals_np).to(dev),
        "L_cot_np": L_cot_np,
        "L_cot_t": L_cot_t,
        "adj_t": torch.from_numpy(d["adj_1ring"]).to(dev),
        "alpha_t": torch.from_numpy(d["region_alpha"]).to(dev),
        "rigid_t": torch.from_numpy(RIGID_UPPER_FACE).to(dev),
        "region_labels": region_labels,
        "region_indices": region_indices,
        "region_idx_t": [torch.from_numpy(ix).to(dev) for ix in region_indices],
        "nose_idx": region_indices[3],
        "ridge_mask": ridge_mask,
        "bnd_mask": bnd_mask,
        "int_mask": int_mask,
        "mirror_idx": mirror_idx,
        "H_sr": H_sr,
        "S_ala": (m_ala * inv_loc) * m_ala.T,
        "S_tip": (m_tip * inv_loc) * m_tip.T,
        "scan_faces_t": torch.from_numpy(sc["faces"].astype(np.int64)).to(dev),
        "tr_sids": d["tr_b_subject"],
        "tr_tgt": d["tr_b_target"],
        "tr_ref_ratio": d["tr_b_ref_ratio"],
    }


def load_anchor_oof() -> dict:
    """Load staged step0_anchor_oof.npz (works both locally and on Colab Pro L4)."""
    candidates = [
        OUT_DIR / "step0_anchor_oof.npz",
        Path("/content/drive/MyDrive/face-studio-colab/staged/agent1_s1_anchor_oof.npz"),
        Path(r"G:\My Drive\face-studio-colab\staged\agent1_s1_anchor_oof.npz"),
    ]
    for p in candidates:
        if p.exists():
            z = np.load(p, allow_pickle=False)
            return {k: z[k] for k in z.files}
    raise FileNotFoundError(f"step0_anchor_oof.npz not found in {candidates}")


# ---------------------------------------------------------------------------
# 6 Synthetic Controlled Physics Stress Suites (Strictly on Outer RDF-232)
# ---------------------------------------------------------------------------
def synth_selfie_env(xv: np.ndarray, rng: np.random.Generator, radial_k1: float = 0.0, off_center_x: float = 0.0, off_center_y: float = 0.0) -> np.ndarray:
    """Wide-angle 26-38 cm perspective warp + optional radial k1 & principal-point offset."""
    out = xv.copy()
    n, v, _, _ = out.shape
    for i in range(n):
        c = out[i].mean(axis=(0, 1))
        for j in range(v):
            d_cm = float(rng.uniform(26.0, 38.0))
            rel = out[i, j] - c[None, :]
            z_rel = rel[:, 2]
            persp = d_cm / np.clip(d_cm - z_rel, 8.0, 200.0)
            px = rel[:, 0] * persp
            py = rel[:, 1] * persp
            if radial_k1 != 0.0 or off_center_x != 0.0 or off_center_y != 0.0:
                sgn = 1.0 if j % 2 == 0 else -1.0
                nx = px / 10.0 + off_center_x * sgn
                ny = py / 10.0 + off_center_y * sgn
                r2 = nx * nx + ny * ny
                dist = 1.0 + radial_k1 * r2
                px = (nx * dist - off_center_x * sgn) * 10.0
                py = (ny * dist - off_center_y * sgn) * 10.0
            out[i, j, :, 0] = c[0] + px
            out[i, j, :, 1] = c[1] + py
            out[i, j, :, 2] = c[2] + z_rel
    return out.astype(np.float32)


def synth_rolling_shutter_env(xv: np.ndarray, rng: np.random.Generator, omega_range: tuple[float, float] = (0.04, 0.09)) -> tuple[np.ndarray, np.ndarray]:
    """2-DOF CMOS row-time angular velocity (omega_x, omega_y) shear vs normalized vertical row y."""
    out = xv.copy()
    n, v, _, _ = out.shape
    omegas = np.zeros((n, v, 2), dtype=np.float32)
    for i in range(n):
        for j in range(v):
            wx = float(rng.uniform(-omega_range[1], omega_range[1]))
            wy = float(rng.uniform(omega_range[0], omega_range[1]) * (1.0 if rng.random() > 0.5 else -1.0))
            omegas[i, j] = [wx, wy]
            y = out[i, j, :, 1]
            y_norm = (y - y.mean()) / max(y.std() * 2.0, 1.0)
            # Row-time horizontal/vertical shear proportional to y_norm
            out[i, j, :, 0] += wx * y_norm * 4.0
            out[i, j, :, 1] += wy * y_norm * 1.5
    return out.astype(np.float32), omegas


def synth_expr_pitch_env(xv: np.ndarray, template: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic +/- pitch gravity droop & micro-expression across views."""
    out = xv.copy()
    n, v, _, _ = out.shape
    pitches = np.zeros((n, v), dtype=np.float32)
    # Soft-tissue lower-face weights (cheeks/jaw/lips droop more under pitch)
    y_norm = np.clip((0.0 - template[:, 1]) / 8.0, 0.0, 1.0)
    soft_w = (y_norm ** 1.5)[None, :]
    for i in range(n):
        for j in range(v):
            p = float(rng.uniform(-1.0, 1.0))  # normalized chin-up (+) / chin-down (-)
            pitches[i, j] = p
            out[i, j, :, 1] += p * 0.25 * soft_w[0]
            out[i, j, :, 2] -= np.abs(p) * 0.12 * soft_w[0]
    return out.astype(np.float32), pitches


def synth_deviated_nose_env(X_base: np.ndarray, nose_idx: np.ndarray, template: np.ndarray, rng: np.random.Generator, amp_mm: tuple[float, float] = (1.5, 4.0)) -> tuple[np.ndarray, np.ndarray]:
    """Inject controlled asymmetric nasal tip/septum lateral deviation (1.5-4.0 mm)."""
    out = X_base.copy()
    n = out.shape[0]
    # Smooth Gaussian weight centered at nasal tip (vertex 4)
    d2 = np.sum((template - template[LM_TIP]) ** 2, axis=-1)
    w = np.exp(-d2 / (2.0 * 1.6 ** 2)).astype(np.float32)
    w_nose = np.zeros(468, dtype=np.float32)
    w_nose[nose_idx] = w[nose_idx]
    shifts_mm = np.zeros(n, dtype=np.float32)
    for i in range(n):
        sgn = 1.0 if rng.random() > 0.5 else -1.0
        s_mm = sgn * float(rng.uniform(amp_mm[0], amp_mm[1]))
        shifts_mm[i] = s_mm
        out[i, :, 0] += (s_mm / 10.0) * w_nose
    return out.astype(np.float32), shifts_mm


def synth_harsh_light_rgb(srgb: np.ndarray, template: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply directional harsh shadow half-plane + gamma + gain shift in linear light."""
    lin = srgb_to_linear(srgb)
    out = np.zeros_like(lin)
    n, v, _, _ = lin.shape
    for i in range(n):
        for j in range(v):
            theta = float(rng.uniform(-np.pi, np.pi))
            nx, ny = np.cos(theta), np.sin(theta)
            proj = template[:, 0] * nx + template[:, 1] * ny
            atten = 0.25 + 0.75 * (1.0 / (1.0 + np.exp(-proj / 1.8)))
            gain = rng.uniform(0.85, 1.25, size=(1, 3))
            gamma = float(rng.uniform(0.75, 1.35))
            p = np.clip(lin[i, j] * atten[:, None] * gain, 0.0, 1.0) ** gamma
            out[i, j] = p
    return linear_to_srgb(out).astype(np.float32)


# ---------------------------------------------------------------------------
# Standardized Frontier Result Record
# ---------------------------------------------------------------------------
def make_frontier_record(
    fid: str,
    pillar: str,
    name: str,
    physical_signal: str,
    clean_delta_whole: float,
    clean_delta_nose: float,
    clean_delta_5023: float,
    ci95_whole: list[float],
    ci95_nose: list[float],
    ci95_5023: list[float],
    stress_or_slope_gain: str,
    null_passed: bool,
    null_detail: str,
    flips: int,
    browser_ms_est: float,
    browser_kb_est: float,
    verdict: str,
    notes: str = "",
) -> dict:
    return {
        "id": fid,
        "pillar": pillar,
        "name": name,
        "physicalSignal": physical_signal,
        "cleanDeltaWhole": float(clean_delta_whole),
        "cleanDeltaNose": float(clean_delta_nose),
        "cleanDelta5023": float(clean_delta_5023),
        "ci95Whole": [float(x) for x in ci95_whole],
        "ci95Nose": [float(x) for x in ci95_nose],
        "ci95Scan5023": [float(x) for x in ci95_5023],
        "stressOrSlopeGain": stress_or_slope_gain,
        "nullControlPassed": bool(null_passed),
        "nullControlDetail": null_detail,
        "flips": int(flips),
        "browserMsEst": float(browser_ms_est),
        "browserKbEst": float(browser_kb_est),
        "verdict": verdict,
        "notes": notes,
    }


def save_json(name: str, payload: dict) -> Path:
    p = OUT_DIR / name
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def safe_guard_and_assert(
    pred: np.ndarray,
    template: np.ndarray,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    faces_np: np.ndarray,
    context: str = "",
) -> np.ndarray:
    """Apply localized 1-ring Jacobian guard relative to template and assert 0 triangle flips."""
    from cgf_net import local_jacobian_topology_guard
    dev = faces_t.device
    tpl_t = torch.from_numpy(template.astype(np.float32)).to(dev)
    if pred.ndim == 2:
        pred_t = torch.from_numpy(pred.astype(np.float32)).to(dev).unsqueeze(0)
        base_t = tpl_t.unsqueeze(0)
        out_t, _, _ = local_jacobian_topology_guard(base_t, pred_t - base_t, faces_t, adj_t)
        out = out_t[0].detach().cpu().numpy().astype(np.float32)
        assert_zero_flips(out, template, faces_np, context=context)
        return out
    pred_t = torch.from_numpy(pred.astype(np.float32)).to(dev)
    base_t = tpl_t.unsqueeze(0).expand(pred_t.shape[0], -1, -1)
    out_t, _, _ = local_jacobian_topology_guard(base_t, pred_t - base_t, faces_t, adj_t)
    out = out_t.detach().cpu().numpy().astype(np.float32)
    assert_zero_flips(out, template, faces_np, context=context)
    return out

