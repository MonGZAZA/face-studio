"""Shared strict zero-leakage evaluation harness for Agent 1 Unexplored Physics Tracks.

Sandbox: research/agent1_unexplored/ -> artifacts/agent1_unexplored/
Never touches RDF-11 or external vault cohorts during Tracks 1-6!
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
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

OUT_DIR = ROOT / "artifacts" / "agent1_unexplored"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_MD = OUT_DIR / "UNEXPLORED_LOG.md"
SEED = 20261229


def append_log(section_md: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with LOG_MD.open("a", encoding="utf-8") as f:
        f.write(f"\n---\n\n### [{ts}]\n\n{section_md.strip()}\n")


def paired_bootstrap_ci(
    cand: np.ndarray,
    base: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = SEED,
) -> dict:
    """10,000-resample paired subject bootstrap 95% CI for (cand - base)."""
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


def mesh_clinical_mm(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (alar_w_mm, tip_proj_mm, icd_mm) directly from 468-vertex mesh in cm."""
    alar = np.linalg.norm(X[:, LM_ALA_L] - X[:, LM_ALA_R], axis=-1) * 10.0
    tip = np.linalg.norm(X[:, LM_TIP] - X[:, LM_SUBNASALE], axis=-1) * 10.0
    icd = np.linalg.norm(X[:, 362] - X[:, 133], axis=-1) * 10.0
    return alar, tip, icd


def nose_rmse_mm_vec(pred: np.ndarray, tgt: np.ndarray, nose_idx: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred[:, nose_idx] - tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0


def load_rdf_bundle():
    """Load strictly RDF-232 development data (NO RDF-11, NO external vault!)."""
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")
    dist_path = resolve_cache("artifacts/cgf_v10_checkpoints/scan_normal_distiller_v10.pt", "scan_normal_distiller_v10.pt")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)
    rgb_path = resolve_cache("artifacts/v7_campaign/rgb_patches_cache.npz", "rgb_patches_cache.npz")
    rgb = np.load(rgb_path, allow_pickle=False)

    template = d["template"]
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    L_cot_np = d["L_cot"]
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(8)]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)

    L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    return {
        "d": d,
        "sc": sc,
        "wd": wd,
        "rgb": rgb,
        "dist_path": dist_path,
        "template": template,
        "faces_np": faces_np,
        "faces_t": torch.from_numpy(faces_np).to(DEVICE),
        "edges_t": torch.from_numpy(d["edges"].astype(np.int64)).to(DEVICE),
        "normals_np": normals_np,
        "normals_t": torch.from_numpy(normals_np).to(DEVICE),
        "L_cot_np": L_cot_np,
        "L_cot_t": L_cot_t,
        "adj_t": torch.from_numpy(d["adj_1ring"]).to(DEVICE),
        "alpha_t": torch.from_numpy(d["region_alpha"]).to(DEVICE),
        "rigid_t": torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE),
        "region_labels": region_labels,
        "region_indices": region_indices,
        "region_idx_t": [torch.from_numpy(ix).to(DEVICE) for ix in region_indices],
        "nose_idx": region_indices[3],
        "ridge_mask": ridge_mask,
        "H_sr": H_sr,
        "S_ala": S_ala,
        "S_tip": S_tip,
        "scan_faces_t": torch.from_numpy(sc["faces"].astype(np.int64)).to(DEVICE),
        "tr_scans": sc["tr_verts"],
        "tr_sids": d["tr_b_subject"],
        "tr_tgt": d["tr_b_target"],
        "tr_ref_ratio": d["tr_b_ref_ratio"],
    }


def synth_selfie_env(bdict: dict, rng: np.random.Generator, radial_k1: float = 0.0, off_center_x: float = 0.0) -> dict:
    """Synthetic wide-angle 26-38 cm selfie warp (+ optional radial k1 & off-center skew)."""
    out = {k: v.copy() for k, v in bdict.items()}
    xv = out["X_views"].copy()
    n, v, k, _ = xv.shape
    for i in range(n):
        c = xv[i].mean(axis=(0, 1))
        for j in range(v):
            d_cm = float(rng.uniform(26.0, 38.0))
            rel = xv[i, j] - c[None, :]
            # Perspective foreshortening: closer nose/tip magnifies more than cheeks/ears
            z_rel = rel[:, 2]
            persp = d_cm / np.clip(d_cm - z_rel, 8.0, 200.0)
            px = rel[:, 0] * persp
            py = rel[:, 1] * persp
            if radial_k1 != 0.0 or off_center_x != 0.0:
                # Normalize by ~10 cm face radius around an off-center principal point
                nx = px / 10.0 + off_center_x * (1.0 if j % 2 == 0 else -1.0)
                ny = py / 10.0
                r2 = nx * nx + ny * ny
                dist = 1.0 + radial_k1 * r2
                px = (nx * dist - off_center_x * (1.0 if j % 2 == 0 else -1.0)) * 10.0
                py = (ny * dist) * 10.0
            xv[i, j, :, 0] = c[0] + px
            xv[i, j, :, 1] = c[1] + py
            xv[i, j, :, 2] = c[2] + z_rel
    out["X_views"] = xv.astype(np.float32)
    out["m_full"] = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(v):
        ml[:, j] = xv[:, [m for m in range(v) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def summarize_predictions(
    pred: np.ndarray,
    tgt: np.ndarray,
    ref_ratio: np.ndarray,
    scans: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_idx: np.ndarray,
    ro_bary=None,
) -> dict:
    n = len(pred)
    w_vec = np.array([whole_rmse_mm(pred[i], tgt[i]) for i in range(n)], dtype=np.float64)
    n_vec = nose_rmse_mm_vec(pred, tgt, nose_idx)
    s_vec = eval_5023_rms_mm(pred, scans, scan_faces_t)
    pred_r = np.array([mesh_ratio(pred[i]) for i in range(n)], dtype=np.float64)
    tgt_r = np.array([mesh_ratio(tgt[i]) for i in range(n)], dtype=np.float64)
    ref_mape = float(np.mean(np.abs(pred_r / ref_ratio - 1.0) * 100.0))
    tgt_mape = float(np.mean(np.abs(pred_r / tgt_r - 1.0) * 100.0))
    bary_mape = None
    if ro_bary is not None:
        bary_r = ro_bary.predict_ratios(pred)
        bary_mape = float(np.mean(np.abs(bary_r / ref_ratio - 1.0) * 100.0))
    p_alar, p_tip, _ = mesh_clinical_mm(pred)
    t_alar, t_tip, _ = mesh_clinical_mm(tgt)
    return {
        "wholeVec": w_vec,
        "noseVec": n_vec,
        "scanVec": s_vec,
        "wholeMm": float(w_vec.mean()),
        "noseMm": float(n_vec.mean()),
        "scan5023Mm": float(s_vec.mean()),
        "refRatioMape": ref_mape,
        "baryRefMape": bary_mape,
        "tgtRatioMape": tgt_mape,
        "tipSlope": compute_slope(p_tip, t_tip),
        "alarSlope": compute_slope(p_alar, t_alar),
    }


def save_json(name: str, payload: dict) -> Path:
    p = OUT_DIR / name
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def strip_vecs(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if not k.endswith("Vec")}
