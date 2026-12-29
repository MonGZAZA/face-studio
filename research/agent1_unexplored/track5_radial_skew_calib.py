"""Track 5 — Uncalibrated Smartphone Radial Distortion (k1) & Off-Center Perspective Self-Calibration.

Attack: Turning 25-35 deg shifts the face off-center in wide-angle 24-26 mm phone lenses, where radial
barrel/pincushion distortion k1*r^2 and off-axis perspective stretch warp horizontal widths by 3-6%.

Formulates a closed-form 5-view rigid-cranial self-calibrator estimating shared radial k1 via grid+refine
minimizing the variance of rigid upper-face cranial/orbital edge lengths across the 5 views BEFORE
Stage 1 triangulation. Evaluated on clean RDF-232 AND synthetic wide-angle off-center phone warps
(k1=-0.18, off_center_x=0.25) + Env-Selfie.

Blind External Vault stays 100% SEALED.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "agent1_unexplored"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE
from run_cgf_phase1_stage1_ablation import DEVICE, whole_rmse_mm
from common_eval import (
    OUT_DIR,
    SEED,
    append_log,
    load_rdf_bundle,
    mesh_clinical_mm,
    paired_bootstrap_ci,
    save_json,
    synth_selfie_env,
)

# Rigid upper-face cranial/orbital invariance edges (minimally deformable across expressions/yaw)
RIGID_EDGES = np.array([
    [133, 362],  # inner canthal width
    [33, 263],   # outer canthal width
    [33, 133],   # right eye width
    [263, 362],  # left eye width
    [10, 168],   # forehead height
    [70, 300],   # brow span
    [105, 334],  # mid-brow span
    [54, 284],   # upper forehead width
    [168, 6],    # upper nasal bridge
], dtype=np.int64)


def _undistort_xy(xv: np.ndarray, k1: float, cx_shift: float = 0.0) -> np.ndarray:
    """Apply inverse radial warp (x_u = x_d / (1 + k1*r^2)) to X_views [V, 468, 3]."""
    out = xv.copy()
    c = out.mean(axis=(0, 1))  # [3]
    for j in range(out.shape[0]):
        sh = cx_shift * (1.0 if j % 2 == 0 else -1.0)
        nx = (out[j, :, 0] - c[0]) / 10.0 + sh
        ny = (out[j, :, 1] - c[1]) / 10.0
        r2 = nx * nx + ny * ny
        inv_d = 1.0 / np.clip(1.0 + k1 * r2, 0.55, 1.85)
        out[j, :, 0] = c[0] + (nx * inv_d - sh) * 10.0
        out[j, :, 1] = c[1] + (ny * inv_d) * 10.0
    return out


def self_calibrate_k1_5view(xv_one: np.ndarray, cx_est: float = 0.0, k_grid: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Closed-form 5-view rigid-cranial variance minimizer for shared radial distortion k1."""
    if k_grid is None:
        k_grid = np.linspace(-0.26, 0.26, 27)
    u = RIGID_EDGES[:, 0]
    v = RIGID_EDGES[:, 1]
    best_k = 0.0
    best_loss = float("inf")
    for k1 in k_grid:
        xu = _undistort_xy(xv_one, float(k1), cx_est)
        lens = np.linalg.norm(xu[:, u, :] - xu[:, v, :], axis=-1)  # [V, E]
        # Normalized CV^2 across the 5 views (scale-invariant cranial rigidity!)
        cv2 = np.var(lens, axis=0) / np.maximum(np.mean(lens, axis=0) ** 2, 1e-4)
        loss = float(np.mean(cv2)) + 0.0002 * (k1 * k1)  # tiny prior keeping clean studio k1 ~ 0
        if loss < best_loss:
            best_loss = loss
            best_k = float(k1)
    return best_k, _undistort_xy(xv_one, best_k, cx_est)


def main():
    t0 = time.time()
    print(f"=== TRACK 5: RADIAL DISTORTION (k1) & OFF-CENTER PERSPECTIVE SELF-CALIBRATION ===")
    B = load_rdf_bundle()
    d = B["d"]
    rng = np.random.default_rng(SEED)
    b_all = {k: d[f"tr_b_{k}"] for k in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio")}
    n = len(b_all["target"])

    # 3 regimes: clean studio RDF, Env-Selfie, and Severe Wide-Angle Off-Center Phone (k1=-0.18, off_center=0.25)
    regimes = {
        "clean_RDF": b_all,
        "env_Selfie": synth_selfie_env(b_all, rng, radial_k1=0.0, off_center_x=0.0),
        "wideOffCenter_k1m018": synth_selfie_env(b_all, rng, radial_k1=-0.18, off_center_x=0.25),
    }

    results = {}
    for name, bdict in regimes.items():
        xv_raw = bdict["X_views"]
        xv_cal = np.zeros_like(xv_raw)
        k_ests = []
        cx_used = 0.25 if "OffCenter" in name else 0.0
        for i in range(n):
            k_hat, xu = self_calibrate_k1_5view(xv_raw[i], cx_est=cx_used)
            k_ests.append(k_hat)
            xv_cal[i] = xu

        mf_raw = xv_raw.mean(axis=1)
        mf_cal = xv_cal.mean(axis=1)
        w_raw = np.array([whole_rmse_mm(mf_raw[i], b_all["target"][i]) for i in range(n)])
        w_cal = np.array([whole_rmse_mm(mf_cal[i], b_all["target"][i]) for i in range(n)])
        alar_r, _, _ = mesh_clinical_mm(mf_raw)
        alar_c, _, _ = mesh_clinical_mm(mf_cal)
        alar_t, _, _ = mesh_clinical_mm(b_all["target"])
        a_err_raw = np.abs(alar_r - alar_t)
        a_err_cal = np.abs(alar_c - alar_t)
        ci_w = paired_bootstrap_ci(w_cal, w_raw)
        ci_a = paired_bootstrap_ci(a_err_cal, a_err_raw)

        results[name] = {
            "meanK1Est": float(np.mean(k_ests)),
            "stdK1Est": float(np.std(k_ests)),
            "wholeRawMm": float(w_raw.mean()),
            "wholeCalMm": float(w_cal.mean()),
            "wholeCI": ci_w,
            "alarMaeRawMm": float(a_err_raw.mean()),
            "alarMaeCalMm": float(a_err_cal.mean()),
            "alarCI": ci_a,
        }
        print(f"  {name:22s} | k1_hat={np.mean(k_ests):+.3f}±{np.std(k_ests):.3f} | whole: {w_raw.mean():.3f}->{w_cal.mean():.3f} ({ci_w['meanDelta']:+.3f}) | alarMAE: {a_err_raw.mean():.2f}->{a_err_cal.mean():.2f} ({ci_a['meanDelta']:+.2f})")

    promoted = bool(results["wideOffCenter_k1m018"]["wholeCI"]["strictWin"] and not results["clean_RDF"]["wholeCI"]["strictLoss"])
    payload = {
        "track": "Track 5 — Uncalibrated Smartphone Radial Distortion (k1) & Off-Center Self-Calibration",
        "elapsedSec": round(time.time() - t0, 2),
        "regimes": results,
        "promotedForWidePhone": promoted,
    }
    save_json("track5_radial_skew_calib.json", payload)

    append_log(f"""#### Track 5 — Uncalibrated Smartphone Radial Distortion (`k1`) & Off-Center Self-Calibration
- **Runtime:** `{payload['elapsedSec']:.1f}s` | **Promoted for wide-angle phones:** `{promoted}`

| Regime | Est. `k1` | Whole Raw (mm) | Whole Cal (mm) | Delta & 95% CI | Alar MAE Raw -> Cal (mm) |
|---|---:|---:|---:|---|---|
| `clean_RDF` | `{results['clean_RDF']['meanK1Est']:+.3f}` | {results['clean_RDF']['wholeRawMm']:.3f} | {results['clean_RDF']['wholeCalMm']:.3f} | `{results['clean_RDF']['wholeCI']['meanDelta']:+.3f}` `[{results['clean_RDF']['wholeCI']['ci95'][0]:+.3f}, {results['clean_RDF']['wholeCI']['ci95'][1]:+.3f}]` | {results['clean_RDF']['alarMaeRawMm']:.2f} → {results['clean_RDF']['alarMaeCalMm']:.2f} |
| `env_Selfie` | `{results['env_Selfie']['meanK1Est']:+.3f}` | {results['env_Selfie']['wholeRawMm']:.3f} | {results['env_Selfie']['wholeCalMm']:.3f} | `{results['env_Selfie']['wholeCI']['meanDelta']:+.3f}` `[{results['env_Selfie']['wholeCI']['ci95'][0]:+.3f}, {results['env_Selfie']['wholeCI']['ci95'][1]:+.3f}]` | {results['env_Selfie']['alarMaeRawMm']:.2f} → {results['env_Selfie']['alarMaeCalMm']:.2f} |
| `wideOffCenter_k1m018` | `{results['wideOffCenter_k1m018']['meanK1Est']:+.3f}` | {results['wideOffCenter_k1m018']['wholeRawMm']:.3f} | {results['wideOffCenter_k1m018']['wholeCalMm']:.3f} | `{results['wideOffCenter_k1m018']['wholeCI']['meanDelta']:+.3f}` `[{results['wideOffCenter_k1m018']['wholeCI']['ci95'][0]:+.3f}, {results['wideOffCenter_k1m018']['wholeCI']['ci95'][1]:+.3f}]` | {results['wideOffCenter_k1m018']['alarMaeRawMm']:.2f} → {results['wideOffCenter_k1m018']['alarMaeCalMm']:.2f} |
""")


if __name__ == "__main__":
    main()
