"""Step 1 — Synthetic Canonical Translator X_0^canon (CGF-Net v13.4-GLR, Zero External Peeking!).

Generates 500 train + 100 held-out test synthetic canonical subjects by evaluating the EXACT SAME
smooth 3D deformation field D_s(x) at both tmpl_468 and canon_663 (exact 0.000 mm studio FLAME offset!).
Fits a compact Rank-32 Canonical Geometric Translator (U_can: 1989 x 32, V_can: 32 x 1404, b_can: 1404)
so canonical turntable / 2-view RMSE drops well below 1.80 mm before any RDF training begins.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import numpy as np

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_3_glr"))

from common import SEED
_s1_v133 = import_module("01_build_v13_3_cache")
_s2_v132 = import_module("02_train_v13_2_cv")

V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_4_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def eval_smooth_deformation(pts: np.ndarray, tip_ref: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    """Evaluate smooth continuous 3D facial deformation D_s(x) in cm (identical at 468 & 663!)."""
    p = pts.astype(np.float64)
    # Center & scale normalization (~6 cm half-face)
    x, y, z = p[:, 0] / 6.0, p[:, 1] / 6.0, p[:, 2] / 6.0
    dx = params["lin"][0] * x + params["quad"][0] * x * y + params["sin"][0] * np.sin(1.2 * y)
    dy = params["lin"][1] * y + params["quad"][1] * (x * x - z * z) + params["sin"][1] * np.sin(1.2 * x)
    dz = params["lin"][2] * z + params["quad"][2] * (x * x + y * y) + params["sin"][2] * np.cos(1.1 * x)
    # Radial nasal tip projection bump (purely geometric, zero topology offset!)
    d_tip2 = np.sum((p - tip_ref[None]) ** 2, axis=-1)
    dz = dz + params["tip_bump"] * np.exp(-0.5 * d_tip2 / (1.4 ** 2))
    # Subtle jaw width taper below eye line
    jaw_w = np.clip(-y, 0.0, 1.5)
    dx = dx + params["jaw_scale"] * x * jaw_w
    return (p + np.stack([dx, dy, dz], axis=-1)).astype(np.float32)


def sample_subject_params(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "lin": rng.normal(0.0, 0.45, size=3),      # ~4.5 mm linear face width/height/depth
        "quad": rng.normal(0.0, 0.18, size=3),     # smooth curvature variation
        "sin": rng.normal(0.0, 0.15, size=3),      # low-freq asymmetry / cheek fullness
        "tip_bump": float(rng.normal(0.0, 0.55)),  # ~5.5 mm nasal tip projection variation
        "jaw_scale": float(rng.normal(0.0, 0.25)), # jaw taper variation
    }


def synth_proj(P_663: np.ndarray, yaws_deg: np.ndarray, rng: np.random.Generator, pitch_std: float = 2.0, noise_px: float = 0.50) -> tuple[np.ndarray, np.ndarray]:
    N = len(yaws_deg)
    xy = np.zeros((N, 663, 2), dtype=np.float64)
    var = np.full((N, 663), max(noise_px ** 2, 0.05), dtype=np.float64)
    for i, yd in enumerate(yaws_deg):
        yr = np.radians(yd)
        pr = np.radians(float(rng.normal(0.0, pitch_std)))
        cy, sy = np.cos(yr), np.sin(yr)
        cp, sp = np.cos(pr), np.sin(pr)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
        R = Rx @ Ry
        proj = 10.0 * (P_663 @ R[:2].T)
        proj[:, 1] *= -1.0
        xy[i] = proj + rng.normal(0.0, noise_px, size=(663, 2))
    return xy, var


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    tmpl_468 = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    W_geo = wgeo_z["W_geo"].astype(np.float32)
    canon_663 = wgeo_z["canon_663"].astype(np.float64)
    rigid_idx = wgeo_z["rigid_idx"].astype(np.int64)
    nose_idx = wgeo_z["nose_idx"].astype(np.int64)
    anat = json.loads(str(wgeo_z["anat_json"]))
    tip_ref = tmpl_468[4].astype(np.float64)

    n_tr, n_te = 500, 100
    n_tot = n_tr + n_te
    rng = np.random.default_rng(SEED + 134)

    X_s1 = np.zeros((n_tot, 1989), dtype=np.float32)
    X0_raw = np.zeros((n_tot, 468, 3), dtype=np.float32)
    Y_gt = np.zeros((n_tot, 468, 3), dtype=np.float32)
    is_2view = np.zeros(n_tot, dtype=bool)

    for i in range(n_tot):
        par = sample_subject_params(rng)
        Y_gt[i] = eval_smooth_deformation(tmpl_468, tip_ref, par)
        P_gt = eval_smooth_deformation(canon_663, tip_ref, par).astype(np.float64)
        # Mix 75% 5-view turntable & 25% 2-view frontal+oblique!
        if i % 4 == 3:
            is_2view[i] = True
            side = float(rng.choice([-1.0, 1.0]))
            yaws = np.array([0.0, side * rng.uniform(22.0, 42.0)])
            xy, var = synth_proj(P_gt, yaws, rng, pitch_std=2.5, noise_px=0.50)
        else:
            yaws = np.array([-50.0, -25.0, 0.0, 25.0, 50.0]) + rng.normal(0.0, 4.0, size=5)
            xy, var = synth_proj(P_gt, yaws, rng, pitch_std=2.0, noise_px=0.50)
        r = _s1_v133.stage1_glr_ray_wls_v13_3(xy, var, canon_663, rigid_idx, nose_idx, anat, n_pose_iters=2)
        dP = (r["P_663"] - canon_663).astype(np.float32)
        X_s1[i] = dP.reshape(-1)
        X0_raw[i] = (tmpl_468 + W_geo @ dP).astype(np.float32)
        if (i + 1) % 150 == 0 or (i + 1) == n_tot:
            print(f"  [SynthCanon] {i+1}/{n_tot} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Fit compact Rank-32 Canonical Geometric Translator strictly on synthetic train split
    Xtr = X_s1[:n_tr]
    Ytr_res = (Y_gt[:n_tr] - X0_raw[:n_tr]).reshape(n_tr, 1404)
    U_can, V_can, b_can = _s2_v132.fit_whitened_rrr(Xtr, Ytr_res, rank=32, lam=150.0)

    # Evaluate on 100 held-out synthetic canonical subjects (5-view & 2-view!)
    pred_te = X0_raw[n_tr:] + (X_s1[n_tr:] @ U_can @ V_can + b_can).reshape(-1, 468, 3)
    raw_rmse = np.sqrt(np.mean(np.sum((X0_raw[n_tr:] - Y_gt[n_tr:]) ** 2, axis=-1), axis=-1)) * 10.0
    can_rmse = np.sqrt(np.mean(np.sum((pred_te - Y_gt[n_tr:]) ** 2, axis=-1), axis=-1)) * 10.0
    m2 = is_2view[n_tr:]
    _, ret_te, flips_te = _s2_v132.localized_zero_flip_guard(pred_te, tmpl_468, faces_np)

    out_npz = OUT_DIR / "x0_canon_rank32.npz"
    np.savez_compressed(out_npz, U_can=U_can, V_can=V_can, b_can=b_can)
    meta = {
        "started_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_train": n_tr,
        "n_test": n_te,
        "rank": 32,
        "raw_test_rmse_mm": round(float(raw_rmse.mean()), 4),
        "canon_test_rmse_mm": round(float(can_rmse.mean()), 4),
        "canon_5v_rmse_mm": round(float(can_rmse[~m2].mean()), 4),
        "canon_2v_rmse_mm": round(float(can_rmse[m2].mean()), 4),
        "guard_retention": round(ret_te, 4),
        "post_guard_flips": flips_te,
        "npz_kb": round(out_npz.stat().st_size / 1024.0, 2),
    }
    (OUT_DIR / "step1_x0_canon_audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[Step 1 X0_canon] DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
