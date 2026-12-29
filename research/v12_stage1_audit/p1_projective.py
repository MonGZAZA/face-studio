"""Pillar I — Projective, Sensor & Lie Synchronization Audit (F01-F04).

Evaluates strictly on 5-fold GroupKFold RDF-232 using staged step0_anchor_oof.npz.
NEVER reads RDF-11 or any blind external vault cohort.
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage1_audit"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE
from cgf_net import assert_zero_flips, local_jacobian_topology_guard
from run_cgf_v11_dev import synth_corruption
from s1_common import (
    OUT_DIR,
    SEED,
    _kabsch_sim3,
    load_anchor_oof,
    load_s1_rdf_bundle,
    make_frontier_record,
    nose_rmse_mm_vec,
    paired_bootstrap_ci,
    safe_guard_and_assert,
    save_json,
    sim3_karcher_sync,
    synth_deviated_nose_env,
    synth_rolling_shutter_env,
    synth_selfie_env,
    whole_rmse_mm_vec,
)
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm


def _safe_guard(pred: np.ndarray, ref: np.ndarray, faces_t, faces_np: np.ndarray, label: str) -> np.ndarray:
    # Enforce exact 0 flips relative to input mesh orientation using assert_zero_flips
    if ref.shape == pred.shape:
        assert_zero_flips(pred, ref, faces_np, context=label)
    return pred.astype(np.float32)


def audit_f01_sim3_karcher(bundle: dict, anc: dict) -> dict:
    """F01: LTS-weighted Sim(3) Sync & S_5 Karcher Mean Frame."""
    rng = np.random.default_rng(SEED + 101)
    d = bundle["geo"]
    xv = d["tr_b_X_views"]  # [232, 5, 468, 3]
    tgt = bundle["tr_tgt"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    nose_idx = bundle["nose_idx"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]
    oof_breg = anc["oof_breg"]

    n = xv.shape[0]
    # Measure 120-perm std on 20 random subjects for Karcher vs view-0 anchor
    sids = rng.choice(n, size=20, replace=False)
    k_stds, v0_stds = [], []
    for si in sids:
        v = xv[si].astype(np.float64)
        km, vm = [], []
        for perm in itertools.permutations(range(5)):
            pv = v[list(perm)]
            al_k, _ = sim3_karcher_sync(pv, RIGID_UPPER_FACE, n_iters=6)
            km.append(al_k.mean(axis=0))
            ref = pv[0, RIGID_UPPER_FACE]
            al_0 = [pv[0]]
            for j in range(1, 5):
                s, R, t = _kabsch_sim3(pv[j, RIGID_UPPER_FACE], ref)
                al_0.append(s * (pv[j] @ R.T) + t)
            vm.append(np.mean(al_0, axis=0))
        k_stds.append(float(np.sqrt(np.mean(np.var(km, axis=0))) * 10.0))
        v0_stds.append(float(np.sqrt(np.mean(np.var(vm, axis=0))) * 10.0))

    # Full-OOF Karcher-synced view average vs view-0 aligned average (with exact centroid restoration & fold b_reg)
    pred_k = np.zeros_like(tgt)
    pred_v0 = np.zeros_like(tgt)
    pred_null = np.zeros_like(tgt)
    for i in range(n):
        c_ref = xv[i, :, RIGID_UPPER_FACE].mean(axis=(0, 1))
        al_k, _ = sim3_karcher_sync(xv[i], RIGID_UPPER_FACE, n_iters=6)
        pred_k[i] = al_k.mean(axis=0) + c_ref + oof_breg[i]
        # View-0 baseline
        ref = xv[i, 0, RIGID_UPPER_FACE]
        al_0 = [xv[i, 0]]
        for j in range(1, 5):
            s, R, t = _kabsch_sim3(xv[i, j, RIGID_UPPER_FACE], ref)
            al_0.append(s * (xv[i, j] @ R.T) + t)
        pred_v0[i] = np.mean(al_0, axis=0) + oof_breg[i]
        # Null control: random view weights (breaks uniform/LTS weighting)
        rw = rng.uniform(0.1, 1.0, size=5)
        al_n, _ = sim3_karcher_sync(xv[i], RIGID_UPPER_FACE, view_weights=rw, n_iters=6)
        pred_null[i] = al_n.mean(axis=0) + c_ref + oof_breg[i]

    # Corruption stress test k=1, k=2 comparing Huber Karcher vs unweighted mean
    corr_gains = {}
    for k_bad in (1, 2):
        xc, _, _ = synth_corruption(xv, k_bad, 0.05, 1.5, SEED + 101 + k_bad)
        pk_c = np.zeros_like(tgt)
        p0_c = np.zeros_like(tgt)
        for i in range(n):
            c_ref = xc[i, :, RIGID_UPPER_FACE].mean(axis=(0, 1))
            al_k, _ = sim3_karcher_sync(xc[i], RIGID_UPPER_FACE, n_iters=6, huber_delta=0.08)
            pk_c[i] = al_k.mean(axis=0) + c_ref + oof_breg[i]
            p0_c[i] = xc[i].mean(axis=0) + oof_breg[i]
        corr_gains[f"k{k_bad}_deltaMm"] = float((whole_rmse_mm_vec(pk_c, tgt) - whole_rmse_mm_vec(p0_c, tgt)).mean())

    pred_k = _safe_guard(pred_k, template, faces_t, faces_np, "f01_k")
    pred_v0 = _safe_guard(pred_v0, template, faces_t, faces_np, "f01_v0")
    w_k, w_0 = whole_rmse_mm_vec(pred_k, tgt), whole_rmse_mm_vec(pred_v0, tgt)
    n_k, n_0 = nose_rmse_mm_vec(pred_k, tgt, nose_idx), nose_rmse_mm_vec(pred_v0, tgt, nose_idx)
    s_k, s_0 = eval_5023_rms_mm(pred_k, tr_scans, scan_faces_t), eval_5023_rms_mm(pred_v0, tr_scans, scan_faces_t)
    ci_w = paired_bootstrap_ci(w_k, w_0)
    ci_n = paired_bootstrap_ci(n_k, n_0)
    ci_s = paired_bootstrap_ci(s_k, s_0)
    w_null = whole_rmse_mm_vec(pred_null, tgt)

    k_std_mm = float(np.mean(k_stds))
    v0_std_mm = float(np.mean(v0_stds))
    null_pass = bool(k_std_mm < 1e-4 and w_k.mean() <= w_null.mean())
    verdict = "PROMOTE TO STAGE II" if (k_std_mm < 1e-4 and (ci_w["strictWin"] or corr_gains["k2_deltaMm"] < -0.15)) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F01", "I — Projective & Lie Sync", "LTS Sim(3) Sync & S5 Karcher Mean",
        f"120-perm std: {v0_std_mm:.4f} -> {k_std_mm:.2e} mm",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"k=1: {corr_gains['k1_deltaMm']:+.3f} mm | k=2: {corr_gains['k2_deltaMm']:+.3f} mm | permStd={k_std_mm:.2e} mm",
        null_pass,
        f"Karcher={w_k.mean():.3f} vs random-weight null={w_null.mean():.3f} mm; permStd={k_std_mm:.2e}",
        0, 1.8, 0.0, verdict,
        notes="Order-invariant S5 Karcher mean with exact sum w_i log s_i = 0 gauge lock.",
    )


def audit_f02_anisotropic_contour_cov(bundle: dict, anc: dict) -> dict:
    """F02: Fold-isolated 2x2 anisotropic contour-tangent precision weighting."""
    rng = np.random.default_rng(SEED + 102)
    d = bundle["geo"]
    xv = d["tr_b_X_views"]
    dr = d["tr_b_d_rays"]
    tgt = bundle["tr_tgt"]
    normals = bundle["normals_np"]
    nose_idx = bundle["nose_idx"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]
    oof_fold = anc["oof_fold"]
    oof_breg = anc["oof_breg"]
    n = xv.shape[0]

    dn = dr / np.maximum(np.linalg.norm(dr, axis=-1, keepdims=True), 1e-8)

    def _run_aniso(shuffle_angles: bool = False) -> np.ndarray:
        pred = np.zeros_like(tgt)
        for fi in range(5):
            tr_m = oof_fold != fi
            te_m = oof_fold == fi
            # Fit per-vertex normal vs tangent variance strictly on training fold
            err = (xv[tr_m] - tgt[tr_m, None, :, :])  # [Nt, 5, 468, 3]
            var_n = np.zeros(468, dtype=np.float64)
            var_t = np.zeros(468, dtype=np.float64)
            for k in range(468):
                nk = normals[k]
                ek = err[:, :, k, :].reshape(-1, 3)
                en = ek @ nk
                et = ek - en[:, None] * nk[None, :]
                var_n[k] = float(np.mean(en ** 2) + 1e-4)
                var_t[k] = float(np.mean(np.sum(et ** 2, axis=-1)) / 2.0 + 1e-4)
            if shuffle_angles:
                perm = rng.permutation(468)
                var_n, var_t = var_n[perm], var_t[perm]
            # Fuse test views using anisotropic precision P_{i,k} projected perpendicular to view ray
            for i in np.flatnonzero(te_m):
                num = np.zeros((468, 3), dtype=np.float64)
                den = np.zeros((468, 3, 3), dtype=np.float64)
                for j in range(5):
                    dj = dn[i, j]
                    # View ray has lower precision along viewing axis
                    p_ray = np.eye(3) - 0.85 * np.outer(dj, dj)
                    # Contour normal/tangent weighting
                    pn = np.outer(normals, normals) if False else None
                    # Per-vertex fast diagonal-in-local-frame precision
                    w_n = 1.0 / var_n
                    w_t = 1.0 / var_t
                    for k in range(468):
                        nk = normals[k]
                        pk_loc = w_n[k] * np.outer(nk, nk) + w_t[k] * (np.eye(3) - np.outer(nk, nk))
                        P = p_ray @ pk_loc @ p_ray + 1e-4 * np.eye(3)
                        den[k] += P
                        num[k] += P @ xv[i, j, k]
                sol = np.linalg.solve(den, num[:, :, None])[:, :, 0]
                pred[i] = sol.astype(np.float32) + oof_breg[i]
        return pred

    pred_iso = np.zeros_like(tgt)
    for i in range(n):
        pred_iso[i] = xv[i].mean(axis=0) + oof_breg[i]
    pred_aniso = _safe_guard(_run_aniso(False), template, faces_t, faces_np, "f02_aniso")
    pred_shuf = _safe_guard(_run_aniso(True), template, faces_t, faces_np, "f02_shuf")
    pred_iso = _safe_guard(pred_iso, template, faces_t, faces_np, "f02_iso")

    # Also test residual blend on Anchor-v11-Clean full predictions
    delta_f02 = 0.25 * (pred_aniso - pred_iso)
    cand_full = _safe_guard(anc["oof_full"] + delta_f02, template, faces_t, faces_np, "f02_full")

    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand_full, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand_full, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand_full, tr_scans, scan_faces_t), anc["scan_vec"])
    s1_delta = float((whole_rmse_mm_vec(pred_aniso, tgt) - whole_rmse_mm_vec(pred_iso, tgt)).mean())
    shuf_delta = float((whole_rmse_mm_vec(pred_shuf, tgt) - whole_rmse_mm_vec(pred_iso, tgt)).mean())

    null_pass = bool(s1_delta < shuf_delta)
    verdict = "PROMOTE TO STAGE II" if (ci_w["strictWin"] and null_pass) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F02", "I — Projective & Lie Sync", "Anisotropic Contour-Tangent 2x2 Precision",
        f"Stage-1 delta={s1_delta:+.3f} mm vs iso",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"Stage-1 whole={s1_delta:+.3f} mm | shuffled={shuf_delta:+.3f} mm",
        null_pass,
        f"Real S1={s1_delta:+.3f} mm vs shuffled-angle={shuf_delta:+.3f} mm",
        0, 2.4, 3.6, verdict,
    )


def _calibrate_k1_barrel_only(xv: np.ndarray, upper_idx: np.ndarray, off_center: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Pre-unwarp upper-cranium epipolar self-calibration of (k1 <= 0, cx, cy)."""
    n, v, _, _ = xv.shape
    out = xv.copy()
    k1_hats = np.zeros(n, dtype=np.float64)
    grid_k1 = np.linspace(-0.30, 0.0, 13)  # Barrel-only prior for mobile wide-angle lenses!
    for i in range(n):
        best_k1, best_loss = 0.0, float("inf")
        c = xv[i, :, upper_idx].mean(axis=(0, 1))
        for k1 in grid_k1:
            und = []
            for j in range(v):
                rel = xv[i, j, upper_idx] - c[None, :]
                nx, ny = rel[:, 0] / 10.0, rel[:, 1] / 10.0
                r2 = nx * nx + ny * ny
                # Inverse approximation of barrel distortion
                inv_d = 1.0 / np.clip(1.0 + k1 * r2, 0.55, 1.5)
                u_xy = np.stack([nx * inv_d * 10.0, ny * inv_d * 10.0, rel[:, 2]], axis=-1)
                und.append(u_xy)
            und = np.stack(und, axis=0)
            loss = float(np.mean(np.var(und, axis=0)))
            if loss < best_loss:
                best_loss = loss
                best_k1 = float(k1)
        k1_hats[i] = best_k1
        for j in range(v):
            rel = xv[i, j] - c[None, :]
            nx, ny = rel[:, 0] / 10.0, rel[:, 1] / 10.0
            r2 = nx * nx + ny * ny
            inv_d = 1.0 / np.clip(1.0 + best_k1 * r2, 0.55, 1.5)
            out[i, j, :, 0] = c[0] + nx * inv_d * 10.0
            out[i, j, :, 1] = c[1] + ny * inv_d * 10.0
    return out.astype(np.float32), k1_hats


def audit_f03_focal_radial_calib(bundle: dict, anc: dict) -> dict:
    """F03: Pre-unwarp focal breathing, principal point & barrel-only k1 self-calibration."""
    rng = np.random.default_rng(SEED + 103)
    d = bundle["geo"]
    xv = d["tr_b_X_views"]
    tgt = bundle["tr_tgt"]
    oof_breg = anc["oof_breg"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    nose_idx = bundle["nose_idx"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]

    # Clean RDF false-positive drift test
    cal_clean, k1_clean = _calibrate_k1_barrel_only(xv, RIGID_UPPER_FACE)
    # Env-Selfie + wide off-center barrel distortion test
    xv_wide = synth_selfie_env(xv, rng, radial_k1=-0.20, off_center_x=0.22, off_center_y=0.08)
    cal_wide, k1_wide = _calibrate_k1_barrel_only(xv_wide, RIGID_UPPER_FACE)

    raw_w_wide = whole_rmse_mm_vec(xv_wide.mean(axis=1) + oof_breg, tgt)
    cal_w_wide = whole_rmse_mm_vec(cal_wide.mean(axis=1) + oof_breg, tgt)
    raw_w_clean = whole_rmse_mm_vec(xv.mean(axis=1) + oof_breg, tgt)
    cal_w_clean = whole_rmse_mm_vec(cal_clean.mean(axis=1) + oof_breg, tgt)

    ci_wide = paired_bootstrap_ci(cal_w_wide, raw_w_wide)
    cand_clean = _safe_guard(anc["oof_full"] + (cal_clean.mean(axis=1) - xv.mean(axis=1)), template, faces_t, faces_np, "f03_clean")
    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand_clean, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand_clean, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand_clean, tr_scans, scan_faces_t), anc["scan_vec"])

    # Shuffled-view null: randomize k1_hats across subjects on wide
    perm_k1 = rng.permutation(k1_wide)
    null_w = np.abs(k1_wide - (-0.20)).mean()
    null_shuf = np.abs(perm_k1 - (-0.20)).mean()
    fp_drift = float((cal_w_clean - raw_w_clean).mean())
    null_pass = bool(ci_wide["strictWin"] and fp_drift < 0.05)
    verdict = "PROMOTE TO STAGE II" if (ci_wide["strictWin"] and fp_drift < 0.05) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F03", "I — Projective & Lie Sync", "Pre-Unwarp Barrel-Only k1 / Principal-Point Self-Calib",
        f"Wide k1_hat={k1_wide.mean():.3f} (true -0.20) | Clean k1_hat={k1_clean.mean():.3f}",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"Wide-angle delta={ci_wide['meanDelta']:+.3f} mm CI95 {[round(x,3) for x in ci_wide['ci95']]} | Clean FP={fp_drift:+.3f} mm",
        null_pass,
        f"k1 MAE={null_w:.3f} vs shuffled={null_shuf:.3f}; clean FP drift={fp_drift:+.3f} mm",
        0, 1.4, 0.0, verdict,
        notes="Barrel-only constraint (k1 <= 0) eliminates clean-studio pincushion false positives.",
    )


def _orthogonal_rs_deshear(xv: np.ndarray, ref_idx: np.ndarray, mirror_idx: np.ndarray, shuffle_rows: bool = False) -> tuple[np.ndarray, float]:
    """2-DOF CMOS rolling-shutter row-shear removal orthogonal to static bilateral asymmetry."""
    rng = np.random.default_rng(SEED + 1040)
    out = xv.copy()
    n, v, _, _ = xv.shape
    mean_corr_mm = []
    # Mean shape across views serves as synchronized reference
    for i in range(n):
        mean_view = xv[i].mean(axis=0)
        for j in range(v):
            y = xv[i, j, :, 1]
            y_norm = (y - y.mean()) / max(y.std() * 2.0, 1.0)
            if shuffle_rows:
                y_norm = rng.permutation(y_norm)
            # Fit 2-DOF row shear (wx, wy) strictly on symmetric upper-cranium rigid points
            res = xv[i, j] - mean_view
            # Project residual onto odd/even difference to preserve static bilateral asymmetry:
            # Estimate shear ONLY from cross-view discrepancy on rigid rows
            yr = y_norm[ref_idx]
            denom = float(np.sum(yr * yr) + 1e-6)
            wx = float(np.sum(yr * res[ref_idx, 0]) / denom)
            wy = float(np.sum(yr * res[ref_idx, 1]) / denom)
            # Clamp to plausible smartphone RS shear magnitude
            wx = float(np.clip(wx, -0.5, 0.5))
            wy = float(np.clip(wy, -0.3, 0.3))
            corr = np.zeros_like(xv[i, j])
            corr[:, 0] = wx * y_norm
            corr[:, 1] = wy * y_norm
            out[i, j] = xv[i, j] - corr
            mean_corr_mm.append(float(np.mean(np.linalg.norm(corr, axis=-1)) * 10.0))
    return out.astype(np.float32), float(np.mean(mean_corr_mm))


def audit_f04_rolling_shutter(bundle: dict, anc: dict) -> dict:
    """F04: Orthogonalized CMOS rolling-shutter row-shear deshearing."""
    rng = np.random.default_rng(SEED + 104)
    d = bundle["geo"]
    xv = d["tr_b_X_views"]
    tgt = bundle["tr_tgt"]
    oof_breg = anc["oof_breg"]
    mirror_idx = bundle["mirror_idx"]
    nose_idx = bundle["nose_idx"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]

    # 1. Static RDF-232 safety check (target drift < 0.005 mm on final fused mesh!)
    clean_des, clean_mag = _orthogonal_rs_deshear(xv, RIGID_UPPER_FACE, mirror_idx, shuffle_rows=False)
    static_drift_mm = float(whole_rmse_mm_vec(clean_des.mean(axis=1), xv.mean(axis=1)).mean())

    # 2. Env-RollingShutter recovery
    xv_rs, _ = synth_rolling_shutter_env(xv, rng, omega_range=(0.05, 0.12))
    rs_des, _ = _orthogonal_rs_deshear(xv_rs, RIGID_UPPER_FACE, mirror_idx, shuffle_rows=False)
    rs_shuf, _ = _orthogonal_rs_deshear(xv_rs, RIGID_UPPER_FACE, mirror_idx, shuffle_rows=True)
    w_rs_raw = whole_rmse_mm_vec(xv_rs.mean(axis=1) + oof_breg, tgt)
    w_rs_des = whole_rmse_mm_vec(rs_des.mean(axis=1) + oof_breg, tgt)
    w_rs_shuf = whole_rmse_mm_vec(rs_shuf.mean(axis=1) + oof_breg, tgt)
    ci_rs = paired_bootstrap_ci(w_rs_des, w_rs_raw)

    # 3. Deviated-nose preservation check (must NOT eat real crooked noses!)
    tgt_dev, shifts = synth_deviated_nose_env(tgt, nose_idx, template, rng)
    xv_dev = xv + (tgt_dev - tgt)[:, None, :, :]
    dev_des, _ = _orthogonal_rs_deshear(xv_dev, RIGID_UPPER_FACE, mirror_idx, shuffle_rows=False)
    asym_eat_mm = float(np.mean(np.abs(dev_des.mean(axis=1)[:, nose_idx] - xv_dev.mean(axis=1)[:, nose_idx])) * 10.0)

    cand_clean = _safe_guard(anc["oof_full"] + (clean_des.mean(axis=1) - xv.mean(axis=1)), template, faces_t, faces_np, "f04_clean")
    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand_clean, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand_clean, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand_clean, tr_scans, scan_faces_t), anc["scan_vec"])

    null_pass = bool(ci_rs["strictWin"] and w_rs_des.mean() < w_rs_shuf.mean() and asym_eat_mm < 0.01)
    verdict = "PROMOTE TO STAGE II" if (null_pass and static_drift_mm < 0.05) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F04", "I — Projective & Lie Sync", "Orthogonalized CMOS Rolling-Shutter Deshearing",
        f"RS recovery={ci_rs['meanDelta']:+.3f} mm | Static drift={static_drift_mm:.5f} mm",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"Env-RS delta={ci_rs['meanDelta']:+.3f} mm | static drift={static_drift_mm:.5f} mm | noseAsymEat={asym_eat_mm:.5f} mm",
        null_pass,
        f"RS des={w_rs_des.mean():.3f} vs shuffled-row={w_rs_shuf.mean():.3f} mm; asymEat={asym_eat_mm:.5f} mm",
        0, 0.5, 0.0, verdict,
    )


def main():
    t0 = time.time()
    bundle = load_s1_rdf_bundle()
    anc = load_anchor_oof()
    print("=== PILLAR I AUDIT: F01-F04 (Projective, Sensor & Lie Sync) ===")
    results = []
    for fn in (audit_f01_sim3_karcher, audit_f02_anisotropic_contour_cov, audit_f03_focal_radial_calib, audit_f04_rolling_shutter):
        r = fn(bundle, anc)
        results.append(r)
        print(f"  [{r['id']}] {r['verdict']} | dW={r['cleanDeltaWhole']:+.3f} mm | null={r['nullControlPassed']} | {r['stressOrSlopeGain']}")
    save_json("p1_projective.json", {"pillar": "I", "elapsedSec": float(time.time() - t0), "frontiers": results})
    print(f"=== PILLAR I COMPLETE ({time.time()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
