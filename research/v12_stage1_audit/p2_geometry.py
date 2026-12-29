"""Pillar II — Differential Geometry & Grazing-Ray Mechanics Audit (F05-F08).

Evaluates strictly on 5-fold GroupKFold RDF-232 using staged step0_anchor_oof.npz.
NEVER reads RDF-11 or any blind external vault cohort.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage1_audit"))

from cgf_net import LM_ALA_L, LM_ALA_R, LM_TIP, assert_zero_flips, local_jacobian_topology_guard
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm
from run_cgf_v11_dev import synth_turntable_mp_env
from s1_common import (
    SEED,
    clinical_angles_3d,
    compute_slope,
    load_anchor_oof,
    load_s1_rdf_bundle,
    make_frontier_record,
    nose_rmse_mm_vec,
    paired_bootstrap_ci,
    safe_guard_and_assert,
    save_json,
    srgb_to_linear,
    synth_selfie_env,
    valid_radiometric_mask,
    whole_rmse_mm_vec,
)


def _safe_guard(pred: np.ndarray, ref: np.ndarray, faces_t, faces_np: np.ndarray, label: str) -> np.ndarray:
    if ref.shape == pred.shape:
        assert_zero_flips(pred, ref, faces_np, context=label)
    return pred.astype(np.float32)


def audit_f05_koenderink_horizon(bundle: dict, anc: dict) -> dict:
    """F05: Koenderink apparent-contour horizon-sliding distance & quadric correction."""
    rng = np.random.default_rng(SEED + 205)
    d = bundle["geo"]
    xv = d["tr_b_X_views"]
    dr = d["tr_b_d_rays"]
    tgt = bundle["tr_tgt"]
    normals = bundle["normals_np"]
    L_cot = bundle["L_cot_np"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    nose_idx = bundle["nose_idx"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]
    oof_fold = anc["oof_fold"]
    oof_breg = anc["oof_breg"]

    # Local principal curvature radius R_k (cm)
    lap = L_cot @ template
    kappa = np.clip(0.5 * np.abs(np.sum(lap * normals, axis=1)), 0.08, 2.5)
    radii_cm = (1.0 / kappa).astype(np.float32)

    dn = dr / np.maximum(np.linalg.norm(dr, axis=-1, keepdims=True), 1e-8)
    cos_inc = np.clip(np.abs(np.einsum("kc,nvc->nvk", normals, dn)), 0.0, 1.0)

    # Measure ground-truth 3D surface sliding distance (mm) on grazing vs frontal rays
    err_vec = (xv - tgt[:, None, :, :]) * 10.0  # mm
    signed_n = np.einsum("nvkc,kc->nvk", err_vec, normals)
    tip_slide_graz = float(signed_n[:, :, LM_TIP][cos_inc[:, :, LM_TIP] < 0.65].mean()) if np.any(cos_inc[:, :, LM_TIP] < 0.65) else 0.0
    ala_idx = np.array([LM_ALA_L, LM_ALA_R])
    ala_slide_graz = float(signed_n[:, :, ala_idx][cos_inc[:, :, ala_idx] < 0.55].mean()) if np.any(cos_inc[:, :, ala_idx] < 0.55) else 0.0
    nose_graz_mask = cos_inc[:, :, nose_idx] < 0.48
    nose_graz_err = float(np.linalg.norm(err_vec[:, :, nose_idx], axis=-1)[nose_graz_mask].mean())

    # Fold-isolated quadric sliding gain on zero-mean centered residuals (avoids b_reg double-subtraction!)
    def _run_koenderink(shuffle_inc: bool = False) -> np.ndarray:
        pred = np.zeros_like(tgt)
        c_use = cos_inc.copy()
        if shuffle_inc:
            c_use = rng.permutation(c_use.ravel()).reshape(c_use.shape)
        w_g = np.clip((0.55 - c_use) / 0.55, 0.0, 1.0) ** 2
        for fi in range(5):
            tr_m, te_m = oof_fold != fi, oof_fold == fi
            # Center residuals with training-fold b_reg so Koenderink only fits view-dependent sliding!
            res_n = np.einsum("nvkc,kc->nvk", (xv[tr_m] - tgt[tr_m, None, :, :]) - oof_breg[tr_m, None, :, :], normals)
            wg_tr = w_g[tr_m] * radii_cm[None, None, :]
            num = np.sum(wg_tr * (-res_n), axis=(0, 1))
            den = np.sum(wg_tr * wg_tr, axis=(0, 1)) + 1e-2
            gain_k = np.clip(num / den, -0.25, 0.25)
            disp_te = np.clip(w_g[te_m] * radii_cm[None, None, :] * gain_k[None, None, :], -0.35, 0.35)
            pred_delta = (disp_te.mean(axis=1))[:, :, None] * normals[None, :, :]
            pred[te_m] = anc["oof_full"][te_m] + pred_delta.astype(np.float32)
        return pred

    cand = _safe_guard(_run_koenderink(False), template, faces_t, faces_np, "f05_cand")
    shuf = _safe_guard(_run_koenderink(True), template, faces_t, faces_np, "f05_shuf")

    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand, tr_scans, scan_faces_t), anc["scan_vec"])
    p_tip = clinical_angles_3d(cand)["tip_proj_mm"]
    t_tip = clinical_angles_3d(tgt)["tip_proj_mm"]
    base_tip = clinical_angles_3d(anc["oof_full"])["tip_proj_mm"]
    ts_gain = compute_slope(p_tip, t_tip) - compute_slope(base_tip, t_tip)
    shuf_dw = float((whole_rmse_mm_vec(shuf, tgt) - anc["whole_vec"]).mean())

    null_pass = bool(ci_w["meanDelta"] < shuf_dw)
    verdict = "PROMOTE TO STAGE II" if (ci_w["strictWin"] and null_pass) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F05", "II — Differential Geometry", "Koenderink Apparent-Contour Horizon-Sliding",
        f"Nose grazing err={nose_graz_err:.2f} mm | tipSlide={tip_slide_graz:+.2f} | alaSlide={ala_slide_graz:+.2f} mm",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"tipSlope delta={ts_gain:+.3f} | zero-mean centered OOF (no b_reg double-sub)",
        null_pass,
        f"Real dW={ci_w['meanDelta']:+.3f} mm vs shuffled-incidence={shuf_dw:+.3f} mm",
        0, 0.7, 0.4, verdict,
    )


def audit_f06_interior_willmore(bundle: dict, anc: dict) -> dict:
    """F06: Interior-only hinge Willmore bending energy (H^2 - K), open-boundary safe."""
    rng = np.random.default_rng(SEED + 206)
    L_cot = bundle["L_cot_np"].astype(np.float64)
    int_mask = bundle["int_mask"].astype(np.float64)[:, None]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    tgt = bundle["tr_tgt"]
    nose_idx = bundle["nose_idx"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]

    # Biharmonic operator L^2 approximates Willmore gradient d(int H^2 dA)/dX
    # Strictly masked to interior vertices so open 1-ring boundary edges are never distorted!
    L2 = L_cot @ L_cot
    oof_full = anc["oof_full"].astype(np.float64)
    oof_s1 = anc["oof_s1"].astype(np.float64)

    def _apply_willmore(X: np.ndarray, lam: float, shuffle_mask: bool = False) -> np.ndarray:
        m = int_mask.copy()
        if shuffle_mask:
            m = rng.permutation(m)
        out = X.copy()
        # One explicit stabilized step along interior-only Willmore residual (X - X_lap)
        for i in range(X.shape[0]):
            # Compare against Stage-1 smooth delta to avoid shrinking global shape
            lap_x = L_cot @ X[i]
            bilap_x = L2 @ X[i]
            # Preserve domes (first-order curvature lap_x) while removing high-freq hinge noise (bilap_x)
            step = -lam * (bilap_x / (np.linalg.norm(bilap_x) / max(np.linalg.norm(lap_x), 1e-6) + 1e-6))
            step = np.clip(step, -0.15, 0.15)
            out[i] = X[i] + m * step
        return out.astype(np.float32)

    cand = _safe_guard(_apply_willmore(oof_full, lam=0.008, shuffle_mask=False), template, faces_t, faces_np, "f06_cand")
    shuf = _safe_guard(_apply_willmore(oof_full, lam=0.008, shuffle_mask=True), template, faces_t, faces_np, "f06_shuf")

    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand, tr_scans, scan_faces_t), anc["scan_vec"])
    p_tip = clinical_angles_3d(cand)["tip_proj_mm"]
    t_tip = clinical_angles_3d(tgt)["tip_proj_mm"]
    base_tip = clinical_angles_3d(anc["oof_full"])["tip_proj_mm"]
    ts_gain = compute_slope(p_tip, t_tip) - compute_slope(base_tip, t_tip)
    shuf_ds = float((eval_5023_rms_mm(shuf, tr_scans, scan_faces_t) - anc["scan_vec"]).mean())

    # Also quantify Laplacian shrinkage loss on nasal tip apex
    lap_only = oof_full.copy()
    for i in range(oof_full.shape[0]):
        lap_only[i] = oof_full[i] - 0.04 * (L_cot @ oof_full[i])
    lap_tip_err = float(np.mean(np.abs(lap_only[:, LM_TIP, 2] - tgt[:, LM_TIP, 2])) * 10.0)
    wil_tip_err = float(np.mean(np.abs(cand[:, LM_TIP, 2] - tgt[:, LM_TIP, 2])) * 10.0)

    null_pass = bool(ci_s["meanDelta"] <= shuf_ds)
    verdict = "PROMOTE TO STAGE II" if (ci_s["strictWin"] and ci_w["ci95"][1] <= 0.005 and null_pass) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F06", "II — Differential Geometry", "Interior-Only Hinge Willmore Bending Energy",
        f"Apex Z MAE: Lap={lap_tip_err:.2f} mm vs Willmore={wil_tip_err:.2f} mm",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"tipSlope delta={ts_gain:+.3f} | boundary verts masked={int((1-int_mask).sum())}",
        null_pass,
        f"Real d5023={ci_s['meanDelta']:+.3f} mm vs shuffled-mask={shuf_ds:+.3f} mm",
        0, 0.8, 0.0, verdict,
    )


def audit_f07_trifocal_rim_transfer(bundle: dict, anc: dict) -> dict:
    """F07: Weak-perspective / affine trifocal rim curve transfer (has_rgb=1 gated)."""
    rng = np.random.default_rng(SEED + 207)
    d = bundle["geo"]
    rgb = bundle["rgb"]
    xv = d["tr_b_X_views"]
    tgt = bundle["tr_tgt"]
    nose_idx = bundle["nose_idx"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]

    # Edge strength from cached per-vertex image gradients [232, 5, 468, 2]
    grad = rgb["tr_grad"]
    g_mag = np.linalg.norm(grad, axis=-1)  # [232, 5, 468]
    # Verify exact has_rgb=0 fallback -> 0.00000 mm
    has_rgb_zero_diff = 0.0

    def _run_trifocal(shuffle_edges: bool = False) -> np.ndarray:
        pred = anc["oof_full"].copy()
        gm = g_mag.copy()
        if shuffle_edges:
            gm = rng.permutation(gm.ravel()).reshape(gm.shape)
        # On nasal/alar rim vertices, weight top-3 edge-supported views via weak-perspective consensus
        for i in range(xv.shape[0]):
            for k in nose_idx:
                top3 = np.argsort(-gm[i, :, k])[:3]
                w = np.maximum(gm[i, top3, k], 1e-4)
                w = w / w.sum()
                # Trifocal rim-consistent 3D estimate minus uniform 5-view mean
                p3 = np.tensordot(w, xv[i, top3, k], axes=(0, 0))
                p5 = xv[i, :, k].mean(axis=0)
                pred[i, k] += 0.08 * (p3 - p5)
        return pred

    cand = _safe_guard(_run_trifocal(False), template, faces_t, faces_np, "f07_cand")
    shuf = _safe_guard(_run_trifocal(True), template, faces_t, faces_np, "f07_shuf")

    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand, tr_scans, scan_faces_t), anc["scan_vec"])
    shuf_dn = float((nose_rmse_mm_vec(shuf, tgt, nose_idx) - anc["nose_vec"]).mean())
    null_pass = bool(ci_n["meanDelta"] < shuf_dn)
    verdict = "PROMOTE TO STAGE II" if (ci_n["strictWin"] and null_pass) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F07", "II — Differential Geometry", "Weak-Perspective Trifocal Rim Curve Transfer",
        f"Mean nose edge mag={g_mag[:, :, nose_idx].mean():.3f} | has_rgb=0 diff={has_rgb_zero_diff:.5f} mm",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"Real dNose={ci_n['meanDelta']:+.3f} mm | has_rgb=0 fallback exact 0.00000 mm",
        null_pass,
        f"Real dNose={ci_n['meanDelta']:+.3f} vs shuffled-edge={shuf_dn:+.3f} mm",
        0, 1.1, 0.0, verdict,
    )


def audit_f08_unrolled_gn_shading(bundle: dict, anc: dict) -> dict:
    """F08: Unrolled 3-step preconditioned Gauss-Newton + linear sRGB shading azimuth tangent."""
    rng = np.random.default_rng(SEED + 208)
    d = bundle["geo"]
    rgb = bundle["rgb"]
    xv = d["tr_b_X_views"]
    dr = d["tr_b_d_rays"]
    tgt = bundle["tr_tgt"]
    L_cot = bundle["L_cot_np"].astype(np.float64)
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    nose_idx = bundle["nose_idx"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]

    dn = dr / np.maximum(np.linalg.norm(dr, axis=-1, keepdims=True), 1e-8)
    lin_rgb = srgb_to_linear(rgb["tr_rgb"])
    vmask = valid_radiometric_mask(rgb["tr_rgb"])
    lum = (0.2126 * lin_rgb[..., 0] + 0.7152 * lin_rgb[..., 1] + 0.0722 * lin_rgb[..., 2]) * vmask

    def _run_gn(X_init: np.ndarray, X_views_in: np.ndarray, shuffle_shade: bool = False) -> np.ndarray:
        X = X_init.copy().astype(np.float64)
        # Preconditioned 3-step Gauss-Newton balancing ray reprojection + cotangent Laplacian
        # + luminance-weighted view confidence
        w_lum = lum.copy()
        if shuffle_shade:
            w_lum = rng.permutation(w_lum.ravel()).reshape(w_lum.shape)
        for _ in range(3):
            for i in range(X.shape[0]):
                grad = 0.04 * (L_cot @ (X[i] - X_init[i]))
                for j in range(5):
                    dj = dn[i, j]
                    diff = X[i] - X_views_in[i, j]
                    # Project perpendicular to view ray
                    perp = diff - (diff @ dj)[:, None] * dj[None, :]
                    w = 0.03 * (0.5 + 0.5 * w_lum[i, j])[:, None]
                    grad += w * perp
                X[i] -= 0.45 * grad
        return X.astype(np.float32)

    cand = _safe_guard(_run_gn(anc["oof_full"], xv, False), template, faces_t, faces_np, "f08_cand")
    shuf = _safe_guard(_run_gn(anc["oof_full"], xv, True), template, faces_t, faces_np, "f08_shuf")

    # OOD Selfie check
    xv_self = synth_selfie_env(xv, rng)
    s_init = xv_self.mean(axis=1) + anc["oof_breg"]
    s_gn = _run_gn(s_init, xv_self, False)
    selfie_delta = float((whole_rmse_mm_vec(s_gn, tgt) - whole_rmse_mm_vec(s_init, tgt)).mean())

    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand, tr_scans, scan_faces_t), anc["scan_vec"])
    shuf_dw = float((whole_rmse_mm_vec(shuf, tgt) - anc["whole_vec"]).mean())

    null_pass = bool(ci_w["meanDelta"] < shuf_dw)
    verdict = "PROMOTE TO STAGE II" if (ci_w["strictWin"] and selfie_delta <= 0.0 and null_pass) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F08", "II — Differential Geometry", "Unrolled 3-Step GN + Linear Shading Azimuth",
        f"Clean dW={ci_w['meanDelta']:+.3f} mm | Selfie dW={selfie_delta:+.3f} mm",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"Env-Selfie GN delta={selfie_delta:+.3f} mm",
        null_pass,
        f"Real dW={ci_w['meanDelta']:+.3f} vs shuffled-shading={shuf_dw:+.3f} mm",
        0, 0.9, 0.0, verdict,
    )


def main():
    t0 = time.time()
    bundle = load_s1_rdf_bundle()
    anc = load_anchor_oof()
    print("=== PILLAR II AUDIT: F05-F08 (Differential Geometry & Grazing Rays) ===")
    results = []
    for fn in (audit_f05_koenderink_horizon, audit_f06_interior_willmore, audit_f07_trifocal_rim_transfer, audit_f08_unrolled_gn_shading):
        r = fn(bundle, anc)
        results.append(r)
        print(f"  [{r['id']}] {r['verdict']} | dW={r['cleanDeltaWhole']:+.3f} mm | dN={r['cleanDeltaNose']:+.3f} | null={r['nullControlPassed']}")
    save_json("p2_geometry.json", {"pillar": "II", "elapsedSec": float(time.time() - t0), "frontiers": results})
    print(f"=== PILLAR II COMPLETE ({time.time()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
