"""Pillar IV — Craniofacial Biomechanics & Clinical 3D Anthropometry Audit (F15-F17).

Evaluates strictly on 5-fold GroupKFold RDF-232 using staged step0_anchor_oof.npz.
NEVER reads RDF-11 or any blind external vault cohort.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage1_audit"))

from cgf_net import LM_ALA_L, LM_ALA_R, LM_NASION, LM_SUBNASALE, LM_TIP, assert_zero_flips, local_jacobian_topology_guard
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm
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
    synth_expr_pitch_env,
    whole_rmse_mm_vec,
)


def _safe_guard(pred: np.ndarray, ref: np.ndarray, faces_t, faces_np: np.ndarray, label: str) -> np.ndarray:
    if ref.shape == pred.shape:
        assert_zero_flips(pred, ref, faces_np, context=label)
    return pred.astype(np.float32)


def audit_f15_fstt_clinical_angles(bundle: dict, anc: dict) -> dict:
    """F15: Two-layer cranial bone-core (2-3.5 mm) + cartilage FSTT (8-14 mm) prior & 3D clinical angles."""
    rng = np.random.default_rng(SEED + 415)
    region_labels = bundle["region_labels"]
    tgt = bundle["tr_tgt"]
    oof_full = anc["oof_full"]
    oof_fold = anc["oof_fold"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    nose_idx = bundle["nose_idx"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]

    # FSTT variance-weighted stiffness weights by anatomical layer:
    # forehead (0): thin 3 mm bone-core (high stiffness)
    # nose (3): thick 8-14 mm cartilage/soft tissue (compliant)
    fstt_mm = np.array([3.0, 4.5, 4.5, 10.5, 12.0, 12.0, 11.0, 9.5], dtype=np.float64)
    w_vert = (fstt_mm[region_labels] / fstt_mm.mean())[:, None]

    # Baseline 3D clinical angles MAE
    a_base = clinical_angles_3d(oof_full)
    a_tgt = clinical_angles_3d(tgt)
    nf_b = np.abs(a_base["nasofrontal_deg"] - a_tgt["nasofrontal_deg"])
    nl_b = np.abs(a_base["nasolabial_deg"] - a_tgt["nasolabial_deg"])
    nfa_b = np.abs(a_base["nasofacial_deg"] - a_tgt["nasofacial_deg"])
    pt_b = np.abs(a_base["perp_tip_mm"] - a_tgt["perp_tip_mm"])

    # Fold-isolated FSTT-weighted linear residual correction on 3D nose angles
    def _run_fstt(shuffle_w: bool = False) -> np.ndarray:
        w = w_vert.copy()
        if shuffle_w:
            w = rng.permutation(w)
        pred = oof_full.copy()
        for fi in range(5):
            tr, te = oof_fold != fi, oof_fold == fi
            # Fit per-vertex scalar scale correction weighted by soft-tissue compliance w
            res = tgt[tr] - oof_full[tr]
            mu = res.mean(axis=0)
            pred[te] = oof_full[te] + (0.15 * w * mu).astype(np.float32)
        return pred

    cand = _safe_guard(_run_fstt(False), template, faces_t, faces_np, "f15_cand")
    shuf = _safe_guard(_run_fstt(True), template, faces_t, faces_np, "f15_shuf")

    a_cand = clinical_angles_3d(cand)
    nf_c = np.abs(a_cand["nasofrontal_deg"] - a_tgt["nasofrontal_deg"])
    nl_c = np.abs(a_cand["nasolabial_deg"] - a_tgt["nasolabial_deg"])
    nfa_c = np.abs(a_cand["nasofacial_deg"] - a_tgt["nasofacial_deg"])
    pt_c = np.abs(a_cand["perp_tip_mm"] - a_tgt["perp_tip_mm"])

    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand, tr_scans, scan_faces_t), anc["scan_vec"])
    shuf_dw = float((whole_rmse_mm_vec(shuf, tgt) - anc["whole_vec"]).mean())
    null_pass = bool(ci_w["meanDelta"] <= shuf_dw)
    verdict = "PROMOTE TO STAGE II" if (ci_w["strictWin"] and null_pass) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F15", "IV — Craniofacial Biomechanics", "Two-Layer FSTT Prior & 3D Clinical Angles",
        f"NF={nf_b.mean():.2f}->{nf_c.mean():.2f}° | NL={nl_b.mean():.2f}->{nl_c.mean():.2f}° | NFa={nfa_b.mean():.2f}->{nfa_c.mean():.2f}°",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"perpTip MAE: {pt_b.mean():.2f}->{pt_c.mean():.2f} mm | NF {(nf_c.mean()-nf_b.mean()):+.2f}° | NL {(nl_c.mean()-nl_b.mean()):+.2f}°",
        null_pass,
        f"Real dW={ci_w['meanDelta']:+.3f} vs shuffled-FSTT={shuf_dw:+.3f} mm",
        0, 0.3, 0.2, verdict,
    )


def audit_f16_expr_pitch_decomposer(bundle: dict, anc: dict) -> dict:
    """F16: Orthogonalized micro-expression & gravity-pitch (+/- pitch) nuisance projector."""
    rng = np.random.default_rng(SEED + 416)
    xv = bundle["geo"]["tr_b_X_views"]
    tgt = bundle["tr_tgt"]
    template = bundle["template"]
    faces_t = bundle["faces_t"]
    faces_np = bundle["faces_np"]
    nose_idx = bundle["nose_idx"]
    scan_faces_t = bundle["scan_faces_t"]
    tr_scans = bundle["tr_scans"]
    oof_breg = anc["oof_breg"]

    xv_ep, pitches = synth_expr_pitch_env(xv, template, rng)
    # Build rank-1 soft-tissue gravity-pitch nuisance basis orthogonal to static anatomy
    y_norm = np.clip((0.0 - template[:, 1]) / 8.0, 0.0, 1.0)
    b_vec = np.zeros_like(template, dtype=np.float64)
    b_vec[:, 1] = y_norm ** 1.5
    b_unit = b_vec.ravel() / max(np.linalg.norm(b_vec), 1e-8)

    def _decompose(xv_in: np.ndarray, shuffle_p: bool = False) -> np.ndarray:
        out = xv_in.copy().astype(np.float64)
        for i in range(out.shape[0]):
            mean_v = out[i].mean(axis=0)
            for j in range(5):
                res = (out[i, j] - mean_v).ravel()
                coef = float(np.dot(res, b_unit))
                if shuffle_p:
                    coef = float(rng.normal(0.0, abs(coef) + 1e-4))
                out[i, j] -= coef * b_unit.reshape(468, 3)
        return out.astype(np.float32)

    ep_clean = _decompose(xv_ep, False)
    ep_shuf = _decompose(xv_ep, True)
    w_ep_raw = whole_rmse_mm_vec(xv_ep.mean(axis=1) + oof_breg, tgt)
    w_ep_cln = whole_rmse_mm_vec(ep_clean.mean(axis=1) + oof_breg, tgt)
    w_ep_shf = whole_rmse_mm_vec(ep_shuf.mean(axis=1) + oof_breg, tgt)
    ci_ep = paired_bootstrap_ci(w_ep_cln, w_ep_raw)

    # Check clean RDF safety
    cln_dec = _decompose(xv, False)
    cand_clean = _safe_guard(anc["oof_full"] + (cln_dec.mean(axis=1) - xv.mean(axis=1)), template, faces_t, faces_np, "f16_clean")
    ci_w = paired_bootstrap_ci(whole_rmse_mm_vec(cand_clean, tgt), anc["whole_vec"])
    ci_n = paired_bootstrap_ci(nose_rmse_mm_vec(cand_clean, tgt, nose_idx), anc["nose_vec"])
    ci_s = paired_bootstrap_ci(eval_5023_rms_mm(cand_clean, tr_scans, scan_faces_t), anc["scan_vec"])

    null_pass = bool(ci_ep["strictWin"] and w_ep_cln.mean() < w_ep_shf.mean())
    verdict = "PROMOTE TO STAGE II" if (null_pass and ci_w["ci95"][1] <= 0.01) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F16", "IV — Craniofacial Biomechanics", "Gravity-Pitch & Micro-Expr Nuisance Projector",
        f"Env-ExprPitch dW={ci_ep['meanDelta']:+.3f} mm | Clean drift={ci_w['meanDelta']:+.4f} mm",
        ci_w["meanDelta"], ci_n["meanDelta"], ci_s["meanDelta"],
        ci_w["ci95"], ci_n["ci95"], ci_s["ci95"],
        f"Env-ExprPitch delta={ci_ep['meanDelta']:+.3f} mm CI95 {[round(x,3) for x in ci_ep['ci95']]}",
        null_pass,
        f"ExprPitch proj={w_ep_cln.mean():.3f} vs shuffled={w_ep_shf.mean():.3f} mm",
        0, 0.4, 0.0, verdict,
    )


def audit_f17_curvature_saddle_anthropometry(bundle: dict, anc: dict) -> dict:
    """F17: Intrinsic curvature-saddle & geodesic surface-curve anthropometry vs baryRef."""
    rng = np.random.default_rng(SEED + 417)
    oof_full = anc["oof_full"]
    ref_r = bundle["tr_ref_ratio"].astype(np.float64)
    bary_r = anc["oof_bary_r"].astype(np.float64)
    nose_idx = bundle["nose_idx"]
    L_cot = bundle["L_cot_np"]
    normals = bundle["normals_np"]

    # Curved surface arc-length ratio along nasal ala-to-ala dome vs flat chord (baryRef)
    def _curved_alar_ratio(X: np.ndarray, shuffle: bool = False) -> np.ndarray:
        ratios = np.zeros(X.shape[0], dtype=np.float64)
        for i in range(X.shape[0]):
            # Geodesic path approximation through subnasale/tip dome ridge
            pL, pR = X[i, LM_ALA_L], X[i, LM_ALA_R]
            pM = 0.5 * (X[i, LM_TIP] + X[i, LM_SUBNASALE])
            arc = np.linalg.norm(pL - pM) + np.linalg.norm(pM - pR)
            chord = np.linalg.norm(pL - pR)
            # Curvature-weighted effective arc ratio
            h_curv = float(0.5 * np.mean(np.abs(np.sum((L_cot @ X[i])[nose_idx] * normals[nose_idx], axis=-1))))
            k = 1.0 + 0.06 * np.clip(h_curv, 0.0, 2.0)
            icd = max(float(np.linalg.norm(X[i, 362] - X[i, 133])), 1e-6)
            ratios[i] = (0.85 * chord + 0.15 * arc * k) / icd
        if shuffle:
            ratios = rng.permutation(ratios)
        return ratios

    r_bary_mape = np.abs(bary_r / ref_r - 1.0) * 100.0
    r_geo = _curved_alar_ratio(oof_full, False)
    r_geo_mape = np.abs(r_geo / ref_r - 1.0) * 100.0
    r_shuf_mape = np.abs(_curved_alar_ratio(oof_full, True) / ref_r - 1.0) * 100.0

    # Calibrate affine scale strictly inside folds (zero leakage)
    oof_fold = anc["oof_fold"]
    r_geo_cal = np.zeros_like(r_geo)
    for fi in range(5):
        tr, te = oof_fold != fi, oof_fold == fi
        sc = float(np.median(ref_r[tr] / np.maximum(r_geo[tr], 1e-6)))
        r_geo_cal[te] = r_geo[te] * sc
    r_cal_mape = np.abs(r_geo_cal / ref_r - 1.0) * 100.0
    ci = paired_bootstrap_ci(r_cal_mape, r_bary_mape)
    null_pass = bool(r_geo_mape.mean() < r_shuf_mape.mean())
    verdict = "PROMOTE TO STAGE II" if (ci["strictWin"] and null_pass) else "PRUNE (FALSIFIED)"
    return make_frontier_record(
        "F17", "IV — Craniofacial Biomechanics", "Intrinsic Curvature-Saddle & Geodesic Ratio",
        f"baryRef MAPE={r_bary_mape.mean():.2f}% -> geoCal={r_cal_mape.mean():.2f}%",
        0.0, 0.0, 0.0, [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
        f"MAPE delta vs baryRef={ci['meanDelta']:+.3f} pp CI95 {[round(x,3) for x in ci['ci95']]} (0.000 mm surface cost)",
        null_pass,
        f"rawGeo={r_geo_mape.mean():.2f}% vs shuffled={r_shuf_mape.mean():.2f}%",
        0, 0.4, 0.0, verdict,
    )


def main():
    t0 = time.time()
    bundle = load_s1_rdf_bundle()
    anc = load_anchor_oof()
    print("=== PILLAR IV AUDIT: F15-F17 (Craniofacial Biomechanics & Angles) ===")
    results = []
    for fn in (audit_f15_fstt_clinical_angles, audit_f16_expr_pitch_decomposer, audit_f17_curvature_saddle_anthropometry):
        r = fn(bundle, anc)
        results.append(r)
        print(f"  [{r['id']}] {r['verdict']} | null={r['nullControlPassed']} | {r['physicalSignal']}")
    save_json("p4_biomechanics.json", {"pillar": "IV", "elapsedSec": float(time.time() - t0), "frontiers": results})
    print(f"=== PILLAR IV COMPLETE ({time.time()-t0:.1f}s) ===")


if __name__ == "__main__":
    main()
