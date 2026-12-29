"""Step 0 (Clean v11.2 5-Fold Anchor) + Track 1 (Koenderink Apparent-Contour Horizon-Sliding Solver).

Runs strictly on local RTX 5050 GPU using subject-disjoint 5-fold GroupKFold (RDF-232).
Blind External Vault (RDF-11, AST-Face, 3dMDLab, Multiface, Pan Shot) stays 100% SEALED.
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

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    BarycentricAnthropometricReadout,
    LtsBest3of5GateV91,
    AsymmetricRayNullspaceGateV11,
    build_v8_gate_zfeat,
    local_jacobian_topology_guard,
    assert_zero_flips,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import DEVICE, whole_rmse_mm
from run_cgf_v10_phase1_v91 import make_group_folds, subset_dict
from run_cgf_v11_dev import (
    build_wild_unwarped,
    stage1_v11_bundle,
    synth_corruption,
    synth_turntable_mp_env,
    train_studio_trunk,
)
from run_cgf_v11_2_dev import enrich_wild_phone_batch, predict_v11_1, train_wild_expert_v11_1
from common_eval import (
    OUT_DIR,
    SEED,
    append_log,
    load_rdf_bundle,
    paired_bootstrap_ci,
    save_json,
    strip_vecs,
    summarize_predictions,
    synth_selfie_env,
)


def estimate_local_curvature_radii(template: np.ndarray, L_cot: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Estimate smooth local principal curvature radius R_k (cm) on template mesh via mean curvature H = 0.5 * ||L*X||."""
    lap = L_cot @ template  # [468, 3]
    mean_curv = 0.5 * np.abs(np.sum(lap * normals, axis=1))  # cm^-1
    # Clamp curvature into physically plausible facial range [0.08, 2.5] cm^-1 -> R in [0.4, 12.5] cm
    kappa = np.clip(mean_curv, 0.08, 2.5)
    return (1.0 / kappa).astype(np.float32)


def measure_apparent_contour_sliding(d_npz, normals_np: np.ndarray, nose_idx: np.ndarray, tau_grazing: float = 0.48) -> dict:
    """Quantify empirical error correlation with |n_k . v_i| and signed radial shift along vertex normals on RDF-232."""
    xv = d_npz["tr_b_X_views"]   # [N, 5, 468, 3]
    dr = d_npz["tr_b_d_rays"]    # [N, 5, 3]
    tgt = d_npz["tr_b_target"]   # [N, 468, 3]
    # Normalize view ray vectors
    dn = dr / np.maximum(np.linalg.norm(dr, axis=-1, keepdims=True), 1e-8)
    # Cosine incidence |n_k . v_i| [N, 5, 468]
    cos_inc = np.abs(np.einsum("kc,nvc->nvk", normals_np, dn))
    err_vec = xv - tgt[:, None, :, :]  # [N, 5, 468, 3]
    err_norm = np.linalg.norm(err_vec, axis=-1) * 10.0  # mm
    # Signed normal error (positive = inflated outward, negative = eroded inward)
    err_signed_n = np.einsum("nvkc,kc->nvk", err_vec, normals_np) * 10.0  # mm

    nose_cos = cos_inc[:, :, nose_idx]
    nose_err = err_norm[:, :, nose_idx]
    nose_sn = err_signed_n[:, :, nose_idx]

    grazing = nose_cos < tau_grazing
    frontal = nose_cos >= 0.75
    return {
        "tauGrazing": float(tau_grazing),
        "noseGrazingFrac": float(grazing.mean()),
        "noseGrazingMeanErrMm": float(nose_err[grazing].mean()),
        "noseFrontalMeanErrMm": float(nose_err[frontal].mean()),
        "noseGrazingSignedNormalMm": float(nose_sn[grazing].mean()),
        "noseFrontalSignedNormalMm": float(nose_sn[frontal].mean()),
        "wholeGrazingMeanErrMm": float(err_norm[cos_inc < tau_grazing].mean()),
        "wholeFrontalMeanErrMm": float(err_norm[cos_inc >= 0.75].mean()),
        "wholeGrazingSignedNormalMm": float(err_signed_n[cos_inc < tau_grazing].mean()),
        "wholeFrontalSignedNormalMm": float(err_signed_n[cos_inc >= 0.75].mean()),
        "corrCosVsNoseErr": float(np.corrcoef(nose_cos.ravel(), nose_err.ravel())[0, 1]),
    }


def apply_koenderink_horizon_correction(
    bdict: dict,
    normals_np: np.ndarray,
    radii_cm: np.ndarray,
    gain_normal: np.ndarray,
    tau_grazing: float = 0.55,
    max_shift_cm: float = 0.45,
) -> dict:
    """Differentiable local quadric tangent-plane envelope offset on grazing vertices (|n.v| < tau_grazing).

    delta_d_slide(R_k, theta_i) = -gain_k * R_k * (1 - cos_i)^2 * n_k
    where sign/magnitude are fit STRICTLY on the training fold against ground-truth target residuals.
    """
    out = {k: v.copy() for k, v in bdict.items()}
    xv = out["X_views"]  # [N, 5, 468, 3]
    dr = out["d_rays"]   # [N, 5, 3]
    dn = dr / np.maximum(np.linalg.norm(dr, axis=-1, keepdims=True), 1e-8)
    cos_inc = np.clip(np.abs(np.einsum("kc,nvc->nvk", normals_np, dn)), 0.0, 1.0)  # [N, 5, 468]
    # Smooth grazing gate: 0 when |n.v| >= tau_grazing, ramps quadratically to 1 as |n.v| -> 0
    w_g = np.clip((tau_grazing - cos_inc) / max(tau_grazing, 1e-4), 0.0, 1.0) ** 2
    # Local quadric sliding displacement magnitude along vertex normal
    mag = np.clip(w_g * radii_cm[None, None, :] * gain_normal[None, None, :], -max_shift_cm, max_shift_cm)
    xv_corr = xv + mag[:, :, :, None] * normals_np[None, None, :, :]
    out["X_views"] = xv_corr.astype(np.float32)
    out["m_full"] = xv_corr.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(xv_corr.shape[1]):
        ml[:, j] = xv_corr[:, [m for m in range(xv_corr.shape[1]) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def fit_koenderink_gains_fold(btr: dict, normals_np: np.ndarray, radii_cm: np.ndarray, region_labels: np.ndarray, tau_grazing: float = 0.55) -> np.ndarray:
    """Fit 1 scalar Koenderink horizon-sliding gain per anatomical region (8 scalars total) strictly on train fold."""
    xv = btr["X_views"]
    dr = btr["d_rays"]
    tgt = btr["target"]
    dn = dr / np.maximum(np.linalg.norm(dr, axis=-1, keepdims=True), 1e-8)
    cos_inc = np.clip(np.abs(np.einsum("kc,nvc->nvk", normals_np, dn)), 0.0, 1.0)
    w_g = np.clip((tau_grazing - cos_inc) / max(tau_grazing, 1e-4), 0.0, 1.0) ** 2
    feat = w_g * radii_cm[None, None, :]  # [N, 5, 468]
    # Desired shift along normal: (tgt - xv) . n_k
    des = np.einsum("nvkc,kc->nvk", tgt[:, None, :, :] - xv, normals_np)
    gain_r = np.zeros(8, dtype=np.float32)
    for r in range(8):
        mask = region_labels == r
        f = feat[:, :, mask].ravel()
        y = des[:, :, mask].ravel()
        denom = float(np.dot(f, f)) + 1.0  # ridge damping
        gain_r[r] = float(np.clip(np.dot(f, y) / denom, -0.35, 0.35))
    return gain_r[region_labels]


def main():
    t0 = time.time()
    print(f"=== STEP 0 + TRACK 1: ANCHOR v11.2 & KOENDERINK HORIZON SOLVER (device={DEVICE}) ===")
    B = load_rdf_bundle()
    d = B["d"]
    n_tr = len(B["tr_sids"])
    folds = make_group_folds(B["tr_sids"], n_splits=5, seed=SEED)
    rng = np.random.default_rng(SEED)

    # 1. Empirical Koenderink Apparent-Contour Sliding Residual Diagnostic
    slide_diag = measure_apparent_contour_sliding(d, B["normals_np"], B["nose_idx"], tau_grazing=0.48)
    print("  [Koenderink Diagnostic]", slide_diag)
    radii_cm = estimate_local_curvature_radii(B["template"], B["L_cot_np"], B["normals_np"])

    oof_anchor = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_anchor_s1 = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_t1_s1 = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_t1_full = np.zeros((n_tr, 468, 3), dtype=np.float32)
    tt_anc_s1, tt_anc_full, tt_t1_s1, tt_t1_full = [], [], [], []
    sf_anc_full, sf_t1_full = [], []
    gain_log = []
    flips_anc = 0
    flips_t1 = 0

    # Save per-fold predictions + models info for fast downstream tracks
    oof_bary_ref = np.zeros(n_tr, dtype=np.float32)
    oof_bary_t1 = np.zeros(n_tr, dtype=np.float32)
    oof_t1_stage2_cm = np.zeros((n_tr, 5), dtype=bool)
    oof_anc_stage2_cm = np.zeros((n_tr, 5), dtype=bool)
    # Also save anchor raw bundle arrays needed by Track 2 & 3
    oof_anc_ag = np.zeros(n_tr, dtype=np.float32)
    oof_anc_as = np.zeros(n_tr, dtype=np.float32)

    for fi, (tr_idx, te_idx) in enumerate(folds):
        tr_set = set(B["tr_sids"][tr_idx].tolist())
        te_set = set(B["tr_sids"][te_idx].tolist())
        w_tr_i = np.flatnonzero(np.isin(B["wd"]["w_sids"], list(tr_set)))
        c_mask = np.isin(d["tr_c_subject"], list(tr_set))

        btr = subset_dict(d, "tr_b_", tr_idx)
        bte = subset_dict(d, "tr_b_", te_idx)
        bw_tr = enrich_wild_phone_batch(build_wild_unwarped(B["wd"], w_tr_i, RIGID_UPPER_FACE), rng)
        btr_tt = synth_turntable_mp_env(btr, rng)
        bte_tt = synth_turntable_mp_env(bte, rng)
        bte_sf = synth_selfie_env(bte, rng)
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

        # ---- ANCHOR: CGF-v11.2 (clean baseline) ----
        enc, fus = train_stage1_v8_vrex(
            btr, ctr, B["L_cot_t"], B["normals_t"], B["alpha_t"], B["rigid_t"],
            B["region_indices"], B["region_idx_t"], lambda_vrex=0.25,
            phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate = LtsBest3of5GateV91().fit(btr["X_views"], B["L_cot_t"], B["rigid_t"], clean_keep_q=0.996)
        ref, _ = train_studio_trunk(
            enc, fus, gate, btr, B["tr_scans"][tr_idx], B["scan_faces_t"], B["L_cot_t"], B["normals_t"],
            B["ridge_mask"], B["H_sr"], B["S_ala"], B["S_tip"], B["faces_t"], B["edges_t"],
            B["alpha_t"], B["rigid_t"], seed=SEED + fi,
        )
        expert, _, st_r, st_t, st_w = train_wild_expert_v11_1(
            enc, fus, gate, ref, btr, btr_tt, bw_tr, B["alpha_t"], B["L_cot_t"], B["rigid_t"], seed=SEED + fi
        )
        zf_r = build_v8_gate_zfeat(st_r[3], st_r[6], st_r[7], st_r[8], ref.p_mean, ref.p_std, st_r[4]).cpu().numpy()
        zf_t = build_v8_gate_zfeat(st_t[3], st_t[6], st_t[7], st_t[8], ref.p_mean, ref.p_std, st_t[4]).cpu().numpy()
        rg = AsymmetricRayNullspaceGateV11().fit_v11(
            st_r[6].cpu().numpy(), zf_r, st_r[9].cpu().numpy(),
            st_r[7].cpu().numpy(), st_w[7].cpu().numpy(), st_r[8].cpu().numpy(),
            (zf_t, st_t[7].cpu().numpy(), st_t[8].cpu().numpy(), st_t[9].cpu().numpy()),
        )

        p_anc, xs1_anc, fl_a, as_a, ag_a, _, _, cm_a = predict_v11_1(
            enc, fus, gate, rg, ref, expert, bte, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf"
        )
        oof_anchor[te_idx] = p_anc
        oof_anchor_s1[te_idx] = xs1_anc
        oof_anc_as[te_idx] = as_a
        oof_anc_ag[te_idx] = ag_a
        oof_anc_stage2_cm[te_idx] = cm_a
        flips_anc += fl_a

        ro_bary = BarycentricAnthropometricReadout().fit(btr["target"], btr["ref_ratio"], B["template"], B["faces_np"])
        oof_bary_ref[te_idx] = ro_bary.predict_ratios(p_anc)

        p_tt_a, s1_tt_a, fl_tta, *_ = predict_v11_1(
            enc, fus, gate, rg, ref, expert, bte_tt, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "canonical"
        )
        p_sf_a, _, fl_sfa, *_ = predict_v11_1(
            enc, fus, gate, rg, ref, expert, bte_sf, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "canonical"
        )
        flips_anc += fl_tta + fl_sfa
        tt_anc_full.extend([whole_rmse_mm(p_tt_a[j], bte["target"][j]) for j in range(len(te_idx))])
        tt_anc_s1.extend([whole_rmse_mm(s1_tt_a[j], bte["target"][j]) for j in range(len(te_idx))])
        sf_anc_full.extend([whole_rmse_mm(p_sf_a[j], bte["target"][j]) for j in range(len(te_idx))])

        # ---- TRACK 1: Koenderink Grazing-Ray Horizon-Sliding Correction (fit strictly on train fold) ----
        gain_k = fit_koenderink_gains_fold(btr, B["normals_np"], radii_cm, B["region_labels"], tau_grazing=0.55)
        gain_log.append([float(gain_k[B["region_indices"][r][0]]) for r in range(8)])

        btr_k = apply_koenderink_horizon_correction(btr, B["normals_np"], radii_cm, gain_k, tau_grazing=0.55)
        bte_k = apply_koenderink_horizon_correction(bte, B["normals_np"], radii_cm, gain_k, tau_grazing=0.55)
        bte_tt_k = apply_koenderink_horizon_correction(bte_tt, B["normals_np"], radii_cm, gain_k, tau_grazing=0.55)
        bte_sf_k = apply_koenderink_horizon_correction(bte_sf, B["normals_np"], radii_cm, gain_k, tau_grazing=0.55)
        btr_tt_k = apply_koenderink_horizon_correction(btr_tt, B["normals_np"], radii_cm, gain_k, tau_grazing=0.55)
        bw_tr_k = apply_koenderink_horizon_correction(bw_tr, B["normals_np"], radii_cm, gain_k, tau_grazing=0.55)

        enc_k, fus_k = train_stage1_v8_vrex(
            btr_k, ctr, B["L_cot_t"], B["normals_t"], B["alpha_t"], B["rigid_t"],
            B["region_indices"], B["region_idx_t"], lambda_vrex=0.25,
            phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate_k = LtsBest3of5GateV91().fit(btr_k["X_views"], B["L_cot_t"], B["rigid_t"], clean_keep_q=0.996)
        ref_k, _ = train_studio_trunk(
            enc_k, fus_k, gate_k, btr_k, B["tr_scans"][tr_idx], B["scan_faces_t"], B["L_cot_t"], B["normals_t"],
            B["ridge_mask"], B["H_sr"], B["S_ala"], B["S_tip"], B["faces_t"], B["edges_t"],
            B["alpha_t"], B["rigid_t"], seed=SEED + fi,
        )
        exp_k, _, str_k, stt_k, stw_k = train_wild_expert_v11_1(
            enc_k, fus_k, gate_k, ref_k, btr_k, btr_tt_k, bw_tr_k, B["alpha_t"], B["L_cot_t"], B["rigid_t"], seed=SEED + fi
        )
        zfr_k = build_v8_gate_zfeat(str_k[3], str_k[6], str_k[7], str_k[8], ref_k.p_mean, ref_k.p_std, str_k[4]).cpu().numpy()
        zft_k = build_v8_gate_zfeat(stt_k[3], stt_k[6], stt_k[7], stt_k[8], ref_k.p_mean, ref_k.p_std, stt_k[4]).cpu().numpy()
        rg_k = AsymmetricRayNullspaceGateV11().fit_v11(
            str_k[6].cpu().numpy(), zfr_k, str_k[9].cpu().numpy(),
            str_k[7].cpu().numpy(), stw_k[7].cpu().numpy(), str_k[8].cpu().numpy(),
            (zft_k, stt_k[7].cpu().numpy(), stt_k[8].cpu().numpy(), stt_k[9].cpu().numpy()),
        )

        p_t1, s1_t1, fl_k, _, _, _, _, cm_k = predict_v11_1(
            enc_k, fus_k, gate_k, rg_k, ref_k, exp_k, bte_k, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf"
        )
        oof_t1_full[te_idx] = p_t1
        oof_t1_s1[te_idx] = s1_t1
        oof_t1_stage2_cm[te_idx] = cm_k
        oof_bary_t1[te_idx] = ro_bary.predict_ratios(p_t1)
        flips_t1 += fl_k

        p_tt_k, s1_tt_k, fl_ttk, *_ = predict_v11_1(
            enc_k, fus_k, gate_k, rg_k, ref_k, exp_k, bte_tt_k, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "canonical"
        )
        p_sf_k, _, fl_sfk, *_ = predict_v11_1(
            enc_k, fus_k, gate_k, rg_k, ref_k, exp_k, bte_sf_k, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "canonical"
        )
        flips_t1 += fl_ttk + fl_sfk
        tt_t1_full.extend([whole_rmse_mm(p_tt_k[j], bte["target"][j]) for j in range(len(te_idx))])
        tt_t1_s1.extend([whole_rmse_mm(s1_tt_k[j], bte["target"][j]) for j in range(len(te_idx))])
        sf_t1_full.extend([whole_rmse_mm(p_sf_k[j], bte["target"][j]) for j in range(len(te_idx))])

        print(f"  Fold {fi+1}/5 | anc_whole={np.mean([whole_rmse_mm(p_anc[j], bte['target'][j]) for j in range(len(te_idx))]):.3f} "
              f"t1_whole={np.mean([whole_rmse_mm(p_t1[j], bte['target'][j]) for j in range(len(te_idx))]):.3f} | "
              f"nose_gain={gain_k[B['nose_idx'][0]]:+.3f}")

    # Save anchor & Track 1 OOF arrays for downstream tracks
    np.savez_compressed(
        OUT_DIR / "anchor_and_t1_oof.npz",
        oof_anchor=oof_anchor,
        oof_anchor_s1=oof_anchor_s1,
        oof_anc_as=oof_anc_as,
        oof_anc_ag=oof_anc_ag,
        oof_anc_cm=oof_anc_stage2_cm,
        oof_t1_full=oof_t1_full,
        oof_t1_s1=oof_t1_s1,
        oof_t1_cm=oof_t1_stage2_cm,
    )

    m_anc = summarize_predictions(oof_anchor, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    m_anc["baryRefMape"] = float(np.mean(np.abs(oof_bary_ref / B["tr_ref_ratio"] - 1.0) * 100.0))
    m_t1 = summarize_predictions(oof_t1_full, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    m_t1["baryRefMape"] = float(np.mean(np.abs(oof_bary_t1 / B["tr_ref_ratio"] - 1.0) * 100.0))
    m_anc_s1 = summarize_predictions(oof_anchor_s1, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    m_t1_s1 = summarize_predictions(oof_t1_s1, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])

    ci_whole = paired_bootstrap_ci(m_t1["wholeVec"], m_anc["wholeVec"])
    ci_nose = paired_bootstrap_ci(m_t1["noseVec"], m_anc["noseVec"])
    ci_scan = paired_bootstrap_ci(m_t1["scanVec"], m_anc["scanVec"])
    ci_s1_whole = paired_bootstrap_ci(m_t1_s1["wholeVec"], m_anc_s1["wholeVec"])
    ci_tt = paired_bootstrap_ci(np.array(tt_t1_full), np.array(tt_anc_full))
    ci_sf = paired_bootstrap_ci(np.array(sf_t1_full), np.array(sf_anc_full))

    promoted = bool(ci_whole["strictWin"] or (ci_nose["strictWin"] and not ci_whole["strictLoss"])) and (not ci_tt["strictLoss"]) and (not ci_sf["strictLoss"]) and flips_t1 == 0
    payload = {
        "track": "Step 0 (v11.2 Anchor) + Track 1 (Koenderink Horizon-Sliding Solver)",
        "elapsedSec": round(time.time() - t0, 2),
        "device": str(DEVICE),
        "koenderinkDiagnostic": slide_diag,
        "regionGainsMean": np.mean(gain_log, axis=0).tolist(),
        "anchor_v11_2": {**strip_vecs(m_anc), "stage1WholeMm": m_anc_s1["wholeMm"], "stage1NoseMm": m_anc_s1["noseMm"], "envTurntableMm": float(np.mean(tt_anc_full)), "envTurntableS1Mm": float(np.mean(tt_anc_s1)), "envSelfieMm": float(np.mean(sf_anc_full)), "flips": int(flips_anc)},
        "track1_koenderink": {**strip_vecs(m_t1), "stage1WholeMm": m_t1_s1["wholeMm"], "stage1NoseMm": m_t1_s1["noseMm"], "envTurntableMm": float(np.mean(tt_t1_full)), "envTurntableS1Mm": float(np.mean(tt_t1_s1)), "envSelfieMm": float(np.mean(sf_t1_full)), "flips": int(flips_t1)},
        "pairedBootstrap10k": {
            "wholeMm": ci_whole, "noseMm": ci_nose, "scan5023Mm": ci_scan,
            "stage1WholeMm": ci_s1_whole, "envTurntableMm": ci_tt, "envSelfieMm": ci_sf,
        },
        "promoted": promoted,
    }
    save_json("track1_koenderink.json", payload)

    print(f"\n=== STEP 0 + TRACK 1 DONE ({payload['elapsedSec']:.1f}s) | PROMOTED={promoted} ===")
    print(f"  Anchor v11.2 : whole={m_anc['wholeMm']:.3f} | nose={m_anc['noseMm']:.3f} | 5023={m_anc['scan5023Mm']:.3f} | tipSl={m_anc['tipSlope']:.3f} | alarSl={m_anc['alarSlope']:.3f} | flips={flips_anc}")
    print(f"  Track 1 Koen.: whole={m_t1['wholeMm']:.3f} ({ci_whole['meanDelta']:+.3f} CI95={ci_whole['ci95']}) | nose={m_t1['noseMm']:.3f} ({ci_nose['meanDelta']:+.3f} CI95={ci_nose['ci95']}) | 5023={m_t1['scan5023Mm']:.3f} | tipSl={m_t1['tipSlope']:.3f} | alarSl={m_t1['alarSlope']:.3f} | flips={flips_t1}")
    print(f"  Stage 1      : anc={m_anc_s1['wholeMm']:.3f} -> t1={m_t1_s1['wholeMm']:.3f} ({ci_s1_whole['meanDelta']:+.3f} CI95={ci_s1_whole['ci95']})")
    print(f"  OOD Envs     : Turntable {np.mean(tt_anc_full):.3f}->{np.mean(tt_t1_full):.3f} | Selfie {np.mean(sf_anc_full):.3f}->{np.mean(sf_t1_full):.3f}")

    append_log(f"""#### Step 0 (Clean v11.2 Anchor) + Track 1 (Koenderink Horizon-Sliding Solver)
- **Device:** `{DEVICE}` | **Runtime:** `{payload['elapsedSec']:.1f}s` | **Flips:** Anchor=`{flips_anc}`, Track1=`{flips_t1}`
- **Koenderink Sliding Diagnostic (`tau=0.48`):**
  - Nose grazing (`|n·v|<0.48`, `{slide_diag['noseGrazingFrac']*100:.1f}%` of rays): mean err **`{slide_diag['noseGrazingMeanErrMm']:.2f} mm`**, signed normal **`{slide_diag['noseGrazingSignedNormalMm']:+.2f} mm`**
  - Nose frontal (`|n·v|≥0.75`): mean err **`{slide_diag['noseFrontalMeanErrMm']:.2f} mm`**, signed normal **`{slide_diag['noseFrontalSignedNormalMm']:+.2f} mm`**
  - Correlation `corr(|n·v|, noseErr)`: **`{slide_diag['corrCosVsNoseErr']:+.3f}`**
- **5-Fold `RDF-232` CV Comparison:**

| Model | Whole (mm) | Nose (mm) | 5,023 RMS (mm) | `refRatio` % | `baryRef` % | `tgtRatio` % | `tipSlope` | `alarSlope` | `Env-TT` (mm) | `Env-Selfie` (mm) | Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anchor `CGF-v11.2` | {m_anc['wholeMm']:.3f} | {m_anc['noseMm']:.3f} | {m_anc['scan5023Mm']:.3f} | {m_anc['refRatioMape']:.2f} | {m_anc['baryRefMape']:.2f} | {m_anc['tgtRatioMape']:.2f} | {m_anc['tipSlope']:.3f} | {m_anc['alarSlope']:.3f} | {np.mean(tt_anc_full):.3f} | {np.mean(sf_anc_full):.3f} | {flips_anc} |
| Track 1 Koenderink | {m_t1['wholeMm']:.3f} | {m_t1['noseMm']:.3f} | {m_t1['scan5023Mm']:.3f} | {m_t1['refRatioMape']:.2f} | {m_t1['baryRefMape']:.2f} | {m_t1['tgtRatioMape']:.2f} | {m_t1['tipSlope']:.3f} | {m_t1['alarSlope']:.3f} | {np.mean(tt_t1_full):.3f} | {np.mean(sf_t1_full):.3f} | {flips_t1} |

- **10k Paired Bootstrap (Track 1 − Anchor):** whole `{ci_whole['meanDelta']:+.3f}` CI95 `[{ci_whole['ci95'][0]:+.3f}, {ci_whole['ci95'][1]:+.3f}]` | nose `{ci_nose['meanDelta']:+.3f}` CI95 `[{ci_nose['ci95'][0]:+.3f}, {ci_nose['ci95'][1]:+.3f}]` | 5023 `{ci_scan['meanDelta']:+.3f}` CI95 `[{ci_scan['ci95'][0]:+.3f}, {ci_scan['ci95'][1]:+.3f}]` | Stage1 whole `{ci_s1_whole['meanDelta']:+.3f}` CI95 `[{ci_s1_whole['ci95'][0]:+.3f}, {ci_s1_whole['ci95'][1]:+.3f}]` | **Promoted:** `{promoted}`
""")


if __name__ == "__main__":
    main()
