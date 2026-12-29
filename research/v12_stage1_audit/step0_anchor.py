"""Step 0: Clean Reference Anchor (Anchor-v11-Clean) on 5-fold GroupKFold RDF-232.

Fixes the two known v11 couplings:
  1. u_eff = alpha_gauge + (1 - alpha_gauge) * u_cone
  2. Zero direct-vertex normal noise (0.000 mm surface perturbation)
Saves OOF tensors to artifacts/v12_stage1_audit/step0_anchor_oof.npz and stages
a copy to /content/drive/MyDrive/face-studio-colab/staged/agent1_s1_anchor_oof.npz
so Pillars I-V load it directly on Colab Pro L4 without retraining.
"""
from __future__ import annotations

import itertools
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage1_audit"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE
from cgf_net import (
    AsymmetricRayNullspaceGateV11,
    BarycentricAnthropometricReadout,
    LtsBest3of5GateV91,
    assert_zero_flips,
    build_v8_gate_zfeat,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import mesh_ratio
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, make_group_folds, subset_dict
from run_cgf_v11_dev import (
    build_wild_unwarped,
    synth_turntable_mp_env,
    train_studio_trunk,
)
from run_cgf_v11_2_dev import enrich_wild_phone_batch, predict_v11_1, train_wild_expert_v11_1
from s1_common import (
    OUT_DIR,
    SEED,
    _kabsch_sim3,
    clinical_angles_3d,
    compute_slope,
    load_s1_rdf_bundle,
    nasal_asymmetry_metrics,
    nose_rmse_mm_vec,
    save_json,
    whole_rmse_mm_vec,
)


def measure_view0_perm_std_mm(X_views: np.ndarray, ref_idx: np.ndarray, max_subjects: int = 20) -> float:
    """Measure 5! = 120 view-permutation std (mm) when aligning views to view 0 (current anchor)."""
    rng = np.random.default_rng(SEED)
    n = min(max_subjects, X_views.shape[0])
    sids = rng.choice(X_views.shape[0], size=n, replace=False)
    stds = []
    for si in sids:
        xv = X_views[si].astype(np.float64)
        means = []
        for perm in itertools.permutations(range(5)):
            pv = xv[list(perm)]
            ref = pv[0, ref_idx]
            aligned = [pv[0]]
            for j in range(1, 5):
                s, R, t = _kabsch_sim3(pv[j, ref_idx], ref)
                aligned.append(s * (pv[j] @ R.T) + t)
            means.append(np.mean(aligned, axis=0))
        means = np.stack(means, axis=0)
        stds.append(float(np.sqrt(np.mean(np.var(means, axis=0))) * 10.0))
    return float(np.mean(stds))


def main():
    t0 = time.time()
    B = load_s1_rdf_bundle()
    dev = B["device"]
    d = B["geo"]
    wd = B["wd"]
    tr_sids = B["tr_sids"]
    tr_tgt = B["tr_tgt"]
    tr_ref_ratio = B["tr_ref_ratio"]
    nose_idx = B["nose_idx"]
    faces_np = B["faces_np"]
    scan_faces_t = B["scan_faces_t"]
    tr_scans = B["tr_scans"]

    print(f"=== STEP 0: ANCHOR-v11-CLEAN (5-fold GroupKFold RDF-232, device={dev}) ===")
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)
    n_tr = len(tr_sids)

    oof_s1 = np.zeros_like(tr_tgt)
    oof_full = np.zeros_like(tr_tgt)
    oof_breg = np.zeros_like(tr_tgt)
    oof_an = np.zeros(n_tr, dtype=np.float32)
    oof_ag = np.zeros(n_tr, dtype=np.float32)
    oof_gw = np.zeros(n_tr, dtype=np.float32)
    oof_bary_r = np.zeros(n_tr, dtype=np.float64)
    oof_fold = np.zeros(n_tr, dtype=np.int64)
    total_flips = 0

    for fi, (tr_idx, te_idx) in enumerate(folds):
        ft0 = time.time()
        rng = np.random.default_rng(SEED + fi * 17)
        tr_set = set(tr_sids[tr_idx].tolist())
        w_tr_i = np.flatnonzero(np.isin(wd["w_sids"], list(tr_set)))
        c_mask = np.isin(d["tr_c_subject"], list(tr_set))

        btr = subset_dict(d, "tr_b_", tr_idx)
        bte = subset_dict(d, "tr_b_", te_idx)
        bw_tr = enrich_wild_phone_batch(build_wild_unwarped(wd, w_tr_i, RIGID_UPPER_FACE), rng)
        btr_tt = synth_turntable_mp_env(btr, rng)
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

        enc, fus = train_stage1_v8_vrex(
            btr, ctr, B["L_cot_t"], B["normals_t"], B["alpha_t"], B["rigid_t"],
            B["region_indices"], B["region_idx_t"], lambda_vrex=0.25,
            phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate = LtsBest3of5GateV91().fit(btr["X_views"], B["L_cot_t"], B["rigid_t"], clean_keep_q=0.996)
        ref, _ = train_studio_trunk(
            enc, fus, gate, btr, tr_scans[tr_idx], scan_faces_t, B["L_cot_t"], B["normals_t"],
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

        # Training-fold mean registration offset b_reg (zero leakage)
        _, xs1_tr, _, _, _, _, _, _ = predict_v11_1(
            enc, fus, gate, rg, ref, expert, btr, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf"
        )
        b_reg_f = (btr["target"] - xs1_tr).mean(axis=0).astype(np.float32)

        p_anc, xs1_anc, fl_a, as_a, ag_a, gw_a, _, _ = predict_v11_1(
            enc, fus, gate, rg, ref, expert, bte, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf"
        )
        assert_zero_flips(p_anc, xs1_anc, faces_np, context=f"step0_fold{fi}")
        total_flips += int(fl_a)

        ro_bary = BarycentricAnthropometricReadout().fit(btr["target"], btr["ref_ratio"], B["template"], faces_np)
        oof_s1[te_idx] = xs1_anc
        oof_full[te_idx] = p_anc
        oof_breg[te_idx] = b_reg_f
        oof_an[te_idx] = as_a
        oof_ag[te_idx] = ag_a
        oof_gw[te_idx] = gw_a if np.ndim(gw_a) > 0 else float(gw_a)
        oof_bary_r[te_idx] = ro_bary.predict_ratios(p_anc)
        oof_fold[te_idx] = fi

        fw = float(whole_rmse_mm_vec(p_anc, bte["target"]).mean())
        fn = float(nose_rmse_mm_vec(p_anc, bte["target"], nose_idx).mean())
        print(f"  fold {fi}: whole={fw:.3f} mm | nose={fn:.3f} mm | ag={np.mean(ag_a):.3f} | as={np.mean(as_a):.3f} | dt={time.time()-ft0:.1f}s")

    # Compute comprehensive Anchor-v11-Clean metrics
    w_vec = whole_rmse_mm_vec(oof_full, tr_tgt)
    n_vec = nose_rmse_mm_vec(oof_full, tr_tgt, nose_idx)
    s_vec = eval_5023_rms_mm(oof_full, tr_scans, scan_faces_t)
    pred_r = np.array([mesh_ratio(oof_full[i]) for i in range(n_tr)], dtype=np.float64)
    tgt_r = np.array([mesh_ratio(tr_tgt[i]) for i in range(n_tr)], dtype=np.float64)
    ref_mape = float(np.mean(np.abs(pred_r / tr_ref_ratio - 1.0) * 100.0))
    tgt_mape = float(np.mean(np.abs(pred_r / tgt_r - 1.0) * 100.0))
    bary_mape = float(np.mean(np.abs(oof_bary_r / tr_ref_ratio - 1.0) * 100.0))

    p_ang = clinical_angles_3d(oof_full)
    t_ang = clinical_angles_3d(tr_tgt)
    p_asym = nasal_asymmetry_metrics(oof_full)
    t_asym = nasal_asymmetry_metrics(tr_tgt)

    perm_std_mm = measure_view0_perm_std_mm(d["tr_b_X_views"], RIGID_UPPER_FACE, max_subjects=20)
    assert_zero_flips(oof_full, oof_s1, faces_np, context="step0_oof_full")

    summary = {
        "anchorName": "Anchor-v11-Clean",
        "device": str(dev),
        "nSubjects": int(n_tr),
        "folds": 5,
        "seed": SEED,
        "elapsedSec": float(time.time() - t0),
        "flips": int(total_flips),
        "stage1WholeMm": float(whole_rmse_mm_vec(oof_s1, tr_tgt).mean()),
        "stage1NoseMm": float(nose_rmse_mm_vec(oof_s1, tr_tgt, nose_idx).mean()),
        "wholeMm": float(w_vec.mean()),
        "noseMm": float(n_vec.mean()),
        "scan5023Mm": float(s_vec.mean()),
        "refRatioMape": ref_mape,
        "baryRefMape": bary_mape,
        "tgtRatioMape": tgt_mape,
        "tipSlope": compute_slope(p_ang["tip_proj_mm"], t_ang["tip_proj_mm"]),
        "alarSlope": compute_slope(p_ang["alar_w_mm"], t_ang["alar_w_mm"]),
        "perpTipSlope": compute_slope(p_ang["perp_tip_mm"], t_ang["perp_tip_mm"]),
        "perpTipMaeMm": float(np.mean(np.abs(p_ang["perp_tip_mm"] - t_ang["perp_tip_mm"]))),
        "clinicalAngles": {
            "nasofrontalMaeDeg": float(np.mean(np.abs(p_ang["nasofrontal_deg"] - t_ang["nasofrontal_deg"]))),
            "nasolabialMaeDeg": float(np.mean(np.abs(p_ang["nasolabial_deg"] - t_ang["nasolabial_deg"]))),
            "nasofacialMaeDeg": float(np.mean(np.abs(p_ang["nasofacial_deg"] - t_ang["nasofacial_deg"]))),
            "dorsalLinearityMaeMm": float(np.mean(np.abs(p_ang["dorsal_dev_mm"] - t_ang["dorsal_dev_mm"]))),
            "dorsalLinearityMaeDeg": float(np.mean(np.abs(p_ang["dorsal_dev_deg"] - t_ang["dorsal_dev_deg"]))),
        },
        "asymmetry": {
            "midlineDevSlope": compute_slope(p_asym["midline_dev_mm"], t_asym["midline_dev_mm"]),
            "midlineDevMaeMm": float(np.mean(np.abs(p_asym["midline_dev_mm"] - t_asym["midline_dev_mm"]))),
            "alarAsymSlope": compute_slope(p_asym["alar_asym_mm"], t_asym["alar_asym_mm"]),
            "alarAsymMaeMm": float(np.mean(np.abs(p_asym["alar_asym_mm"] - t_asym["alar_asym_mm"]))),
        },
        "perm120View0StdMm": perm_std_mm,
        "meanAlphaNull": float(oof_an.mean()),
        "meanAlphaGauge": float(oof_ag.mean()),
        "meanGWild": float(oof_gw.mean()),
    }

    save_json("step0_anchor.json", summary)
    oof_path = OUT_DIR / "step0_anchor_oof.npz"
    np.savez_compressed(
        oof_path,
        oof_s1=oof_s1.astype(np.float32),
        oof_full=oof_full.astype(np.float32),
        oof_breg=oof_breg.astype(np.float32),
        oof_an=oof_an,
        oof_ag=oof_ag,
        oof_gw=oof_gw,
        oof_bary_r=oof_bary_r,
        oof_fold=oof_fold,
        whole_vec=w_vec,
        nose_vec=n_vec,
        scan_vec=s_vec,
    )
    drive_staged = Path("/content/drive/MyDrive/face-studio-colab/staged")
    if drive_staged.exists():
        shutil.copy2(oof_path, drive_staged / "agent1_s1_anchor_oof.npz")
        print(f"  staged -> {drive_staged / 'agent1_s1_anchor_oof.npz'}")

    print("\n=== STEP 0 ANCHOR-v11-CLEAN COMPLETE (flips=0) ===")
    print(f"  Whole RMSE   : {summary['wholeMm']:.3f} mm (Stage1: {summary['stage1WholeMm']:.3f} mm)")
    print(f"  Nose RMSE    : {summary['noseMm']:.3f} mm (Stage1: {summary['stage1NoseMm']:.3f} mm)")
    print(f"  5023-Scan RMS: {summary['scan5023Mm']:.3f} mm")
    print(f"  Ratios MAPE  : ref={ref_mape:.2f}% | bary={bary_mape:.2f}% | tgt={tgt_mape:.2f}%")
    print(f"  Slopes       : tip={summary['tipSlope']:.3f} | alar={summary['alarSlope']:.3f} | perpTip={summary['perpTipSlope']:.3f}")
    print(f"  Angles MAE   : NF={summary['clinicalAngles']['nasofrontalMaeDeg']:.2f} deg | NL={summary['clinicalAngles']['nasolabialMaeDeg']:.2f} deg | NFa={summary['clinicalAngles']['nasofacialMaeDeg']:.2f} deg | Dorsal={summary['clinicalAngles']['dorsalLinearityMaeDeg']:.2f} deg")
    print(f"  Asymmetry    : midlineSlope={summary['asymmetry']['midlineDevSlope']:.3f} | alarAsymSlope={summary['asymmetry']['alarAsymSlope']:.3f}")
    print(f"  120-perm std : {perm_std_mm:.4f} mm (view-0 anchor)")


if __name__ == "__main__":
    main()
