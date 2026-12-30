"""Step 5 — Single Frozen Blind Vault Unseal Across All 6 Cohorts for CGF-Net v13.1-GLR.

Verifies SHA-256 of CGF-v13.1-GLR-Frozen.pt BEFORE reading sealed_blind_vault.npz!
Uses EXACT same eval_5023_rms_mm, chamfer_pct_roi, and Matched Composite-5 formulas as CGF-v12.1!
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_glr"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_SUBNASALE,
    LM_TIP,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
)
from common import GLR_SMALL_NPZ_MAP, SEED, paired_bootstrap_ci
from modules import InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm
from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi

_s2_v13 = import_module("02_stage1_glr_native")
_s1_loo = import_module("01_build_glr663_loo_bank")
_s2_wf = import_module("02_train_v13_1_waterfall")

V13_ART = REPO_ROOT / "artifacts" / "cgf_v13_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_1_glr"
SH9_PATH = REPO_ROOT / "artifacts" / "agent2_colab_explorer" / "agent2_wave3_shading_vertex_features.npz"
LM_ICD_L, LM_ICD_R = 133, 362


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


def run_frozen_v13_1(
    cohort_npz: Path,
    subject_ids: list[str],
    cal_ck: dict,
    frozen_ck: dict,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    tmpl_np: np.ndarray,
    W_bridge: np.ndarray,
    faces_np: np.ndarray,
    adj_np: np.ndarray,
    wm: InteriorWillmoreBendingSolver,
    H_sr_t: torch.Tensor,
    ridge_mask_t: torch.Tensor,
    dev: torch.device,
    sh9_arr: np.ndarray | None = None,
    has_rgb: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run frozen 5-fold ensemble CGF-Net v13.1-GLR on any N in {2,3,4,5}-view GLR-Small cohort."""
    z = np.load(cohort_npz, allow_pickle=False)
    loo_lists: dict[str, list[np.ndarray]] = {k: [] for k in ["P_full_468", "P_full_663", "lam_663", "z_cam_raw", "jack_std_663", "jack_bias_663"]}
    views_seen = []
    for sid in subject_ids:
        m = z["subject"] == str(sid)
        if m.sum() < 2 and str(sid).isdigit():
            m = z["subject"] == f"{int(sid):03d}"
        if m.sum() < 2 and str(sid).isdigit():
            m = z["subject"] == str(int(sid))
        assert m.sum() >= 2, f"Missing >=2 views for {cohort_npz.name} sid={sid}"
        oi = np.argsort(z["view"][m])
        xy_c, var_c = _s2_v13.apply_per_view_calibrator(
            z["xy"][m][oi].astype(np.float64),
            z["variance"][m][oi].astype(np.float64),
            z["origin"][m][oi].astype(np.float64),
            z["step"][m][oi].astype(np.float64),
            cal_ck,
        )
        views_seen.append(int(xy_c.shape[0]))
        r = _s1_loo.compute_subject_glr663_loo(xy_c, var_c, canon_663, rigid_idx, tmpl_np.astype(np.float64), W_bridge)
        for k in loo_lists:
            loo_lists[k].append(r[k])

    loo_d = {k: np.stack(v).astype(np.float32) for k, v in loo_lists.items()}
    X_geom = _s2_wf.build_base_features(loo_d, canon_663.astype(np.float32), tmpl_np, use_loo=False)
    if sh9_arr is not None and has_rgb > 0.0:
        sh9_sum = np.concatenate([sh9_arr.mean(axis=1), sh9_arr.std(axis=1)], axis=1).astype(np.float32)
    else:
        sh9_sum = np.zeros((len(subject_ids), int(frozen_ck.get("sh9_dim", 36))), dtype=np.float32)

    selected_arm = str(frozen_ck.get("selected_arm", "arm2_plus_hsr_f20_5023_willmore"))
    use_nn = selected_arm.startswith("arm2") or selected_arm.startswith("arm3")
    zc_t = torch.from_numpy(loo_d["z_cam_raw"]).to(dev)
    fold_preds = []
    with torch.no_grad():
        for fi, rb in enumerate(frozen_ck["ridge_bundles"]):
            Xn = np.clip((X_geom - rb["x_mu"]) / rb["x_sd"], -6.0, 6.0)
            pred_lin = tmpl_np[None] + (Xn @ rb["coef"].T + rb["intercept"]).reshape(-1, 468, 3)
            pred_lin_t = torch.from_numpy(pred_lin.astype(np.float32)).to(dev)
            if use_nn:
                nb = frozen_ck["nn_bundles"][fi]
                Z_g = (Xn @ nb["Px"].T).astype(np.float32)
                if nb["in_dim"] > Z_g.shape[1]:
                    if sh9_arr is not None and has_rgb > 0.0:
                        S_n = np.clip((sh9_sum - nb["s_mu"]) / nb["s_sd"], -5.0, 5.0).astype(np.float32)
                    else:
                        S_n = np.zeros((len(subject_ids), nb["in_dim"] - Z_g.shape[1]), dtype=np.float32)
                    Z_np = np.concatenate([Z_g, S_n], axis=1).astype(np.float32)
                else:
                    Z_np = Z_g
                net = _s2_wf.CompactResidualHead(nb["in_dim"], k_modes=32, hidden=96, drop_p=0.0, use_hsr=True).to(dev)
                net.load_state_dict({k: v.to(dev) for k, v in nb["model_state"].items()})
                net.eval()
                c, a, d_hsr = net(torch.from_numpy(Z_np).to(dev), zc_t, H_sr=H_sr_t, ridge_mask=ridge_mask_t)
                y_mu = torch.from_numpy(nb["y_mu"]).to(dev)
                pca_y = torch.from_numpy(nb["pca_y"]).to(dev)
                pred_t = pred_lin_t + (y_mu + (c * a) @ pca_y).view(-1, 468, 3)
                if d_hsr is not None:
                    pred_t = pred_t + d_hsr
                pred_t = wm(pred_t)
                fold_preds.append(pred_t.cpu().numpy())
            else:
                fold_preds.append(pred_lin.astype(np.float32))
        raw_pred = np.mean(fold_preds, axis=0).astype(np.float32)

    safe_np, ret_m, fd = _s2_wf.apply_3substep_guard(raw_pred, tmpl_np, torch.from_numpy(faces_np), torch.from_numpy(adj_np))
    return safe_np, raw_pred, {
        "n_subjects": len(subject_ids),
        "views_per_subject": sorted(set(views_seen)),
        "guard_retention": ret_m,
        **fd,
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    # 1. Verify frozen SHA-256 BEFORE reading sealed_blind_vault.npz!
    wf_meta = json.loads((OUT_DIR / "step3_waterfall.json").read_text(encoding="utf-8"))
    frozen_pt = OUT_DIR / "CGF-v13.1-GLR-Frozen.pt"
    actual_sha = sha256_file(frozen_pt)
    assert actual_sha == wf_meta["frozen_sha256"], f"SHA mismatch: {actual_sha}"
    print(f"[Step 5 Vault] Verified SHA-256={actual_sha[:16]}... UNSEALING ONCE!", flush=True)

    frozen_ck = torch.load(frozen_pt, map_location="cpu", weights_only=False)
    cal_ck = torch.load(V13_ART / "per_view_calibrator.pt", map_location="cpu", weights_only=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    vz = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "sealed_blind_vault.npz", allow_pickle=True)
    t663 = np.load(V13_ART / "canonical_663_template.npz", allow_pickle=False)
    W_bridge = np.load(V13_ART / "W_663_to_468.npz", allow_pickle=False)["W"].astype(np.float32)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    adj_np = cgf_cache["adj_1ring"].astype(np.float32)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    region_labels = cgf_cache["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, tmpl_np, faces_np)
    H_sr_t = torch.from_numpy(compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)).to(dev)
    ridge_mask_t = torch.from_numpy(ridge_mask.astype(np.float32)).to(dev)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.015, max_step=0.06).to(dev); wm.eval()
    canon_663 = t663["canon_663"].astype(np.float64)
    rigid_idx = t663["rigid_idx"].astype(np.int64)

    out: dict[str, Any] = {"frozen_sha256": actual_sha, "started_utc": started, "cohorts": {}}

    # A. RDF-11 (n=11)
    va_sids = [str(int(s)) for s in cgf_cache["va_b_subject"]]
    va_tgt = cgf_cache["va_b_target"].astype(np.float32)
    va_b0 = cgf_cache["va_b_m_full"].astype(np.float32)
    va_rr = cgf_cache["va_b_ref_ratio"].astype(np.float64)
    scan_va = np.stack([scan_cache["va_verts"][list(scan_cache["va_sids"]).index(int(s))] for s in va_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(dev)
    sh9_npz = np.load(SH9_PATH, allow_pickle=False)
    sh9_va = np.stack([sh9_npz["va_features"][list(sh9_npz["va_subject"]).index(int(s))] for s in va_sids]).astype(np.float32)

    p_va, p_va_raw, fl_va = run_frozen_v13_1(GLR_SMALL_NPZ_MAP["rdf11"], va_sids, cal_ck, frozen_ck, canon_663, rigid_idx, tmpl_np, W_bridge, faces_np, adj_np, wm, H_sr_t, ridge_mask_t, dev, sh9_arr=sh9_va, has_rgb=1.0)
    p_va_norgb, _, _ = run_frozen_v13_1(GLR_SMALL_NPZ_MAP["rdf11"], va_sids, cal_ck, frozen_ck, canon_663, rigid_idx, tmpl_np, W_bridge, faces_np, adj_np, wm, H_sr_t, ridge_mask_t, dev, sh9_arr=None, has_rgb=0.0)

    s_v131 = eval_5023_rms_mm(p_va, scan_va, scan_faces_t)
    s_b0 = eval_5023_rms_mm(va_b0, scan_va, scan_faces_t)
    w_v131 = np.sqrt(np.mean(np.sum((p_va - va_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    n_v131 = np.sqrt(np.mean(np.sum((p_va[:, nose_idx] - va_tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0
    w_b0 = np.sqrt(np.mean(np.sum((va_b0 - va_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    r_v131 = np.array([abs(ratio_alar_icd(p_va[i]) - va_rr[i]) / max(va_rr[i], 1e-6) * 100.0 for i in range(11)])
    b_v131 = np.array([abs(ratio_alar_icd(p_va[i]) - ratio_alar_icd(va_tgt[i])) / max(ratio_alar_icd(va_tgt[i]), 1e-6) * 100.0 for i in range(11)])
    q90_thr = float(frozen_ck["conformal_q90_mm"])
    out["cohorts"]["rdf11"] = {
        **fl_va,
        "whole_mm": float(w_v131.mean()),
        "nose_mm": float(n_v131.mean()),
        "scan_5023_rms_mm": float(s_v131.mean()),
        "ref_ratio_mape": float(r_v131.mean()),
        "bary_ratio_mape": float(b_v131.mean()),
        "conformal_q90_mm": q90_thr,
        "conformal_cov_pct": float(np.mean(w_v131 <= q90_thr) * 100.0),
        "has_rgb0_max_delta_mm": float(np.max(np.abs(p_va_norgb - p_va)) * 10.0),
        "paired_vs_b0_whole": paired_bootstrap_ci(w_v131, w_b0, seed=SEED),
        "paired_vs_b0_scan5023": paired_bootstrap_ci(s_v131, s_b0, seed=SEED),
    }
    print("[Vault][RDF-11]:", json.dumps(out["cohorts"]["rdf11"]), flush=True)

    # B. AST-Face (n=96)
    z_ast = np.load(GLR_SMALL_NPZ_MAP["ast96"], allow_pickle=False)
    ast_sids = [s for s in sorted(set(z_ast["subject"].tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x)) if (z_ast["subject"] == s).sum() >= 5]
    p_ast, _, fl_ast = run_frozen_v13_1(GLR_SMALL_NPZ_MAP["ast96"], ast_sids, cal_ck, frozen_ck, canon_663, rigid_idx, tmpl_np, W_bridge, faces_np, adj_np, wm, H_sr_t, ridge_mask_t, dev)
    ast_gt = vz["ast_gt"].astype(np.float32)
    ast_w = float(np.mean(np.sqrt(np.mean(np.sum((p_ast - ast_gt) ** 2, axis=-1), axis=-1)) * 10.0))
    ast_n = float(np.mean(np.sqrt(np.mean(np.sum((p_ast[:, nose_idx] - ast_gt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0))
    out["cohorts"]["ast96"] = {**fl_ast, "whole_mm": ast_w, "nose_mm": ast_n}
    print("[Vault][AST-96]:", json.dumps(out["cohorts"]["ast96"]), flush=True)

    # C. 3dMDLab (8 scans, 4 subjects × 2 views, native 2-view GLR-Small!)
    d3_sids = ["1", "2", "3", "4"]
    p_d3_4, _, fl_d3 = run_frozen_v13_1(GLR_SMALL_NPZ_MAP["3dmdlab"], d3_sids, cal_ck, frozen_ck, canon_663, rigid_idx, tmpl_np, W_bridge, faces_np, adj_np, wm, H_sr_t, ridge_mask_t, dev)
    # 8 scans correspond to 2 scans per subject (or match d3_sroi order: repeat 2x)
    d3_iwd = []
    for si in range(8):
        subj_i = min(si // 2, 3)
        d3_iwd.append(float(chamfer_pct_roi(p_d3_4[subj_i], vz["d3_sroi"][si], vz["d3_anc"][si], vz["mp_anchors"], faces_np)))
    out["cohorts"]["3dmdlab"] = {**fl_d3, "n_scans": 8, "mean_iwd_pct": float(np.mean(d3_iwd))}
    print("[Vault][3dMDLab]:", json.dumps(out["cohorts"]["3dmdlab"]), flush=True)

    # D. Multiface (n=8)
    z_mf = np.load(GLR_SMALL_NPZ_MAP["multiface"], allow_pickle=False)
    mf_sids = [s for s in sorted(set(z_mf["subject"].tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x)) if (z_mf["subject"] == s).sum() >= 5]
    p_mf, _, fl_mf = run_frozen_v13_1(GLR_SMALL_NPZ_MAP["multiface"], mf_sids, cal_ck, frozen_ck, canon_663, rigid_idx, tmpl_np, W_bridge, faces_np, adj_np, wm, H_sr_t, ridge_mask_t, dev)
    mf_tr = vz["mf_tr"].astype(np.float64)
    mf_ratio = float(np.mean([abs(ratio_alar_icd(p_mf[i]) - mf_tr[i]) / max(mf_tr[i], 1e-6) * 100.0 for i in range(8)]))
    out["cohorts"]["multiface"] = {**fl_mf, "ref_ratio_mape": mf_ratio}
    print("[Vault][Multiface]:", json.dumps(out["cohorts"]["multiface"]), flush=True)

    # E. Pan Shot (n=15)
    z_ps = np.load(GLR_SMALL_NPZ_MAP["panshot"], allow_pickle=False)
    ps_all_sids = [s for s in sorted(set(z_ps["subject"].tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x)) if (z_ps["subject"] == s).sum() >= 5][:15]
    p_ps, _, fl_ps = run_frozen_v13_1(GLR_SMALL_NPZ_MAP["panshot"], ps_all_sids, cal_ck, frozen_ck, canon_663, rigid_idx, tmpl_np, W_bridge, faces_np, adj_np, wm, H_sr_t, ridge_mask_t, dev)
    ps_tr = vz["ps_tr"].astype(np.float64)
    ps_ratio = float(np.mean([abs(ratio_alar_icd(p_ps[i]) - ps_tr[i]) / max(ps_tr[i], 1e-6) * 100.0 for i in range(15)]))
    out["cohorts"]["panshot"] = {**fl_ps, "ref_ratio_mape": ps_ratio}
    print("[Vault][PanShot]:", json.dumps(out["cohorts"]["panshot"]), flush=True)

    # F. 3DWF (n=92 auxiliary)
    z_wf = np.load(GLR_SMALL_NPZ_MAP["3dwf"], allow_pickle=False)
    wf_sids = [s for s in sorted(set(z_wf["subject"].tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x)) if (z_wf["subject"] == s).sum() >= 5]
    p_wf, _, fl_wf = run_frozen_v13_1(GLR_SMALL_NPZ_MAP["3dwf"], wf_sids, cal_ck, frozen_ck, canon_663, rigid_idx, tmpl_np, W_bridge, faces_np, adj_np, wm, H_sr_t, ridge_mask_t, dev)
    out["cohorts"]["3dwf"] = {**fl_wf, "finite_all": bool(np.isfinite(p_wf).all())}
    print("[Vault][3DWF]:", json.dumps(out["cohorts"]["3dwf"]), flush=True)

    # Exact Matched Composite-5 (same formula as CGF-v12.1!)
    sel_arm_name = str(frozen_ck.get("selected_arm", wf_meta["selected_arm"]))
    sel_arm = next(a for a in wf_meta["arms"] if a["arm"] == sel_arm_name)
    rdf232_oof_w = float(sel_arm["whole_mm"])
    comp5 = (rdf232_oof_w + ast_w + float(np.mean(d3_iwd)) + mf_ratio + ps_ratio) / 5.0
    all_zero = all(c["flips_vs_template"] == 0 and c["flips_vs_stage1"] == 0 and c["flips_vs_b0"] == 0 for c in out["cohorts"].values())
    promote = bool(
        all_zero
        and float(sel_arm["scan_5023_rms_mm"]) < 5.249
        and float(s_v131.mean()) < 5.725
        and comp5 < 7.6011
    )
    out["selected_arm"] = sel_arm_name
    out["rdf232_oof_whole_mm"] = round(rdf232_oof_w, 4)
    out["rdf232_oof_scan5023_mm"] = round(float(sel_arm["scan_5023_rms_mm"]), 4)
    out["matched_composite5"] = round(comp5, 4)
    out["all_zero_dual_ref_flips"] = all_zero
    out["promotion_gate_passed"] = promote
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "step5_blind_vault.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 5 Vault] DONE in {out['elapsed_s']}s | Composite-5={comp5:.4f} | all_zero_flips={all_zero} | promote={promote}", flush=True)


if __name__ == "__main__":
    main()
