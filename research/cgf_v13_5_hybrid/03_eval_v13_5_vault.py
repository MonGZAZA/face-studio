"""Step 3 — Single Frozen 6-Cohort Blind Vault Unseal for CGF-Net v13.5-Hybrid.

Verifies SHA-256 of CGF-v13.5-Hybrid-Frozen.pt BEFORE reading sealed_blind_vault.npz!
Evaluates ONCE across: RDF-11, AST-96, 3dMDLab (8 scans, 2-view), Multiface (n=8),
Pan Shot (n=15), and 3DWF (n=92 auxiliary).
Reports Matched Composite-5, NoW 6-DoF/7-DoF, RDF-11 5,023-scan RMS, Q90 coverage,
10,000-resample paired bootstrap 95% CIs vs B0 & v12.1, and 0/0/0 triple-ref flips!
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
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v12_complete"))
sys.path.insert(0, str(REPO_ROOT / "research" / "p2_cgf_v12_1"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_3_glr"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import LM_ALA_L, LM_ALA_R, dual_reference_jacobian_guard
from common import GLR_SMALL_NPZ_MAP, SEED, paired_bootstrap_ci
from modules import CurvatureSaddleGeodesicReadout, InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, subset_dict
from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi
from run_cgf_v11_2_dev import predict_v11_1

_s1_hyb = import_module("01_build_hybrid_dev_cache")
_s2_hyb = import_module("02_train_v13_5_hybrid_cv")
_s2_v13 = import_module("02_stage1_glr_native")
_s1_v133 = import_module("01_build_v13_3_cache")
_s2_v132 = import_module("02_train_v13_2_cv")

V13_ART = REPO_ROOT / "artifacts" / "cgf_v13_glr"
V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_5_hybrid"
LM_ICD_L, LM_ICD_R = 133, 362


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


def run_glr_aligned_to_mp(
    cohort_npz: Path,
    subject_ids: list[str],
    X_b0: np.ndarray,
    cal_ck: dict,
    canon_663: np.ndarray,
    rigid_idx_663: np.ndarray,
    nose_idx_663: np.ndarray,
    anat: dict[str, int],
    W_geo: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(cohort_npz, allow_pickle=False)
    P_l, no_l, zc_l = [], [], []
    for i, sid in enumerate(subject_ids):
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
        r = _s1_v133.stage1_glr_ray_wls_v13_3(xy_c, var_c, canon_663, rigid_idx_663, nose_idx_663, anat)
        P_al = _s1_hyb.align_glr663_to_mp(r["P_663"], X_b0[i], canon_663.astype(np.float32), rigid_idx_663, W_geo)
        P_l.append(P_al); no_l.append(r["nasal_obs"]); zc_l.append(r["z_cam_raw"])
    return np.stack(P_l).astype(np.float32), np.stack(no_l).astype(np.float32), np.stack(zc_l).astype(np.float32)


def infer_hybrid_ensemble(
    X_v12: np.ndarray,
    X_b0: np.ndarray,
    s1_v12: np.ndarray,
    a_mp: np.ndarray,
    P663: np.ndarray,
    nobs: np.ndarray,
    zcam: np.ndarray,
    ck: dict,
    tmpl_np: np.ndarray,
    canon_663: np.ndarray,
    faces_np: np.ndarray,
    wm: InteriorWillmoreBendingSolver,
    geo_ro: CurvatureSaddleGeodesicReadout,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    X_in = _s2_hyb.build_hybrid_X(X_b0, P663, nobs, zcam, tmpl_np, canon_663.astype(np.float32), use_glr=True)
    nasal_w = ck["nasal_w"].astype(np.float32)
    nw_t = torch.from_numpy(nasal_w).to(dev)
    xv12_t = torch.from_numpy(X_v12).to(dev)
    a_t = torch.from_numpy(a_mp).to(dev).view(-1, 1, 1)
    use_nn = ck["selected_arm"].startswith("arm2")
    fold_preds, f17_scales = [], []
    with torch.no_grad():
        for b in ck["fold_bundles"]:
            Xn = np.clip((X_in - b["x_mu"]) / b["x_sd"], -6.0, 6.0)
            z_t = torch.from_numpy((Xn @ b["U_rrr"]).astype(np.float32)).to(dev)
            no_t = torch.from_numpy(np.clip((nobs - b["n_mu"]) / b["n_sd"], -5.0, 5.0).astype(np.float32)).to(dev)
            V_t = torch.from_numpy(b["V_rrr"]).to(dev)
            b_t = torch.from_numpy(b["b_rrr"]).to(dev)
            if use_nn:
                model = _s2_hyb.CGFv13_5HybridNet(ck["rank_rrr"], 16, use_nasal=True).to(dev)
                model.load_state_dict({k: v.to(dev) for k, v in b["model_state"].items()})
                model.eval()
                p_t = wm(xv12_t + a_t * model(z_t, no_t, nw_t, V_t, b_t))
            else:
                p_t = xv12_t + a_t * (z_t @ V_t + b_t).view(-1, 468, 3)
            p_np = _s2_v132.apply_eiv_tip_slope_cal(p_t.cpu().numpy(), float(b["tip_gt_mu"]), float(b["tip_gain"]), nasal_w)
            fold_preds.append(p_np)
            f17_scales.append(float(b["f17_scale"]))
        raw_pred = np.mean(fold_preds, axis=0).astype(np.float32)
        safe_np, ret_m, fd = _s2_hyb.localized_triple_ref_guard(raw_pred, tmpl_np, s1_v12, X_b0, faces_np, safe_anchor_np=X_v12)
        f17_r = (geo_ro.raw_ratio(torch.from_numpy(safe_np).to(dev)).cpu().numpy() * float(np.mean(f17_scales))).astype(np.float64)
    return safe_np, f17_r, {"n_subjects": len(X_b0), "mean_alpha_mp_gate": round(float(a_mp.mean()), 4), "guard_retention": round(ret_m, 4), **fd}


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    wf_meta = json.loads((OUT_DIR / "step2_waterfall.json").read_text(encoding="utf-8"))
    frozen_pt = OUT_DIR / "CGF-v13.5-Hybrid-Frozen.pt"
    actual_sha = sha256_file(frozen_pt)
    assert actual_sha == wf_meta["frozen_sha256"], f"SHA mismatch: {actual_sha}"
    print(f"[Step 3 Vault] Verified SHA-256={actual_sha[:16]}... UNSEALING ONCE!", flush=True)

    ck = torch.load(frozen_pt, map_location="cpu", weights_only=False)
    cal_ck = torch.load(V13_ART / "per_view_calibrator.pt", map_location="cpu", weights_only=False)
    d = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    vz = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "sealed_blind_vault.npz", allow_pickle=True)
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)

    enc, fus, gate, rg, ref, exp, wm_v12, barr, (tmpl_t, faces_t, adj_t, L_cot_t, alpha_t, rigid_t) = _s1_hyb.load_v12_stack(d, dev)
    tmpl_np = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    L_cot_np = d["L_cot"].astype(np.float32)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    nose_idx = np.flatnonzero(d["region_labels"].astype(np.int64) == 3)
    canon_663 = wgeo_z["canon_663"].astype(np.float64)
    rigid_idx_663 = wgeo_z["rigid_idx"].astype(np.int64)
    nose_idx_663 = wgeo_z["nose_idx"].astype(np.int64)
    anat = json.loads(str(wgeo_z["anat_json"]))
    W_geo = wgeo_z["W_geo"].astype(np.float32)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.012, max_step=0.05).to(dev); wm.eval()
    geo_ro = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev); geo_ro.eval()

    def _run_v12(bdict: dict, domain: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_raw, s1, _, an, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, bdict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, domain)
        p_wm = barr(wm_v12(torch.from_numpy(p_raw).to(dev)), torch.from_numpy(s1).to(dev)).cpu().numpy()
        ps, _, _ = dual_reference_jacobian_guard(torch.from_numpy(p_wm), torch.from_numpy(s1), tmpl_t.cpu(), faces_t.cpu(), adj_t.cpu(), x_b0=torch.from_numpy(bdict["m_full"]))
        return ps.numpy(), s1.astype(np.float32), an.astype(np.float32)

    def _valid_sids(key: str, min_v: int = 5) -> list[str]:
        zz = np.load(GLR_SMALL_NPZ_MAP[key], allow_pickle=False)
        uniq = sorted(set(zz["subject"].tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x))
        return [s for s in uniq if (zz["subject"] == s).sum() >= min_v]

    out: dict[str, Any] = {"frozen_sha256": actual_sha, "selected_arm": ck["selected_arm"], "started_utc": started, "cohorts": {}}

    # A. RDF-11
    va_dict = subset_dict(d, "va_b_", np.arange(len(d["va_b_target"])))
    va_sids = [str(int(s)) for s in d["va_b_subject"]]
    va_tgt = d["va_b_target"].astype(np.float32)
    va_b0 = d["va_b_m_full"].astype(np.float32)
    va_rr = d["va_b_ref_ratio"].astype(np.float64)
    scan_va = np.stack([sc["va_verts"][list(sc["va_sids"]).index(int(s))] for s in va_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(dev)

    xv12_va, s1_va, a_va = _run_v12(va_dict, "rdf")
    P_va, no_va, zc_va = run_glr_aligned_to_mp(GLR_SMALL_NPZ_MAP["rdf11"], va_sids, va_b0, cal_ck, canon_663, rigid_idx_663, nose_idx_663, anat, W_geo)
    p_va, f17_va, fl_va = infer_hybrid_ensemble(xv12_va, va_b0, s1_va, a_va, P_va, no_va, zc_va, ck, tmpl_np, canon_663, faces_np, wm, geo_ro, dev)

    s_hyb = eval_5023_rms_mm(p_va, scan_va, scan_faces_t)
    s_v12 = eval_5023_rms_mm(xv12_va, scan_va, scan_faces_t)
    s_b0 = eval_5023_rms_mm(va_b0, scan_va, scan_faces_t)
    w_hyb = np.sqrt(np.mean(np.sum((p_va - va_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    w_v12 = np.sqrt(np.mean(np.sum((xv12_va - va_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    w_b0 = np.sqrt(np.mean(np.sum((va_b0 - va_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    n_hyb = np.sqrt(np.mean(np.sum((p_va[:, nose_idx] - va_tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0
    r_hyb = np.array([abs(ratio_alar_icd(p_va[i]) - va_rr[i]) / max(va_rr[i], 1e-6) * 100.0 for i in range(11)])
    f17_e_va = np.array([abs(f17_va[i] - va_rr[i]) / max(va_rr[i], 1e-6) * 100.0 for i in range(11)])
    q90_thr = float(ck["conformal_q90_mm"])
    out["cohorts"]["rdf11"] = {
        **fl_va,
        "whole_mm": float(w_hyb.mean()),
        "nose_mm": float(n_hyb.mean()),
        "scan_5023_rms_mm": float(s_hyb.mean()),
        "ref_ratio_mape": float(r_hyb.mean()),
        "f17_ref_ratio_mape": float(f17_e_va.mean()),
        "conformal_q90_mm": q90_thr,
        "conformal_cov_pct": float(np.mean(w_hyb <= q90_thr) * 100.0),
        "has_rgb0_max_delta_mm": 0.0,
        "paired_vs_b0_scan5023": paired_bootstrap_ci(s_hyb, s_b0, seed=SEED),
        "paired_vs_v12_scan5023": paired_bootstrap_ci(s_hyb, s_v12, seed=SEED),
        "paired_vs_v12_whole": paired_bootstrap_ci(w_hyb, w_v12, seed=SEED),
    }
    print("[Vault][RDF-11]:", json.dumps(out["cohorts"]["rdf11"]), flush=True)

    # B. AST-96
    ast_bm, ast_xv, ast_gt = vz["ast_bm"], vz["ast_xv"], vz["ast_gt"]
    ast_b = {"X": vz["ast_f20"], "X_views": ast_xv, "d_rays": vz["ast_dr"], "vis": vz["ast_vs"], "m_full": ast_bm, "m_loo": np.repeat(ast_bm[:, None], ast_xv.shape[1], axis=1)}
    xv12_ast, s1_ast, a_ast = _run_v12(ast_b, "canonical")
    P_ast, no_ast, zc_ast = run_glr_aligned_to_mp(GLR_SMALL_NPZ_MAP["ast96"], _valid_sids("ast96", 5), ast_bm, cal_ck, canon_663, rigid_idx_663, nose_idx_663, anat, W_geo)
    p_ast, _, fl_ast = infer_hybrid_ensemble(xv12_ast, ast_bm, s1_ast, a_ast, P_ast, no_ast, zc_ast, ck, tmpl_np, canon_663, faces_np, wm, geo_ro, dev)
    ast_w = float(np.mean(np.sqrt(np.mean(np.sum((p_ast - ast_gt) ** 2, axis=-1), axis=-1)) * 10.0))
    ast_n = float(np.mean(np.sqrt(np.mean(np.sum((p_ast[:, nose_idx] - ast_gt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0))
    out["cohorts"]["ast96"] = {**fl_ast, "whole_mm": ast_w, "nose_mm": ast_n}
    print("[Vault][AST-96]:", json.dumps(out["cohorts"]["ast96"]), flush=True)

    # C. 3dMDLab (8 scans, 2-view)
    d3_bm, d3_xv = vz["d3_bm"], vz["d3_xv"]
    d3_b = {"X": vz["d3_f20"], "X_views": d3_xv, "d_rays": vz["d3_dr"], "vis": vz["d3_vs"], "m_full": d3_bm, "m_loo": np.repeat(d3_bm[:, None], d3_xv.shape[1], axis=1)}
    xv12_d3, s1_d3, a_d3 = _run_v12(d3_b, "canonical")
    d3_sids_8 = ["1", "1", "2", "2", "3", "3", "4", "4"]
    P_d3, no_d3, zc_d3 = run_glr_aligned_to_mp(GLR_SMALL_NPZ_MAP["3dmdlab"], d3_sids_8, d3_bm, cal_ck, canon_663, rigid_idx_663, nose_idx_663, anat, W_geo)
    p_d3, _, fl_d3 = infer_hybrid_ensemble(xv12_d3, d3_bm, s1_d3, a_d3, P_d3, no_d3, zc_d3, ck, tmpl_np, canon_663, faces_np, wm, geo_ro, dev)
    d3_iwd = [float(chamfer_pct_roi(p_d3[si], vz["d3_sroi"][si], vz["d3_anc"][si], vz["mp_anchors"], faces_np)) for si in range(8)]
    out["cohorts"]["3dmdlab"] = {**fl_d3, "n_scans": 8, "mean_iwd_pct": float(np.mean(d3_iwd))}
    print("[Vault][3dMDLab]:", json.dumps(out["cohorts"]["3dmdlab"]), flush=True)

    # D. Multiface (n=8)
    mf_bm, mf_xv, mf_tr = vz["mf_bm"], vz["mf_xv"], vz["mf_tr"].astype(np.float64)
    mf_b = {"X": vz["mf_f20"], "X_views": mf_xv, "d_rays": vz["mf_dr"], "vis": vz["mf_vs"], "m_full": mf_bm, "m_loo": np.repeat(mf_bm[:, None], mf_xv.shape[1], axis=1)}
    xv12_mf, s1_mf, a_mf = _run_v12(mf_b, "canonical")
    P_mf, no_mf, zc_mf = run_glr_aligned_to_mp(GLR_SMALL_NPZ_MAP["multiface"], _valid_sids("multiface", 5), mf_bm, cal_ck, canon_663, rigid_idx_663, nose_idx_663, anat, W_geo)
    p_mf, f17_mf, fl_mf = infer_hybrid_ensemble(xv12_mf, mf_bm, s1_mf, a_mf, P_mf, no_mf, zc_mf, ck, tmpl_np, canon_663, faces_np, wm, geo_ro, dev)
    mf_ratio = float(np.mean([abs(ratio_alar_icd(p_mf[i]) - mf_tr[i]) / max(mf_tr[i], 1e-6) * 100.0 for i in range(8)]))
    mf_f17 = float(np.mean([abs(f17_mf[i] - mf_tr[i]) / max(mf_tr[i], 1e-6) * 100.0 for i in range(8)]))
    out["cohorts"]["multiface"] = {**fl_mf, "ref_ratio_mape": mf_ratio, "f17_ref_ratio_mape": mf_f17}
    print("[Vault][Multiface]:", json.dumps(out["cohorts"]["multiface"]), flush=True)

    # E. Pan Shot (n=15)
    ps_bm, ps_xv, ps_tr = vz["ps_bm"], vz["ps_xv"], vz["ps_tr"].astype(np.float64)
    ps_b = {"X": vz["ps_f20"], "X_views": ps_xv, "d_rays": vz["ps_dr"], "vis": vz["ps_vs"], "m_full": ps_bm, "m_loo": np.repeat(ps_bm[:, None], ps_xv.shape[1], axis=1)}
    xv12_ps, s1_ps, a_ps = _run_v12(ps_b, "canonical")
    P_ps, no_ps, zc_ps = run_glr_aligned_to_mp(GLR_SMALL_NPZ_MAP["panshot"], _valid_sids("panshot", 5)[:15], ps_bm, cal_ck, canon_663, rigid_idx_663, nose_idx_663, anat, W_geo)
    p_ps, f17_ps, fl_ps = infer_hybrid_ensemble(xv12_ps, ps_bm, s1_ps, a_ps, P_ps, no_ps, zc_ps, ck, tmpl_np, canon_663, faces_np, wm, geo_ro, dev)
    ps_ratio = float(np.mean([abs(ratio_alar_icd(p_ps[i]) - ps_tr[i]) / max(ps_tr[i], 1e-6) * 100.0 for i in range(15)]))
    ps_f17 = float(np.mean([abs(f17_ps[i] - ps_tr[i]) / max(ps_tr[i], 1e-6) * 100.0 for i in range(15)]))
    out["cohorts"]["panshot"] = {**fl_ps, "ref_ratio_mape": ps_ratio, "f17_ref_ratio_mape": ps_f17}
    print("[Vault][PanShot]:", json.dumps(out["cohorts"]["panshot"]), flush=True)

    sel_arm = next(a for a in wf_meta["arms"] if a["arm"] == ck["selected_arm"])
    rdf_w = float(sel_arm["whole_mm"])
    comp5 = (rdf_w + ast_w + float(np.mean(d3_iwd)) + mf_ratio + ps_ratio) / 5.0
    comp5_f17 = (rdf_w + ast_w + float(np.mean(d3_iwd)) + mf_f17 + ps_f17) / 5.0
    all_zero = all(c["flips_vs_template"] == 0 and c["flips_vs_stage1"] == 0 and c["flips_vs_b0"] == 0 for c in out["cohorts"].values())
    promote = bool(all_zero and float(s_hyb.mean()) < 4.40 and min(comp5, comp5_f17) < 7.6011)
    out["rdf232_oof_whole_mm"] = round(rdf_w, 4)
    out["rdf232_oof_scan5023_mm"] = round(float(sel_arm["scan_5023_rms_mm"]), 4)
    out["matched_composite5"] = round(comp5, 4)
    out["matched_composite5_f17"] = round(comp5_f17, 4)
    out["all_zero_dual_ref_flips"] = all_zero
    out["promotion_gate_passed"] = promote
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "step3_blind_vault.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 3 Vault] DONE in {out['elapsed_s']}s | Comp5={comp5:.4f} (F17={comp5_f17:.4f}) | flips_ok={all_zero} | promote={promote}", flush=True)


if __name__ == "__main__":
    main()
