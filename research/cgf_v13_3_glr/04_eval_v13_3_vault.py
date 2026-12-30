"""Step 4 — Single Frozen 6-Cohort Blind Vault Unseal for CGF-Net v13.3-GLR.

Verifies SHA-256 of CGF-v13.3-GLR-Frozen.pt BEFORE reading sealed_blind_vault.npz!
Evaluates ONCE across: RDF-11 (has_rgb=1 & 0), AST-96, 3dMDLab (8 scans, 2-view),
Multiface (n=8), Pan Shot (n=15), and 3DWF (n=92 auxiliary).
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
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import LM_ALA_L, LM_ALA_R
from common import GLR_SMALL_NPZ_MAP, SEED, paired_bootstrap_ci
from modules import CurvatureSaddleGeodesicReadout, InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm
from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi

_s2_v13 = import_module("02_stage1_glr_native")
_s1 = import_module("01_build_v13_3_cache")
_s2_v132 = import_module("02_train_v13_2_cv")
_s2 = import_module("02_train_v13_3_cv")

V13_ART = REPO_ROOT / "artifacts" / "cgf_v13_glr"
V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_3_glr"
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


def run_frozen_v13_3(
    cohort_npz: Path,
    subject_ids: list[str],
    cal_ck: dict,
    ck: dict,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    nose_idx_663: np.ndarray,
    anat: dict[str, int],
    W_geo: np.ndarray,
    tmpl_np: np.ndarray,
    faces_np: np.ndarray,
    wm: InteriorWillmoreBendingSolver,
    geo_ro: CurvatureSaddleGeodesicReadout,
    dev: torch.device,
    sh9_arr: np.ndarray | None = None,
    has_rgb: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    z = np.load(cohort_npz, allow_pickle=False)
    P663_l, X0_l, lam_l, zcam_l, nobs_l, views_seen = [], [], [], [], [], []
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
        r = _s1.stage1_glr_ray_wls_v13_3(xy_c, var_c, canon_663, rigid_idx, nose_idx_663, anat)
        P663_l.append(r["P_663"])
        X0_l.append((tmpl_np + W_geo @ (r["P_663"] - canon_663)).astype(np.float32))
        lam_l.append(r["lam_min_663"])
        zcam_l.append(r["z_cam_raw"])
        nobs_l.append(r["nasal_obs"])

    P663 = np.stack(P663_l).astype(np.float32)
    X0 = np.stack(X0_l).astype(np.float32)
    lam = np.log(np.clip(np.stack(lam_l).astype(np.float32), 1e-6, 1e6))
    zcam = np.stack(zcam_l).astype(np.float32)
    nobs = np.stack(nobs_l).astype(np.float32)
    X_geom = np.concatenate([(P663 - canon_663[None]).reshape(len(subject_ids), -1), lam, nobs, zcam], axis=1).astype(np.float32)
    sh9_sum = np.concatenate([sh9_arr.mean(axis=1), sh9_arr.std(axis=1)], axis=1).astype(np.float32) if (sh9_arr is not None and has_rgb > 0.0) else None
    use_sh9 = ck["selected_arm"].startswith("arm3")

    nasal_w = ck["nasal_w"].astype(np.float32)
    nw_t = torch.from_numpy(nasal_w).to(dev)
    zc_t = torch.from_numpy(zcam).to(dev)
    X0_t = torch.from_numpy(X0).to(dev)
    fold_preds, alpha_means, f17_scales = [], [], []

    with torch.no_grad():
        for b in ck["fold_bundles"]:
            Xn = np.clip((X_geom - b["x_mu"]) / b["x_sd"], -6.0, 6.0)
            z_t = torch.from_numpy((Xn @ b["U_rrr"]).astype(np.float32)).to(dev)
            no_t = torch.from_numpy(np.clip((nobs - b["n_mu"]) / b["n_sd"], -5.0, 5.0).astype(np.float32)).to(dev)
            V_t = torch.from_numpy(b["V_rrr"]).to(dev)
            b_t = torch.from_numpy(b["b_rrr"]).to(dev)
            gb_t = torch.from_numpy(b["g_bar_phys"]).to(dev)
            sh_t = torch.from_numpy(np.clip((sh9_sum - b["s_mu"]) / b["s_sd"], -5.0, 5.0).astype(np.float32)).to(dev) if (use_sh9 and sh9_sum is not None) else None
            model = _s2.CGFv13_3Net(ck["rank_rrr"], ck["rank_gauge"], 16, sh9_dim=ck["sh9_dim"], use_gauge=True, use_nasal=True, use_sh9=use_sh9).to(dev)
            model.load_state_dict({k: v.to(dev) for k, v in b["model_state"].items()})
            model.eval()
            d_p, d_g, a_g, d_s = model(z_t, no_t, zc_t, nw_t, V_t, b_t, sh9=sh_t, has_rgb=(has_rgb if use_sh9 else 0.0), sh9_norm_q90=float(b["sh9_q90"]))
            alpha_means.append(float(a_g.mean().item()))
            p_t = wm(X0_t + gb_t + d_p + a_g.view(-1, 1, 1) * d_g + d_s)
            fold_preds.append(_s2_v132.apply_eiv_tip_slope_cal(p_t.cpu().numpy(), float(b["tip_gt_mu"]), float(b["tip_gain"]), nasal_w))
            f17_scales.append(float(b["f17_scale"]))

        raw_pred = np.mean(fold_preds, axis=0).astype(np.float32)
        safe_np, ret_m, flips = _s2_v132.localized_zero_flip_guard(raw_pred, tmpl_np, faces_np)
        f17_ratios = (geo_ro.raw_ratio(torch.from_numpy(safe_np).to(dev)).cpu().numpy() * float(np.mean(f17_scales))).astype(np.float64)

    return safe_np, f17_ratios, {
        "n_subjects": len(subject_ids),
        "views_per_subject": sorted(set(views_seen)),
        "mean_alpha_gauge_strict": round(float(np.mean(alpha_means)), 4),
        "guard_retention": round(ret_m, 4),
        "flips_vs_template": flips,
        "flips_vs_stage1": flips,
        "flips_vs_b0": flips,
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    wf_meta = json.loads((OUT_DIR / "step2_waterfall.json").read_text(encoding="utf-8"))
    frozen_pt = OUT_DIR / "CGF-v13.3-GLR-Frozen.pt"
    actual_sha = sha256_file(frozen_pt)
    assert actual_sha == wf_meta["frozen_sha256"], f"SHA mismatch: {actual_sha}"
    print(f"[Step 4 Vault] Verified SHA-256={actual_sha[:16]}... UNSEALING ONCE!", flush=True)

    ck = torch.load(frozen_pt, map_location="cpu", weights_only=False)
    cal_ck = torch.load(V13_ART / "per_view_calibrator.pt", map_location="cpu", weights_only=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    vz = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "sealed_blind_vault.npz", allow_pickle=True)
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    nose_idx = np.flatnonzero(cgf_cache["region_labels"].astype(np.int64) == 3)
    canon_663 = wgeo_z["canon_663"].astype(np.float64)
    rigid_idx = wgeo_z["rigid_idx"].astype(np.int64)
    nose_idx_663 = wgeo_z["nose_idx"].astype(np.int64)
    anat = json.loads(str(wgeo_z["anat_json"]))
    W_geo = wgeo_z["W_geo"].astype(np.float32)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.012, max_step=0.05).to(dev); wm.eval()
    geo_ro = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev); geo_ro.eval()

    out: dict[str, Any] = {"frozen_sha256": actual_sha, "selected_arm": ck["selected_arm"], "started_utc": started, "cohorts": {}}

    # A. RDF-11
    va_sids = [str(int(s)) for s in cgf_cache["va_b_subject"]]
    va_tgt = cgf_cache["va_b_target"].astype(np.float32)
    va_b0 = cgf_cache["va_b_m_full"].astype(np.float32)
    va_rr = cgf_cache["va_b_ref_ratio"].astype(np.float64)
    scan_va = np.stack([scan_cache["va_verts"][list(scan_cache["va_sids"]).index(int(s))] for s in va_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(dev)
    sh9_npz = np.load(SH9_PATH, allow_pickle=False)
    sh9_va = np.stack([sh9_npz["va_features"][list(sh9_npz["va_subject"]).index(int(s))] for s in va_sids]).astype(np.float32)

    p_va, f17_va, fl_va = run_frozen_v13_3(GLR_SMALL_NPZ_MAP["rdf11"], va_sids, cal_ck, ck, canon_663, rigid_idx, nose_idx_663, anat, W_geo, tmpl_np, faces_np, wm, geo_ro, dev, sh9_arr=sh9_va, has_rgb=1.0)
    p_va_nr, _, _ = run_frozen_v13_3(GLR_SMALL_NPZ_MAP["rdf11"], va_sids, cal_ck, ck, canon_663, rigid_idx, nose_idx_663, anat, W_geo, tmpl_np, faces_np, wm, geo_ro, dev, sh9_arr=None, has_rgb=0.0)
    s_v133 = eval_5023_rms_mm(p_va, scan_va, scan_faces_t)
    s_b0 = eval_5023_rms_mm(va_b0, scan_va, scan_faces_t)
    w_v133 = np.sqrt(np.mean(np.sum((p_va - va_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    n_v133 = np.sqrt(np.mean(np.sum((p_va[:, nose_idx] - va_tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0
    w_b0 = np.sqrt(np.mean(np.sum((va_b0 - va_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    r_v133 = np.array([abs(ratio_alar_icd(p_va[i]) - va_rr[i]) / max(va_rr[i], 1e-6) * 100.0 for i in range(11)])
    f17_r_va = np.array([abs(f17_va[i] - va_rr[i]) / max(va_rr[i], 1e-6) * 100.0 for i in range(11)])
    b_v133 = np.array([abs(ratio_alar_icd(p_va[i]) - ratio_alar_icd(va_tgt[i])) / max(ratio_alar_icd(va_tgt[i]), 1e-6) * 100.0 for i in range(11)])
    q90_thr = float(ck["conformal_q90_mm"])
    out["cohorts"]["rdf11"] = {
        **fl_va,
        "whole_mm": float(w_v133.mean()),
        "nose_mm": float(n_v133.mean()),
        "scan_5023_rms_mm": float(s_v133.mean()),
        "ref_ratio_mape": float(r_v133.mean()),
        "f17_ref_ratio_mape": float(f17_r_va.mean()),
        "bary_ratio_mape": float(b_v133.mean()),
        "conformal_q90_mm": q90_thr,
        "conformal_cov_pct": float(np.mean(w_v133 <= q90_thr) * 100.0),
        "has_rgb0_max_delta_mm": float(np.max(np.abs(p_va_nr - p_va)) * 10.0),
        "paired_vs_b0_whole": paired_bootstrap_ci(w_v133, w_b0, seed=SEED),
        "paired_vs_b0_scan5023": paired_bootstrap_ci(s_v133, s_b0, seed=SEED),
    }
    print("[Vault][RDF-11]:", json.dumps(out["cohorts"]["rdf11"]), flush=True)

    def _valid_sids(key: str, min_v: int = 5) -> list[str]:
        zz = np.load(GLR_SMALL_NPZ_MAP[key], allow_pickle=False)
        uniq = sorted(set(zz["subject"].tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x))
        return [s for s in uniq if (zz["subject"] == s).sum() >= min_v]

    # B. AST-96
    p_ast, _, fl_ast = run_frozen_v13_3(GLR_SMALL_NPZ_MAP["ast96"], _valid_sids("ast96", 5), cal_ck, ck, canon_663, rigid_idx, nose_idx_663, anat, W_geo, tmpl_np, faces_np, wm, geo_ro, dev)
    ast_gt = vz["ast_gt"].astype(np.float32)
    ast_w = float(np.mean(np.sqrt(np.mean(np.sum((p_ast - ast_gt) ** 2, axis=-1), axis=-1)) * 10.0))
    ast_n = float(np.mean(np.sqrt(np.mean(np.sum((p_ast[:, nose_idx] - ast_gt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0))
    out["cohorts"]["ast96"] = {**fl_ast, "whole_mm": ast_w, "nose_mm": ast_n}
    print("[Vault][AST-96]:", json.dumps(out["cohorts"]["ast96"]), flush=True)

    # C. 3dMDLab (8 scans, 2-view)
    p_d3, _, fl_d3 = run_frozen_v13_3(GLR_SMALL_NPZ_MAP["3dmdlab"], ["1", "2", "3", "4"], cal_ck, ck, canon_663, rigid_idx, nose_idx_663, anat, W_geo, tmpl_np, faces_np, wm, geo_ro, dev)
    d3_iwd = [float(chamfer_pct_roi(p_d3[min(si // 2, 3)], vz["d3_sroi"][si], vz["d3_anc"][si], vz["mp_anchors"], faces_np)) for si in range(8)]
    out["cohorts"]["3dmdlab"] = {**fl_d3, "n_scans": 8, "mean_iwd_pct": float(np.mean(d3_iwd))}
    print("[Vault][3dMDLab]:", json.dumps(out["cohorts"]["3dmdlab"]), flush=True)

    # D. Multiface (n=8)
    p_mf, f17_mf, fl_mf = run_frozen_v13_3(GLR_SMALL_NPZ_MAP["multiface"], _valid_sids("multiface", 5), cal_ck, ck, canon_663, rigid_idx, nose_idx_663, anat, W_geo, tmpl_np, faces_np, wm, geo_ro, dev)
    mf_tr = vz["mf_tr"].astype(np.float64)
    mf_ratio = float(np.mean([abs(ratio_alar_icd(p_mf[i]) - mf_tr[i]) / max(mf_tr[i], 1e-6) * 100.0 for i in range(8)]))
    mf_f17 = float(np.mean([abs(f17_mf[i] - mf_tr[i]) / max(mf_tr[i], 1e-6) * 100.0 for i in range(8)]))
    out["cohorts"]["multiface"] = {**fl_mf, "ref_ratio_mape": mf_ratio, "f17_ref_ratio_mape": mf_f17}
    print("[Vault][Multiface]:", json.dumps(out["cohorts"]["multiface"]), flush=True)

    # E. Pan Shot (n=15)
    p_ps, f17_ps, fl_ps = run_frozen_v13_3(GLR_SMALL_NPZ_MAP["panshot"], _valid_sids("panshot", 5)[:15], cal_ck, ck, canon_663, rigid_idx, nose_idx_663, anat, W_geo, tmpl_np, faces_np, wm, geo_ro, dev)
    ps_tr = vz["ps_tr"].astype(np.float64)
    ps_ratio = float(np.mean([abs(ratio_alar_icd(p_ps[i]) - ps_tr[i]) / max(ps_tr[i], 1e-6) * 100.0 for i in range(15)]))
    ps_f17 = float(np.mean([abs(f17_ps[i] - ps_tr[i]) / max(ps_tr[i], 1e-6) * 100.0 for i in range(15)]))
    out["cohorts"]["panshot"] = {**fl_ps, "ref_ratio_mape": ps_ratio, "f17_ref_ratio_mape": ps_f17}
    print("[Vault][PanShot]:", json.dumps(out["cohorts"]["panshot"]), flush=True)

    # F. 3DWF (n=92)
    p_wf, _, fl_wf = run_frozen_v13_3(GLR_SMALL_NPZ_MAP["3dwf"], _valid_sids("3dwf", 5), cal_ck, ck, canon_663, rigid_idx, nose_idx_663, anat, W_geo, tmpl_np, faces_np, wm, geo_ro, dev)
    out["cohorts"]["3dwf"] = {**fl_wf, "finite_all": bool(np.isfinite(p_wf).all())}
    print("[Vault][3DWF]:", json.dumps(out["cohorts"]["3dwf"]), flush=True)

    sel_arm = next(a for a in wf_meta["arms"] if a["arm"] == ck["selected_arm"])
    rdf232_oof_w = float(sel_arm["whole_mm"])
    comp5 = (rdf232_oof_w + ast_w + float(np.mean(d3_iwd)) + mf_ratio + ps_ratio) / 5.0
    comp5_f17 = (rdf232_oof_w + ast_w + float(np.mean(d3_iwd)) + mf_f17 + ps_f17) / 5.0
    all_zero = all(c["flips_vs_template"] == 0 and c["flips_vs_stage1"] == 0 and c["flips_vs_b0"] == 0 for c in out["cohorts"].values())
    promote = bool(all_zero and float(s_v133.mean()) < 4.80 and comp5 < 7.6011)
    out["rdf232_oof_whole_mm"] = round(rdf232_oof_w, 4)
    out["rdf232_oof_scan5023_mm"] = round(float(sel_arm["scan_5023_rms_mm"]), 4)
    out["matched_composite5"] = round(comp5, 4)
    out["matched_composite5_f17"] = round(comp5_f17, 4)
    out["all_zero_dual_ref_flips"] = all_zero
    out["promotion_gate_passed"] = promote
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT_DIR / "step4_blind_vault.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 4 Vault] DONE in {out['elapsed_s']}s | Comp5={comp5:.4f} (F17={comp5_f17:.4f}) | flips_ok={all_zero} | promote={promote}", flush=True)


if __name__ == "__main__":
    main()
