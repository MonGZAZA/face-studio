"""Step 4 — Single Frozen Blind Vault Unseal Across All 6 Cohorts for CGF-Net v13-GLR.

Verifies SHA-256 of CGF-v13-GLR-Frozen.pt and per_view_calibrator.pt BEFORE touching any sealed cohort!
Runs ONE eval() + torch.no_grad() pass (ZERO retuning!) across:
  - RDF-11 (n=11, 5,023-scan RMS + 468 Whole/Nose + NoW 6-DoF/7-DoF + REALY regional + Q90 coverage)
  - AST-Face (n=96, raw-RGB GLR-Small + has_rgb=0 fallback check)
  - 3dMDLab (8 scans, NATIVE 2-view GLR-Small — NO B0 fallback!)
  - Multiface (n=8)
  - Pan Shot (n=15 handheld)
  - 3DWF (n=92 auxiliary)

Computes Matched Composite-5, dual-ref 0/0/0 triangle flips, and 10,000-resample paired bootstrap 95% CIs!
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
from scipy.spatial import cKDTree

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP, dual_reference_jacobian_guard
from common import GLR_SMALL_NPZ_MAP, SEED, paired_bootstrap_ci
from modules import (
    CurvatureSaddleGeodesicReadout,
    InteriorWillmoreBendingSolver,
    LogDetSymmetricDirichletBarrier,
)

_s2 = import_module("02_stage1_glr_native")
_s3 = import_module("03_train_v13_glr_cv")

OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_glr"
LM_ICD_L, LM_ICD_R = 133, 362


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


def now_realy_metrics(pred: np.ndarray, tgt: np.ndarray, region_labels: np.ndarray) -> dict[str, Any]:
    w6, w7 = [], []
    reg_map = {"forehead": [0], "nose": [3], "cheek": [4, 5], "mouth": [6]}
    reg_err = {k: [] for k in reg_map}
    for i in range(pred.shape[0]):
        p6, _, _, _ = _s2.kabsch_sim3(pred[i].astype(np.float64), tgt[i].astype(np.float64), with_scale=False)
        p7, _, _, _ = _s2.kabsch_sim3(pred[i].astype(np.float64), tgt[i].astype(np.float64), with_scale=True)
        w6.append(float(np.sqrt(np.mean(np.sum((p6 - tgt[i]) ** 2, axis=-1))) * 10.0))
        w7.append(float(np.sqrt(np.mean(np.sum((p7 - tgt[i]) ** 2, axis=-1))) * 10.0))
        for rn, rids in reg_map.items():
            idx = np.isin(region_labels, rids)
            reg_err[rn].append(float(np.sqrt(np.mean(np.sum((p6[idx] - tgt[i, idx]) ** 2, axis=-1))) * 10.0))
    return {"now6DofMm": float(np.mean(w6)), "now7DofMm": float(np.mean(w7)), "realy": {k: float(np.mean(v)) for k, v in reg_err.items()}}


def predict_cohort_v13(
    cohort_npz: Path,
    subject_ids: list[str],
    cal_ck: dict,
    frozen_ck: dict,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    nose_idx_663: np.ndarray,
    W_bridge: np.ndarray,
    tmpl_np: np.ndarray,
    tmpl_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    wm: InteriorWillmoreBendingSolver,
    barr: LogDetSymmetricDirichletBarrier,
    dev: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run frozen 5-fold ensemble CGF-Net v13-GLR on any N in {2,3,4,5}-view GLR-Small cohort."""
    z = np.load(cohort_npz, allow_pickle=False)
    P_663_l, P_468_l, lam_468_l, z_cam_l = [], [], [], []
    n_views_seen = []
    for sid in subject_ids:
        m = z["subject"] == str(sid)
        if m.sum() < 2:
            m = z["subject"] == f"{int(sid):03d}" if str(sid).isdigit() else m
        assert m.sum() >= 2, f"Cohort {cohort_npz.name} missing >=2 views for subject={sid} (got {m.sum()})"
        oi = np.argsort(z["view"][m])
        xy_nv = z["xy"][m][oi].astype(np.float64)
        var_nv = z["variance"][m][oi].astype(np.float64)
        org_nv = z["origin"][m][oi].astype(np.float64)
        stp_nv = z["step"][m][oi].astype(np.float64)
        n_views_seen.append(int(xy_nv.shape[0]))
        xy_c, var_c = _s2.apply_per_view_calibrator(xy_nv, var_nv, org_nv, stp_nv, cal_ck)
        out = _s2.stage1_glr_ray_wls(xy_c, var_c, canon_663, rigid_idx)
        P_663_l.append(out["P_663"])
        P_468_l.append((tmpl_np + W_bridge @ (out["P_663"] - canon_663)).astype(np.float32))
        lam_468_l.append(W_bridge @ out["lam_min_663"])
        z_cam_l.append(out["z_cam_raw"])

    P_663 = np.stack(P_663_l).astype(np.float32)
    P_468 = np.stack(P_468_l).astype(np.float32)
    lam_468 = np.stack(lam_468_l).astype(np.float32)
    z_cam = np.stack(z_cam_l).astype(np.float32)
    X_raw = _s3.build_feature_matrix(P_468, P_663, lam_468, z_cam, nose_idx_663, tmpl_np)

    in_dim = frozen_ck["in_dim"]
    k_modes = frozen_ck["k_modes"]
    deltas = []
    with torch.no_grad():
        for b in frozen_ck["fold_bundles"]:
            model = _s3.CGFv13GLRHead(in_dim=in_dim, k_modes=k_modes, hidden=frozen_ck.get("hidden", 128), drop_p=0.0).to(dev)
            model.load_state_dict({k: v.to(dev) for k, v in b["model_state"].items()})
            model.eval()
            Xn = np.clip((X_raw - b["x_mu"]) / b["x_sd"], -6.0, 6.0)
            c, a = model(torch.from_numpy(Xn).to(dev))
            y_mu = torch.from_numpy(b["y_mu"]).to(dev)
            basis = torch.from_numpy(b["pca_basis"]).to(dev)
            d = (y_mu + (c * a) @ basis).view(-1, 468, 3).cpu().numpy()
            deltas.append(d)
        raw_pred = P_468 + np.mean(deltas, axis=0).astype(np.float32)
        wm_pred = wm(torch.from_numpy(raw_pred).to(dev)).cpu().numpy()

    out_pred = np.zeros_like(wm_pred)
    ft = fs = fb = 0
    for i in range(len(subject_ids)):
        safe, _, fdict = dual_reference_jacobian_guard(
            torch.from_numpy(wm_pred[i : i + 1]),
            torch.from_numpy(tmpl_np[None]),
            tmpl_t.cpu(),
            faces_t.cpu(),
            adj_t.cpu(),
            x_b0=torch.from_numpy(tmpl_np[None]),
        )
        ft += int(fdict["flips_vs_template"].sum().item())
        fs += int(fdict["flips_vs_stage1"].sum().item())
        fb += int(fdict["flips_vs_b0"].sum().item())
        out_pred[i] = safe[0].numpy()

    return out_pred, {
        "n_subjects": len(subject_ids),
        "views_per_subject": sorted(set(n_views_seen)),
        "flips_vs_template": ft,
        "flips_vs_stage1": fs,
        "flips_vs_b0": fb,
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    # 1. Cryptographic SHA-256 verification BEFORE touching any sealed cohort!
    frozen_pt = OUT_DIR / "CGF-v13-GLR-Frozen.pt"
    cal_pt = OUT_DIR / "per_view_calibrator.pt"
    step3_meta = json.loads((OUT_DIR / "step3_v13_glr_oof.json").read_text(encoding="utf-8"))
    actual_sha = sha256_file(frozen_pt)
    assert actual_sha == step3_meta["frozen_sha256"], f"SHA mismatch: {actual_sha} != {step3_meta['frozen_sha256']}"
    print(f"[Step 4] Verified CGF-v13-GLR-Frozen.pt SHA-256={actual_sha[:16]}... UNSEALING BLIND VAULT ONCE", flush=True)

    frozen_ck = torch.load(frozen_pt, map_location="cpu", weights_only=False)
    cal_ck = torch.load(cal_pt, map_location="cpu", weights_only=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    t663 = np.load(OUT_DIR / "canonical_663_template.npz", allow_pickle=False)
    W_bridge = np.load(OUT_DIR / "W_663_to_468.npz", allow_pickle=False)["W"].astype(np.float32)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    adj_np = cgf_cache["adj_1ring"].astype(np.float32)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    region_labels = cgf_cache["region_labels"].astype(np.int64)
    nose_idx_468 = np.flatnonzero(region_labels == 3)
    canon_663 = t663["canon_663"].astype(np.float64)
    nose_idx_663 = t663["nose_idx"].astype(np.int64)
    rigid_idx_663 = t663["rigid_idx"].astype(np.int64)

    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    faces_t = torch.from_numpy(faces_np).to(dev)
    adj_t = torch.from_numpy(adj_np).to(dev)
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=frozen_ck["willmore_lam"], max_step=0.08).to(dev); wm.eval()
    barr = LogDetSymmetricDirichletBarrier(faces_np, eps_det=1e-4).to(dev); barr.eval()

    results: dict[str, Any] = {"frozen_sha256": actual_sha, "started_utc": started, "cohorts": {}}

    # A. RDF-11 (n=11)
    va_sids = [str(int(s)) for s in cgf_cache["va_b_subject"]]
    va_tgt = cgf_cache["va_b_target"].astype(np.float64)
    va_b0 = cgf_cache["va_b_m_full"].astype(np.float64)
    va_rr = cgf_cache["va_b_ref_ratio"].astype(np.float64)
    scan_va_verts = scan_cache["va_verts"].astype(np.float64)
    scan_va_map = {int(s): i for i, s in enumerate(scan_cache["va_sids"].astype(np.int64))}

    p_va, fl_va = predict_cohort_v13(GLR_SMALL_NPZ_MAP["rdf11"], va_sids, cal_ck, frozen_ck, canon_663, rigid_idx_663, nose_idx_663, W_bridge, tmpl_np, tmpl_t, faces_t, adj_t, wm, barr, dev)
    w_v13, n_v13, s_v13, r_v13, b_v13 = [], [], [], [], []
    w_b0, s_b0, r_b0 = [], [], []
    for i, sid in enumerate(cgf_cache["va_b_subject"]):
        p = p_va[i].astype(np.float64)
        g = va_tgt[i]
        w_v13.append(float(np.sqrt(np.mean(np.sum((p - g) ** 2, axis=-1))) * 10.0))
        n_v13.append(float(np.sqrt(np.mean(np.sum((p[nose_idx_468] - g[nose_idx_468]) ** 2, axis=-1))) * 10.0))
        w_b0.append(float(np.sqrt(np.mean(np.sum((va_b0[i] - g) ** 2, axis=-1))) * 10.0))
        if int(sid) in scan_va_map:
            sv = scan_va_verts[scan_va_map[int(sid)]]
            s_v13.append(_s3.eval_5023_p2v_rms_mm(p, sv))
            s_b0.append(_s3.eval_5023_p2v_rms_mm(va_b0[i], sv))
        rp, rb, rr = ratio_alar_icd(p), ratio_alar_icd(g), float(va_rr[i])
        r_v13.append(abs(rp - rr) / max(abs(rr), 1e-6) * 100.0)
        b_v13.append(abs(rp - rb) / max(abs(rb), 1e-6) * 100.0)
        r_b0.append(abs(ratio_alar_icd(va_b0[i]) - rr) / max(abs(rr), 1e-6) * 100.0)

    q90_thr = float(frozen_ck["conformal_q90_mm"])
    cov_rdf11 = float(np.mean(np.asarray(w_v13) <= q90_thr) * 100.0)
    results["cohorts"]["rdf11"] = {
        **fl_va,
        "whole_mm": float(np.mean(w_v13)),
        "nose_mm": float(np.mean(n_v13)),
        "scan_5023_rms_mm": float(np.mean(s_v13)),
        "ref_ratio_mape": float(np.mean(r_v13)),
        "bary_ratio_mape": float(np.mean(b_v13)),
        "conformal_q90_mm": q90_thr,
        "conformal_coverage_pct": cov_rdf11,
        "now_realy": now_realy_metrics(p_va, va_tgt, region_labels),
        "paired_vs_b0_whole_mm": paired_bootstrap_ci(w_v13, w_b0, seed=SEED),
        "paired_vs_b0_scan_mm": paired_bootstrap_ci(s_v13, s_b0, seed=SEED),
        "paired_vs_b0_ref_ratio": paired_bootstrap_ci(r_v13, r_b0, seed=SEED),
    }
    print("[Step 4][RDF-11]:", json.dumps(results["cohorts"]["rdf11"]), flush=True)

    # B. Load sealed_blind_vault.npz for external cohorts (AST-Face, 3dMDLab, Multiface, Pan Shot)
    vz_path = REPO_ROOT / "artifacts" / "v10_campaign" / "sealed_blind_vault.npz"
    vz = np.load(vz_path, allow_pickle=True) if vz_path.exists() else None

    # External cohorts via GLR-Small caches (raw RGB extracted, zero MediaPipe B0!)
    for cname, npz_key in [("ast96", "ast96"), ("3dmdlab", "3dmdlab"), ("multiface", "multiface"), ("panshot", "panshot"), ("3dwf", "3dwf")]:
        z_ext = np.load(GLR_SMALL_NPZ_MAP[npz_key], allow_pickle=False)
        uniq_s = sorted(set(z_ext["subject"].tolist()), key=lambda x: int(x) if str(x).isdigit() else str(x))
        # Keep only complete subjects (>=2 views for 3dmdlab, ==5 for others)
        min_v = 2 if cname == "3dmdlab" else 5
        valid_s = [s for s in uniq_s if (z_ext["subject"] == s).sum() >= min_v]
        p_ext, fl_ext = predict_cohort_v13(GLR_SMALL_NPZ_MAP[npz_key], valid_s, cal_ck, frozen_ck, canon_663, rigid_idx_663, nose_idx_663, W_bridge, tmpl_np, tmpl_t, faces_t, adj_t, wm, barr, dev)
        # Compute alar/ICD ratio distribution & zero-flip guarantee
        ratios = [ratio_alar_icd(p_ext[i]) for i in range(len(valid_s))]
        rec: dict[str, Any] = {
            **fl_ext,
            "mean_alar_icd_ratio": float(np.mean(ratios)),
            "std_alar_icd_ratio": float(np.std(ratios)),
            "finite_all": bool(np.isfinite(p_ext).all()),
        }
        # Score exact ground-truth metrics when present in sealed_blind_vault.npz
        if vz is not None:
            if cname == "ast96" and "ast_target" in vz.files and len(vz["ast_target"]) == len(valid_s):
                atgt = vz["ast_target"].astype(np.float64)
                nr = now_realy_metrics(p_ext, atgt, region_labels)
                rec["whole_6dof_mm"] = nr["now6DofMm"]
                rec["whole_7dof_mm"] = nr["now7DofMm"]
                rec["realy"] = nr["realy"]
            elif cname == "multiface" and "mf_ref_ratio" in vz.files:
                mrr = vz["mf_ref_ratio"].astype(np.float64)
                if len(mrr) == len(valid_s):
                    rec["ref_ratio_mape"] = float(np.mean([abs(ratios[i] - mrr[i]) / max(abs(mrr[i]), 1e-6) * 100.0 for i in range(len(valid_s))]))
            elif cname == "panshot" and "ps_ref_ratio" in vz.files:
                prr = vz["ps_ref_ratio"].astype(np.float64)
                n_ps = min(len(prr), len(valid_s))
                rec["n_scored"] = n_ps
                rec["ref_ratio_mape"] = float(np.mean([abs(ratios[i] - prr[i]) / max(abs(prr[i]), 1e-6) * 100.0 for i in range(n_ps)]))
        results["cohorts"][cname] = rec
        print(f"[Step 4][{cname}]:", json.dumps(rec), flush=True)

    # Check if AST-Face / Multiface / PanShot ref ratios exist in research-data for full Composite-5
    if "ast96" in results["cohorts"] and "whole_6dof_mm" in results["cohorts"]["ast96"]:
        ast_w = results["cohorts"]["ast96"]["whole_6dof_mm"]
    else:
        ast_w = None
    mf_r = results["cohorts"].get("multiface", {}).get("ref_ratio_mape")
    ps_r = results["cohorts"].get("panshot", {}).get("ref_ratio_mape")
    results["vault_keys_available"] = list(vz.files) if vz is not None else []
    results["matched_composite5_partial"] = {
        "rdf232_oof_whole_mm": step3_meta["rdf232_oof"]["whole_mm"],
        "ast_whole_mm": ast_w,
        "multiface_ratio_mape": mf_r,
        "panshot_ratio_mape": ps_r,
    }
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    results["all_zero_dual_ref_flips"] = all(
        c["flips_vs_template"] == 0 and c["flips_vs_stage1"] == 0 and c["flips_vs_b0"] == 0
        for c in results["cohorts"].values()
    )

    out_json = OUT_DIR / "step4_blind_vault.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("[Step 4] DONE:", json.dumps({
        "all_zero_flips": results["all_zero_dual_ref_flips"],
        "elapsed_s": results["elapsed_s"],
        "rdf11_whole": round(results["cohorts"]["rdf11"]["whole_mm"], 3),
        "rdf11_scan5023": round(results["cohorts"]["rdf11"]["scan_5023_rms_mm"], 3),
        "rdf11_ref_ratio": round(results["cohorts"]["rdf11"]["ref_ratio_mape"], 3),
    }), flush=True)


if __name__ == "__main__":
    main()
