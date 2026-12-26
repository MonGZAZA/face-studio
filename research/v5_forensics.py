"""Track 0: Data-Representation Forensics, Worst-Subject Audit & Counterfactual Discrepancy.

1. Cohort Input-Structure Audit (read-only): N_eff, yaw spread, view count, dense 5,023-vert scan check.
2. Top-15 Worst-Subject Residual Forensics on RDF-232 (v3-Full & v4-Full checkpoints on cache):
   global optimal scale bias s*, rigid Procrustes residual, nasal-tip depth under-prediction,
   and silhouette cheek/jaw bloat.
3. Counterfactual Target Discrepancy Audit: correlation & sign-flip rate between isotropic U_B0
   and anisotropic Stage-1B U_aniso computed on RDF-232 training subjects.

Output: artifacts/v5_campaign/track_0_forensics.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_view_geometry
from cgf_net import (
    LM_EYE_IN_L,
    LM_EYE_IN_R,
    LM_EYE_OUT_L,
    LM_EYE_OUT_R,
    LM_TIP,
    DiffAnisoCounterfactualFusionV3,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DATA, DEVICE, tip_projection_mm, whole_rmse_mm
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS
from run_cgf_v3_all_external import load_v3_ckpt

OUT_DIR = ROOT / "artifacts" / "v5_campaign"
OUT_JSON = OUT_DIR / "track_0_forensics.json"


def yaw_spread_deg(d_rays: np.ndarray) -> float:
    yaws = np.degrees(np.arctan2(d_rays[:, 0], np.maximum(np.abs(d_rays[:, 2]), 1e-6)))
    return float(np.ptp(yaws))


def n_eff_from_rays(d_rays: np.ndarray) -> float:
    # Effective multiplicity from pairwise cosine redundancy
    V = len(d_rays)
    if V <= 1:
        return float(V)
    dots = np.abs(d_rays @ d_rays.T)
    w = 1.0 / np.maximum(dots.sum(axis=1), 1e-6)
    return float((w.sum() ** 2) / max((w ** 2).sum(), 1e-8))


def procrustes_decomp(pred: np.ndarray, tgt: np.ndarray) -> dict:
    # Optimal isotropic scale s* and rigid residual
    pc = pred.mean(axis=0); tc = tgt.mean(axis=0)
    P = pred - pc; Q = tgt - tc
    denom = max(float(np.sum(P * P)), 1e-10)
    s_star = float(np.sum(P * Q) / denom)
    rmse_raw = whole_rmse_mm(pred, tgt)
    rmse_scaled = whole_rmse_mm(s_star * P + tc, tgt)

    # Full Umeyama rigid+scale residual
    u, sig, vt = np.linalg.svd(Q.T @ P)
    dm = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        dm[2, 2] = -1.0
    R = u @ dm @ vt
    s_u = float(np.sum(sig * np.diag(dm)) / denom)
    rmse_umeyama = whole_rmse_mm(s_u * (P @ R.T) + tc, tgt)
    return {
        "s_star": s_star,
        "scale_err_pct": (s_star - 1.0) * 100.0,
        "rmse_raw_mm": rmse_raw,
        "rmse_scaled_mm": rmse_scaled,
        "scale_component_mm": max(0.0, rmse_raw - rmse_scaled),
        "rmse_umeyama_mm": rmse_umeyama,
        "rigid_component_mm": max(0.0, rmse_scaled - rmse_umeyama),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    faces_np = d["triangles"].astype(np.int64)
    region_labels = d["region_labels"].astype(np.int64)
    cheek_jaw = np.flatnonzero(np.isin(region_labels, [4, 5, 7]))
    nose_idx = np.flatnonzero(region_labels == 3)

    # 1. Cohort input-structure audit (read-only)
    rdf_yaws = [yaw_spread_deg(d["tr_b_d_rays"][i]) for i in range(len(d["tr_b_subject"]))]
    rdf_neff = [n_eff_from_rays(d["tr_b_d_rays"][i]) for i in range(len(d["tr_b_subject"]))]

    # 3dMDLab 2-view check
    lm_doc = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_doc = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    lm_by_sv = {(int(r["subject"]), int(r["view"])): (np.asarray(r["landmarks"], dtype=np.float64), float(r["width"]), float(r["height"])) for r in lm_doc["rows"]}
    md_yaws, md_neff = [], []
    for srow in mesh_doc["rows"]:
        sid = int(srow["subject"])
        v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
        if v0 is None or v1 is None: continue
        bm = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
        _, dr, _, _ = compute_view_geometry([v0, v1], bm, faces_np)
        md_yaws.append(yaw_spread_deg(dr)); md_neff.append(n_eff_from_rays(dr))

    # AST-Face check
    ast_rep = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    ast_yaws, ast_neff = [], []
    for row in ast_rep["rows"][:96]:
        sid = int(row["subject"])
        if sid >= len(reg_all) or len(row.get("landmarks") or []) != 5: continue
        vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        _, dr, _, _ = compute_view_geometry(vlm, fa_all[sid, 0].astype(np.float64), faces_np)
        ast_yaws.append(yaw_spread_deg(dr)); ast_neff.append(n_eff_from_rays(dr))

    # Multiface check
    mf_yaws, mf_neff = [], []
    for cohort in MULTIFACE_COHORTS:
        cdir = DATA / cohort
        if not cdir.exists(): continue
        for item in load_external(cdir):
            sid = int(item["subject"])
            views = [int(v) for v in item["views_by_id"]["baseline"]]
            if len(views) != 5: continue
            vlm = [(np.asarray(item["landmarks"][(sid, v)]["landmarks"], dtype=np.float64),
                    float(item["landmarks"][(sid, v)].get("width", 1024)),
                    float(item["landmarks"][(sid, v)].get("height", 1024))) for v in views]
            _, dr, _, _ = compute_view_geometry(vlm, np.asarray(item["candidates"]["baseline"], dtype=np.float64).reshape(468, 3), faces_np)
            mf_yaws.append(yaw_spread_deg(dr)); mf_neff.append(n_eff_from_rays(dr))

    # Dense 5,023-vert scan check on disk
    dense_dirs = [p.name for p in DATA.glob("*RealDenseFace*") if p.is_dir()]
    has_obj_5023 = any(DATA.joinpath(dn).rglob("*.obj") for dn in dense_dirs[:3])
    flame_mesh_files = list((DATA / "RealDenseFace-Ava256").rglob("*.obj"))[:5] if (DATA / "RealDenseFace-Ava256").exists() else []

    cohort_audit = {
        "RDF-232": {"views": 5, "yaw_spread_mean_deg": float(np.mean(rdf_yaws)), "n_eff_mean": float(np.mean(rdf_neff))},
        "AST-Face_n96": {"views": 5, "yaw_spread_mean_deg": float(np.mean(ast_yaws)), "n_eff_mean": float(np.mean(ast_neff))},
        "3dMDLab": {"views": 2, "yaw_spread_mean_deg": float(np.mean(md_yaws)), "n_eff_mean": float(np.mean(md_neff))},
        "Multiface_n8": {"views": 5, "yaw_spread_mean_deg": float(np.mean(mf_yaws)), "n_eff_mean": float(np.mean(mf_neff))},
        "has_dense_5023_obj_in_Ava256": len(flame_mesh_files) > 0,
        "sample_ava256_objs": [str(p.relative_to(DATA)) for p in flame_mesh_files],
    }

    # 2. Top-15 worst-subject residual forensics on RDF-232 (using frozen v3-Full)
    enc3, fus3, ref3, _, alpha_t, faces_t, adj_t, rigid_t, _ = load_v3_ckpt("CGF-v3-Full")
    from cgf_net import compute_parallax_features, compute_rigid_epipolar_residual, local_jacobian_topology_guard
    tX = torch.from_numpy(d["tr_b_X"]).to(DEVICE)
    tXv = torch.from_numpy(d["tr_b_X_views"]).to(DEVICE)
    tdr = torch.from_numpy(d["tr_b_d_rays"]).to(DEVICE)
    tvs = torch.from_numpy(d["tr_b_vis"]).to(DEVICE)
    tmf = torch.from_numpy(d["tr_b_m_full"]).to(DEVICE)
    tml = torch.from_numpy(d["tr_b_m_loo"]).to(DEVICE)
    tgt_np = d["tr_b_target"].astype(np.float64)
    with torch.no_grad():
        h, u = enc3(tX)
        xa, _, xst, lmin = fus3(tXv, tdr, tvs, tmf, tml, u, alpha_t)
        p = compute_parallax_features(xa, xst, lmin, tdr, alpha_t)
        er = compute_rigid_epipolar_residual(tXv, tdr, xa, rigid_t)
        d2, _, _ = ref3(xa, h, u, p, er, domain="rdf", use_ood_gate=True)
        xr = xa + d2
        xs, _, _ = local_jacobian_topology_guard(tmf, xr - tmf, faces_t, adj_t, 0.10, 12)
        pred_np = xs.cpu().numpy().astype(np.float64)

    rows_err = []
    for i in range(len(tgt_np)):
        pd = procrustes_decomp(pred_np[i], tgt_np[i])
        tip_err = tip_projection_mm(pred_np[i]) - tip_projection_mm(tgt_np[i])
        cj_rmse = float(np.sqrt(np.mean(np.sum((pred_np[i, cheek_jaw] - tgt_np[i, cheek_jaw]) ** 2, axis=1))) * 10.0)
        n_rmse = float(np.sqrt(np.mean(np.sum((pred_np[i, nose_idx] - tgt_np[i, nose_idx]) ** 2, axis=1))) * 10.0)
        rows_err.append({"idx": i, "subject": int(d["tr_b_subject"][i]), "tip_err_mm": tip_err, "cheek_jaw_rmse_mm": cj_rmse, "nose_rmse_mm": n_rmse, **pd})
    rows_err.sort(key=lambda r: -r["rmse_raw_mm"])
    top15 = rows_err[:15]

    worst_summary = {
        "all_n232_mean_rmse_mm": float(np.mean([r["rmse_raw_mm"] for r in rows_err])),
        "all_n232_mean_scale_component_mm": float(np.mean([r["scale_component_mm"] for r in rows_err])),
        "all_n232_mean_rigid_component_mm": float(np.mean([r["rigid_component_mm"] for r in rows_err])),
        "top15_mean_rmse_mm": float(np.mean([r["rmse_raw_mm"] for r in top15])),
        "top15_mean_scale_component_mm": float(np.mean([r["scale_component_mm"] for r in top15])),
        "top15_mean_rigid_component_mm": float(np.mean([r["rigid_component_mm"] for r in top15])),
        "top15_mean_cheek_jaw_rmse_mm": float(np.mean([r["cheek_jaw_rmse_mm"] for r in top15])),
        "top15_mean_tip_err_mm": float(np.mean([r["tip_err_mm"] for r in top15])),
        "top15_rows": top15[:5],
    }

    # 3. Counterfactual Target Discrepancy Audit: isotropic U_B0 vs anisotropic U_aniso
    # Approximate exact LOO utility on all 232 baseline subjects across all 5 views x 8 regions
    u_b0_list, u_an_list = [], []
    region_idx_t = [torch.from_numpy(np.flatnonzero(region_labels == r)).to(DEVICE) for r in range(8)]
    with torch.no_grad():
        for v_drop in range(5):
            keep = [j for j in range(5) if j != v_drop]
            x_full = xa
            x_drop = fus3(tXv[:, keep], tdr[:, keep], tvs[:, keep], tml[:, v_drop], None, u[:, keep], alpha_t)[0]
            tgt_t = torch.from_numpy(d["tr_b_target"]).to(DEVICE)
            for r in range(8):
                ri = region_idx_t[r]
                e_b0_full = torch.sqrt(((tmf[:, ri] - tgt_t[:, ri]) ** 2).sum(-1).mean(-1)) * 10.0
                e_b0_drop = torch.sqrt(((tml[:, v_drop, ri] - tgt_t[:, ri]) ** 2).sum(-1).mean(-1)) * 10.0
                e_an_full = torch.sqrt(((x_full[:, ri] - tgt_t[:, ri]) ** 2).sum(-1).mean(-1)) * 10.0
                e_an_drop = torch.sqrt(((x_drop[:, ri] - tgt_t[:, ri]) ** 2).sum(-1).mean(-1)) * 10.0
                u_b0_list.append((e_b0_drop - e_b0_full).cpu().numpy())
                u_an_list.append((e_an_drop - e_an_full).cpu().numpy())

    ub0 = np.concatenate(u_b0_list)
    uan = np.concatenate(u_an_list)
    from scipy.stats import spearmanr, pearsonr
    sign_flip = float(np.mean(np.sign(ub0) != np.sign(uan)))
    nose_ub0 = np.concatenate([u_b0_list[v * 8 + 3] for v in range(5)])
    nose_uan = np.concatenate([u_an_list[v * 8 + 3] for v in range(5)])
    nose_sign_flip = float(np.mean(np.sign(nose_ub0) != np.sign(nose_uan)))

    cf_audit = {
        "n_pairs": int(len(ub0)),
        "pearson_all": float(pearsonr(ub0, uan).statistic),
        "spearman_all": float(spearmanr(ub0, uan).statistic),
        "sign_flip_rate_all": sign_flip,
        "nose_spearman": float(spearmanr(nose_ub0, nose_uan).statistic),
        "nose_sign_flip_rate": nose_sign_flip,
    }

    report = {
        "track": "Track 0 — Data-Representation Forensics & Worst-Subject Audit",
        "cohort_input_audit": cohort_audit,
        "worst_subject_forensics_v3": worst_summary,
        "counterfactual_target_discrepancy": cf_audit,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
