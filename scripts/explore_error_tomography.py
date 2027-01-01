"""Phase 1 — Deep Error Tomography of CGF-Net v15-Unified (RDF-232 5-Fold OOF).

Maps every millimeter of residual error against ground-truth 5,023-vertex laser scans:
  1. Normal vs. Tangent error split + 6-DoF vs. 7-DoF (scale-aligned) RMS
  2. Cotangent Laplacian spectral frequency decomposition (DC, Low 1-15, Mid 16-80, High 81-467)
  3. Anatomical region heatmap (8 cache regions + fine nasal/midface subregions) + tail-10% outlier noses
  4. Morphometric slopes (tipSlope, alarSlope, dorsal hump retention)
  5. View-geometry failure correlations (z_cam, yaw span, lighting asymmetry, MP-vs-GLR, guard loss)

STRICT SANDBOX: NEVER reads sealed_blind_vault.npz or Texas 3DFRD.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_5_hybrid"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_6_hybrid"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v14_stages" / "stage_w1"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_nextgen_p1_costvol"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_p5_foundation_distill"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v15_marathon"))

from common import SEED
from modules import InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import build_orifice_mask, localized_one_ring_relaxation_guard

_p5a = import_module("01_gnm10k_pretrain")
_p1 = import_module("ray_cost_volume")

OUT_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> np.ndarray:
    """Align src [N,3] to dst [N,3] via rigid (6-DoF) or similarity (7-DoF) Umeyama."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    d = np.linalg.det(U @ Vt)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = U @ D @ Vt
    if with_scale:
        var_s = float(np.sum(sc ** 2) / len(src))
        scale = float(np.sum(S * np.diag(D)) / max(var_s, 1e-12))
    else:
        scale = 1.0
    return (scale * (sc @ R.T)) + mu_d


def linear_slope(pred: np.ndarray, gt: np.ndarray) -> float:
    xc = gt - gt.mean()
    denom = float(np.sum(xc ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(xc * (pred - pred.mean())) / denom)


def safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0}
    pr, pp = pearsonr(x[mask], y[mask])
    sr, sp = spearmanr(x[mask], y[mask])
    return {
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(f"{pp:.2e}"),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": float(f"{sp:.2e}"),
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1 Tomography] Device={dev} ({started})")

    # Load only RDF-232 dev caches (NEVER sealed_blind_vault.npz!)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    hc = np.load(REPO_ROOT / "artifacts" / "cgf_v13_5_hybrid" / "v13_5_hybrid_dev_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    w2_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w2" / "w2_nasal_obs_cache.npz", allow_pickle=False)
    wgeo_z = np.load(REPO_ROOT / "artifacts" / "cgf_v13_2_glr" / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    p1_cache = np.load(REPO_ROOT / "artifacts" / "agent1_nextgen_p1_costvol" / "p1_costvol_cache.npz", allow_pickle=False)
    p1_frozen = torch.load(REPO_ROOT / "artifacts" / "agent1_nextgen_p1_costvol" / "p1_costvol_frozen.pt", map_location="cpu", weights_only=False)
    pre_ck = torch.load(REPO_ROOT / "artifacts" / "agent1_p5_foundation_distill" / "gnm10k_pretrained_trunk.pt", map_location="cpu", weights_only=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float32)
    tr_m_full = cgf_cache["tr_b_m_full"].astype(np.float32)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)
    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))

    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(dev)

    X_b0 = hc["X_b0"].astype(np.float32)
    X_v12 = hc["X_v12"].astype(np.float32)
    s1_v12 = hc["s1_v12"].astype(np.float32)
    X_w1 = np.load(REPO_ROOT / "artifacts" / "agent1_p4_metric_scale" / "stage_w1_oof_e0.npy").astype(np.float32)

    # ------------------------------------------------------------------
    # 0. Reproduce exact CGF-v15-Marathon 5-fold OOF baseline
    # ------------------------------------------------------------------
    ap_mask = build_orifice_mask(faces_np)
    ap_mask_t = torch.from_numpy(ap_mask).to(dev)[None, :, None]
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.015, max_step=0.06).to(dev)
    wm.eval()

    disp_663 = (w1_data["env0_clean5_P663_k"].astype(np.float32) - canon_663[None]).reshape(n, -1)
    X_g = np.clip((disp_663 - pre_ck["x_mu"]) / pre_ck["x_sd"], -6.0, 6.0)
    Xt_g = torch.from_numpy(X_g).to(dev)
    Yt_g = torch.from_numpy(tr_tgt - X_w1).to(dev)

    oof_raw = np.zeros_like(X_w1)
    for fi, (tr_i, va_i) in enumerate(folds):
        torch.manual_seed(SEED + fi)
        trunk = _p5a.GNM10KPretrainedTrunk(1989, 48, 1404).to(dev)
        trunk.load_state_dict({k: v.to(torch.float32).to(dev) for k, v in pre_ck["state_dict_fp16"].items()})
        opt = torch.optim.AdamW(trunk.parameters(), lr=3.5e-4, weight_decay=2.5e-2)
        for _ in range(32):
            trunk.train()
            d_pred = trunk(Xt_g[tr_i]).view(-1, 468, 3) * 0.24 * ap_mask_t
            loss = torch.mean((d_pred - Yt_g[tr_i] * ap_mask_t) ** 2) + 0.05 * torch.mean(torch.relu(torch.norm(d_pred, dim=-1) - 0.55) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        trunk.eval()
        with torch.no_grad():
            d_va = trunk(Xt_g[va_i]).view(-1, 468, 3) * 0.24 * ap_mask_t
            oof_raw[va_i] = wm(torch.from_numpy(X_w1[va_i]).to(dev) + d_va).cpu().numpy()

    cv_clean = p1_cache["cv_clean"].astype(np.float32)
    nrms = p1_cache["normals"].astype(np.float32)
    S_cot_t = torch.as_tensor(p1_frozen["S_cot"], dtype=torch.float32, device=dev)
    reg_oh = np.asarray(p1_frozen["reg_oh"], dtype=np.float32)
    oof_p1 = np.zeros_like(X_w1)
    for fi, (_, va_i) in enumerate(folds):
        fs = p1_frozen["fold_states"][fi]
        p1_net = _p1.CotangentNormalDispNet(15).to(dev)
        p1_net.load_state_dict({k: v.to(torch.float32).to(dev) for k, v in fs["state_fp16"].items()})
        p1_net.eval()
        mu_q = np.asarray(fs["mu"], dtype=np.float16).astype(np.float32)
        sd_q = np.asarray(fs["sd"], dtype=np.float16).astype(np.float32)
        ro = np.broadcast_to(reg_oh[None], (len(va_i), 468, reg_oh.shape[-1]))
        with torch.no_grad():
            fc = torch.from_numpy(np.concatenate([np.clip((cv_clean[va_i] - mu_q) / sd_q, -5.0, 5.0), ro], axis=-1).astype(np.float32)).to(dev)
            ec = torch.from_numpy(cv_clean[va_i, :, 1]).to(dev)
            dz_c = p1_net(fc, ec, 1.0, S_cot_t).cpu().numpy()
            oof_p1[va_i] = oof_raw[va_i] + (dz_c * ap_mask[None])[..., None] * nrms[va_i]

    oof_safe, ret_pct, flips = localized_one_ring_relaxation_guard(oof_p1, X_v12, tmpl_np, s1_v12, X_b0, faces_np)
    e_v15 = eval_5023_rms_mm(oof_safe, scans_cm, scan_faces_t)
    e_raw = eval_5023_rms_mm(oof_raw, scans_cm, scan_faces_t)
    e_p1 = eval_5023_rms_mm(oof_p1, scans_cm, scan_faces_t)
    e_w1 = eval_5023_rms_mm(X_w1, scans_cm, scan_faces_t)
    e_v12 = eval_5023_rms_mm(X_v12, scans_cm, scan_faces_t)

    print(f"  Baseline v15-safe 5023={e_v15.mean():.4f} mm | raw={e_raw.mean():.4f} mm | p1={e_p1.mean():.4f} mm | W1={e_w1.mean():.4f} mm | v12={e_v12.mean():.4f} mm | ret={ret_pct:.2f}% | flips={flips}")

    np.savez_compressed(
        OUT_DIR / "baseline_v15_oof.npz",
        oof_safe=oof_safe,
        oof_raw=oof_raw,
        oof_p1=oof_p1,
        X_w1=X_w1,
        X_v12=X_v12,
        s1_v12=s1_v12,
        X_b0=X_b0,
        tr_tgt=tr_tgt,
        tr_sids=tr_sids,
        e_v15_5023=e_v15,
        e_raw_5023=e_raw,
        e_p1_5023=e_p1,
        e_w1_5023=e_w1,
        e_v12_5023=e_v12,
    )

    # ------------------------------------------------------------------
    # 1. Normal vs. Tangent Error Split on 5,023-vertex Laser Scans
    #    + 6-DoF vs 7-DoF (scale-aligned) comparison
    # ------------------------------------------------------------------
    res_468_mm = (oof_safe - tr_tgt) * 10.0  # [232, 468, 3]
    res_raw_mm = (oof_raw - tr_tgt) * 10.0
    res_p1_mm = (oof_p1 - tr_tgt) * 10.0

    # Closest point on 5,023-vertex laser scan triangle mesh for every vertex
    scan_res_vec_mm = np.zeros((n, 468, 3), dtype=np.float32)
    scan_res_n_mm = np.zeros((n, 468), dtype=np.float32)
    scan_res_t_mm = np.zeros((n, 468), dtype=np.float32)
    scan_dist_mm = np.zeros((n, 468), dtype=np.float32)
    scan_dist_7dof_mm = np.zeros((n, 468), dtype=np.float32)
    whole_6dof = np.zeros(n, dtype=np.float64)
    whole_7dof = np.zeros(n, dtype=np.float64)
    tgt_n_signed_mm = np.zeros((n, 468), dtype=np.float32)
    tgt_t_norm_mm = np.zeros((n, 468), dtype=np.float32)

    with torch.no_grad():
        for i in range(n):
            p = torch.from_numpy(oof_safe[i]).to(dev)
            sv = torch.from_numpy(scans_cm[i]).to(dev)
            cp, sn, d_cm = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
            vec_mm = ((p - cp) * 10.0).cpu().numpy()
            sn_np = sn.cpu().numpy()
            n_comp = np.sum(vec_mm * sn_np, axis=-1)
            t_vec = vec_mm - n_comp[:, None] * sn_np
            t_comp = np.linalg.norm(t_vec, axis=-1)
            scan_res_vec_mm[i] = vec_mm
            scan_res_n_mm[i] = n_comp
            scan_res_t_mm[i] = t_comp
            scan_dist_mm[i] = d_cm.cpu().numpy() * 10.0

            # Also decompose 468-correspondence residual along vertex normal
            n468 = nrms[i]
            n468_unit = n468 / np.maximum(np.linalg.norm(n468, axis=-1, keepdims=True), 1e-8)
            nc468 = np.sum(res_468_mm[i] * n468_unit, axis=-1)
            tc468 = np.linalg.norm(res_468_mm[i] - nc468[:, None] * n468_unit, axis=-1)
            tgt_n_signed_mm[i] = nc468
            tgt_t_norm_mm[i] = tc468

            # 6-DoF vs 7-DoF aligned 468
            p6 = umeyama_align(oof_safe[i], tr_tgt[i], with_scale=False)
            p7 = umeyama_align(oof_safe[i], tr_tgt[i], with_scale=True)
            whole_6dof[i] = float(np.sqrt(np.mean(np.sum((p6 - tr_tgt[i]) ** 2, axis=-1))) * 10.0)
            whole_7dof[i] = float(np.sqrt(np.mean(np.sum((p7 - tr_tgt[i]) ** 2, axis=-1))) * 10.0)

            # 7-DoF aligned distance to 5,023 scan
            p7_t = torch.from_numpy(p7.astype(np.float32)).to(dev)
            _, _, d7_cm = closest_point_on_scan_gpu(p7_t, sv, scan_faces_t, chunk=768)
            scan_dist_7dof_mm[i] = d7_cm.cpu().numpy() * 10.0

    # Variance/energy split
    e_scan_sq = float(np.mean(scan_dist_mm ** 2))
    e_scan_n_sq = float(np.mean(scan_res_n_mm ** 2))
    e_scan_t_sq = float(np.mean(scan_res_t_mm ** 2))
    e_468_sq = float(np.mean(np.sum(res_468_mm ** 2, axis=-1)))
    e_468_n_sq = float(np.mean(tgt_n_signed_mm ** 2))
    e_468_t_sq = float(np.mean(tgt_t_norm_mm ** 2))

    # Also compute true 5023 -> 468 bias gap (difference between dense scan and 468 target)
    scan_vs_468_bias_mm = float(np.sqrt(np.mean(scan_dist_mm ** 2)))
    e_gt468_5023 = eval_5023_rms_mm(tr_tgt, scans_cm, scan_faces_t)

    normal_tangent_split = {
        "dense_5023_closest_point": {
            "total_rms_mm": round(float(e_v15.mean()), 4),
            "pooled_rms_mm": round(float(np.sqrt(e_scan_sq)), 4),
            "normal_rms_mm": round(float(np.sqrt(e_scan_n_sq)), 4),
            "tangent_rms_mm": round(float(np.sqrt(e_scan_t_sq)), 4),
            "normal_energy_pct": round(100.0 * e_scan_n_sq / max(e_scan_sq, 1e-12), 2),
            "tangent_energy_pct": round(100.0 * e_scan_t_sq / max(e_scan_sq, 1e-12), 2),
            "signed_normal_bias_mm": round(float(np.mean(scan_res_n_mm)), 4),
            "gt_468_target_to_5023_scan_rms_mm": round(float(e_gt468_5023.mean()), 4),
            "scan_7dof_rms_mm": round(float(np.sqrt(np.mean(scan_dist_7dof_mm ** 2, axis=1)).mean()), 4),
        },
        "correspondence_468": {
            "total_rms_mm": round(float(np.sqrt(np.sum(res_468_mm ** 2, axis=-1)).mean()), 4),
            "pooled_rms_mm": round(float(np.sqrt(e_468_sq)), 4),
            "normal_rms_mm": round(float(np.sqrt(e_468_n_sq)), 4),
            "tangent_rms_mm": round(float(np.sqrt(e_468_t_sq)), 4),
            "normal_energy_pct": round(100.0 * e_468_n_sq / max(e_468_sq, 1e-12), 2),
            "tangent_energy_pct": round(100.0 * e_468_t_sq / max(e_468_sq, 1e-12), 2),
            "signed_normal_bias_mm": round(float(np.mean(tgt_n_signed_mm)), 4),
            "whole_6dof_umeyama_rms_mm": round(float(whole_6dof.mean()), 4),
            "whole_7dof_umeyama_rms_mm": round(float(whole_7dof.mean()), 4),
            "scale_error_rms_gap_mm": round(float(whole_6dof.mean() - whole_7dof.mean()), 4),
        },
        "oof_stages_5023_mm": {
            "X_b0": round(float(eval_5023_rms_mm(X_b0, scans_cm, scan_faces_t).mean()), 4),
            "X_v12": round(float(e_v12.mean()), 4),
            "X_w1": round(float(e_w1.mean()), 4),
            "oof_raw_p5": round(float(e_raw.mean()), 4),
            "oof_p1_costvol": round(float(e_p1.mean()), 4),
            "oof_v15_safe": round(float(e_v15.mean()), 4),
            "guard_loss_mm": round(float(e_v15.mean() - e_p1.mean()), 4),
            "guard_retention_pct": round(float(ret_pct), 2),
        },
    }

    # ------------------------------------------------------------------
    # 2. Spectral Frequency Decomposition on Cotangent Laplacian L_cot
    # ------------------------------------------------------------------
    L_sym = 0.5 * (L_cot_np + L_cot_np.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    # Order ascending by |eigval| (DC first)
    order = np.argsort(np.abs(eigvals))
    eigvals = eigvals[order]
    U = eigvecs[:, order]  # [468, 468]

    # Project both dense scan vector residual AND 468 residual onto Laplacian eigenmodes
    coeff_468 = np.einsum("vk,nvc->nkc", U, res_468_mm)  # [232, 468, 3]
    coeff_scan = np.einsum("vk,nvc->nkc", U, scan_res_vec_mm)
    coeff_scan_n = np.einsum("vk,nv->nk", U, scan_res_n_mm)
    # Mean-squared energy per mode across subjects
    pow_468 = np.mean(np.sum(coeff_468 ** 2, axis=-1), axis=0) / 468.0
    pow_scan = np.mean(np.sum(coeff_scan ** 2, axis=-1), axis=0) / 468.0
    pow_scan_n = np.mean(coeff_scan_n ** 2, axis=0) / 468.0

    bands = [
        ("DC_global_translation", 0, 1),
        ("Low_1_15_skull_perspective", 1, 16),
        ("Mid_16_80_cheek_chin_contour", 16, 81),
        ("High_81_200_nose_lip_folds", 81, 201),
        ("VeryHigh_201_467_fine_creases", 201, 468),
    ]
    spectral = {}
    tot_p468 = float(pow_468.sum())
    tot_pscan = float(pow_scan.sum())
    tot_pscan_n = float(pow_scan_n.sum())
    for bname, a, b in bands:
        s468 = float(pow_468[a:b].sum())
        sscan = float(pow_scan[a:b].sum())
        sscan_n = float(pow_scan_n[a:b].sum())
        spectral[bname] = {
            "modes": f"{a}..{b - 1}",
            "eigval_range": [round(float(eigvals[a]), 4), round(float(eigvals[b - 1]), 4)],
            "corr468_energy_pct": round(100.0 * s468 / max(tot_p468, 1e-12), 2),
            "corr468_rms_mm": round(float(np.sqrt(s468)), 4),
            "scan5023_energy_pct": round(100.0 * sscan / max(tot_pscan, 1e-12), 2),
            "scan5023_rms_mm": round(float(np.sqrt(sscan)), 4),
            "scan5023_normal_energy_pct": round(100.0 * sscan_n / max(tot_pscan_n, 1e-12), 2),
        }

    # ------------------------------------------------------------------
    # 3. Anatomical Region Heatmap + Tail-10% Outlier Noses + Slopes
    # ------------------------------------------------------------------
    nose_all = np.array([1, 2, 4, 5, 6, 48, 49, 64, 98, 129, 168, 195, 197, 278, 279, 294, 327, 358], dtype=np.int64)
    subregions: dict[str, np.ndarray] = {
        "forehead_brow": np.array([9, 10, 21, 54, 67, 68, 69, 70, 71, 103, 104, 105, 107, 108, 109, 151, 251, 284, 297, 298, 299, 300, 301, 332, 333, 334, 336, 337, 338], dtype=np.int64),
        "orbits_eyes": np.array([33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 246, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466], dtype=np.int64),
        "nasal_bridge": np.array([6, 168, 195, 197, 5], dtype=np.int64),
        "nasal_tip": np.array([1, 4, 19, 44, 274], dtype=np.int64),
        "alar_wings": np.array([48, 49, 64, 98, 129, 278, 279, 294, 327, 358], dtype=np.int64),
        "columella_subnasale": np.array([2, 94, 141, 370, 164], dtype=np.int64),
        "cheeks_zygoma": np.array([50, 93, 116, 117, 118, 123, 137, 147, 187, 205, 207, 213, 234, 280, 323, 345, 346, 347, 352, 366, 376, 411, 425, 427, 433, 454], dtype=np.int64),
        "lips_philtrum": np.array([0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 84, 91, 181, 267, 269, 270, 291, 314, 321, 405], dtype=np.int64),
        "chin_jaw": np.array([18, 132, 136, 148, 149, 150, 152, 172, 175, 176, 199, 200, 361, 365, 377, 378, 379, 396, 397, 400], dtype=np.int64),
        "nose_full_18": nose_all,
    }
    for r_id, r_name in enumerate(reg_names):
        subregions[f"cache_{r_name}"] = np.where(reg_labels == r_id)[0]

    # Morphometric metrics & tail-10% largest/sharpest noses
    tip_proj_pred = np.linalg.norm(oof_safe[:, 1] - 0.5 * (oof_safe[:, 129] + oof_safe[:, 358]), axis=-1) * 10.0
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    alar_pred = np.linalg.norm(oof_safe[:, 129] - oof_safe[:, 358], axis=-1) * 10.0
    alar_gt = np.linalg.norm(tr_tgt[:, 129] - tr_tgt[:, 358], axis=-1) * 10.0
    icd_pred = np.linalg.norm(oof_safe[:, 133] - oof_safe[:, 362], axis=-1) * 10.0
    icd_gt = np.linalg.norm(tr_tgt[:, 133] - tr_tgt[:, 362], axis=-1) * 10.0
    # Dorsal hump height: perpendicular distance of mid-bridge (197) above nasion(168)->tip(1) line
    def dorsal_hump(pts: np.ndarray) -> np.ndarray:
        a = pts[:, 168]
        b = pts[:, 1]
        p = pts[:, 197]
        ab = b - a
        ab_u = ab / np.maximum(np.linalg.norm(ab, axis=-1, keepdims=True), 1e-8)
        proj = np.sum((p - a) * ab_u, axis=-1, keepdims=True) * ab_u
        return np.linalg.norm((p - a) - proj, axis=-1) * 10.0
    hump_pred = dorsal_hump(oof_safe)
    hump_gt = dorsal_hump(tr_tgt)
    # Tail-10% largest/sharpest noses (top 10% tip projection)
    tail_thr = float(np.percentile(tip_proj_gt, 90))
    tail_mask = tip_proj_gt >= tail_thr

    regions_out: dict[str, Any] = {}
    for rname, idx in subregions.items():
        if len(idx) == 0:
            continue
        r_scan = float(np.sqrt(np.mean(scan_dist_mm[:, idx] ** 2, axis=1)).mean())
        r_scan7 = float(np.sqrt(np.mean(scan_dist_7dof_mm[:, idx] ** 2, axis=1)).mean())
        r_468 = float(np.sqrt(np.mean(np.sum(res_468_mm[:, idx] ** 2, axis=-1), axis=1)).mean())
        r_nbias = float(np.mean(scan_res_n_mm[:, idx]))
        r_nrms = float(np.sqrt(np.mean(scan_res_n_mm[:, idx] ** 2)))
        r_trms = float(np.sqrt(np.mean(scan_res_t_mm[:, idx] ** 2)))
        r_tail = float(np.sqrt(np.mean(scan_dist_mm[tail_mask][:, idx] ** 2, axis=1)).mean())
        regions_out[rname] = {
            "n_verts": int(len(idx)),
            "scan5023_6dof_mm": round(r_scan, 4),
            "scan5023_7dof_mm": round(r_scan7, 4),
            "corr468_mm": round(r_468, 4),
            "normal_rms_mm": round(r_nrms, 4),
            "tangent_rms_mm": round(r_trms, 4),
            "signed_normal_bias_mm": round(r_nbias, 4),
            "tail10_nose_scan_mm": round(r_tail, 4),
        }

    morphometrics = {
        "tipSlope": round(linear_slope(tip_proj_pred, tip_proj_gt), 4),
        "tipProj_mae_mm": round(float(np.mean(np.abs(tip_proj_pred - tip_proj_gt))), 4),
        "tipProj_bias_mm": round(float(np.mean(tip_proj_pred - tip_proj_gt)), 4),
        "alarSlope": round(linear_slope(alar_pred, alar_gt), 4),
        "alar_mae_mm": round(float(np.mean(np.abs(alar_pred - alar_gt))), 4),
        "alar_bias_mm": round(float(np.mean(alar_pred - alar_gt)), 4),
        "icd_mae_mm": round(float(np.mean(np.abs(icd_pred - icd_gt))), 4),
        "dorsal_hump_slope": round(linear_slope(hump_pred, hump_gt), 4),
        "dorsal_hump_retention_pct": round(100.0 * float(np.mean(hump_pred) / max(np.mean(hump_gt), 1e-8)), 2),
        "tail10_nose_count": int(tail_mask.sum()),
        "tail10_tip_threshold_mm": round(tail_thr, 3),
        "tail10_whole_5023_mm": round(float(e_v15[tail_mask].mean()), 4),
        "rest90_whole_5023_mm": round(float(e_v15[~tail_mask].mean()), 4),
        "tail10_nose_468_mm": round(float(np.sqrt(np.mean(np.sum(res_468_mm[tail_mask][:, nose_all] ** 2, axis=-1), axis=1)).mean()), 4),
    }

    # ------------------------------------------------------------------
    # 4. View-Geometry Failure Mode Correlations
    # ------------------------------------------------------------------
    zcam = w1_data["env0_clean5_zcam_k"].astype(np.float32)  # [232, 8]
    max_yaw = w2_data["max_abs_yaw_deg"].astype(np.float32)
    # MP vs GLR disagreement proxy (X_b0 vs X_w1)
    mp_glr_dis = np.sqrt(np.mean(np.sum((tr_m_full - X_w1) ** 2, axis=-1), axis=1)) * 10.0
    # Lighting asymmetry from tr_rgb [232, 5, 468, 3]: left cheek vs right cheek luma difference
    rgb_luma = (0.299 * rgb_cache["tr_rgb"][..., 0] + 0.587 * rgb_cache["tr_rgb"][..., 1] + 0.114 * rgb_cache["tr_rgb"][..., 2]).astype(np.float32)
    left_cheek = np.array([280, 345, 346, 352, 366, 425], dtype=np.int64)
    right_cheek = np.array([50, 116, 117, 123, 137, 205], dtype=np.int64)
    light_asym = np.mean(np.abs(rgb_luma[:, :, left_cheek].mean(axis=-1) - rgb_luma[:, :, right_cheek].mean(axis=-1)), axis=-1)
    c_photo_var = np.std(rgb_cache["tr_c_photo"].astype(np.float32), axis=(1, 2))
    guard_loss = np.sqrt(np.mean(np.sum((oof_safe - oof_p1) ** 2, axis=-1), axis=1)) * 10.0
    ipd_est = iris_cache["tr_ipd_est_mm"].astype(np.float32)
    gt_scan_size = np.std(scans_cm, axis=(1, 2)) * 10.0

    # Worst-10 subject IDs (for diagnostics)
    worst_idx = np.argsort(-e_v15)[:10]
    worst_subjects = [
        {
            "sid": int(tr_sids[i]),
            "e_5023_mm": round(float(e_v15[i]), 3),
            "e_w1_mm": round(float(e_w1[i]), 3),
            "e_v12_mm": round(float(e_v12[i]), 3),
            "max_yaw_deg": round(float(max_yaw[i]), 1),
            "guard_loss_mm": round(float(guard_loss[i]), 3),
            "mp_glr_dis_mm": round(float(mp_glr_dis[i]), 3),
        }
        for i in worst_idx
    ]

    correlations = {
        "max_abs_yaw_deg": safe_corr(max_yaw, e_v15),
        "zcam_0": safe_corr(zcam[:, 0], e_v15),
        "zcam_1": safe_corr(zcam[:, 1], e_v15),
        "zcam_2": safe_corr(zcam[:, 2], e_v15),
        "zcam_3": safe_corr(zcam[:, 3], e_v15),
        "zcam_norm": safe_corr(np.linalg.norm(zcam, axis=-1), e_v15),
        "mp_vs_glr_disagreement_mm": safe_corr(mp_glr_dis, e_v15),
        "lighting_asymmetry": safe_corr(light_asym, e_v15),
        "c_photo_std": safe_corr(c_photo_var, e_v15),
        "guard_loss_mm": safe_corr(guard_loss, e_v15),
        "tip_proj_gt_mm": safe_corr(tip_proj_gt, e_v15),
        "gt_scan_spread_mm": safe_corr(gt_scan_size, e_v15),
        "iris_ipd_est_mm": safe_corr(ipd_est, e_v15),
    }

    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(dev),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        "n_subjects": int(n),
        "flips": flips,
        "normal_tangent_split": normal_tangent_split,
        "spectral_bands": spectral,
        "regions": regions_out,
        "morphometrics": morphometrics,
        "failure_correlations": correlations,
        "worst_10_subjects": worst_subjects,
    }
    (OUT_DIR / "phase1_tomography.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PHASE 1 SUMMARY ===")
    d = normal_tangent_split["dense_5023_closest_point"]
    print(f"  5023 Closest-Pt: total={d['total_rms_mm']:.4f} | normal={d['normal_rms_mm']:.4f} ({d['normal_energy_pct']:.1f}%) | tangent={d['tangent_rms_mm']:.4f} ({d['tangent_energy_pct']:.1f}%) | 7-DoF={d['scan_7dof_rms_mm']:.4f} | GT468->5023={d['gt_468_target_to_5023_scan_rms_mm']:.4f}")
    c = normal_tangent_split["correspondence_468"]
    print(f"  468 Corr:        total={c['total_rms_mm']:.4f} | 6-DoF={c['whole_6dof_umeyama_rms_mm']:.4f} | 7-DoF={c['whole_7dof_umeyama_rms_mm']:.4f} | scale_gap={c['scale_error_rms_gap_mm']:.4f} mm")
    print("  Spectral Energy (5023 scan residual):")
    for k, v in spectral.items():
        print(f"    {k:32s}: {v['scan5023_energy_pct']:5.1f}% (rms={v['scan5023_rms_mm']:.3f} mm) | corr468={v['corr468_energy_pct']:5.1f}%")
    print(f"  Morphometrics: tipSlope={morphometrics['tipSlope']:.3f} alarSlope={morphometrics['alarSlope']:.3f} humpRet={morphometrics['dorsal_hump_retention_pct']:.1f}% tail10={morphometrics['tail10_whole_5023_mm']:.3f} vs rest90={morphometrics['rest90_whole_5023_mm']:.3f} mm")
    print("  Top correlations with 5023-scan error:")
    for k, v in sorted(correlations.items(), key=lambda kv: -abs(kv[1]["pearson_r"]))[:6]:
        print(f"    {k:30s}: r={v['pearson_r']:+.3f} rho={v['spearman_rho']:+.3f} (p={v['pearson_p']})")
    print(f"  Saved {OUT_DIR / 'phase1_tomography.json'} in {report['elapsed_s']:.2f}s (VRAM {report['peak_vram_mb']:.1f} MB)")


if __name__ == "__main__":
    main()
