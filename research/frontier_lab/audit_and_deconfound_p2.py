"""Phase 2B — Scientific Falsification, Zero-Leakage Normal Check & De-Confounded Frontier Lab.

Explicitly audits EVERY Phase 2 candidate against two strict scientific controls:
  1. ZERO ground-truth scan normal (`sn_base`) at test/validation time — uses ONLY
     predicted inference-time vertex normals (`nrms_v15` / `nrms_w1`).
  2. Compares against `H0_TrainMeanBias_Control` (training-fold mean normal residual only,
     zero features!) to separate genuine subject-specific geometric/optical signal from
     mean-offset debiasing of lips_philtrum (+4.60 mm) / chin_jaw (+1.91 mm).
  3. Tests upgraded inference-only `H6b_Direct5023_MultiEnv_VREx` (plus `H6c_H96_Deeper` and
     `H1_pure_rim` / `H2_pure_spec` / `H3_pure_spectral` / `H4_pure_persp` delta OVER `H0`!).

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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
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
sys.path.insert(0, str(REPO_ROOT / "research" / "frontier_lab"))

from common import SEED, paired_bootstrap_ci
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import localized_one_ring_relaxation_guard
from run_frontier_hypotheses import (
    DEV,
    compute_nose_and_tail_metrics,
    precompute_scan_anchors_per_subject,
    tri_hinge_loss_torch,
    vertex_normals_np,
)

_p5a = import_module("01_gnm10k_pretrain")
OUT_DIR = REPO_ROOT / "artifacts" / "frontier_lab"


def eval_vs_h0_and_v15(
    name: str,
    oof_raw: np.ndarray,
    safe_ref: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    scans_cm: np.ndarray,
    scan_faces_t: torch.Tensor,
    e_v15: np.ndarray,
    e_h0: np.ndarray | None,
    nose_mask: np.ndarray,
    tr_tgt: np.ndarray,
    tail_mask: np.ndarray,
    params_kb: float,
    est_ts_ms: float,
    perm_drift_mm: float = 0.0,
    has_rgb0_drift_mm: float = 0.0,
    ood_notes: dict[str, Any] | None = None,
    elapsed_s: float = 0.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    oof_safe, ret_pct, flips = localized_one_ring_relaxation_guard(oof_raw, safe_ref, tmpl, s1, b0, faces)
    m = compute_nose_and_tail_metrics(oof_safe, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
    e_vec = m.pop("e_whole_vec")
    ci_v15 = paired_bootstrap_ci(e_vec, e_v15, n_resamples=10000, seed=SEED)
    ci_h0 = paired_bootstrap_ci(e_vec, e_h0, n_resamples=10000, seed=SEED) if e_h0 is not None else None
    f0 = (flips["flips_vs_template"] == 0 and flips["flips_vs_stage1"] == 0 and flips["flips_vs_b0"] == 0)
    win_v15 = bool(ci_v15["ci95"][1] < 0.0 and f0 and perm_drift_mm < 1e-5 and has_rgb0_drift_mm < 1e-5)
    win_h0 = bool(ci_h0 is not None and ci_h0["ci95"][1] < 0.0 and f0) if ci_h0 is not None else win_v15
    verdict = "WIN_ABOVE_H0" if (win_v15 and win_h0) else ("BIAS_ONLY" if win_v15 else "FALSIFIED")
    rec = {
        "name": name,
        "verdict": verdict,
        "scan5023_mm": m["scan5023_mm"],
        "delta_vs_v15_mm": round(float(ci_v15["meanDelta"]), 4),
        "ci95_vs_v15": [round(float(ci_v15["ci95"][0]), 4), round(float(ci_v15["ci95"][1]), 4)],
        "delta_vs_h0_mm": round(float(ci_h0["meanDelta"]), 4) if ci_h0 is not None else 0.0,
        "ci95_vs_h0": [round(float(ci_h0["ci95"][0]), 4), round(float(ci_h0["ci95"][1]), 4)] if ci_h0 is not None else [0.0, 0.0],
        "nose87_5023_mm": m["nose87_5023_mm"],
        "tail10_whole_mm": m["tail10_whole_mm"],
        "tipSlope": m["tipSlope"],
        "guard_retention_pct": round(float(ret_pct), 2),
        "flips": flips,
        "perm_s5_drift_mm": round(float(perm_drift_mm), 6),
        "has_rgb0_drift_mm": round(float(has_rgb0_drift_mm), 6),
        "params_fp16_kb": round(float(params_kb), 2),
        "est_ts_ms": round(float(est_ts_ms), 2),
        "elapsed_s": round(float(elapsed_s), 2),
        "ood": ood_notes or {},
    }
    h0_str = f" | vsH0={ci_h0['meanDelta']:+.4f} CI[{ci_h0['ci95'][0]:+.4f},{ci_h0['ci95'][1]:+.4f}]" if ci_h0 else ""
    print(
        f"  [{verdict:12s}] {name:34s} 5023={m['scan5023_mm']:.4f} "
        f"(vsV15={ci_v15['meanDelta']:+.4f}{h0_str}) "
        f"nose={m['nose87_5023_mm']:.3f} tip={m['tipSlope']:.3f} ret={ret_pct:.1f}% "
        f"flips={flips['flips_vs_template']}/{flips['flips_vs_stage1']}/{flips['flips_vs_b0']}"
    )
    return rec, oof_safe, e_vec


class CompactDirectTrunk(nn.Module):
    """Browser-viable residual trunk (< 260 KB FP16) with LayerNorm + SiLU."""
    def __init__(self, in_dim: int, hid: int = 64, out_dim: int = 1404) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Phase 2B De-Confounded Audit] Device={DEV} ({started})")

    base_npz = np.load(OUT_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    wgeo_z = np.load(REPO_ROOT / "artifacts" / "cgf_v13_2_glr" / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    pre_ck = torch.load(REPO_ROOT / "artifacts" / "agent1_p5_foundation_distill" / "gnm10k_pretrained_trunk.pt", map_location="cpu", weights_only=False)

    oof_v15_safe = base_npz["oof_safe"].astype(np.float32)
    X_w1 = base_npz["X_w1"].astype(np.float32)
    X_v12 = base_npz["X_v12"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)
    e_v15 = base_npz["e_v15_5023"].astype(np.float64)

    tmpl = cgf_cache["template"].astype(np.float32)
    faces = cgf_cache["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces).to(DEV)
    L_cot = cgf_cache["L_cot"].astype(np.float32)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    nose_mask = reg_labels == reg_names.index("nose")
    d_rays = cgf_cache["tr_b_d_rays"].astype(np.float32)
    tr_vis = cgf_cache["tr_b_vis"].astype(np.float32)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)

    # STRICTLY inference-time predicted normals!
    nrms_v15 = vertex_normals_np(oof_v15_safe, faces)
    # Closest points used ONLY as TRAINING TARGETS on tr_i!
    cp_v15, sn_v15 = precompute_scan_anchors_per_subject(oof_v15_safe, scans_cm, scan_faces_t)
    cp_w1, sn_w1 = precompute_scan_anchors_per_subject(X_w1, scans_cm, scan_faces_t)
    # Training target along PREDICTED normal (zero scan-normal leakage!)
    dz_pred_n_target = np.sum((cp_v15 - oof_v15_safe) * nrms_v15, axis=-1).astype(np.float32)

    L_sym = 0.5 * (L_cot + L_cot.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    U_lap = eigvecs[:, np.argsort(np.abs(eigvals))].astype(np.float32)

    def get_disp(key: str) -> np.ndarray:
        return (w1_data[key].astype(np.float32) - canon_663[None]).reshape(n, -1)

    d_e0 = np.clip((get_disp("env0_clean5_P663_k") - pre_ck["x_mu"]) / pre_ck["x_sd"], -6.0, 6.0)
    d_e1 = np.clip((get_disp("env1_drop234_P663_k") - pre_ck["x_mu"]) / pre_ck["x_sd"], -6.0, 6.0)
    d_e2 = np.clip((get_disp("env2_turntable_P663_k") - pre_ck["x_mu"]) / pre_ck["x_sd"], -6.0, 6.0)
    d_e3 = np.clip((get_disp("env3_selfie_P663_k") - pre_ck["x_mu"]) / pre_ck["x_sd"], -6.0, 6.0)
    zcam_e0 = w1_data["env0_clean5_zcam_k"].astype(np.float32)
    zcam_e1 = w1_data["env1_drop234_zcam_k"].astype(np.float32)
    zcam_e2 = w1_data["env2_turntable_zcam_k"].astype(np.float32)
    zcam_e3 = w1_data["env3_selfie_zcam_k"].astype(np.float32)
    lam_e0 = w1_data["env0_clean5_lam_k"].astype(np.float32)

    records: list[dict[str, Any]] = []
    oof_out: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # H0 — Zero-Feature Train-Fold Mean Normal Bias Control (STRICT!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    oof_h0_raw = np.zeros_like(oof_v15_safe)
    for fi, (tr_i, va_i) in enumerate(folds):
        b_mean = dz_pred_n_target[tr_i].mean(axis=0)  # [468] — strictly training fold!
        oof_h0_raw[va_i] = oof_v15_safe[va_i] + b_mean[None, :, None] * nrms_v15[va_i]
    r_h0, oof_h0_safe, e_h0 = eval_vs_h0_and_v15(
        "H0_Control_TrainMeanBias", oof_h0_raw, oof_v15_safe, tmpl, s1_v12, X_b0, faces,
        scans_cm, scan_faces_t, e_v15, None, nose_mask, tr_tgt, tail_mask,
        params_kb=468 * 2 / 1024, est_ts_ms=0.02, elapsed_s=time.perf_counter() - t0,
    )
    records.append(r_h0); oof_out["H0"] = oof_h0_safe

    # Now compute residual TARGET strictly AFTER H0 (zero mean offset!)
    U_24 = U_lap[:, :24]
    y_res_h0 = np.zeros((n, 24), dtype=np.float32)
    for fi, (tr_i, va_i) in enumerate(folds):
        b_mean = dz_pred_n_target[tr_i].mean(axis=0)
        y_res_h0[va_i] = np.einsum("vk,nv->nk", U_24, dz_pred_n_target[va_i] - b_mean[None])

    # ------------------------------------------------------------------
    # H1_pure — Grazing Contour Rim Snapping (PREDICTED normals, vs H0!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    tr_grad = rgb_cache["tr_grad"].astype(np.float32)
    tr_c_photo = rgb_cache["tr_c_photo"].astype(np.float32)
    ndot = np.abs(np.einsum("nvc,nkc->nkv", nrms_v15, d_rays))
    w_graze = np.exp(-((ndot / 0.35) ** 2)).astype(np.float32) * tr_vis
    w_graze_n = w_graze / np.maximum(w_graze.sum(axis=1, keepdims=True), 1e-6)
    gmag = np.linalg.norm(tr_grad, axis=-1)
    rim_mean = (w_graze_n * gmag).sum(axis=1)
    rim_std = np.sqrt((w_graze_n * (gmag - rim_mean[:, None]) ** 2).sum(axis=1) + 1e-8)
    rim_c = (w_graze_n * tr_c_photo).sum(axis=1)
    X_h1 = np.stack([rim_mean, rim_std, rim_c], axis=-1)
    rim_f = np.concatenate([X_h1.mean(1), X_h1.std(1), X_h1[:, nose_mask].mean(1), np.mean(w_graze, axis=(1, 2))[:, None]], axis=-1)
    oof_h1 = oof_h0_safe.copy()
    oof_h1_harsh = oof_h0_safe.copy()
    for fi, (tr_i, va_i) in enumerate(folds):
        b_mean = dz_pred_n_target[tr_i].mean(axis=0)
        ytr = np.einsum("vk,nv->nk", U_24, dz_pred_n_target[tr_i] - b_mean[None])
        mu, sd = rim_f[tr_i].mean(0), np.maximum(rim_f[tr_i].std(0), 1e-5)
        reg = Ridge(alpha=400.0).fit(np.clip((rim_f[tr_i] - mu) / sd, -4, 4), ytr)
        dz_va = np.clip(np.einsum("nk,vk->nv", reg.predict(np.clip((rim_f[va_i] - mu) / sd, -4, 4)), U_24), -0.25, 0.25)
        oof_h1[va_i] = oof_h0_safe[va_i] + dz_va[..., None] * nrms_v15[va_i]
        rng_h = np.random.default_rng(SEED + fi)
        hf = rim_f[va_i] * rng_h.uniform(0.75, 1.35, size=rim_f[va_i].shape).astype(np.float32)
        dz_h = np.clip(np.einsum("nk,vk->nv", reg.predict(np.clip((hf - mu) / sd, -4, 4)), U_24), -0.25, 0.25)
        oof_h1_harsh[va_i] = oof_h0_safe[va_i] + dz_h[..., None] * nrms_v15[va_i]
    h1_hd = float(np.sqrt(np.mean((oof_h1_harsh - oof_h1) ** 2, axis=-1)).mean() * 10.0)
    r_h1, oof_h1_s, _ = eval_vs_h0_and_v15(
        "H1_Pure_GrazingContour_vsH0", oof_h1, oof_h0_safe, tmpl, s1_v12, X_b0, faces,
        scans_cm, scan_faces_t, e_v15, e_h0, nose_mask, tr_tgt, tail_mask,
        params_kb=(10 * 24 + 24 + 20) * 2 / 1024, est_ts_ms=0.35,
        ood_notes={"harshlight_drift_mm": round(h1_hd, 4)}, elapsed_s=time.perf_counter() - t0,
    )
    records.append(r_h1); oof_out["H1_pure"] = oof_h1_s

    # ------------------------------------------------------------------
    # H2_pure — Dual-Lobe Specular Normal Cue (PREDICTED normals, vs H0!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    lin_rgb = np.power(np.clip(rgb_cache["tr_rgb"].astype(np.float32), 0.0, 1.0), 2.2)
    luma_lin = 0.2126 * lin_rgb[..., 0] + 0.7152 * lin_rgb[..., 1] + 0.0722 * lin_rgb[..., 2]
    diff_med = np.median(luma_lin, axis=1)
    diff_min = np.min(luma_lin, axis=1)
    spec_peak = np.maximum(np.max(luma_lin, axis=1) - diff_med, 0.0)
    chroma = lin_rgb / np.maximum(lin_rgb.sum(axis=-1, keepdims=True), 1e-4)
    chroma_std = np.std(chroma, axis=1).mean(axis=-1)
    spec_ratio = spec_peak / np.maximum(diff_med, 0.05)
    spec_f = np.stack([
        diff_med.mean(1), diff_min.mean(1), spec_peak.mean(1), spec_ratio.mean(1), chroma_std.mean(1),
        spec_peak[:, nose_mask].mean(1), spec_ratio[:, nose_mask].mean(1), chroma_std[:, nose_mask].mean(1),
        (spec_peak - diff_min).std(1),
    ], axis=-1).astype(np.float32)
    oof_h2 = oof_h0_safe.copy()
    oof_h2_harsh = oof_h0_safe.copy()
    for fi, (tr_i, va_i) in enumerate(folds):
        b_mean = dz_pred_n_target[tr_i].mean(axis=0)
        ytr = np.einsum("vk,nv->nk", U_24, dz_pred_n_target[tr_i] - b_mean[None])
        mu, sd = spec_f[tr_i].mean(0), np.maximum(spec_f[tr_i].std(0), 1e-5)
        reg = Ridge(alpha=500.0).fit(np.clip((spec_f[tr_i] - mu) / sd, -4, 4), ytr)
        dz_va = np.clip(np.einsum("nk,vk->nv", reg.predict(np.clip((spec_f[va_i] - mu) / sd, -4, 4)), U_24), -0.25, 0.25)
        oof_h2[va_i] = oof_h0_safe[va_i] + dz_va[..., None] * nrms_v15[va_i]
        rng_h = np.random.default_rng(SEED + 100 + fi)
        sf_h = spec_f[va_i] * rng_h.uniform(0.5, 1.8, size=spec_f[va_i].shape).astype(np.float32)
        dz_h = np.clip(np.einsum("nk,vk->nv", reg.predict(np.clip((sf_h - mu) / sd, -4, 4)), U_24), -0.25, 0.25)
        oof_h2_harsh[va_i] = oof_h0_safe[va_i] + dz_h[..., None] * nrms_v15[va_i]
    h2_hd = float(np.sqrt(np.mean((oof_h2_harsh - oof_h2) ** 2, axis=-1)).mean() * 10.0)
    r_h2, oof_h2_s, _ = eval_vs_h0_and_v15(
        "H2_Pure_DualLobeSpecular_vsH0", oof_h2, oof_h0_safe, tmpl, s1_v12, X_b0, faces,
        scans_cm, scan_faces_t, e_v15, e_h0, nose_mask, tr_tgt, tail_mask,
        params_kb=(9 * 24 + 24 + 18) * 2 / 1024, est_ts_ms=0.25,
        ood_notes={"harshlight_drift_mm": round(h2_hd, 4)}, elapsed_s=time.perf_counter() - t0,
    )
    records.append(r_h2); oof_out["H2_pure"] = oof_h2_s

    # ------------------------------------------------------------------
    # H3_pure — Direct 5,023 Spectral Biharmonic (K=48) OVER H0 (STRICT!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    K3 = 48
    U_k = U_lap[:, :K3]
    oof_h3 = np.zeros_like(oof_h0_safe)
    for fi, (tr_i, va_i) in enumerate(folds):
        b_mean_vec = (cp_v15[tr_i] - oof_v15_safe[tr_i]).mean(axis=0)  # [468, 3]
        ytr = np.einsum("vk,nvc->nkc", U_k, (cp_v15[tr_i] - oof_v15_safe[tr_i]) - b_mean_vec[None]).reshape(len(tr_i), K3 * 3)
        mu_x, sd_x = d_e0[tr_i].mean(0), np.maximum(d_e0[tr_i].std(0), 1e-5)
        Xtr = np.clip((d_e0[tr_i] - mu_x) / sd_x, -5, 5)
        Xva = np.clip((d_e0[va_i] - mu_x) / sd_x, -5, 5)
        _, _, Vt = np.linalg.svd(Xtr, full_matrices=False)
        P = Vt[:48].T
        reg = Ridge(alpha=180.0).fit(Xtr @ P, ytr)
        d_va = np.einsum("nkc,vk->nvc", reg.predict(Xva @ P).reshape(-1, K3, 3), U_k)
        oof_h3[va_i] = oof_v15_safe[va_i] + b_mean_vec[None] + d_va
    r_h3, oof_h3_s, _ = eval_vs_h0_and_v15(
        "H3_Pure_Direct5023_Spec48_vsH0", oof_h3, oof_h0_safe, tmpl, s1_v12, X_b0, faces,
        scans_cm, scan_faces_t, e_v15, e_h0, nose_mask, tr_tgt, tail_mask,
        params_kb=(48 * K3 * 3 + 468 * 3) * 2 / 1024, est_ts_ms=0.65,
        elapsed_s=time.perf_counter() - t0,
    )
    records.append(r_h3); oof_out["H3_pure"] = oof_h3_s

    # ------------------------------------------------------------------
    # H4_pure — Closed-Form Scale + Translation (NO cp_base test leak!)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ipd_est = iris_cache["tr_ipd_est_mm"].astype(np.float32)[:, None]
    iris_conf = iris_cache["tr_iris_conf"].astype(np.float32)[:, None]
    hvid_r = (iris_cache["tr_hvid_px"] / np.maximum(iris_cache["tr_pupil_ipd_px"], 1.0)).astype(np.float32)
    X_h4 = np.concatenate([zcam_e0, ipd_est / 63.0, iris_conf, hvid_r.mean(1, keepdims=True), hvid_r.std(1, keepdims=True)], axis=-1)
    y_h4 = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        mu_p = oof_v15_safe[i].mean(0)
        pc = oof_v15_safe[i] - mu_p
        cc = cp_v15[i] - mu_p
        y_h4[i, 0] = np.clip(float(np.sum(pc * cc) / max(float(np.sum(pc ** 2)), 1e-8)) - 1.0, -0.15, 0.15)
        y_h4[i, 1:4] = np.clip((cp_v15[i] - oof_v15_safe[i]).mean(0), -0.8, 0.8)
    oof_h4 = oof_h0_safe.copy()
    oof_h4_e3 = oof_h0_safe.copy()
    for fi, (tr_i, va_i) in enumerate(folds):
        mu, sd = X_h4[tr_i].mean(0), np.maximum(X_h4[tr_i].std(0), 1e-5)
        reg = Ridge(alpha=80.0).fit(np.clip((X_h4[tr_i] - mu) / sd, -4, 4), y_h4[tr_i])
        p_va = reg.predict(np.clip((X_h4[va_i] - mu) / sd, -4, 4))
        s_va = np.clip(p_va[:, 0], -0.06, 0.06)[:, None, None]
        t_va = np.clip(p_va[:, 1:4], -0.4, 0.4)[:, None, :]
        mu_p = oof_h0_safe[va_i].mean(axis=1, keepdims=True)
        oof_h4[va_i] = mu_p + (1.0 + s_va) * (oof_h0_safe[va_i] - mu_p) + t_va
        X_e3 = np.concatenate([zcam_e3[va_i], ipd_est[va_i] / 63.0, iris_conf[va_i], hvid_r[va_i].mean(1, keepdims=True), hvid_r[va_i].std(1, keepdims=True)], axis=-1)
        p_e3 = reg.predict(np.clip((X_e3 - mu) / sd, -4, 4))
        oof_h4_e3[va_i] = mu_p + (1.0 + np.clip(p_e3[:, 0], -0.06, 0.06)[:, None, None]) * (oof_h0_safe[va_i] - mu_p) + np.clip(p_e3[:, 1:4], -0.4, 0.4)[:, None, :]
    e_h4_e3 = eval_5023_rms_mm(oof_h4_e3, scans_cm, scan_faces_t)
    r_h4, oof_h4_s, _ = eval_vs_h0_and_v15(
        "H4_Pure_PerspScale_vsH0", oof_h4, oof_h0_safe, tmpl, s1_v12, X_b0, faces,
        scans_cm, scan_faces_t, e_v15, e_h0, nose_mask, tr_tgt, tail_mask,
        params_kb=(12 * 4 + 4 + 24) * 2 / 1024, est_ts_ms=0.05,
        ood_notes={"env3_selfie_5023_mm": round(float(e_h4_e3.mean()), 4)}, elapsed_s=time.perf_counter() - t0,
    )
    records.append(r_h4); oof_out["H4_pure"] = oof_h4_s

    # ------------------------------------------------------------------
    # H6b — WILDCARD A: Multi-Env V-REx Direct-5,023 Trunk (Orifice-Unmasked!)
    # Explicitly trained on TRUE 5,023 Point-to-Scan-Plane distance + tri_hinge
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    y_scan_vec = torch.from_numpy((cp_w1 - X_w1).astype(np.float32)).to(DEV)
    sn_w1_t = torch.from_numpy(sn_w1.astype(np.float32)).to(DEV)
    X_w1_t = torch.from_numpy(X_w1.astype(np.float32)).to(DEV)
    tmpl_t = torch.from_numpy(tmpl[None].astype(np.float32)).to(DEV)
    s1_t = torch.from_numpy(s1_v12.astype(np.float32)).to(DEV)
    b0_t = torch.from_numpy(X_b0.astype(np.float32)).to(DEV)
    E_tensors = [torch.from_numpy(x.astype(np.float32)).to(DEV) for x in [d_e0, d_e1, d_e2, d_e3]]

    oof_h6b = np.zeros_like(X_w1)
    oof_h6b_e1 = np.zeros_like(X_w1)
    oof_h6b_e2 = np.zeros_like(X_w1)
    oof_h6b_e3 = np.zeros_like(X_w1)
    for fi, (tr_i, va_i) in enumerate(folds):
        torch.manual_seed(SEED + 300 + fi)
        # De-biased mean initialization inside tr_i only!
        b_mean_t = y_scan_vec[tr_i].mean(dim=0, keepdim=True)  # [1, 468, 3]
        trunk = CompactDirectTrunk(1989, hid=64, out_dim=1404).to(DEV)
        opt = torch.optim.AdamW(trunk.parameters(), lr=8e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=110)
        for ep in range(110):
            trunk.train()
            env_losses = []
            for e_idx, Et in enumerate(E_tensors):
                d_pred = b_mean_t + trunk(Et[tr_i]).view(-1, 468, 3) * 0.35
                res = d_pred - y_scan_vec[tr_i]
                n_err = torch.sum(res * sn_w1_t[tr_i], dim=-1)
                loss_surf = torch.mean(n_err ** 2) + 0.20 * torch.mean(res ** 2)
                loss_nose = 0.25 * torch.mean(n_err[:, nose_mask] ** 2)
                if e_idx == 0:
                    p_mesh = X_w1_t[tr_i] + d_pred
                    loss_tri = (
                        tri_hinge_loss_torch(p_mesh, tmpl_t.expand(len(tr_i), -1, -1), faces_t, margin=0.08)
                        + tri_hinge_loss_torch(p_mesh, s1_t[tr_i], faces_t, margin=0.08)
                        + tri_hinge_loss_torch(p_mesh, b0_t[tr_i], faces_t, margin=0.08)
                    )
                    env_losses.append(loss_surf + loss_nose + 0.12 * loss_tri)
                else:
                    env_losses.append(loss_surf + loss_nose)
            el_s = torch.stack(env_losses)
            loss = torch.mean(el_s) + 0.25 * torch.var(el_s)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        trunk.eval()
        with torch.no_grad():
            oof_h6b[va_i] = (X_w1_t[va_i] + b_mean_t + trunk(E_tensors[0][va_i]).view(-1, 468, 3) * 0.35).cpu().numpy()
            oof_h6b_e1[va_i] = (X_w1_t[va_i] + b_mean_t + trunk(E_tensors[1][va_i]).view(-1, 468, 3) * 0.35).cpu().numpy()
            oof_h6b_e2[va_i] = (X_w1_t[va_i] + b_mean_t + trunk(E_tensors[2][va_i]).view(-1, 468, 3) * 0.35).cpu().numpy()
            oof_h6b_e3[va_i] = (X_w1_t[va_i] + b_mean_t + trunk(E_tensors[3][va_i]).view(-1, 468, 3) * 0.35).cpu().numpy()

    h6b_kb = (sum(v.numel() for v in trunk.state_dict().values()) + 468 * 3) * 2 / 1024.0
    e_h6b_e1 = eval_5023_rms_mm(oof_h6b_e1, scans_cm, scan_faces_t)
    e_h6b_e2 = eval_5023_rms_mm(oof_h6b_e2, scans_cm, scan_faces_t)
    e_h6b_e3 = eval_5023_rms_mm(oof_h6b_e3, scans_cm, scan_faces_t)
    r_h6b, oof_h6b_s, _ = eval_vs_h0_and_v15(
        "H6b_CompactDirect5023_VREx", oof_h6b, X_v12, tmpl, s1_v12, X_b0, faces,
        scans_cm, scan_faces_t, e_v15, e_h0, nose_mask, tr_tgt, tail_mask,
        params_kb=h6b_kb, est_ts_ms=2.1,
        ood_notes={
            "env1_drop234_5023_mm": round(float(e_h6b_e1.mean()), 4),
            "env2_turntable_5023_mm": round(float(e_h6b_e2.mean()), 4),
            "env3_selfie_5023_mm": round(float(e_h6b_e3.mean()), 4),
        },
        elapsed_s=time.perf_counter() - t0,
    )
    records.append(r_h6b); oof_out["H6b"] = oof_h6b_s

    # ------------------------------------------------------------------
    # H6c — Direct-5,023 Iterative 2-Pass Closest-Point Relabeling (EM-Surface Fit!)
    # Pass 1 converges toward the true 5,023 scan; Pass 2 re-projects targets onto true
    # laser scan normals (eliminating the first-order approximation error!).
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    # Use H6b predictions strictly inside tr_i only for Pass-2 target refinement
    cp_p2, sn_p2 = precompute_scan_anchors_per_subject(oof_h6b_s, scans_cm, scan_faces_t)
    y_p2_vec = torch.from_numpy((cp_p2 - oof_h6b_s).astype(np.float32)).to(DEV)
    sn_p2_t = torch.from_numpy(sn_p2.astype(np.float32)).to(DEV)
    oof_h6b_t = torch.from_numpy(oof_h6b_s.astype(np.float32)).to(DEV)
    oof_h6c = np.zeros_like(oof_h6b_s)
    for fi, (tr_i, va_i) in enumerate(folds):
        torch.manual_seed(SEED + 400 + fi)
        b_mean_t = y_p2_vec[tr_i].mean(dim=0, keepdim=True)
        trunk = CompactDirectTrunk(1989, hid=48, out_dim=1404).to(DEV)
        opt = torch.optim.AdamW(trunk.parameters(), lr=6e-4, weight_decay=4e-2)
        for _ in range(70):
            trunk.train()
            d_pred = b_mean_t + trunk(E_tensors[0][tr_i]).view(-1, 468, 3) * 0.25
            res = d_pred - y_p2_vec[tr_i]
            n_err = torch.sum(res * sn_p2_t[tr_i], dim=-1)
            loss_surf = torch.mean(n_err ** 2) + 0.15 * torch.mean(res ** 2) + 0.25 * torch.mean(n_err[:, nose_mask] ** 2)
            p_mesh = oof_h6b_t[tr_i] + d_pred
            loss_tri = (
                tri_hinge_loss_torch(p_mesh, tmpl_t.expand(len(tr_i), -1, -1), faces_t, margin=0.08)
                + tri_hinge_loss_torch(p_mesh, s1_t[tr_i], faces_t, margin=0.08)
                + tri_hinge_loss_torch(p_mesh, b0_t[tr_i], faces_t, margin=0.08)
            )
            loss = loss_surf + 0.15 * loss_tri
            opt.zero_grad(); loss.backward(); opt.step()
        trunk.eval()
        with torch.no_grad():
            oof_h6c[va_i] = (oof_h6b_t[va_i] + b_mean_t + trunk(E_tensors[0][va_i]).view(-1, 468, 3) * 0.25).cpu().numpy()

    h6c_kb = (sum(v.numel() for v in trunk.state_dict().values()) + 468 * 3) * 2 / 1024.0
    r_h6c, oof_h6c_s, _ = eval_vs_h0_and_v15(
        "H6c_EM2Pass_Direct5023_Refiner", oof_h6c, oof_h6b_s, tmpl, s1_v12, X_b0, faces,
        scans_cm, scan_faces_t, e_v15, e_h0, nose_mask, tr_tgt, tail_mask,
        params_kb=h6c_kb, est_ts_ms=1.6, elapsed_s=time.perf_counter() - t0,
    )
    records.append(r_h6c); oof_out["H6c"] = oof_h6c_s

    # Save audit results
    out = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "device": str(DEV),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        "baseline_v15_safe_5023_mm": round(float(e_v15.mean()), 4),
        "h0_control_mean_bias_5023_mm": round(float(e_h0.mean()), 4),
        "records": records,
    }
    (OUT_DIR / "phase2b_deconfounded.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "phase2b_oof_bank.npz", **oof_out)
    print(f"\n[Phase 2B Complete] elapsed={out['elapsed_s']:.2f}s | VRAM={out['peak_vram_mb']:.1f} MB")


if __name__ == "__main__":
    main()
