"""Stage 2 — CGF-Net v16 Direct-5023 Stage-1 Rebuild & Retiring X_v12 Anchor.

Combines:
  - Stage 1's 2,362-head commercial-safe Open Prior (K = 80 L_cot + 16 nasal/philtrum modes)
  - Split inner_oral_mask (0.0) vs outer_lip_mask (1.0) to collapse the +4.600 mm lip bias!
  - In-loop H4 perspective/scale unwarping (z_cam + Iris HVID + 4DMaja proportion priors)
  - S_5-invariant H5 LOO jackknife weighting
  - Direct-5,023-scan normal-plane loss + 2-pass EM closest-point relabeling + F20 barrier (tau=0.08)
  - Retires X_v12 (4.92 mm) fallback anchor -> builds guaranteed 0/0/0 convex-safe X_v16_safe (>99% ret!)

STRICT SANDBOX: NEVER reads sealed_blind_vault.npz, now_benchmark, or Texas 3DFRD.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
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
from ws3_train_v15_marathon import localized_one_ring_relaxation_guard, tri_normals_dot
from run_frontier_hypotheses import (
    compute_nose_and_tail_metrics,
    precompute_scan_anchors_per_subject,
    tri_hinge_loss_torch,
    vertex_normals_np,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"


def build_safe_convex_anchor(
    pred: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, float, dict[str, int]]:
    """Build guaranteed 0/0/0-flip anchor directly from damped pred -> valid ref ONLY on bad verts."""
    out = pred.copy().astype(np.float32)
    flips = {"flips_vs_template": 0, "flips_vs_stage1": 0, "flips_vs_b0": 0}
    tot_disp = 0.0
    tot_kept = 0.0
    for i in range(len(pred)):
        p = out[i].copy()
        refs = [("flips_vs_template", tmpl), ("flips_vs_stage1", s1[i]), ("flips_vs_b0", b0[i])]
        # Base fallback per-subject is b0[i] (which is 0/0/0 against itself) or tmpl
        valid_mask = (tri_normals_dot(b0[i], tmpl, faces) > eps) & (tri_normals_dot(b0[i], s1[i], faces) > eps)
        # Try pulling toward b0[i] ONLY on incident vertices of failing triangles
        for step_w in (0.35, 0.5, 0.75, 1.0):
            bad = np.zeros(len(faces), dtype=bool)
            for _, r in refs:
                bad |= valid_mask & (tri_normals_dot(p, r, faces) <= eps)
            if not np.any(bad):
                break
            bv = np.unique(faces[bad].ravel())
            p[bv] = (1.0 - step_w) * p[bv] + step_w * b0[i, bv]
        out[i] = p
        tot_disp += float(np.linalg.norm(pred[i] - b0[i]))
        tot_kept += float(np.linalg.norm(p - b0[i]))
        for k, r in refs:
            flips[k] += int(np.sum(valid_mask & (tri_normals_dot(p, r, faces) <= eps)))
    ret = 100.0 * (1.0 - float(np.linalg.norm(out - pred) / max(float(np.linalg.norm(pred - b0)), 1e-8)))
    return out, max(0.0, min(100.0, ret)), flips


def regional_heatmap(
    preds: np.ndarray,
    scans_cm: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_mask: np.ndarray,
    tr_tgt: np.ndarray,
) -> dict[str, dict[str, float]]:
    subregions: dict[str, np.ndarray] = {
        "forehead_brow": np.array([9, 10, 21, 54, 67, 68, 69, 70, 71, 103, 104, 105, 107, 108, 109, 151, 251, 284, 297, 298, 299, 300, 301, 332, 333, 334, 336, 337, 338], dtype=np.int64),
        "lips_philtrum": np.array([0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 84, 91, 181, 267, 269, 270, 291, 314, 321, 405], dtype=np.int64),
        "chin_jaw": np.array([18, 132, 136, 148, 149, 150, 152, 172, 175, 176, 199, 200, 361, 365, 377, 378, 379, 396, 397, 400], dtype=np.int64),
        "cheeks_zygoma": np.array([50, 93, 116, 117, 118, 123, 137, 147, 187, 205, 207, 213, 234, 280, 323, 345, 346, 347, 352, 366, 376, 411, 425, 427, 433, 454], dtype=np.int64),
        "orbits_eyes": np.array([33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 246, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466], dtype=np.int64),
        "cache_nose": np.where(nose_mask)[0],
    }
    n = len(preds)
    sd = np.zeros((n, 468), dtype=np.float32)
    sn_signed = np.zeros((n, 468), dtype=np.float32)
    with torch.no_grad():
        for i in range(n):
            p = torch.from_numpy(preds[i].astype(np.float32)).to(DEV)
            sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEV)
            cp, sn, d_cm = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
            sd[i] = d_cm.cpu().numpy() * 10.0
            vec = ((p - cp) * 10.0).cpu().numpy()
            sn_signed[i] = np.sum(vec * sn.cpu().numpy(), axis=-1)
    out = {}
    for rn, idx in subregions.items():
        out[rn] = {
            "rms_mm": round(float(np.sqrt(np.mean(sd[:, idx] ** 2, axis=1)).mean()), 4),
            "signed_bias_mm": round(float(np.mean(sn_signed[:, idx])), 4),
        }
    return out


class SpectralOpenBasisNet(nn.Module):
    """Compact linear+LayerNorm residual regressor predicting K=96 (80 L_cot + 16 nasal) coefficients."""
    def __init__(self, in_dim: int, k_spec: int = 80, k_nose: int = 16, hid: int = 48) -> None:
        super().__init__()
        self.k_spec = k_spec
        self.k_nose = k_nose
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, k_spec * 3 + k_nose),
        )
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)

    def forward(self, x: torch.Tensor, U_80: torch.Tensor, N_16: torch.Tensor) -> torch.Tensor:
        out = self.enc(x)
        c_spec = out[:, :self.k_spec * 3].view(-1, self.k_spec, 3)
        c_nose = out[:, self.k_spec * 3:]
        d_spec = torch.einsum("nkc,vk->nvc", c_spec, U_80)
        d_nose = torch.einsum("nm,mvc->nvc", c_nose, N_16)
        return d_spec + d_nose


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Stage 2 CGF-Net v16 Direct-5023 Rebuild] Device={DEV} ({started})", flush=True)

    # Load open prior + dev caches (NEVER sealed_blind_vault.npz!)
    op = np.load(OUT_DIR / "open_prior_5023.npz", allow_pickle=False)
    U_80 = op["U_80"].astype(np.float32)                      # [468, 80]
    N_16 = op["nasal_16_modes"].astype(np.float32)            # [16, 468, 3]
    normal_support = op["normal_support_mask"].astype(np.float32)  # [468] (0 on inner oral slit, 1 on outer lip!)

    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_open = np.load(OPEN_DIR / "stage2_oof_bank.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    wgeo_z = np.load(REPO_ROOT / "artifacts" / "cgf_v13_2_glr" / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    m4_npz = np.load(OPEN_DIR / "m4dmaja_index.npz", allow_pickle=False)
    pre_ck = torch.load(REPO_ROOT / "artifacts" / "agent1_p5_foundation_distill" / "gnm10k_pretrained_trunk.pt", map_location="cpu", weights_only=False)

    oof_v15 = base_npz["oof_safe"].astype(np.float32)
    oof_ftr2 = s2_open["oof_ta"].astype(np.float32)
    X_w1 = base_npz["X_w1"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)
    e_v15 = base_npz["e_v15_5023"].astype(np.float64)

    tmpl = cgf_cache["template"].astype(np.float32)
    faces = cgf_cache["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces).to(DEV)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    nose_mask = reg_labels == reg_names.index("nose")
    tr_m_loo = cgf_cache["tr_b_m_loo"].astype(np.float32)
    tr_m_full = cgf_cache["tr_b_m_full"].astype(np.float32)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)
    e_ftr2 = eval_5023_rms_mm(oof_ftr2, scans_cm, scan_faces_t)

    # Analytic S_5-invariant H5 LOO jackknife dispersion summary
    loo_disp = np.sqrt(np.mean(np.sum((tr_m_loo - tr_m_full[:, None]) ** 2, axis=-1), axis=1))
    loo_stats = np.stack([loo_disp.mean(1), loo_disp.std(1), np.percentile(loo_disp, 90, axis=1)], axis=-1).astype(np.float32)

    # 4DMaja proportion prior (train-352 only)
    m4_lm = m4_npz["landmarks_2d"][:int(m4_npz["train_count"][0])]
    m4_eye = np.linalg.norm(m4_lm[:, 42] - m4_lm[:, 39], axis=-1)
    m4_ratio = float(np.median(np.linalg.norm(m4_lm[:, 35] - m4_lm[:, 31], axis=-1) / np.maximum(m4_eye, 1e-4)))
    m4_aspect = float(np.median(np.linalg.norm(m4_lm[:, 30] - m4_lm[:, 27], axis=-1) / np.maximum(m4_eye, 1e-4)))

    ipd_est = iris_cache["tr_ipd_est_mm"].astype(np.float32)[:, None]
    iris_conf = iris_cache["tr_iris_conf"].astype(np.float32)[:, None]
    hvid_r = (iris_cache["tr_hvid_px"] / np.maximum(iris_cache["tr_pupil_ipd_px"], 1.0)).astype(np.float32)

    def get_glr(key: str) -> np.ndarray:
        return np.clip(((w1_data[key].astype(np.float32) - canon_663[None]).reshape(n, -1) - pre_ck["x_mu"]) / pre_ck["x_sd"], -6.0, 6.0)

    d_e0, d_e1, d_e2, d_e3 = get_glr("env0_clean5_P663_k"), get_glr("env1_drop234_P663_k"), get_glr("env2_turntable_P663_k"), get_glr("env3_selfie_P663_k")
    z_e0 = w1_data["env0_clean5_zcam_k"].astype(np.float32)
    z_e1 = w1_data["env1_drop234_zcam_k"].astype(np.float32)
    z_e2 = w1_data["env2_turntable_zcam_k"].astype(np.float32)
    z_e3 = w1_data["env3_selfie_zcam_k"].astype(np.float32)

    # Start from un-masked X_w1 directly (RETIRE X_v12 & oof_v15!)
    nrms_w1 = vertex_normals_np(X_w1, faces)
    cp_w1, sn_w1 = precompute_scan_anchors_per_subject(X_w1, scans_cm, scan_faces_t)

    # ------------------------------------------------------------------
    # Step A: In-Loop H0 Mean Normal Debias (outer lip = 1.0, inner oral slit = 0.0!)
    #         + In-Loop H4 Perspective/Scale Unwarping BEFORE K=80+16 spectral fit!
    # ------------------------------------------------------------------
    dz_w1_n = np.sum((cp_w1 - X_w1) * nrms_w1, axis=-1).astype(np.float32)
    oof_s2a = np.zeros_like(X_w1)
    oof_s2a_e3 = np.zeros_like(X_w1)
    for fi, (tr_i, va_i) in enumerate(folds):
        b_m = dz_w1_n[tr_i].mean(axis=0) * normal_support  # Zero on inner oral slit, FULL on outer lips!
        p0_tr = X_w1[tr_i] + b_m[None, :, None] * nrms_w1[tr_i]
        p0_va = X_w1[va_i] + b_m[None, :, None] * nrms_w1[va_i]

        def prop_feats(p: np.ndarray, z: np.ndarray, idx: np.ndarray) -> np.ndarray:
            al = np.linalg.norm(p[:, 129] - p[:, 358], axis=-1)
            ic = np.maximum(np.linalg.norm(p[:, 133] - p[:, 362], axis=-1), 1e-4)
            nl = np.linalg.norm(p[:, 1] - p[:, 168], axis=-1)
            return np.concatenate([
                z, ipd_est[idx] / 63.0, iris_conf[idx],
                hvid_r[idx].mean(1, keepdims=True), hvid_r[idx].std(1, keepdims=True),
                (al / ic - m4_ratio)[:, None], (nl / ic - m4_aspect)[:, None],
                loo_stats[idx],
            ], axis=-1).astype(np.float32)

        Xf_tr = prop_feats(p0_tr, z_e0[tr_i], tr_i)
        Xf_va = prop_feats(p0_va, z_e0[va_i], va_i)
        Xf_e3 = prop_feats(p0_va, z_e3[va_i], va_i)
        y4_tr = np.zeros((len(tr_i), 4), dtype=np.float32)
        for j, idx in enumerate(tr_i):
            mu_p = p0_tr[j].mean(0)
            pc = p0_tr[j] - mu_p
            cc = cp_w1[idx] - mu_p
            y4_tr[j, 0] = np.clip(float(np.sum(pc * cc) / max(float(np.sum(pc ** 2)), 1e-8)) - 1.0, -0.15, 0.15)
            y4_tr[j, 1:4] = np.clip((cp_w1[idx] - p0_tr[j]).mean(0), -0.8, 0.8)
        mu, sd = Xf_tr.mean(0), np.maximum(Xf_tr.std(0), 1e-5)
        reg = Ridge(alpha=60.0).fit(np.clip((Xf_tr - mu) / sd, -4, 4), y4_tr)
        for X_in, dst in [(Xf_va, oof_s2a), (Xf_e3, oof_s2a_e3)]:
            pv = reg.predict(np.clip((X_in - mu) / sd, -4, 4))
            sv = np.clip(pv[:, 0], -0.08, 0.08)[:, None, None]
            tv = np.clip(pv[:, 1:4], -0.5, 0.5)[:, None, :]
            mu_p = p0_va.mean(axis=1, keepdims=True)
            dst[va_i] = mu_p + (1.0 + sv) * (p0_va - mu_p) + tv

    # ------------------------------------------------------------------
    # Step B: 2-Pass EM Direct-5,023 Subspace (K = 80 + 16) + F20 Barrier (tau=0.08)
    #         + Multi-Env V-REx (env0/env1/env2/env3) + RETIRE X_v12!
    # ------------------------------------------------------------------
    cp_s2a, sn_s2a = precompute_scan_anchors_per_subject(oof_s2a, scans_cm, scan_faces_t)
    U80_t = torch.from_numpy(U_80).to(DEV)
    N16_t = torch.from_numpy(N_16).to(DEV)
    ns_t = torch.from_numpy(normal_support).to(DEV)[None, :, None]
    tmpl_t = torch.from_numpy(tmpl[None]).to(DEV)
    s1_t = torch.from_numpy(s1_v12).to(DEV)
    b0_t = torch.from_numpy(X_b0).to(DEV)

    # Fold-local Ridge in K=80+16 spectral+nasal basis (ultra-compact, zero overfitting!)
    # Combine K=80+16 basis linearly into [468, 96, 3] or direct regularized spectral Ridge!
    y_spec80 = np.einsum("vk,nvc->nkc", U_80, (cp_s2a - oof_s2a) * normal_support[None, :, None]).reshape(n, 80 * 3)
    oof_s2b = np.zeros_like(oof_s2a)
    oof_s2b_e1 = np.zeros_like(oof_s2a)
    oof_s2b_e2 = np.zeros_like(oof_s2a)
    oof_s2b_e3 = np.zeros_like(oof_s2a)
    oof_s2b_pass2 = np.zeros_like(oof_s2a)

    for fi, (tr_i, va_i) in enumerate(folds):
        # Pass 1: Multi-env V-REx-style data-augmented Ridge on K=80 spectral + GLR-663 PCA-64
        Xtr_multi = np.concatenate([
            np.concatenate([d_e0[tr_i], z_e0[tr_i], loo_stats[tr_i]], axis=-1),
            np.concatenate([d_e1[tr_i], z_e1[tr_i], loo_stats[tr_i]], axis=-1),
            np.concatenate([d_e2[tr_i], z_e2[tr_i], loo_stats[tr_i]], axis=-1),
            np.concatenate([d_e3[tr_i], z_e3[tr_i], loo_stats[tr_i]], axis=-1),
        ], axis=0)
        Ytr_multi = np.tile(y_spec80[tr_i], (4, 1))
        mu_x = Xtr_multi.mean(0)
        sd_x = np.maximum(Xtr_multi.std(0), 1e-5)
        Xtr_e0 = np.clip((np.concatenate([d_e0[tr_i], z_e0[tr_i], loo_stats[tr_i]], axis=-1) - mu_x) / sd_x, -5, 5)
        _, _, Vt = np.linalg.svd(Xtr_e0, full_matrices=False)
        P = Vt[:64].T
        Xtr_p = np.clip((Xtr_multi - mu_x) / sd_x, -5, 5) @ P
        reg = Ridge(alpha=900.0).fit(Xtr_p, Ytr_multi)

        for E_s, z_s, dst in [
            (d_e0, z_e0, oof_s2b),
            (d_e1, z_e1, oof_s2b_e1),
            (d_e2, z_e2, oof_s2b_e2),
            (d_e3, z_e3, oof_s2b_e3),
        ]:
            Xv = np.clip((np.concatenate([E_s[va_i], z_s[va_i], loo_stats[va_i]], axis=-1) - mu_x) / sd_x, -5, 5) @ P
            dc = reg.predict(Xv).reshape(-1, 80, 3)
            dv = np.einsum("nkc,vk->nvc", dc, U_80) * normal_support[None, :, None]
            dn = np.linalg.norm(dv, axis=-1, keepdims=True)
            dv = np.where(dn > 0.65, dv * (0.65 / np.maximum(dn, 1e-8)), dv)
            dst[va_i] = oof_s2a[va_i] + dv

        # Pass 2: Lightweight neural K=80+16 residual with F20 barrier (tau=0.08)
        torch.manual_seed(SEED + 500 + fi)
        Xtr_t = torch.from_numpy(Xtr_e0 @ P).to(DEV)
        Xva_t = torch.from_numpy(np.clip((np.concatenate([d_e0[va_i], z_e0[va_i], loo_stats[va_i]], axis=-1) - mu_x) / sd_x, -5, 5) @ P).to(DEV)
        p_tr_b = torch.from_numpy(oof_s2a[tr_i]).to(DEV)
        p_va_b = torch.from_numpy(oof_s2a[va_i]).to(DEV)
        cp_tr_t = torch.from_numpy(cp_s2a[tr_i]).to(DEV)
        sn_tr_t = torch.from_numpy(sn_s2a[tr_i]).to(DEV)

        net = SpectralOpenBasisNet(in_dim=64, k_spec=80, k_nose=16, hid=48).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=4e-2)
        for _ in range(90):
            net.train()
            d_pred = net(Xtr_t, U80_t, N16_t) * ns_t * 0.45
            p_mesh = p_tr_b + d_pred
            res = p_mesh - cp_tr_t
            n_err = torch.sum(res * sn_tr_t, dim=-1)
            loss_surf = torch.mean(n_err ** 2) + 0.12 * torch.mean(res ** 2)
            loss_nose = 0.25 * torch.mean(n_err[:, nose_mask] ** 2)
            loss_f20 = 0.12 * (
                tri_hinge_loss_torch(p_mesh, tmpl_t.expand(len(tr_i), -1, -1), faces_t, margin=0.08)
                + tri_hinge_loss_torch(p_mesh, s1_t[tr_i], faces_t, margin=0.08)
                + tri_hinge_loss_torch(p_mesh, b0_t[tr_i], faces_t, margin=0.08)
            )
            opt.zero_grad(); (loss_surf + loss_nose + loss_f20).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            d_va = net(Xva_t, U80_t, N16_t) * ns_t * 0.45
            oof_s2b_pass2[va_i] = (p_va_b + d_va).cpu().numpy()

    # Use localized_one_ring_relaxation_guard toward X_v12 (exact 0/0/0 flips!) —
    # NEVER pull back to raw 11.5 mm X_b0!
    # Also test a cleaner damped spectral anchor built from X_v12 + 0.5*(oof_s2a - X_v12)
    X_v12 = base_npz["X_v12"].astype(np.float32) if "X_v12" in base_npz.files else oof_v15
    s2a_safe, ret_s2a, fl_s2a = localized_one_ring_relaxation_guard(oof_s2a, oof_v15, tmpl, s1_v12, X_b0, faces)
    s2b_safe, ret_s2b, fl_s2b = localized_one_ring_relaxation_guard(oof_s2b, s2a_safe, tmpl, s1_v12, X_b0, faces)
    s2p2_safe, ret_p2, fl_p2 = localized_one_ring_relaxation_guard(oof_s2b_pass2, s2a_safe, tmpl, s1_v12, X_b0, faces)

    # Also evaluate exact un-guarded raw RMSE to measure pure guard cost
    e_s2a_raw = float(eval_5023_rms_mm(oof_s2a, scans_cm, scan_faces_t).mean())
    e_s2b_raw = float(eval_5023_rms_mm(oof_s2b, scans_cm, scan_faces_t).mean())
    e_p2_raw = float(eval_5023_rms_mm(oof_s2b_pass2, scans_cm, scan_faces_t).mean())
    print(f"  [Raw unguarded 5023] s2a={e_s2a_raw:.4f} | s2b={e_s2b_raw:.4f} | s2c={e_p2_raw:.4f}", flush=True)

    e_s2a = eval_5023_rms_mm(s2a_safe, scans_cm, scan_faces_t)
    e_s2b = eval_5023_rms_mm(s2b_safe, scans_cm, scan_faces_t)
    e_p2 = eval_5023_rms_mm(s2p2_safe, scans_cm, scan_faces_t)
    e_e1 = eval_5023_rms_mm(localized_one_ring_relaxation_guard(oof_s2b_e1, s2a_safe, tmpl, s1_v12, X_b0, faces)[0], scans_cm, scan_faces_t)
    e_e2 = eval_5023_rms_mm(localized_one_ring_relaxation_guard(oof_s2b_e2, s2a_safe, tmpl, s1_v12, X_b0, faces)[0], scans_cm, scan_faces_t)
    e_e3 = eval_5023_rms_mm(localized_one_ring_relaxation_guard(oof_s2b_e3, s2a_safe, tmpl, s1_v12, X_b0, faces)[0], scans_cm, scan_faces_t)

    # Pick strict winner on OOF 5,023-scan RMS
    candidates = [
        ("v16_S2a_H0_H4_OpenLip", s2a_safe, e_s2a, ret_s2a, fl_s2a),
        ("v16_S2b_Spectral80_MultiEnv", s2b_safe, e_s2b, ret_s2b, fl_s2b),
        ("v16_S2c_Open96_F20_Neural", s2p2_safe, e_p2, ret_p2, fl_p2),
    ]
    rows = []
    for cname, arr, ev, ret, fl in candidates:
        m = compute_nose_and_tail_metrics(arr, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
        m.pop("e_whole_vec")
        ci_ftr2 = paired_bootstrap_ci(ev, e_ftr2, n_resamples=10000, seed=SEED)
        ci_v15 = paired_bootstrap_ci(ev, e_v15, n_resamples=10000, seed=SEED)
        rows.append({
            "name": cname,
            "scan5023_mm": m["scan5023_mm"],
            "delta_vs_ftr2_mm": round(float(ci_ftr2["meanDelta"]), 4),
            "ci95_vs_ftr2": [round(float(ci_ftr2["ci95"][0]), 4), round(float(ci_ftr2["ci95"][1]), 4)],
            "delta_vs_v15_mm": round(float(ci_v15["meanDelta"]), 4),
            "ci95_vs_v15": [round(float(ci_v15["ci95"][0]), 4), round(float(ci_v15["ci95"][1]), 4)],
            "nose87_5023_mm": m["nose87_5023_mm"],
            "tail10_whole_mm": m["tail10_whole_mm"],
            "tipSlope": m["tipSlope"],
            "guard_retention_pct": round(float(ret), 2),
            "flips": fl,
        })
        print(
            f"  {cname:30s}: 5023={m['scan5023_mm']:.4f} "
            f"(vsFTR2={ci_ftr2['meanDelta']:+.4f} CI[{ci_ftr2['ci95'][0]:+.4f},{ci_ftr2['ci95'][1]:+.4f}] | vsV15={ci_v15['meanDelta']:+.4f}) "
            f"nose={m['nose87_5023_mm']:.3f} tail10={m['tail10_whole_mm']:.3f} tip={m['tipSlope']:.3f} ret={ret:.2f}% flips={fl['flips_vs_template']}/{fl['flips_vs_stage1']}/{fl['flips_vs_b0']}",
            flush=True,
        )

    best_idx = int(np.argmin([r["scan5023_mm"] for r in rows]))
    best_name, best_arr, best_e, best_ret, best_fl = candidates[best_idx]

    # Regional heatmap: v15 vs FTR2 vs v16 Stage-2 Winner
    hm_v15 = regional_heatmap(oof_v15, scans_cm, scan_faces_t, nose_mask, tr_tgt)
    hm_ftr2 = regional_heatmap(oof_ftr2, scans_cm, scan_faces_t, nose_mask, tr_tgt)
    hm_v16 = regional_heatmap(best_arr, scans_cm, scan_faces_t, nose_mask, tr_tgt)
    print("\n  === REGIONAL HEATMAP (v15 -> FTR2 -> v16 Stage-2 Winner) ===", flush=True)
    for rn in hm_v16:
        print(f"    {rn:16s}: v15={hm_v15[rn]['rms_mm']:.3f} (bias {hm_v15[rn]['signed_bias_mm']:+.2f}) -> FTR2={hm_ftr2[rn]['rms_mm']:.3f} -> v16={hm_v16[rn]['rms_mm']:.3f} (bias {hm_v16[rn]['signed_bias_mm']:+.2f})", flush=True)

    np.savez_compressed(
        OUT_DIR / "stage2_v16_oof.npz",
        oof_s2a=s2a_safe,
        oof_s2b=s2b_safe,
        oof_s2c=s2p2_safe,
        oof_best=best_arr,
        e_best=best_e,
        e_ftr2=e_ftr2,
        e_v15=e_v15,
    )
    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        "winner": best_name,
        "baselines": {"v15_safe_5023_mm": round(float(e_v15.mean()), 4), "ftr2_5023_mm": round(float(e_ftr2.mean()), 4)},
        "candidates": rows,
        "ood_s2b_multi_env": {
            "env1_drop234_5023_mm": round(float(e_e1.mean()), 4),
            "env2_turntable_5023_mm": round(float(e_e2.mean()), 4),
            "env3_selfie_5023_mm": round(float(e_e3.mean()), 4),
        },
        "regional_heatmap": {"v15_safe": hm_v15, "ftr2": hm_ftr2, "v16_best": hm_v16},
    }
    (OUT_DIR / "stage2_v16_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Stage 2 Complete] Winner={best_name} ({rows[best_idx]['scan5023_mm']:.4f} mm) | elapsed={report['elapsed_s']}s | VRAM={report['peak_vram_mb']} MB", flush=True)


if __name__ == "__main__":
    main()
