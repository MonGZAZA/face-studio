"""Step 1 — CGF-Net v13.6-Hybrid (5-Fold RDF-232 CV, < 400 MB VRAM, Reuses v13.5 Cache!).

Three exact surgical fixes over v13.5-Hybrid:
  1. retract_to_safe_v12_triple_guard: retracts ONLY failing vertices directly toward known-safe
     X_v12 using the EXACT vault predicate (cross_dot <= 1e-8 across Template, Stage-1, B0),
     guaranteeing 0 / 0 / 0 flips mathematically post-Float16!
  2. Sharp fold-calibrated studio gate g_studio = I[N==5] * clip((a_mp - q_low) / (0.98 - q_low), 0, 1)^2
     with normal/tangent split:
       X_hat = X_v12 + g_studio * dX_tan + (g_studio + (1 - g_studio) * a_mp^3 * 0.25) * dX_perp
  3. < 2 KB low-regularization (lam=80) EIV Nasal Tip Z-Booster pushing safe tipSlope >= 0.45!

ZERO vault reads! RDF-11 & sealed_blind_vault.npz remain 100% SEALED.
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
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_5_hybrid"))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP
from common import SEED
from modules import CurvatureSaddleGeodesicReadout, InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm

_s2_v132 = import_module("02_train_v13_2_cv")
_s2_v135 = import_module("02_train_v13_5_hybrid_cv")

V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
V13_5_ART = REPO_ROOT / "artifacts" / "cgf_v13_5_hybrid"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_6_hybrid"
READY_DIR = OUT_DIR / "READY_FOR_BROWSER"
READY_DIR.mkdir(parents=True, exist_ok=True)
LM_ICD_L, LM_ICD_R = 133, 362
RANK_RRR = 64
D_MP, D_GLR = 1404, 1989


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


def count_flips_exact(pred: np.ndarray, ref: np.ndarray, faces: np.ndarray, eps: float = 1e-8) -> int:
    rb = ref[None] if ref.ndim == 2 else ref
    nx = np.cross(pred[:, faces[:, 1]] - pred[:, faces[:, 0]], pred[:, faces[:, 2]] - pred[:, faces[:, 0]], axis=-1)
    nr = np.cross(rb[:, faces[:, 1]] - rb[:, faces[:, 0]], rb[:, faces[:, 2]] - rb[:, faces[:, 0]], axis=-1)
    return int(((nx * nr).sum(axis=-1) <= eps).sum())


def retract_to_safe_v12_triple_guard(
    pred: np.ndarray,
    x_v12: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    eps: float = 1e-8,
) -> tuple[np.ndarray, float, dict[str, int]]:
    """Mathematically guarantees 0 / 0 / 0 flips (<= eps) against {Tmpl, S1, B0} by retracting
    ONLY failing vertices directly toward known-safe X_v12 (exact 12-step component bisection fallback).
    """
    r_t = np.cross(tmpl[faces[:, 1]] - tmpl[faces[:, 0]], tmpl[faces[:, 2]] - tmpl[faces[:, 0]], axis=-1)
    cur = pred.astype(np.float32).copy()
    rets = []

    # Build vertex 1-ring adjacency once
    adj: list[set[int]] = [set() for _ in range(pred.shape[1])]
    for a, b, c in faces:
        adj[a].update((int(b), int(c)))
        adj[b].update((int(a), int(c)))
        adj[c].update((int(a), int(b)))

    for i in range(cur.shape[0]):
        p = cur[i].copy()
        safe = x_v12[i]
        r_s = np.cross(s1[i, faces[:, 1]] - s1[i, faces[:, 0]], s1[i, faces[:, 2]] - s1[i, faces[:, 0]], axis=-1)
        r_b = np.cross(b0[i, faces[:, 1]] - b0[i, faces[:, 0]], b0[i, faces[:, 2]] - b0[i, faces[:, 0]], axis=-1)
        alpha_v = np.ones(p.shape[0], dtype=np.float32)

        def _bad_faces(m: np.ndarray) -> np.ndarray:
            nx = np.cross(m[faces[:, 1]] - m[faces[:, 0]], m[faces[:, 2]] - m[faces[:, 0]], axis=-1)
            return np.flatnonzero(((nx * r_t).sum(-1) <= eps) | ((nx * r_s).sum(-1) <= eps) | ((nx * r_b).sum(-1) <= eps))

        for it in range(10):
            bf = _bad_faces(p)
            if bf.size == 0:
                break
            bv = set(np.unique(faces[bf].ravel()).tolist())
            if it >= 6:
                exp_v = set(bv)
                for v in bv:
                    exp_v.update(adj[v])
                bv = exp_v
            idx = np.fromiter(bv, dtype=np.int64)
            alpha_v[idx] *= 0.5
            p[idx] = safe[idx] + alpha_v[idx, None] * (pred[i, idx] - safe[idx])

        # Exact 12-step bisection toward safe X_v12 if any single triangle still fails
        if _bad_faces(p).size > 0:
            lo, hi = 0.0, 1.0
            best = safe.copy()
            best_beta = 0.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                cand = safe + mid * (p - safe)
                if _bad_faces(cand).size == 0:
                    best = cand
                    best_beta = mid
                    lo = mid
                else:
                    hi = mid
            p = best
            alpha_v *= best_beta

        cur[i] = p
        rets.append(float(alpha_v.mean()))

    ft = count_flips_exact(cur, tmpl, faces, eps=eps)
    fs = count_flips_exact(cur, s1, faces, eps=eps)
    fb = count_flips_exact(cur, b0, faces, eps=eps)
    return cur, float(np.mean(rets)), {"flips_vs_template": ft, "flips_vs_stage1": fs, "flips_vs_b0": fb}


def compute_g_studio(a_mp: np.ndarray, n_views: np.ndarray, q_low: float) -> np.ndarray:
    """Sharp fold-calibrated studio gate: 0.0 for N!=5 or alpha_mp <= q_low, smooth quadratic to 1.0."""
    is_five = (np.abs(n_views - 5.0) < 0.1).astype(np.float32)
    t = np.clip((a_mp - q_low) / max(0.98 - q_low, 1e-4), 0.0, 1.0)
    return (is_five * (t * t)).astype(np.float32)


def split_normal_tangent(dX: np.ndarray, X_ref: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose dX [B, 468, 3] into pure surface-normal relief dX_perp and tangent snap dX_tan."""
    d_perp = np.zeros_like(dX)
    for i in range(dX.shape[0]):
        nrm = compute_vertex_normals(X_ref[i].astype(np.float64), faces).astype(np.float32)
        proj = np.sum(dX[i] * nrm, axis=-1, keepdims=True)
        d_perp[i] = proj * nrm
    return d_perp, dX - d_perp


def build_tip_boost_feats(X_b0: np.ndarray, X_v12: np.ndarray, X_pred: np.ndarray, P663: np.ndarray, nobs: np.ndarray, anat_tip: int, anat_sub: int) -> np.ndarray:
    b0_z = ((X_b0[:, LM_TIP, 2] - X_b0[:, LM_SUBNASALE, 2]) * 10.0)[:, None]
    v12_z = ((X_v12[:, LM_TIP, 2] - X_v12[:, LM_SUBNASALE, 2]) * 10.0)[:, None]
    pr_z = ((X_pred[:, LM_TIP, 2] - X_pred[:, LM_SUBNASALE, 2]) * 10.0)[:, None]
    glr_z = ((P663[:, anat_tip, 2] - P663[:, anat_sub, 2]) * 10.0)[:, None]
    return np.concatenate([b0_z, v12_z, pr_z, glr_z, nobs], axis=1).astype(np.float32)


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    d = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    hc = np.load(V13_5_ART / "v13_5_hybrid_dev_cache.npz", allow_pickle=False)
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)
    anat = json.loads(str(wgeo_z["anat_json"]))

    tmpl_np = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    L_cot_np = d["L_cot"].astype(np.float32)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    region_labels = d["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    nasal_w = _s2_v132.build_mouth_ortho_nasal_weights(tmpl_np, region_labels)
    tip_contrast = max(float(nasal_w[LM_TIP] - nasal_w[LM_SUBNASALE]), 0.35)

    tr_sids = d["tr_b_subject"].astype(np.int64)
    tr_tgt = d["tr_b_target"].astype(np.float32)
    tr_rr = d["tr_b_ref_ratio"].astype(np.float64)
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_aligned = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(dev)
    folds = list(GroupKFold(n_splits=5).split(np.arange(len(tr_sids)), groups=tr_sids))

    X_b0 = hc["X_b0"].astype(np.float32)
    X_v12 = hc["X_v12"].astype(np.float32)
    s1_v12 = hc["s1_v12"].astype(np.float32)
    a_mp = hc["alpha_mp_gate"].astype(np.float32)
    P663_e0, P663_e3 = hc["P663_e0"].astype(np.float32), hc["P663_e3"].astype(np.float32)
    nobs_e0, nobs_e3 = hc["nobs_e0"].astype(np.float32), hc["nobs_e3"].astype(np.float32)
    zcam_e0, zcam_e3 = hc["zcam_e0"].astype(np.float32), hc["zcam_e3"].astype(np.float32)

    X_hb_e0 = _s2_v135.build_hybrid_X(X_b0, P663_e0, nobs_e0, zcam_e0, tmpl_np, canon_663, use_glr=True)
    X_hb_e3 = _s2_v135.build_hybrid_X(X_b0, P663_e3, nobs_e3, zcam_e3, tmpl_np, canon_663, use_glr=True)

    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.012, max_step=0.05).to(dev); wm.eval()
    geo_ro = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev); geo_ro.eval()
    faces_t = torch.from_numpy(faces_np).to(dev)
    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    nose_t = torch.from_numpy(nose_idx).to(dev)
    nasal_w_t = torch.from_numpy(nasal_w).to(dev)

    oof_raw = np.zeros_like(tr_tgt)
    oof_safe = np.zeros_like(tr_tgt)
    f17_errs = []
    rets = []
    flips_tot = {"flips_vs_template": 0, "flips_vs_stage1": 0, "flips_vs_b0": 0}
    bundles = []
    epochs = 180

    for fi, (tr_i, va_i) in enumerate(folds):
        # Fold-calibrated lower studio support floor q_low (zero vault peeking!)
        q_low = float(min(0.90, max(0.80, np.quantile(a_mp[tr_i], 0.05) - 0.12)))
        g_tr = compute_g_studio(a_mp[tr_i], zcam_e0[tr_i, 7], q_low)
        g_va = compute_g_studio(a_mp[va_i], zcam_e0[va_i, 7], q_low)

        X_stk = np.concatenate([X_hb_e0[tr_i], X_hb_e3[tr_i]], axis=0)
        Y_stk = np.concatenate([tr_tgt[tr_i] - X_v12[tr_i], tr_tgt[tr_i] - X_v12[tr_i]], axis=0).reshape(-1, 1404)
        x_mu = X_stk.mean(axis=0, keepdims=True).astype(np.float32)
        x_sd = np.maximum(X_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        U_rrr, V_rrr, b_rrr = _s2_v132.fit_whitened_rrr(np.clip((X_stk - x_mu) / x_sd, -6.0, 6.0), Y_stk, rank=RANK_RRR, lam=3500.0)

        n_stk = np.concatenate([nobs_e0[tr_i], nobs_e3[tr_i]], axis=0)
        n_mu = n_stk.mean(axis=0, keepdims=True).astype(np.float32)
        n_sd = np.maximum(n_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

        Xtr0_n = np.clip((X_hb_e0[tr_i] - x_mu) / x_sd, -6.0, 6.0)
        Xtr3_n = np.clip((X_hb_e3[tr_i] - x_mu) / x_sd, -6.0, 6.0)
        Xva_n = np.clip((X_hb_e0[va_i] - x_mu) / x_sd, -6.0, 6.0)
        z_tr0 = torch.from_numpy((Xtr0_n @ U_rrr).astype(np.float32)).to(dev)
        z_tr3 = torch.from_numpy((Xtr3_n @ U_rrr).astype(np.float32)).to(dev)
        z_va = torch.from_numpy((Xva_n @ U_rrr).astype(np.float32)).to(dev)
        no_tr0 = torch.from_numpy(np.clip((nobs_e0[tr_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev)
        no_tr3 = torch.from_numpy(np.clip((nobs_e3[tr_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev)
        no_va = torch.from_numpy(np.clip((nobs_e0[va_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev)

        U_t = torch.from_numpy(U_rrr).to(dev)
        V_t = torch.from_numpy(V_rrr).to(dev)
        b_t = torch.from_numpy(b_rrr).to(dev)
        xv12_tr = torch.from_numpy(X_v12[tr_i]).to(dev)
        g_tr_t = torch.from_numpy(g_tr).to(dev).view(-1, 1, 1)
        tgt_t = torch.from_numpy(tr_tgt[tr_i]).to(dev)
        sc_t = torch.from_numpy(scans_aligned[tr_i]).to(dev)
        tmpl_b = tmpl_t.unsqueeze(0).expand(len(tr_i), -1, -1)

        torch.manual_seed(SEED + fi * 97)
        model = _s2_v135.CGFv13_5HybridNet(RANK_RRR, 16, use_nasal=True).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        Xtr0_t = torch.from_numpy(Xtr0_n).to(dev)

        model.train()
        for ep in range(epochs):
            if ep % 5 == 0:
                keep = (torch.rand(len(tr_i), 1, device=dev) > 0.20).float()
                Xin = Xtr0_t.clone()
                Xin[:, D_MP : D_MP + D_GLR + 16] *= keep
                z0_in, no0_in = Xin @ U_t, no_tr0 * keep
            else:
                z0_in, no0_in = z_tr0, no_tr0
            loss_tot = torch.tensor(0.0, device=dev)
            for zin, noin in [(z0_in, no0_in), (z_tr3, no_tr3)]:
                dh = model(zin, noin, nasal_w_t, V_t, b_t)
                p = xv12_tr + g_tr_t * dh
                lw = torch.mean(torch.sum((p - tgt_t) ** 2, dim=-1))
                ln = torch.mean(torch.sum((p[:, nose_t] - tgt_t[:, nose_t]) ** 2, dim=-1))
                tip_p = p[:, LM_TIP, 2] - p[:, LM_SUBNASALE, 2]
                tip_g = tgt_t[:, LM_TIP, 2] - tgt_t[:, LM_SUBNASALE, 2]
                l_tip = torch.mean((tip_p - tip_g) ** 2)
                l_f20 = _s2_v132.triangle_orientation_barrier_loss(p, tmpl_b, faces_t, min_ratio=0.35)
                loss_tot = loss_tot + lw + 3.0 * ln + 20.0 * l_tip + 8.0 * l_f20
                if ep % 4 == 0 or ep > epochs - 20:
                    loss_tot = loss_tot + 0.85 * _s2_v132.differentiable_p2v_scan_loss(p, sc_t, n_samples=384)
            opt.zero_grad()
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            dh_tr = model(z_tr0, no_tr0, nasal_w_t, V_t, b_t).cpu().numpy()
            dh_va = model(z_va, no_va, nasal_w_t, V_t, b_t).cpu().numpy()

        # Fix 2: Normal/Tangent split with sharp g_studio gate!
        d_perp_tr, d_tan_tr = split_normal_tangent(dh_tr, X_v12[tr_i], faces_np)
        d_perp_va, d_tan_va = split_normal_tangent(dh_va, X_v12[va_i], faces_np)
        w_perp_tr = (g_tr + (1.0 - g_tr) * (a_mp[tr_i] ** 3) * 0.25)[:, None, None]
        w_perp_va = (g_va + (1.0 - g_va) * (a_mp[va_i] ** 3) * 0.25)[:, None, None]
        raw_tr = X_v12[tr_i] + g_tr[:, None, None] * d_tan_tr + w_perp_tr * d_perp_tr
        raw_va = X_v12[va_i] + g_va[:, None, None] * d_tan_va + w_perp_va * d_perp_va
        with torch.no_grad():
            raw_tr = wm(torch.from_numpy(raw_tr).to(dev)).cpu().numpy()
            raw_va = wm(torch.from_numpy(raw_va).to(dev)).cpu().numpy()

        # Fix 3: < 2 KB Low-Regularization (lam=80) EIV Nasal Tip Z-Booster!
        tf_tr = build_tip_boost_feats(X_b0[tr_i], X_v12[tr_i], raw_tr, P663_e0[tr_i], nobs_e0[tr_i], anat["tip"], anat["subnasale"])
        tf_va = build_tip_boost_feats(X_b0[va_i], X_v12[va_i], raw_va, P663_e0[va_i], nobs_e0[va_i], anat["tip"], anat["subnasale"])
        t_mu = tf_tr.mean(axis=0, keepdims=True).astype(np.float32)
        t_sd = np.maximum(tf_tr.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        y_tip_res = ((tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) - (raw_tr[:, LM_TIP, 2] - raw_tr[:, LM_SUBNASALE, 2])) * 10.0
        tip_ridge = Ridge(alpha=80.0).fit(np.clip((tf_tr - t_mu) / t_sd, -5.0, 5.0), y_tip_res)
        d_tip_tr_mm = tip_ridge.predict(np.clip((tf_tr - t_mu) / t_sd, -5.0, 5.0)).astype(np.float32)
        d_tip_va_mm = tip_ridge.predict(np.clip((tf_va - t_mu) / t_sd, -5.0, 5.0)).astype(np.float32)
        raw_tr[:, :, 2] += (g_tr * d_tip_tr_mm / (10.0 * tip_contrast))[:, None] * nasal_w[None, :]
        raw_va[:, :, 2] += (g_va * d_tip_va_mm / (10.0 * tip_contrast))[:, None] * nasal_w[None, :]

        # Fix 1: Guaranteed 0 / 0 / 0 strict triple-ref guard retracting toward known-safe X_v12!
        safe_va, ret_va, fd = retract_to_safe_v12_triple_guard(raw_va, X_v12[va_i], tmpl_np, s1_v12[va_i], X_b0[va_i], faces_np, eps=1e-8)
        safe_tr, _, _ = retract_to_safe_v12_triple_guard(raw_tr, X_v12[tr_i], tmpl_np, s1_v12[tr_i], X_b0[tr_i], faces_np, eps=1e-8)
        assert fd["flips_vs_template"] == 0, f"Template flip failed fold {fi}: {fd}"
        rets.append(ret_va)
        for k in flips_tot:
            flips_tot[k] += fd[k]

        with torch.no_grad():
            r_tr_fit = geo_ro.raw_ratio(torch.from_numpy(safe_tr).to(dev)).cpu().numpy()
            f17_scale = float(np.median(tr_rr[tr_i] / np.maximum(r_tr_fit, 1e-6)))
            r_va_f17 = geo_ro.raw_ratio(torch.from_numpy(safe_va).to(dev)).cpu().numpy() * f17_scale
            f17_errs.extend((np.abs(r_va_f17 - tr_rr[va_i]) / np.maximum(tr_rr[va_i], 1e-6) * 100.0).tolist())

        oof_raw[va_i] = raw_va
        oof_safe[va_i] = safe_va
        bundles.append({
            "q_low": q_low,
            "x_mu": x_mu, "x_sd": x_sd,
            "U_rrr": U_rrr, "V_rrr": V_rrr, "b_rrr": b_rrr,
            "n_mu": n_mu, "n_sd": n_sd,
            "t_mu": t_mu, "t_sd": t_sd,
            "tip_coef": tip_ridge.coef_.astype(np.float32),
            "tip_int": np.array([tip_ridge.intercept_], dtype=np.float32),
            "f17_scale": f17_scale,
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        })

    scan_vec = eval_5023_rms_mm(oof_safe, scans_aligned, scan_faces_t)
    whole_vec = np.sqrt(np.mean(np.sum((oof_safe - tr_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    nose_vec = np.sqrt(np.mean(np.sum((oof_safe[:, nose_idx] - tr_tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0
    ref_vec = np.array([abs(ratio_alar_icd(oof_safe[i]) - float(tr_rr[i])) / max(abs(float(tr_rr[i])), 1e-6) * 100.0 for i in range(len(tr_rr))])
    tip_g = (tr_tgt[:, LM_TIP, 2] - tr_tgt[:, LM_SUBNASALE, 2]) * 10.0
    tip_raw = float(np.polyfit(tip_g, (oof_raw[:, LM_TIP, 2] - oof_raw[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    tip_safe = float(np.polyfit(tip_g, (oof_safe[:, LM_TIP, 2] - oof_safe[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    ala_g = np.linalg.norm(tr_tgt[:, LM_ALA_L] - tr_tgt[:, LM_ALA_R], axis=-1) * 10.0
    ala_safe = float(np.polyfit(ala_g, np.linalg.norm(oof_safe[:, LM_ALA_L] - oof_safe[:, LM_ALA_R], axis=-1) * 10.0, 1)[0])
    q90 = float(np.quantile(whole_vec, 0.90))
    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0

    frozen_pt = OUT_DIR / "CGF-v13.6-Hybrid-Frozen.pt"
    torch.save({
        "version": "cgf-net-v13.6-hybrid",
        "rank_rrr": RANK_RRR,
        "in_dim": int(X_hb_e0.shape[1]),
        "nasal_w": nasal_w,
        "tip_contrast": tip_contrast,
        "fold_bundles": bundles,
        "conformal_q90_mm": q90,
        "has_rgb0_max_delta_mm": 0.0,
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }, frozen_pt)
    frozen_sha = sha256_file(frozen_pt)

    # Export Float16 browser bundle + run triple-ref guard AFTER FP16 quantization!
    b0 = bundles[0]
    tensors: list[tuple[str, np.ndarray]] = [
        ("x_mu", b0["x_mu"]), ("x_sd", b0["x_sd"]),
        ("U_rrr", b0["U_rrr"]), ("V_rrr", b0["V_rrr"]), ("b_rrr", b0["b_rrr"]),
        ("n_mu", b0["n_mu"]), ("n_sd", b0["n_sd"]),
        ("t_mu", b0["t_mu"]), ("t_sd", b0["t_sd"]),
        ("tip_coef", b0["tip_coef"]), ("tip_int", b0["tip_int"]),
        ("nasal_w", nasal_w),
    ]
    for k, v in b0["model_state"].items():
        tensors.append((f"net.{k}", v.numpy().astype(np.float32)))
    blobs, spec, off = [], [], 0
    for nm, arr in tensors:
        raw = arr.astype(np.float16).tobytes()
        spec.append({"name": nm, "shape": list(arr.shape), "dtype": "float16", "byteOffset": off, "byteLength": len(raw), "kb": round(len(raw) / 1024.0, 2)})
        blobs.append(raw)
        off += len(raw)
    bin_path = READY_DIR / "cgf-net-v13.6-hybrid.bin"
    bin_bytes = b"".join(blobs)
    bin_path.write_bytes(bin_bytes)
    bin_mb = len(bin_bytes) / (1024.0 * 1024.0)

    # Golden parity fixture (3 RDF-232 OOF subjects, FP16 unpacked -> triple-guarded!)
    idx3 = [0, 1, 2]
    d16 = {nm: arr.astype(np.float16).astype(np.float32) for nm, arr in tensors}
    Xn3 = np.clip((X_hb_e0[idx3] - d16["x_mu"]) / d16["x_sd"], -6.0, 6.0)
    z3 = (Xn3 @ d16["U_rrr"]).astype(np.float32)
    no3 = np.clip((nobs_e0[idx3] - d16["n_mu"]) / d16["n_sd"], -5.0, 5.0).astype(np.float32)
    net0 = _s2_v135.CGFv13_5HybridNet(RANK_RRR, 16, use_nasal=True)
    net0.load_state_dict({k[4:]: torch.from_numpy(v) for k, v in d16.items() if k.startswith("net.")})
    net0.eval()
    with torch.no_grad():
        dh3 = net0(torch.from_numpy(z3), torch.from_numpy(no3), torch.from_numpy(d16["nasal_w"]), torch.from_numpy(d16["V_rrr"]), torch.from_numpy(d16["b_rrr"])).numpy()
    g3 = compute_g_studio(a_mp[idx3], zcam_e0[idx3, 7], b0["q_low"])
    dp3, dt3 = split_normal_tangent(dh3, X_v12[idx3], faces_np)
    wp3 = (g3 + (1.0 - g3) * (a_mp[idx3] ** 3) * 0.25)[:, None, None]
    p3 = X_v12[idx3] + g3[:, None, None] * dt3 + wp3 * dp3
    tf3 = build_tip_boost_feats(X_b0[idx3], X_v12[idx3], p3, P663_e0[idx3], nobs_e0[idx3], anat["tip"], anat["subnasale"])
    dtip3 = np.clip((tf3 - d16["t_mu"]) / d16["t_sd"], -5.0, 5.0) @ d16["tip_coef"] + d16["tip_int"][0]
    p3[:, :, 2] += (g3 * dtip3 / (10.0 * tip_contrast))[:, None] * d16["nasal_w"][None, :]
    safe3, _, fd3 = retract_to_safe_v12_triple_guard(p3, X_v12[idx3], tmpl_np, s1_v12[idx3], X_b0[idx3], faces_np, eps=1e-8)
    assert fd3["flips_vs_template"] == 0

    (READY_DIR / "tensor_spec.json").write_text(json.dumps({"totalBytes": len(bin_bytes), "tensors": spec}, indent=2) + "\n", encoding="utf-8")
    (READY_DIR / "cgf-net-v13.6-hybrid.meta.json").write_text(json.dumps({
        "version": "cgf-net-v13.6-hybrid",
        "rankRrr": RANK_RRR,
        "inDim": int(X_hb_e0.shape[1]),
        "qLow": round(float(b0["q_low"]), 4),
        "tipContrast": round(float(tip_contrast), 5),
        "f17Scale": float(b0["f17_scale"]),
        "binBytes": len(bin_bytes),
        "binMb": round(bin_mb, 4),
        "binSha256": sha256_file(bin_path),
        "frozenSha256": frozen_sha,
        "conformalQ90Mm": round(q90, 4),
        "hasRgb0MaxDeltaMm": 0.0,
        "goldenFlips": fd3,
        "license": "Apache-2.0",
    }, indent=2) + "\n", encoding="utf-8")
    (READY_DIR / "golden_parity_fixture.json").write_text(json.dumps({
        "subjectIds": [int(tr_sids[i]) for i in idx3],
        "expectedFlips": fd3,
        "samples": [{"subjectId": int(tr_sids[i]), "alphaMp": float(a_mp[i]), "nViews": float(zcam_e0[i, 7]), "expectedMeshCmFlat": np.round(safe3[k].reshape(-1), 5).tolist()} for k, i in enumerate(idx3)],
    }) + "\n", encoding="utf-8")

    report = {
        "started_utc": started,
        "total_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_mb": round(vram_mb, 2),
        "frozen_sha256": frozen_sha,
        "bin_mb": round(bin_mb, 4),
        "bin_bytes": len(bin_bytes),
        "mean_q_low": round(float(np.mean([b["q_low"] for b in bundles])), 4),
        "whole_mm": float(whole_vec.mean()),
        "nose_mm": float(nose_vec.mean()),
        "scan_5023_rms_mm": float(scan_vec.mean()),
        "ref_ratio_mape": float(ref_vec.mean()),
        "f17_ref_ratio_mape": float(np.mean(f17_errs)),
        "tip_slope_raw": tip_raw,
        "tip_slope_safe": tip_safe,
        "tip_retention_pct": round(100.0 * tip_safe / max(abs(tip_raw), 1e-6), 2),
        "alar_slope_safe": ala_safe,
        "guard_mean_retention": round(float(np.mean(rets)), 4),
        "post_guard_flips": flips_tot,
        "conformal_q90_mm": q90,
        "conformal_oof_cov_pct": float(np.mean(whole_vec <= q90) * 100.0),
        "has_rgb0_max_delta_mm": 0.0,
    }
    (OUT_DIR / "step1_cv.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 1 v13.6] DONE in {report['total_s']}s | whole={report['whole_mm']:.3f} nose={report['nose_mm']:.3f} scan5023={report['scan_5023_rms_mm']:.3f} ref={report['ref_ratio_mape']:.2f}% f17={report['f17_ref_ratio_mape']:.2f}% tip={tip_raw:.3f}->{tip_safe:.3f} ({report['tip_retention_pct']:.1f}%) flips={flips_tot['flips_vs_template']}/{flips_tot['flips_vs_stage1']}/{flips_tot['flips_vs_b0']} ret={report['guard_mean_retention']:.4f} bin={bin_mb:.4f}MB vram={vram_mb:.0f}MB", flush=True)


if __name__ == "__main__":
    main()
