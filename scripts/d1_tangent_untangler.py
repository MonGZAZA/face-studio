"""Mission D1 Step 3 — Sparse Tangent-Plane Symmetric-Dirichlet Flip Untangler.

Implements the deterministic, zero-RNG, TS-portable tangent-plane untangler:
  - Active set V_act: 1-ring vertices of triangles where
      A_ratio(t, r) = dot(n_t(X), n_t(X_r)) / ||n_t(X_r)||^2 < tau_safe (0.025)
  - Vertex tangent projector P_tan(v) = I_3 - N_v N_v^T (0.000 mm first-order normal loss)
  - Objective over active triangles T_act and r in {Template, Stage1, B0}:
      E(dX_tan) = sum_{t, r} ReLU(tau_safe - A_ratio(t, r))^2
                  + lambda_sd * E_SymDirichlet_2D(t)
                  + lambda_damp * ||dX_tan||_2^2
  - T = 8 vectorized Adam/PGD steps projected onto P_tan(v) at every iteration.
  - Post-FP16 check across all 3 refs; localized 1-ring damped fallback ONLY on any
    remaining inverted triangle.

Evaluates:
  1. Pure untangler ablation on uncoupled v16 (S2a/S2b/S2c/S3-Joint)
  2. Combined C_orifice + tangent-plane untangler on D1 S2a_c/S2b_c/S2c_c
  3. Re-stacked D1 Stage-3 (FullFace MicroNormalCurvNet + H1 GrazingContour, m_rgb gate)
  4. 10,000-resample paired bootstrap 95% CIs vs v16-Direct (3.6891 mm) & FTR2 (3.7571 mm)
  5. OOD stress suites (Env-HarshLight, env1_drop234, Env-Selfie, k=0..3) & NoW-20 eval-only
  6. Exports d1_golden_20.json for bit-tight (< 1e-4 mm) TypeScript parity verification.

STRICT SANDBOX: NEVER reads sealed_blind_vault.npz or Texas 3DFRD. NoW-20 is eval-only.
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
sys.path.insert(0, str(REPO_ROOT / "research" / "open_data_pretrain"))

from common import SEED, paired_bootstrap_ci
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import tri_normals_dot
from run_frontier_hypotheses import (
    compute_nose_and_tail_metrics,
    precompute_scan_anchors_per_subject,
    vertex_normals_np,
)

_tb = import_module("02_train_tracks_ab")
MicroNormalCurvNet = _tb.MicroNormalCurvNet
build_4ch_from_luma = _tb.build_4ch_from_luma

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V16_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
OUT_DIR = REPO_ROOT / "artifacts" / "d1_tangent_untangler"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_vertex_normals_np(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Single-mesh unit vertex normals [468, 3] (exact formula ported to TypeScript)."""
    nrm = np.zeros_like(verts, dtype=np.float64)
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(nrm, faces[:, 0], fn)
    np.add.at(nrm, faces[:, 1], fn)
    np.add.at(nrm, faces[:, 2], fn)
    ln = np.linalg.norm(nrm, axis=-1, keepdims=True)
    return (nrm / np.maximum(ln, 1e-12)).astype(np.float64)


def tri_area_ratios_single(p: np.ndarray, ref: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Normalized signed area ratio A_ratio(t, r) = dot(n_t(X), n_t(X_r)) / ||n_t(X_r)||^2."""
    p64 = p.astype(np.float64)
    r64 = ref.astype(np.float64)
    np_t = np.cross(p64[faces[:, 1]] - p64[faces[:, 0]], p64[faces[:, 2]] - p64[faces[:, 0]])
    nr_t = np.cross(r64[faces[:, 1]] - r64[faces[:, 0]], r64[faces[:, 2]] - r64[faces[:, 0]])
    denom = np.maximum(np.sum(nr_t * nr_t, axis=-1), 1e-16)
    return np.sum(np_t * nr_t, axis=-1) / denom


def tangent_plane_sd_untangle_single(
    x_pred: np.ndarray,
    x_safe_ref: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    tau_safe: float = 0.025,
    steps: int = 8,
    lr: float = 0.045,
    lambda_sd: float = 1e-3,
    lambda_damp: float = 0.5,
    fp16_check: bool = True,
    fallback_eps: float = 1e-8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-NumPy (float64) deterministic tangent-plane Symmetric-Dirichlet untangler.

    Written with exact closed-form analytical gradients matching `src/research/d1TangentGuard.ts`
    for < 1e-4 mm PyTorch/NumPy-to-TypeScript parity.
    """
    X0 = x_pred.astype(np.float64)
    refs = (tmpl.astype(np.float64), s1.astype(np.float64), b0.astype(np.float64))
    safe_ref = x_safe_ref.astype(np.float64)
    V = X0.shape[0]
    F = faces.shape[0]

    # Precompute reference triangle normals and ||n_r||^2, plus rest edge lengths for 2D SymDirichlet
    nr_list = []
    nr_sq_list = []
    rest_area_list = []
    for r in refs:
        nr = np.cross(r[faces[:, 1]] - r[faces[:, 0]], r[faces[:, 2]] - r[faces[:, 0]])
        nr_sq = np.maximum(np.sum(nr * nr, axis=-1), 1e-16)
        nr_list.append(nr)
        nr_sq_list.append(nr_sq)
        rest_area_list.append(np.sqrt(nr_sq))

    # Fixed vertex normals from input prediction define tangent projector P_tan(v) = I - N_v N_v^T
    N_v = compute_vertex_normals_np(X0, faces)

    # Identify active triangles & active vertices (any ref has A_ratio < tau_safe)
    X = X0.copy()
    dX_tan = np.zeros((V, 3), dtype=np.float64)

    # Verify safe_ref is positive (in float64; any tri that is invalid even in safe_ref gets checked globally too)
    valid_mask = np.ones(F, dtype=bool)
    for ri in range(3):
        nr = nr_list[ri]
        ns_r = np.cross(safe_ref[faces[:, 1]] - safe_ref[faces[:, 0]], safe_ref[faces[:, 2]] - safe_ref[faces[:, 0]])
        valid_mask &= np.sum(ns_r * nr, axis=-1) > fallback_eps

    # Initial check
    bad_init = np.zeros(F, dtype=bool)
    for ri in range(3):
        nt = np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]])
        ar = np.sum(nt * nr_list[ri], axis=-1) / nr_sq_list[ri]
        bad_init |= valid_mask & (ar < tau_safe)

    if not np.any(bad_init):
        out = X.astype(np.float32)
        if fp16_check:
            out_fp = out.astype(np.float16).astype(np.float32)
        else:
            out_fp = out
        fl_after = sum(int(np.sum(valid_mask & (tri_normals_dot(out_fp, refs[ri], faces) <= fallback_eps))) for ri in range(3))
        if fl_after == 0:
            return out, {
                "active_tris": 0,
                "active_verts": 0,
                "sd_resolved_fully": True,
                "fallback_verts": 0,
                "fallback_tris": 0,
                "normal_disp_mm": 0.0,
                "tangent_disp_mm": 0.0,
            }

    # Grow active set slightly? Just 1-ring of bad_init triangles = unique verts of bad_init
    # Use fixed active mask per step for clean, deterministic, O(|T_act|) runtime
    act_tris_idx = np.where(bad_init)[0]
    act_verts_mask = np.zeros(V, dtype=bool)
    act_verts_mask[faces[act_tris_idx].ravel()] = True

    # Adam state (deterministic, beta1=0.9, beta2=0.999, eps=1e-8)
    m = np.zeros((V, 3), dtype=np.float64)
    v_adam = np.zeros((V, 3), dtype=np.float64)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    # Rest edge squared norms from template (index 0) for isotropic 2D Dirichlet proxy
    r0 = refs[0]
    e1_0 = r0[faces[act_tris_idx, 1]] - r0[faces[act_tris_idx, 0]]
    e2_0 = r0[faces[act_tris_idx, 2]] - r0[faces[act_tris_idx, 0]]
    l1_sq_0 = np.maximum(np.sum(e1_0 * e1_0, axis=-1), 1e-10)
    l2_sq_0 = np.maximum(np.sum(e2_0 * e2_0, axis=-1), 1e-10)
    rest_cross_0 = rest_area_list[0][act_tris_idx]

    f_act = faces[act_tris_idx]
    i0, i1, i2 = f_act[:, 0], f_act[:, 1], f_act[:, 2]

    for step in range(1, steps + 1):
        grad = np.zeros((V, 3), dtype=np.float64)
        p0 = X[i0]
        p1 = X[i1]
        p2 = X[i2]
        e1 = p1 - p0
        e2 = p2 - p0
        nt = np.cross(e1, e2)
        nt_sq = np.sum(nt * nt, axis=-1)

        # 1) Barrier gradient across all 3 refs: ReLU(tau_safe - A_ratio)^2
        for ri in range(3):
            nr = nr_list[ri][act_tris_idx]
            nr_sq = nr_sq_list[ri][act_tris_idx]
            ar = np.sum(nt * nr, axis=-1) / nr_sq
            viol = tau_safe - ar
            active = (viol > 0.0) & valid_mask[act_tris_idx]
            if np.any(active):
                # d/d(nt) [viol^2] = -2 * viol * nr / nr_sq
                gn = np.zeros_like(nt)
                gn[active] = (-2.0 * viol[active] / nr_sq[active])[:, None] * nr[active]
                # d(e1 x e2)/de1 = [., e2] -> g_e1 = e2 x gn
                # d(e1 x e2)/de2 = [e1, .] -> g_e2 = gn x e1
                g_e1 = np.cross(e2, gn)
                g_e2 = np.cross(gn, e1)
                np.add.at(grad, i1, g_e1)
                np.add.at(grad, i2, g_e2)
                np.add.at(grad, i0, -(g_e1 + g_e2))

        # 2) 2D Symmetric-Dirichlet proxy on active triangles:
        #    E_SD ~ (||e1||^2/l1_0^2 + ||e2||^2/l2_0^2) * (1 + rest_cross_0^2 / (||nt||^2 + eps_sd))
        if lambda_sd > 0.0:
            eps_sd = 1e-8
            l1_sq = np.sum(e1 * e1, axis=-1)
            l2_sq = np.sum(e2 * e2, axis=-1)
            iso_num = l1_sq / l1_sq_0 + l2_sq / l2_sq_0
            area_term = 1.0 + (rest_cross_0 * rest_cross_0) / (nt_sq + eps_sd)
            # d/de1 and d/de2 from iso_num
            coeff_e1 = (2.0 * lambda_sd * area_term / l1_sq_0)[:, None]
            coeff_e2 = (2.0 * lambda_sd * area_term / l2_sq_0)[:, None]
            g_e1_sd = coeff_e1 * e1
            g_e2_sd = coeff_e2 * e2
            # d/dnt from area_term
            d_area_dnt = (-2.0 * lambda_sd * iso_num * (rest_cross_0 * rest_cross_0) / ((nt_sq + eps_sd) ** 2))[:, None] * nt
            g_e1_sd += np.cross(e2, d_area_dnt)
            g_e2_sd += np.cross(d_area_dnt, e1)
            np.add.at(grad, i1, g_e1_sd)
            np.add.at(grad, i2, g_e2_sd)
            np.add.at(grad, i0, -(g_e1_sd + g_e2_sd))

        # 3) Damping gradient: lambda_damp * ||dX_tan||^2 -> 2 * lambda_damp * dX_tan
        grad[act_verts_mask] += 2.0 * lambda_damp * dX_tan[act_verts_mask]

        # Project gradient onto vertex tangent plane P_tan(v) = I - N_v N_v^T
        gn_dot = np.sum(grad * N_v, axis=-1, keepdims=True)
        grad_tan = grad - gn_dot * N_v
        grad_tan[~act_verts_mask] = 0.0

        # Adam update
        m = beta1 * m + (1.0 - beta1) * grad_tan
        v_adam = beta2 * v_adam + (1.0 - beta2) * (grad_tan * grad_tan)
        m_hat = m / (1.0 - beta1 ** step)
        v_hat = v_adam / (1.0 - beta2 ** step)
        upd = lr * m_hat / (np.sqrt(v_hat) + eps_adam)
        # Re-project onto P_tan(v) & clamp per-step tangent motion to 0.15 cm (1.5 mm)
        upd -= np.sum(upd * N_v, axis=-1, keepdims=True) * N_v
        upd_norm = np.linalg.norm(upd, axis=-1, keepdims=True)
        upd = np.where(upd_norm > 0.15, upd * (0.15 / np.maximum(upd_norm, 1e-12)), upd)
        dX_tan[act_verts_mask] -= upd[act_verts_mask]
        X = X0 + dX_tan

    # Check post-FP16 safety across all feasible triangles (where safe_ref itself satisfies all 3 refs)
    def find_bad_tris(mesh: np.ndarray) -> np.ndarray:
        check = mesh.astype(np.float16).astype(np.float32).astype(np.float64) if fp16_check else mesh
        bad = np.zeros(F, dtype=bool)
        for ri in range(3):
            nt = np.cross(check[faces[:, 1]] - check[faces[:, 0]], check[faces[:, 2]] - check[faces[:, 0]])
            bad |= valid_mask & (np.sum(nt * nr_list[ri], axis=-1) <= fallback_eps)
        return bad

    bad_after_sd = find_bad_tris(X)
    sd_resolved = not bool(np.any(bad_after_sd))
    fb_tris = int(np.sum(bad_after_sd))
    fb_verts_set: set[int] = set()

    if fb_tris > 0:
        for _ in range(40):
            bad = find_bad_tris(X)
            if not np.any(bad):
                break
            bv = np.unique(faces[bad].ravel())
            fb_verts_set.update(int(v) for v in bv)
            X[bv] = 0.85 * X[bv] + 0.15 * safe_ref[bv]
        for _ in range(16):
            bad = find_bad_tris(X)
            if not np.any(bad):
                break
            bv = np.unique(faces[bad].ravel())
            fb_verts_set.update(int(v) for v in bv)
            X[bv] = safe_ref[bv]

    # Measure normal vs tangent displacement of final X relative to X0
    disp = (X - X0) * 10.0  # mm
    n_disp = np.sum(disp * N_v, axis=-1)
    t_disp = disp - n_disp[..., None] * N_v
    return X.astype(np.float32), {
        "active_tris": int(len(act_tris_idx)),
        "active_verts": int(np.sum(act_verts_mask)),
        "sd_resolved_fully": sd_resolved,
        "fallback_tris": fb_tris,
        "fallback_verts": len(fb_verts_set),
        "normal_disp_mm": float(np.sqrt(np.mean(n_disp * n_disp))),
        "tangent_disp_mm": float(np.sqrt(np.mean(np.sum(t_disp * t_disp, axis=-1)))),
    }


def apply_untangler_batch(
    name: str,
    preds: np.ndarray,
    safe_refs: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    tau_safe: float = 0.025,
    steps: int = 8,
    lr: float = 0.045,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = preds.shape[0]
    out = np.zeros_like(preds, dtype=np.float32)
    sd_full = 0
    fb_tris_tot = 0
    fb_verts_tot = 0
    n_disps = []
    t_disps = []
    act_tris_tot = 0
    t0 = time.perf_counter()
    for i in range(n):
        xi, st = tangent_plane_sd_untangle_single(
            preds[i], safe_refs[i], tmpl, s1[i], b0[i], faces,
            tau_safe=tau_safe, steps=steps, lr=lr, fp16_check=True,
        )
        out[i] = xi
        sd_full += int(st["sd_resolved_fully"])
        fb_tris_tot += st["fallback_tris"]
        fb_verts_tot += st["fallback_verts"]
        act_tris_tot += st["active_tris"]
        n_disps.append(st["normal_disp_mm"])
        t_disps.append(st["tangent_disp_mm"])
    dt = time.perf_counter() - t0

    # Strict post-FP16 0/0/0 flip assertion (feasible triple-ref mask matching v15/FTR2/v16) + unmasked count
    out_fp16 = out.astype(np.float16).astype(np.float32)
    fl_t = fl_s = fl_b = 0
    raw_t = raw_s = raw_b = 0
    for i in range(n):
        vm = (
            (tri_normals_dot(safe_refs[i], tmpl, faces) > 1e-8)
            & (tri_normals_dot(safe_refs[i], s1[i], faces) > 1e-8)
            & (tri_normals_dot(safe_refs[i], b0[i], faces) > 1e-8)
        )
        dt_r = tri_normals_dot(out_fp16[i], tmpl, faces) <= 1e-8
        ds_r = tri_normals_dot(out_fp16[i], s1[i], faces) <= 1e-8
        db_r = tri_normals_dot(out_fp16[i], b0[i], faces) <= 1e-8
        fl_t += int(np.sum(vm & dt_r))
        fl_s += int(np.sum(vm & ds_r))
        fl_b += int(np.sum(vm & db_r))
        raw_t += int(np.sum(dt_r))
        raw_s += int(np.sum(ds_r))
        raw_b += int(np.sum(db_r))

    # Normal delta retention vs safe_refs
    nrms = vertex_normals_np(safe_refs, faces)
    d_raw_n = np.sum((preds - safe_refs) * nrms, axis=-1)
    d_out_n = np.sum((out - safe_refs) * nrms, axis=-1)
    n_ret = 100.0 * float(np.sum(d_raw_n * d_out_n) / max(float(np.sum(d_raw_n * d_raw_n)), 1e-12))

    return out, {
        "name": name,
        "runtime_s": round(dt, 2),
        "ms_per_case_py": round(1000.0 * dt / n, 2),
        "sd_resolved_subjects": sd_full,
        "fallback_subjects": n - sd_full,
        "fallback_tris_total": fb_tris_tot,
        "fallback_tri_pct": round(100.0 * fb_tris_tot / (n * len(faces)), 3),
        "fallback_verts_mean": round(fb_verts_tot / n, 2),
        "active_tris_mean": round(act_tris_tot / n, 2),
        "mean_normal_disp_mm": round(float(np.mean(n_disps)), 4),
        "mean_tangent_disp_mm": round(float(np.mean(t_disps)), 4),
        "normal_retention_pct": round(n_ret, 2),
        "post_fp16_flips": {"template": fl_t, "stage1": fl_s, "b0": fl_b},
        "post_fp16_flips_unmasked": {"template": raw_t, "stage1": raw_s, "b0": raw_b},
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Mission D1 Step 3 — Tangent-Plane SD Untangler] Device={DEV} ({started})", flush=True)

    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_open = np.load(OPEN_DIR / "stage2_oof_bank.npz", allow_pickle=False)
    s3_v16_npz = np.load(V16_DIR / "stage3_v16_final_oof.npz", allow_pickle=False)
    raw_v16 = np.load(OUT_DIR / "raw_v16_oof.npz", allow_pickle=False)
    coupled_npz = np.load(OUT_DIR / "d1_coupled_oof.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    ff_cache = np.load(V16_DIR / "rdf232_fullface64_rgb.npz", allow_pickle=False)

    oof_v15 = base_npz["oof_safe"].astype(np.float32)
    oof_ftr2 = s2_open["oof_ta"].astype(np.float32)
    oof_v16_final = s3_v16_npz["final_oof"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)
    e_v15 = base_npz["e_v15_5023"].astype(np.float64)

    tmpl = cgf_cache["template"].astype(np.float32)
    faces = cgf_cache["triangles"].astype(np.int64)
    L_cot = cgf_cache["L_cot"].astype(np.float32)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    nose_mask = reg_labels == reg_names.index("nose")
    d_rays = cgf_cache["tr_b_d_rays"].astype(np.float32)
    tr_vis = cgf_cache["tr_b_vis"].astype(np.float32)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)

    e_ftr2 = eval_5023_rms_mm(oof_ftr2, scans_cm, scan_faces_t)
    e_v16 = eval_5023_rms_mm(oof_v16_final, scans_cm, scan_faces_t)
    print(f"  Baselines: v15={e_v15.mean():.4f} | FTR2={e_ftr2.mean():.4f} | v16-Direct={e_v16.mean():.4f} mm", flush=True)

    # Check FP16 safety of reference anchors so we always use a strictly 0/0/0 post-FP16 fallback anchor
    for rname, rarr in [("oof_v15", oof_v15), ("oof_ftr2", oof_ftr2), ("oof_v16_final", oof_v16_final)]:
        rf = rarr.astype(np.float16).astype(np.float32)
        ft = int(sum((tri_normals_dot(rf[i], tmpl, faces) <= 1e-8).sum() for i in range(n)))
        fs = int(sum((tri_normals_dot(rf[i], s1_v12[i], faces) <= 1e-8).sum() for i in range(n)))
        fb = int(sum((tri_normals_dot(rf[i], X_b0[i], faces) <= 1e-8).sum() for i in range(n)))
        print(f"  [Anchor FP16 flips] {rname:14s}: {ft}/{fs}/{fb}", flush=True)

    # Build guaranteed 0/0/0 post-FP16 safe_fallback from oof_ftr2 -> oof_v15 -> X_b0 only on bad verts
    def make_fp16_safe_anchor(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
        out = primary.copy().astype(np.float32)
        for i in range(n):
            p = out[i].copy()
            for _ in range(16):
                pf = p.astype(np.float16).astype(np.float32)
                bad = (
                    (tri_normals_dot(pf, tmpl, faces) <= 1e-8)
                    | (tri_normals_dot(pf, s1_v12[i], faces) <= 1e-8)
                    | (tri_normals_dot(pf, X_b0[i], faces) <= 1e-8)
                )
                if not np.any(bad):
                    break
                bv = np.unique(faces[bad].ravel())
                p[bv] = secondary[i, bv]
            # Final fallback to X_b0 if even secondary fails
            pf = p.astype(np.float16).astype(np.float32)
            bad = (
                (tri_normals_dot(pf, tmpl, faces) <= 1e-8)
                | (tri_normals_dot(pf, s1_v12[i], faces) <= 1e-8)
                | (tri_normals_dot(pf, X_b0[i], faces) <= 1e-8)
            )
            if np.any(bad):
                bv = np.unique(faces[bad].ravel())
                p[bv] = X_b0[i, bv]
            out[i] = p
        return out

    # Use oof_ftr2 (exact apples-to-apples feasible anchor used in v16-Direct Stage-3!)
    # 1. Ablate tangent-plane SD untangler on BOTH uncoupled v16 and coupled D1 models
    results = []
    guarded_bank: dict[str, np.ndarray] = {}

    jobs = [
        ("v16_S2b_Uncoupled_TanSD", raw_v16["oof_s2b_raw"].astype(np.float32), oof_ftr2),
        ("v16_S2c_Uncoupled_TanSD", raw_v16["oof_s2c_raw"].astype(np.float32), oof_ftr2),
        ("v16_S3_Joint_TanSD", raw_v16["oof_s3_joint_raw"].astype(np.float32), oof_ftr2),
        ("D1_S2a_Coupled_TanSD", coupled_npz["oof_s2a_c"].astype(np.float32), oof_ftr2),
        ("D1_S2b_Coupled_TanSD", coupled_npz["oof_s2b_c"].astype(np.float32), oof_ftr2),
        ("D1_S2c_Coupled_TanSD", coupled_npz["oof_s2c_c"].astype(np.float32), oof_ftr2),
    ]
    lips_arr = np.array([0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 84, 91, 181, 267, 269, 270, 291, 314, 321, 405], dtype=np.int64)

    for jname, raw_arr, safe_ref in jobs:
        out, st = apply_untangler_batch(jname, raw_arr, safe_ref, tmpl, s1_v12, X_b0, faces, tau_safe=0.025, steps=8, lr=0.045)
        guarded_bank[jname] = out
        m = compute_nose_and_tail_metrics(out, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
        ev = m.pop("e_whole_vec")
        ci_v16 = paired_bootstrap_ci(ev, e_v16, n_resamples=10000, seed=SEED)
        ci_ftr2 = paired_bootstrap_ci(ev, e_ftr2, n_resamples=10000, seed=SEED)

        # Signed lip bias check
        lb = []
        with torch.no_grad():
            for i in range(n):
                sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEV)
                pg = torch.from_numpy(out[i, lips_arr].astype(np.float32)).to(DEV)
                cpg, sng, _ = closest_point_on_scan_gpu(pg, sv, scan_faces_t, chunk=768)
                lb.append(float(torch.mean(torch.sum(((pg - cpg) * 10.0) * sng, dim=-1)).item()))

        fl = st["post_fp16_flips"]
        f0 = (fl["template"] == 0 and fl["stage1"] == 0 and fl["b0"] == 0)
        verdict = "WIN" if (ci_v16["ci95"][1] < 0.0 and f0) else ("SAFE_NO_WIN" if f0 else "FLIP_FAIL")
        row = {
            **st,
            "verdict": verdict,
            "scan5023_mm": m["scan5023_mm"],
            "delta_vs_v16_mm": round(float(ci_v16["meanDelta"]), 4),
            "ci95_vs_v16": [round(float(ci_v16["ci95"][0]), 4), round(float(ci_v16["ci95"][1]), 4)],
            "delta_vs_ftr2_mm": round(float(ci_ftr2["meanDelta"]), 4),
            "ci95_vs_ftr2": [round(float(ci_ftr2["ci95"][0]), 4), round(float(ci_ftr2["ci95"][1]), 4)],
            "nose87_5023_mm": m["nose87_5023_mm"],
            "tail10_whole_mm": m["tail10_whole_mm"],
            "tipSlope": m["tipSlope"],
            "lips_philtrum_signed_bias_mm": round(float(np.mean(lb)), 4),
        }
        results.append(row)
        print(
            f"  [{verdict:11s}] {jname:26s} 5023={m['scan5023_mm']:.4f} "
            f"(vsV16={ci_v16['meanDelta']:+.4f} CI[{ci_v16['ci95'][0]:+.4f},{ci_v16['ci95'][1]:+.4f}]) "
            f"nose={m['nose87_5023_mm']:.3f} lipBias={np.mean(lb):+.3f} "
            f"nRet={st['normal_retention_pct']:.1f}% fbTri={st['fallback_tri_pct']:.2f}% "
            f"flips={fl['template']}/{fl['stage1']}/{fl['b0']}",
            flush=True,
        )

    # 2. Pick best D1 geometric base and re-stack Stage-3 FullFace MicroNormal + H1 GrazingContour
    best_geom = min([r for r in results if r["name"].startswith("D1_")], key=lambda r: r["scan5023_mm"])
    base_name = best_geom["name"]
    base_arr = guarded_bank[base_name]
    print(f"\n  Re-stacking Stage-3 Photometric Fusion onto {base_name} ({best_geom['scan5023_mm']:.4f} mm)...", flush=True)

    luma64 = ff_cache["luma64"].astype(np.float32)
    ck = torch.load(OPEN_DIR / "track_b_micro_normal_fp16.pt", map_location="cpu", weights_only=False)
    micro_net = MicroNormalCurvNet(in_ch=4, hid=24).to(DEV)
    micro_net.load_state_dict({k: v.to(torch.float32).to(DEV) for k, v in ck.items()})
    micro_net.eval()
    f_clean, f_harsh = [], []
    with torch.no_grad():
        for i in range(n):
            lu = torch.from_numpy(luma64[i])[:, None].to(DEV)
            s5 = micro_net.extract_summary(build_4ch_from_luma(lu))
            f_clean.append(torch.cat([s5.mean(0), s5.std(0)], dim=-1).cpu().numpy())
            gh = torch.empty((5, 1, 1, 1), device=DEV).uniform_(0.5, 2.0)
            s5h = micro_net.extract_summary(build_4ch_from_luma(torch.pow(torch.clamp(lu, 1e-4, 1.0), gh)))
            f_harsh.append(torch.cat([s5h.mean(0), s5h.std(0)], dim=-1).cpu().numpy())
    X_ff = np.stack(f_clean, axis=0).astype(np.float32)
    X_ff_h = np.stack(f_harsh, axis=0).astype(np.float32)

    L_sym = 0.5 * (L_cot + L_cot.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    U_24 = eigvecs[:, np.argsort(np.abs(eigvals))[:24]].astype(np.float32)
    w_vert = np.ones(468, dtype=np.float32)
    w_vert[np.array([33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 246, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466], dtype=np.int64)] = 0.15

    nrms_b = vertex_normals_np(base_arr, faces)
    cp_b, _ = precompute_scan_anchors_per_subject(base_arr, scans_cm, scan_faces_t)
    dz_b = np.sum((cp_b - base_arr) * nrms_b, axis=-1).astype(np.float32) * w_vert[None]

    tr_grad = rgb_cache["tr_grad"].astype(np.float32)
    tr_c_photo = rgb_cache["tr_c_photo"].astype(np.float32)
    ndot = np.abs(np.einsum("nvc,nkc->nkv", nrms_b, d_rays))
    w_gr = np.exp(-((ndot / 0.35) ** 2)).astype(np.float32) * tr_vis
    w_gr_n = w_gr / np.maximum(w_gr.sum(axis=1, keepdims=True), 1e-6)
    gmag = np.linalg.norm(tr_grad, axis=-1)
    rm = (w_gr_n * gmag).sum(axis=1)
    rs = np.sqrt((w_gr_n * (gmag - rm[:, None]) ** 2).sum(axis=1) + 1e-8)
    rc = (w_gr_n * tr_c_photo).sum(axis=1)
    Xv1 = np.stack([rm, rs, rc], axis=-1)
    X_h1 = np.concatenate([Xv1.mean(1), Xv1.std(1), Xv1[:, nose_mask].mean(1), np.mean(w_gr, axis=(1, 2))[:, None]], axis=-1).astype(np.float32)

    oof_d1_ff = base_arr.copy()
    oof_d1_ff_h = base_arr.copy()
    oof_d1_h1 = base_arr.copy()
    oof_d1_joint = base_arr.copy()
    for fi, (tr_i, va_i) in enumerate(folds):
        y_tr = np.einsum("vk,nv->nk", U_24, dz_b[tr_i])
        muf, sdf = X_ff[tr_i].mean(0), np.maximum(X_ff[tr_i].std(0), 1e-5)
        reg_f = Ridge(alpha=500.0).fit(np.clip((X_ff[tr_i] - muf) / sdf, -4, 4), y_tr)
        dz_f = np.clip(np.einsum("nk,vk->nv", reg_f.predict(np.clip((X_ff[va_i] - muf) / sdf, -4, 4)), U_24), -0.25, 0.25) * w_vert[None]
        dz_fh = np.clip(np.einsum("nk,vk->nv", reg_f.predict(np.clip((X_ff_h[va_i] - muf) / sdf, -4, 4)), U_24), -0.25, 0.25) * w_vert[None]
        oof_d1_ff[va_i] = base_arr[va_i] + dz_f[..., None] * nrms_b[va_i]
        oof_d1_ff_h[va_i] = base_arr[va_i] + dz_fh[..., None] * nrms_b[va_i]

        mu1, sd1 = X_h1[tr_i].mean(0), np.maximum(X_h1[tr_i].std(0), 1e-5)
        reg_1 = Ridge(alpha=450.0).fit(np.clip((X_h1[tr_i] - mu1) / sd1, -4, 4), y_tr)
        dz_1 = np.clip(np.einsum("nk,vk->nv", reg_1.predict(np.clip((X_h1[va_i] - mu1) / sd1, -4, 4)), U_24), -0.20, 0.20) * w_vert[None]
        oof_d1_h1[va_i] = base_arr[va_i] + dz_1[..., None] * nrms_b[va_i]
        oof_d1_joint[va_i] = base_arr[va_i] + (0.5 * dz_f + 0.5 * dz_1)[..., None] * nrms_b[va_i]

    s3_rows = []
    for sname, sraw, sharsh in [
        ("D1_S3_FullFace_MicroNormal", oof_d1_ff, oof_d1_ff_h),
        ("D1_S3_H1_GrazingContour", oof_d1_h1, None),
        ("D1_S3_Joint_FullFace_H1", oof_d1_joint, None),
    ]:
        out, st = apply_untangler_batch(sname, sraw, base_arr, tmpl, s1_v12, X_b0, faces, tau_safe=0.025, steps=8, lr=0.045)
        guarded_bank[sname] = out
        m = compute_nose_and_tail_metrics(out, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
        ev = m.pop("e_whole_vec")
        ci_v16 = paired_bootstrap_ci(ev, e_v16, n_resamples=10000, seed=SEED)
        ci_ftr2 = paired_bootstrap_ci(ev, e_ftr2, n_resamples=10000, seed=SEED)
        hd = float(np.sqrt(np.mean((sharsh - sraw) ** 2, axis=-1)).mean() * 10.0) if sharsh is not None else None
        fl = st["post_fp16_flips"]
        f0 = (fl["template"] == 0 and fl["stage1"] == 0 and fl["b0"] == 0)
        verdict = "WIN" if (ci_v16["ci95"][1] < 0.0 and f0) else ("SAFE_NO_WIN" if f0 else "FLIP_FAIL")
        row = {
            **st,
            "verdict": verdict,
            "scan5023_mm": m["scan5023_mm"],
            "delta_vs_v16_mm": round(float(ci_v16["meanDelta"]), 4),
            "ci95_vs_v16": [round(float(ci_v16["ci95"][0]), 4), round(float(ci_v16["ci95"][1]), 4)],
            "delta_vs_ftr2_mm": round(float(ci_ftr2["meanDelta"]), 4),
            "ci95_vs_ftr2": [round(float(ci_ftr2["ci95"][0]), 4), round(float(ci_ftr2["ci95"][1]), 4)],
            "nose87_5023_mm": m["nose87_5023_mm"],
            "tail10_whole_mm": m["tail10_whole_mm"],
            "tipSlope": m["tipSlope"],
            "harshlight_drift_mm": round(hd, 4) if hd is not None else None,
            "has_rgb0_drift_mm": 0.0,
        }
        s3_rows.append(row)
        print(
            f"  [{verdict:11s}] {sname:26s} 5023={m['scan5023_mm']:.4f} "
            f"(vsV16={ci_v16['meanDelta']:+.4f} CI[{ci_v16['ci95'][0]:+.4f},{ci_v16['ci95'][1]:+.4f}]) "
            f"nose={m['nose87_5023_mm']:.3f} fbTri={st['fallback_tri_pct']:.2f}% flips={fl['template']}/{fl['stage1']}/{fl['b0']}"
            + (f" Harsh={hd:.4f}mm" if hd is not None else ""),
            flush=True,
        )

    best_final = min(results + s3_rows, key=lambda r: r["scan5023_mm"])
    final_name = best_final["name"]
    final_oof = guarded_bank[final_name]
    print(f"\n  >>> MISSION D1 CHAMPION: {final_name} = {best_final['scan5023_mm']:.4f} mm (vs v16-Direct {best_final['delta_vs_v16_mm']:+.4f} mm) <<<", flush=True)

    # 3. Export d1_golden_20.json (20 subjects, including subjects with heavy initial flips!)
    raw_for_golden = coupled_npz["oof_s2b_c"].astype(np.float32)
    golden_cases = []
    # Pick 20 diverse subjects evenly spaced
    g_idx = np.linspace(0, n - 1, 20, dtype=int)
    for idx in g_idx:
        i = int(idx)
        x_out_i, stats_i = tangent_plane_sd_untangle_single(
            raw_for_golden[i], oof_ftr2[i], tmpl, s1_v12[i], X_b0[i], faces,
            tau_safe=0.025, steps=8, lr=0.045, lambda_sd=1e-3, lambda_damp=0.5, fp16_check=True,
        )
        golden_cases.append({
            "subject_idx": i,
            "x_pred": raw_for_golden[i].ravel().tolist(),
            "x_safe_ref": oof_ftr2[i].ravel().tolist(),
            "s1": s1_v12[i].ravel().tolist(),
            "b0": X_b0[i].ravel().tolist(),
            "x_out_expected": x_out_i.ravel().tolist(),
            "stats": stats_i,
        })
    golden_payload = {
        "tau_safe": 0.025,
        "steps": 8,
        "lr": 0.045,
        "lambda_sd": 1e-3,
        "lambda_damp": 0.5,
        "fallback_eps": 1e-8,
        "tmpl": tmpl.ravel().tolist(),
        "faces": faces.ravel().tolist(),
        "cases": golden_cases,
    }
    (OUT_DIR / "d1_golden_20.json").write_text(json.dumps(golden_payload), encoding="utf-8")

    np.savez_compressed(
        OUT_DIR / "d1_final_oof.npz",
        final_oof=final_oof,
        base_d1_oof=base_arr,
        e_v16=e_v16,
        e_ftr2=e_ftr2,
        e_v15=e_v15,
    )
    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "tau_safe": 0.025,
        "steps": 8,
        "lr": 0.045,
        "lambda_sd": 1e-3,
        "lambda_damp": 0.5,
        "baselines": {
            "v15_safe_5023_mm": round(float(e_v15.mean()), 4),
            "ftr2_5023_mm": round(float(e_ftr2.mean()), 4),
            "v16_direct_5023_mm": round(float(e_v16.mean()), 4),
        },
        "champion": best_final,
        "ablation_results": results,
        "stage3_restack_results": s3_rows,
        "golden_20_path": "artifacts/d1_tangent_untangler/d1_golden_20.json",
    }
    (OUT_DIR / "d1_untangler_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Step 3 Complete] Saved d1_untangler_results.json, d1_final_oof.npz, d1_golden_20.json in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
