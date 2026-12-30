"""Step 1 — Fix 1: Eigenvalue-Adaptive Stage-1 Ray Damping + Displacement-Transfer X_0^GLR
+ Pure Surface-Normal Physical Targets Y_surf + 4-Env Dev Cache (CGF-Net v13.3-GLR).

ZERO vault reads! RDF-11 & sealed_blind_vault.npz remain 100% SEALED.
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
from scipy.spatial import cKDTree

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_glr"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))

from common import GLR_SMALL_NPZ_MAP, SEED
_s2_v13 = import_module("02_stage1_glr_native")
_s1_v132 = import_module("01_build_v13_2_multienv_cache")

V13_ART = REPO_ROOT / "artifacts" / "cgf_v13_glr"
V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_3_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def stage1_glr_ray_wls_v13_3(
    xy_Nv: np.ndarray,
    var_Nv: np.ndarray,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    nose_idx: np.ndarray,
    anat: dict[str, int],
    tau_floor_cm: float = 0.04,
    n_pose_iters: int = 3,
    lam_lo: float = 0.012,
    lam_hi: float = 0.45,
    eig_thr: float = 0.035,
) -> dict[str, Any]:
    """Stabilized S_N-symmetric Stage1-GLR-663 with per-eigenmode directional ray damping.

    Along well-observed stereo directions (normalized lam_d >= 0.035), applies minimal prior
    lam_lo=0.012 so ±18-deg stereo Z-depth (nose tip projection!) is NOT crushed by isotropic
    damping. Along under-observed/2-view null directions (lam_d < 0.035), smoothly ramps prior
    up to lam_hi=0.45.
    """
    N, K, _ = xy_Nv.shape
    assert N >= 2 and K == 663
    xy = xy_Nv.astype(np.float64).copy()
    xy[:, :, 1] *= -1.0
    var = np.maximum(var_Nv.astype(np.float64), 1e-6)

    P_cur = canon_663.astype(np.float64).copy()
    R_list = np.zeros((N, 3, 3), dtype=np.float64)
    t_list = np.zeros((N, 2), dtype=np.float64)
    s_list = np.zeros(N, dtype=np.float64)
    res_list = np.zeros(N, dtype=np.float64)
    kappas = np.zeros(N, dtype=np.float64)
    m_lts = np.ones(N, dtype=np.float64)
    lam_min = np.ones(K, dtype=np.float64)

    for _ in range(n_pose_iters):
        for i in range(N):
            wi = 1.0 / np.maximum(var[i, rigid_idx], 1e-4)
            wi = wi / np.maximum(wi.mean(), 1e-9)
            R, t, s, wrmse = _s2_v13.fit_weak_perspective_pose(P_cur[rigid_idx], xy[i, rigid_idx], wi)
            R_list[i], t_list[i], s_list[i], res_list[i] = R, t, s, wrmse

        if N >= 4:
            med_r = float(np.median(res_list))
            ratio = res_list / max(med_r, 1e-6)
            m_lts = np.exp(-0.5 * np.maximum(ratio - 1.15, 0.0) ** 2 / (0.6 ** 2))
            top3 = np.argsort(res_list)[:3]
            m_lts[top3] = np.maximum(m_lts[top3], 0.85)
        else:
            m_lts = np.ones(N, dtype=np.float64)

        xy_unwarp = xy.copy()
        for i in range(N):
            z_rel = (P_cur @ R_list[i, 2]) - float(np.mean(P_cur @ R_list[i, 2]))
            proj = s_list[i] * (P_cur @ R_list[i, :2].T) + t_list[i]
            err_2d = xy[i] - proj
            radial = proj - t_list[i]
            denom = float(np.sum((z_rel[:, None] * radial) ** 2)) + 1e-6
            num = float(np.sum((z_rel[:, None] * radial) * err_2d))
            kappa = float(np.clip(num / denom, -0.02, 0.02))
            kappas[i] = kappa
            xy_unwarp[i] = t_list[i] + radial / np.maximum(1.0 + kappa * z_rel[:, None], 0.8) + err_2d

        P_new = np.zeros((K, 3), dtype=np.float64)
        lam_min = np.zeros(K, dtype=np.float64)
        for j in range(K):
            A = np.zeros((3, 3), dtype=np.float64)
            b = np.zeros(3, dtype=np.float64)
            w_sum = 0.0
            for i in range(N):
                sig2_cm = var[i, j] / max(s_list[i] ** 2, 1e-8)
                wij = float(m_lts[i] / (sig2_cm + tau_floor_cm ** 2))
                Ri = R_list[i, :2]
                yi = (xy_unwarp[i, j] - t_list[i]) / max(s_list[i], 1e-6)
                A += wij * (Ri.T @ Ri)
                b += wij * (Ri.T @ yi)
                w_sum += wij
            # Normalized eigen-decomposition for dimensionless directional observability
            w_scale = max(w_sum, 1e-9)
            eigvals, Q = np.linalg.eigh(A)
            lam_norm = np.maximum(eigvals / w_scale, 0.0)
            ramp = np.clip(1.0 - lam_norm / eig_thr, 0.0, 1.0) ** 2
            lam_prior = (lam_lo + (lam_hi - lam_lo) * ramp) * max(w_scale * 0.02, 1.0)
            A_reg = Q @ np.diag(eigvals + lam_prior) @ Q.T
            b_reg = b + Q @ (lam_prior * (Q.T @ canon_663[j]))
            P_new[j] = np.linalg.solve(A_reg, b_reg)
            lam_min[j] = float(max(eigvals[0], 0.0))

        # Rigid Sim(3) Procrustes re-alignment onto canon_663[rigid_idx]
        _, s_sim, R_sim, t_sim = _s2_v13.kabsch_sim3(P_new[rigid_idx], canon_663[rigid_idx], with_scale=True)
        P_aligned = s_sim * (P_new @ R_sim.T) + t_sim
        P_cur = 0.20 * P_cur + 0.80 * P_aligned

    yaws = np.array([np.degrees(np.arctan2(R_list[i, 2, 0], R_list[i, 2, 2])) for i in range(N)], dtype=np.float64)
    pitches = np.array([np.degrees(np.arcsin(np.clip(-R_list[i, 2, 1], -1.0, 1.0))) for i in range(N)], dtype=np.float64)
    z_cam = np.array([
        float(yaws.max() - yaws.min()),
        float(np.std(yaws)),
        float(pitches.max() - pitches.min()),
        float(np.mean(res_list / np.maximum(s_list, 1e-6))),
        float(np.max(res_list) / max(float(np.median(res_list)), 1e-6)),
        float(np.mean(m_lts)),
        float(np.mean(np.abs(kappas))),
        float(N),
    ], dtype=np.float32)

    nasal_obs = _s1_v132.extract_nasal_parallax_obs(P_cur, lam_min, xy_Nv, var_Nv, R_list, s_list, yaws, anat, nose_idx)
    return {
        "P_663": P_cur.astype(np.float32),
        "lam_min_663": lam_min.astype(np.float32),
        "z_cam_raw": z_cam,
        "nasal_obs": nasal_obs,
        "yaws_deg": yaws.astype(np.float32),
    }


def build_surface_normal_target(X0: np.ndarray, scan_verts: np.ndarray, max_clamp_cm: float = 1.2) -> np.ndarray:
    """Project X0 rigidly-aligned onto ground-truth 5,023-vertex scan to form pure Y_surf (zero RDF gauge!)."""
    tree = cKDTree(scan_verts)
    dists, nn = tree.query(X0, k=1)
    closest = scan_verts[nn]
    disp = closest - X0
    norm = np.linalg.norm(disp, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_clamp_cm / np.maximum(norm, 1e-9))
    return (X0 + disp * scale).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    cal_ck = torch.load(V13_ART / "per_view_calibrator.pt", map_location="cpu", weights_only=False)
    zs = np.load(GLR_SMALL_NPZ_MAP["rdf232"], allow_pickle=False)

    tmpl_468 = cgf_cache["template"].astype(np.float64)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float32)
    scan_map = {int(s): i for i, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}

    W_geo = wgeo_z["W_geo"].astype(np.float32)
    canon_663 = wgeo_z["canon_663"].astype(np.float64)
    rigid_idx = wgeo_z["rigid_idx"].astype(np.int64)
    nose_idx = wgeo_z["nose_idx"].astype(np.int64)
    anat = json.loads(str(wgeo_z["anat_json"]))

    rng = np.random.default_rng(SEED + 133)
    n = len(tr_sids)
    envs = ["env0_clean5", "env1_drop234", "env2_turntable", "env3_selfie"]
    data: dict[str, np.ndarray] = {"tr_sids": tr_sids, "Y_surf": np.zeros((n, 468, 3), dtype=np.float32)}
    for e in envs:
        data[f"{e}_P663"] = np.zeros((n, 663, 3), dtype=np.float32)
        data[f"{e}_X0"] = np.zeros((n, 468, 3), dtype=np.float32)
        data[f"{e}_lam"] = np.zeros((n, 663), dtype=np.float32)
        data[f"{e}_zcam"] = np.zeros((n, 8), dtype=np.float32)
        data[f"{e}_nobs"] = np.zeros((n, 16), dtype=np.float32)

    perm_max_mm = 0.0
    for i, sid in enumerate(tr_sids):
        m = zs["subject"] == str(int(sid))
        assert m.sum() == 5
        oi = np.argsort(zs["view"][m])
        xy_c, var_c = _s2_v13.apply_per_view_calibrator(
            zs["xy"][m][oi].astype(np.float64),
            zs["variance"][m][oi].astype(np.float64),
            zs["origin"][m][oi].astype(np.float64),
            zs["step"][m][oi].astype(np.float64),
            cal_ck,
        )
        r0 = stage1_glr_ray_wls_v13_3(xy_c, var_c, canon_663, rigid_idx, nose_idx, anat)
        if i == 0:
            for _ in range(5):
                p = rng.permutation(5)
                rp = stage1_glr_ray_wls_v13_3(xy_c[p], var_c[p], canon_663, rigid_idx, nose_idx, anat)
                perm_max_mm = max(perm_max_mm, float(np.max(np.abs(rp["P_663"] - r0["P_663"])) * 10.0))

        nv = [2, 3, 4][i % 3]
        if nv == 2:
            idx_sub = np.array([2, int(rng.choice([0, 1, 3, 4]))])
        else:
            idx_sub = np.sort(rng.choice(5, size=nv, replace=False))
        r1 = stage1_glr_ray_wls_v13_3(xy_c[idx_sub], var_c[idx_sub], canon_663, rigid_idx, nose_idx, anat)

        xy_tt, var_tt = _s1_v132.synth_turntable_obs(r0["P_663"].astype(np.float64), rng)
        r2 = stage1_glr_ray_wls_v13_3(xy_tt, var_tt, canon_663, rigid_idx, nose_idx, anat)

        xy_sf, var_sf = _s1_v132.synth_selfie_warp(xy_c, var_c, rng)
        r3 = stage1_glr_ray_wls_v13_3(xy_sf, var_sf, canon_663, rigid_idx, nose_idx, anat)

        for e, r in zip(envs, [r0, r1, r2, r3]):
            data[f"{e}_P663"][i] = r["P_663"]
            data[f"{e}_X0"][i] = (tmpl_468 + W_geo @ (r["P_663"] - canon_663)).astype(np.float32)
            data[f"{e}_lam"][i] = r["lam_min_663"]
            data[f"{e}_zcam"][i] = r["z_cam_raw"]
            data[f"{e}_nobs"][i] = r["nasal_obs"]

        # Pure surface-normal physical target Y_surf (projected from env0 X0 onto 5,023 scan!)
        sv = scan_cache["tr_verts"][scan_map[int(sid)]].astype(np.float32)
        data["Y_surf"][i] = build_surface_normal_target(data["env0_X0" if "env0_X0" in data else "env0_clean5_X0"][i], sv, max_clamp_cm=1.2)
        if (i + 1) % 60 == 0 or (i + 1) == n:
            print(f"  [v13.3 Cache] {i+1}/{n} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Audit raw Stage-1 X_0 tipSlope, drift on env2_turntable, and guard retention
    tip_gt = (tr_tgt[:, 4, 2] - tr_tgt[:, 2, 2]) * 10.0
    env_audit = {}
    for e in envs:
        X0e = data[f"{e}_X0"]
        _, ret, flips = _s1_v132.localized_zero_flip_guard(X0e, tmpl_468.astype(np.float32), faces_np)
        tip_e = (X0e[:, 4, 2] - X0e[:, 2, 2]) * 10.0
        tip_slope = float(np.polyfit(tip_gt, tip_e, 1)[0])
        disp_mm = float(np.mean(np.linalg.norm(X0e - tmpl_468[None], axis=-1)) * 10.0)
        ysurf_gap_mm = float(np.mean(np.linalg.norm(X0e - data["Y_surf"], axis=-1)) * 10.0)
        env_audit[e] = {
            "guard_retention": round(ret, 4),
            "post_guard_flips": flips,
            "raw_tip_slope": round(tip_slope, 4),
            "mean_disp_from_tmpl_mm": round(disp_mm, 3),
            "mean_gap_to_ysurf_mm": round(ysurf_gap_mm, 3),
            "mean_yaw_span_deg": round(float(np.mean(data[f"{e}_zcam"][:, 0])), 2),
        }

    out_npz = OUT_DIR / "v13_3_multienv_dev_cache.npz"
    np.savez_compressed(out_npz, **data)
    meta = {
        "started_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_subjects": n,
        "perm_invariance_mm": perm_max_mm,
        "cache_mb": round(out_npz.stat().st_size / 1e6, 2),
        "envs": env_audit,
    }
    (OUT_DIR / "step1_audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[Step 1 v13.3] DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
