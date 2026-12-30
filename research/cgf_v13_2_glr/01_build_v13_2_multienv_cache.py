"""Step 1 — Canonical Geometric Base X_0^GLR + Multi-Environment Dev Cache (CGF-Net v13.2-GLR).

Builds:
  1. Static canonical surface bridge W_geo^canonical (468 x 663, k=8 nearest front-face neighbors,
     Gaussian weights, ZERO RDF-232 target fitting!) + deterministic anatomical indices on GLR-663.
  2. Stabilized stage1_glr_ray_wls_v13_2(xy_cal, var_cal, canon_663, rigid_idx):
     - Exact S_N-symmetric Best-3-of-5 soft-LTS + perspective unwarp + 1/sigma^2 ray-bundle WLS.
     - Rigid Sim(3) Procrustes re-alignment of P_cur onto canon_663[rigid_idx] every iteration.
     - Adaptive prior_lam (0.15 for N>=4, 0.45 for N<=3) so 2-view 3dMDLab stays stable.
     - Scale-free 16D oblique-parallax nasal relief observables (yaw-weighted tip projection,
       dorsal bridge height above canthal-alar plane, alar/ICD ratio, lam_min observability).
  3. 4 simultaneous RDF-232 environments (ZERO vault reads!):
     - env0_clean5: clean 5-view studio (N=5)
     - env1_drop234: deterministic random N in {2,3,4} view-dropout subsets (mimicking 2-view 3dMDLab)
     - env2_turntable: synthetic 110-deg wide-arc turntable views
     - env3_selfie: synthetic handheld perspective warp (kappa in [0.008, 0.018]) + jitter

Verifies S_N permutation invariance (< 1e-5 mm), zero studio drift on X_0_GLR, and localized
guard retention on 2-view env1_drop234.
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

from common import GLR_SMALL_NPZ_MAP, SEED
_s2 = import_module("02_stage1_glr_native")

V13_ART = REPO_ROOT / "artifacts" / "cgf_v13_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_canonical_w_geo(tmpl_468_cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build static k=8 Gaussian surface bridge W_geo^canonical (ZERO RDF-232 target fitting!)."""
    _, gnm_vids, tmpl_663_m = _s2.load_gnm_non_tongue_indices()
    with np.load(_s2.GNM_HEAD_NPZ, allow_pickle=False) as rig:
        names = rig["vertex_group_names"].tolist()
        vg = rig["vertex_groups"]
        nose_m = vg[names.index("nose_region"), gnm_vids] > 0
        l_orb_m = vg[names.index("left_orbital_region"), gnm_vids] > 0
        r_orb_m = vg[names.index("right_orbital_region"), gnm_vids] > 0
        rigid_m = np.zeros(len(gnm_vids), dtype=bool)
        for gn in ["forehead_region", "left_brow_region", "middle_brow_region", "right_brow_region", "left_orbital_region", "right_orbital_region"]:
            rigid_m |= vg[names.index(gn), gnm_vids] > 0
        front_m = np.zeros(len(gnm_vids), dtype=bool)
        for gn in [
            "forehead_region", "left_brow_region", "middle_brow_region", "right_brow_region",
            "left_orbital_region", "right_orbital_region", "nose_region",
            "left_cheek_region", "right_cheek_region", "upper_lip_region",
            "lower_lip_region", "chin_region", "left_infraorbital_region", "right_infraorbital_region",
        ]:
            if gn in names:
                front_m |= vg[names.index(gn), gnm_vids] > 0

    nose_idx = np.flatnonzero(nose_m)
    rigid_idx = np.flatnonzero(rigid_m)
    front_idx = np.flatnonzero(front_m)
    l_orb_idx = np.flatnonzero(l_orb_m)
    r_orb_idx = np.flatnonzero(r_orb_m)

    # Align GNM-663 neutral skin to canonical 468 frame (reuses step-2 static alignment)
    t663 = np.load(V13_ART / "canonical_663_template.npz", allow_pickle=False)
    canon_663 = t663["canon_663"].astype(np.float64)

    # Static k=8 Gaussian surface bridge strictly from canonical neutral geometry
    tree_663 = cKDTree(canon_663[front_idx])
    dists_k, nn_local = tree_663.query(tmpl_468_cm, k=8)
    sigma = float(np.median(dists_k[:, 3])) + 1e-6
    weights = np.exp(-0.5 * (dists_k / max(sigma, 0.25)) ** 2)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    W_geo = np.zeros((468, 663), dtype=np.float32)
    for i in range(468):
        for j_pos in range(8):
            W_geo[i, front_idx[nn_local[i, j_pos]]] = float(weights[i, j_pos])

    # Deterministic anatomical landmark indices on canonical 663 mesh
    nose_pts = canon_663[nose_idx]
    mid_m = np.abs(nose_pts[:, 0]) < 0.8
    idx_tip = int(nose_idx[np.argmax(nose_pts[:, 2])])
    sub_cand = nose_idx[mid_m] if mid_m.any() else nose_idx
    idx_sub = int(sub_cand[np.argmin(canon_663[sub_cand, 1])])
    idx_bridge = int(sub_cand[np.argmax(canon_663[sub_cand, 1])])
    idx_ala_l = int(nose_idx[np.argmin(nose_pts[:, 0])])
    idx_ala_r = int(nose_idx[np.argmax(nose_pts[:, 0])])
    idx_icd_l = int(l_orb_idx[np.argmin(np.abs(canon_663[l_orb_idx, 0]))])
    idx_icd_r = int(r_orb_idx[np.argmin(np.abs(canon_663[r_orb_idx, 0]))])
    idx_ocd_l = int(l_orb_idx[np.argmax(np.abs(canon_663[l_orb_idx, 0]))])
    idx_ocd_r = int(r_orb_idx[np.argmax(np.abs(canon_663[r_orb_idx, 0]))])
    anat = {
        "tip": idx_tip, "subnasale": idx_sub, "bridge": idx_bridge,
        "ala_l": idx_ala_l, "ala_r": idx_ala_r,
        "icd_l": idx_icd_l, "icd_r": idx_icd_r,
        "ocd_l": idx_ocd_l, "ocd_r": idx_ocd_r,
    }
    return canon_663, W_geo, rigid_idx, nose_idx, anat


def extract_nasal_parallax_obs(
    P_663: np.ndarray,
    lam_min: np.ndarray,
    xy_Nv: np.ndarray,
    var_Nv: np.ndarray,
    R_list: np.ndarray,
    s_list: np.ndarray,
    yaws_deg: np.ndarray,
    anat: dict[str, int],
    nose_idx: np.ndarray,
) -> np.ndarray:
    """Extract 16D scale-free oblique-parallax nasal relief observables (S_N symmetric!)."""
    tip = P_663[anat["tip"]]
    sub = P_663[anat["subnasale"]]
    br = P_663[anat["bridge"]]
    al = P_663[anat["ala_l"]]
    ar = P_663[anat["ala_r"]]
    il = P_663[anat["icd_l"]]
    ir = P_663[anat["icd_r"]]
    ol = P_663[anat["ocd_l"]]
    orr = P_663[anat["ocd_r"]]

    icd = max(float(np.linalg.norm(il - ir)), 1e-6)
    ocd = max(float(np.linalg.norm(ol - orr)), 1e-6)
    ala_w = float(np.linalg.norm(al - ar))
    tip_sub = tip - sub
    tip_proj_z = float(tip_sub[2])
    tip_proj_norm = float(np.linalg.norm(tip_sub))
    nose_len = max(float(np.linalg.norm(br - sub)), 1e-6)

    # Dorsal bridge height above the canthal-alar reference plane
    canth_mid = 0.5 * (il + ir)
    ala_mid = 0.5 * (al + ar)
    plane_u = (ar - al) / max(float(np.linalg.norm(ar - al)), 1e-6)
    plane_v = (canth_mid - ala_mid)
    plane_v = plane_v / max(float(np.linalg.norm(plane_v)), 1e-6)
    plane_n = np.cross(plane_u, plane_v)
    plane_n /= max(float(np.linalg.norm(plane_n)), 1e-6)
    if plane_n[2] < 0:
        plane_n = -plane_n
    dorsal_h_tip = float(np.dot(tip - ala_mid, plane_n))
    dorsal_h_br = float(np.dot(br - canth_mid, plane_n))
    nasal_z_mean = float(np.mean(P_663[nose_idx, 2] - canth_mid[2]))

    # Oblique-view parallax observable: sin|yaw| / sigma weighted tip-to-subnasale X projection
    N = xy_Nv.shape[0]
    w_sum = 0.0
    par_sum = 0.0
    obliq_count = 0.0
    for i in range(N):
        ay = abs(float(yaws_deg[i]))
        if ay >= 12.0:
            sy = float(np.sin(np.radians(ay)))
            sig = float(np.sqrt(max(var_Nv[i, anat["tip"]] + var_Nv[i, anat["subnasale"]], 1e-4))) / max(float(s_list[i]), 1e-6)
            wi = sy / max(sig, 0.05)
            dx_obs = float((xy_Nv[i, anat["tip"], 0] - xy_Nv[i, anat["subnasale"], 0]) / max(float(s_list[i]), 1e-6))
            sign_yaw = 1.0 if yaws_deg[i] >= 0 else -1.0
            par_sum += wi * (sign_yaw * dx_obs) / max(sy, 0.15)
            w_sum += wi
            obliq_count += 1.0
    obliq_tip_est = (par_sum / w_sum) if w_sum > 1e-6 else tip_proj_z
    max_abs_yaw = float(np.max(np.abs(yaws_deg)))
    mean_abs_yaw = float(np.mean(np.abs(yaws_deg)))
    lam_tip = float(np.log(max(lam_min[anat["tip"]], 1e-6)))
    lam_nose = float(np.log(max(float(np.mean(lam_min[nose_idx])), 1e-6)))
    lam_ala = float(np.log(max(0.5 * (lam_min[anat["ala_l"]] + lam_min[anat["ala_r"]]), 1e-6)))

    return np.array([
        ala_w / icd,
        ala_w / ocd,
        tip_proj_z / icd,
        tip_proj_norm / icd,
        nose_len / icd,
        tip_proj_z / nose_len,
        dorsal_h_tip / icd,
        dorsal_h_br / icd,
        nasal_z_mean / icd,
        obliq_tip_est / icd,
        float(np.clip(obliq_tip_est - tip_proj_z, -3.0, 3.0)) / icd,
        max_abs_yaw / 60.0,
        mean_abs_yaw / 60.0,
        obliq_count / max(float(N), 1.0),
        lam_tip / 10.0,
        0.5 * (lam_nose + lam_ala) / 10.0,
    ], dtype=np.float32)


def stage1_glr_ray_wls_v13_2(
    xy_Nv: np.ndarray,
    var_Nv: np.ndarray,
    canon_663: np.ndarray,
    rigid_idx: np.ndarray,
    nose_idx: np.ndarray,
    anat: dict[str, int],
    tau_floor_cm: float = 0.04,
    n_pose_iters: int = 3,
) -> dict[str, Any]:
    """Stabilized S_N-symmetric Stage1-GLR-663 for ANY N in {2,3,4,5} views.

    Adds rigid Sim(3) re-alignment onto canon_663[rigid_idx] + adaptive prior_lam so
    2-view 3dMDLab and canonical external cohorts never suffer scale/Z blowout.
    """
    N, K, _ = xy_Nv.shape
    assert N >= 2 and K == 663
    prior_lam = 0.15 if N >= 4 else 0.45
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
            R, t, s, wrmse = _s2.fit_weak_perspective_pose(P_cur[rigid_idx], xy[i, rigid_idx], wi)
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
        I3 = np.eye(3, dtype=np.float64)
        for j in range(K):
            A = prior_lam * I3
            b = prior_lam * canon_663[j]
            for i in range(N):
                sig2_cm = var[i, j] / max(s_list[i] ** 2, 1e-8)
                wij = float(m_lts[i] / (sig2_cm + tau_floor_cm ** 2))
                Ri = R_list[i, :2]
                yi = (xy_unwarp[i, j] - t_list[i]) / max(s_list[i], 1e-6)
                A += wij * (Ri.T @ Ri)
                b += wij * (Ri.T @ yi)
            P_new[j] = np.linalg.solve(A, b)
            lam_min[j] = float(np.linalg.eigvalsh(A)[0])

        # Rigid Sim(3) Procrustes re-alignment onto canon_663[rigid_idx] (eliminates gauge/scale drift!)
        _, s_sim, R_sim, t_sim = _s2.kabsch_sim3(P_new[rigid_idx], canon_663[rigid_idx], with_scale=True)
        P_aligned = s_sim * (P_new @ R_sim.T) + t_sim
        P_cur = 0.25 * P_cur + 0.75 * P_aligned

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

    nasal_obs = extract_nasal_parallax_obs(P_cur, lam_min, xy_Nv, var_Nv, R_list, s_list, yaws, anat, nose_idx)
    return {
        "P_663": P_cur.astype(np.float32),
        "lam_min_663": lam_min.astype(np.float32),
        "z_cam_raw": z_cam,
        "nasal_obs": nasal_obs,
        "yaws_deg": yaws.astype(np.float32),
    }


def localized_zero_flip_guard(pred: np.ndarray, tmpl_np: np.ndarray, faces_np: np.ndarray) -> tuple[np.ndarray, float, int]:
    r0, r1, r2 = tmpl_np[faces_np[:, 0]], tmpl_np[faces_np[:, 1]], tmpl_np[faces_np[:, 2]]
    nr = np.cross(r1 - r0, r2 - r0, axis=-1)
    cur = pred.astype(np.float32).copy()
    rets = []
    for i in range(cur.shape[0]):
        p = cur[i]
        alpha_v = np.ones(p.shape[0], dtype=np.float32)
        for _ in range(40):
            v0, v1, v2 = p[faces_np[:, 0]], p[faces_np[:, 1]], p[faces_np[:, 2]]
            nx = np.cross(v1 - v0, v2 - v0, axis=-1)
            bad_f = np.flatnonzero((nx * nr).sum(axis=-1) <= 0.0)
            if bad_f.size == 0:
                break
            bad_v = np.unique(faces_np[bad_f].ravel())
            alpha_v[bad_v] *= 0.65
            p[bad_v] = tmpl_np[bad_v] + alpha_v[bad_v, None] * (pred[i, bad_v] - tmpl_np[bad_v])
        for _ in range(6):
            v0, v1, v2 = p[faces_np[:, 0]], p[faces_np[:, 1]], p[faces_np[:, 2]]
            nx = np.cross(v1 - v0, v2 - v0, axis=-1)
            bad_f = np.flatnonzero((nx * nr).sum(axis=-1) <= 0.0)
            if bad_f.size == 0:
                break
            bad_v = np.unique(faces_np[bad_f].ravel())
            alpha_v[bad_v] = 0.0
            p[bad_v] = tmpl_np[bad_v]
        cur[i] = p
        rets.append(float(alpha_v.mean()))
    v0, v1, v2 = cur[:, faces_np[:, 0]], cur[:, faces_np[:, 1]], cur[:, faces_np[:, 2]]
    nx = np.cross(v1 - v0, v2 - v0, axis=-1)
    flips = int(((nx * nr[None]).sum(axis=-1) <= 0.0).sum())
    return cur, float(np.mean(rets)), flips


def synth_turntable_obs(P_663: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize 5-view 110-deg wide-arc turntable observations from P_663."""
    yaws_deg = np.array([-55.0, -27.5, 0.0, 27.5, 55.0]) + rng.normal(0, 2.5, size=5)
    xy = np.zeros((5, 663, 2), dtype=np.float64)
    var = np.full((5, 663), 0.35, dtype=np.float64)
    for i, yd in enumerate(yaws_deg):
        rad = np.radians(yd)
        c, s = np.cos(rad), np.sin(rad)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
        proj = 10.0 * (P_663 @ R[:2].T)
        proj[:, 1] *= -1.0
        noise = rng.normal(0, np.sqrt(var[i])[:, None], size=(663, 2))
        xy[i] = proj + noise
    return xy, var


def synth_selfie_warp(xy_cal: np.ndarray, var_cal: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize handheld selfie perspective warp + jitter."""
    xy_w = xy_cal.copy()
    var_w = var_cal.copy() * rng.uniform(1.15, 1.55)
    for i in range(xy_w.shape[0]):
        ctr = np.mean(xy_w[i], axis=0, keepdims=True)
        rad = xy_w[i] - ctr
        r2 = np.sum(rad ** 2, axis=1, keepdims=True)
        r_scale = max(float(np.mean(r2)), 1e-6)
        kappa = float(rng.uniform(0.008, 0.018))
        xy_w[i] = ctr + rad * (1.0 + kappa * (r2 / r_scale)) + rng.normal(0, 0.15, size=xy_w[i].shape)
    return xy_w, var_w


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl_468 = cgf_cache["template"].astype(np.float64)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)

    canon_663, W_geo, rigid_idx, nose_idx, anat = build_canonical_w_geo(tmpl_468)
    bridge_path = OUT_DIR / "W_geo_canonical_v13_2.npz"
    np.savez_compressed(bridge_path, W_geo=W_geo, canon_663=canon_663.astype(np.float32), rigid_idx=rigid_idx, nose_idx=nose_idx, anat_json=json.dumps(anat))
    print(f"[Step 1] W_geo_canonical saved ({bridge_path.stat().st_size/1024:.2f} KB, nnz={(W_geo>0).sum()}) | anat={anat}", flush=True)

    cal_ck = torch.load(V13_ART / "per_view_calibrator.pt", map_location="cpu", weights_only=False)
    zs = np.load(GLR_SMALL_NPZ_MAP["rdf232"], allow_pickle=False)
    rng = np.random.default_rng(SEED + 132)

    n = len(tr_sids)
    envs = ["env0_clean5", "env1_drop234", "env2_turntable", "env3_selfie"]
    data: dict[str, np.ndarray] = {"tr_sids": tr_sids}
    for e in envs:
        data[f"{e}_P663"] = np.zeros((n, 663, 3), dtype=np.float32)
        data[f"{e}_X0"] = np.zeros((n, 468, 3), dtype=np.float32)
        data[f"{e}_lam"] = np.zeros((n, 663), dtype=np.float32)
        data[f"{e}_zcam"] = np.zeros((n, 8), dtype=np.float32)
        data[f"{e}_nobs"] = np.zeros((n, 16), dtype=np.float32)

    perm_max_mm = 0.0
    drop_counts = []
    for i, sid in enumerate(tr_sids):
        m = zs["subject"] == str(int(sid))
        assert m.sum() == 5
        oi = np.argsort(zs["view"][m])
        xy_c, var_c = _s2.apply_per_view_calibrator(
            zs["xy"][m][oi].astype(np.float64),
            zs["variance"][m][oi].astype(np.float64),
            zs["origin"][m][oi].astype(np.float64),
            zs["step"][m][oi].astype(np.float64),
            cal_ck,
        )
        # env0: clean 5-view
        r0 = stage1_glr_ray_wls_v13_2(xy_c, var_c, canon_663, rigid_idx, nose_idx, anat)
        if i == 0:
            for _ in range(5):
                p = rng.permutation(5)
                rp = stage1_glr_ray_wls_v13_2(xy_c[p], var_c[p], canon_663, rigid_idx, nose_idx, anat)
                perm_max_mm = max(perm_max_mm, float(np.max(np.abs(rp["P_663"] - r0["P_663"])) * 10.0))

        # env1: random N in {2,3,4} view-dropout (cycle so 1/3 are strictly 2-view!)
        nv = [2, 3, 4][i % 3]
        drop_counts.append(nv)
        if nv == 2:
            # Prefer frontal + oblique pair mimicking 3dMDLab
            idx_sub = np.array([2, int(rng.choice([0, 1, 3, 4]))])
        else:
            idx_sub = np.sort(rng.choice(5, size=nv, replace=False))
        r1 = stage1_glr_ray_wls_v13_2(xy_c[idx_sub], var_c[idx_sub], canon_663, rigid_idx, nose_idx, anat)

        # env2: synthetic 110-deg turntable from r0["P_663"]
        xy_tt, var_tt = synth_turntable_obs(r0["P_663"].astype(np.float64), rng)
        r2 = stage1_glr_ray_wls_v13_2(xy_tt, var_tt, canon_663, rigid_idx, nose_idx, anat)

        # env3: handheld selfie perspective warp
        xy_sf, var_sf = synth_selfie_warp(xy_c, var_c, rng)
        r3 = stage1_glr_ray_wls_v13_2(xy_sf, var_sf, canon_663, rigid_idx, nose_idx, anat)

        for e, r in zip(envs, [r0, r1, r2, r3]):
            data[f"{e}_P663"][i] = r["P_663"]
            data[f"{e}_X0"][i] = (tmpl_468 + W_geo @ (r["P_663"] - canon_663)).astype(np.float32)
            data[f"{e}_lam"][i] = r["lam_min_663"]
            data[f"{e}_zcam"][i] = r["z_cam_raw"]
            data[f"{e}_nobs"][i] = r["nasal_obs"]

        if (i + 1) % 60 == 0 or (i + 1) == n:
            print(f"  [MultiEnv] {i+1}/{n} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Audit X_0^GLR guard retention & zero-drift sanity across all 4 environments
    env_audit = {}
    for e in envs:
        _, ret, flips = localized_zero_flip_guard(data[f"{e}_X0"], tmpl_468.astype(np.float32), faces_np)
        drift_mm = float(np.mean(np.linalg.norm(data[f"{e}_X0"] - tmpl_468[None], axis=-1)) * 10.0)
        mean_yaw_span = float(np.mean(data[f"{e}_zcam"][:, 0]))
        env_audit[e] = {
            "guard_retention": round(ret, 4),
            "post_guard_flips": flips,
            "mean_disp_from_tmpl_mm": round(drift_mm, 3),
            "mean_yaw_span_deg": round(mean_yaw_span, 2),
        }

    out_npz = OUT_DIR / "v13_2_multienv_dev_cache.npz"
    np.savez_compressed(out_npz, **data)
    meta = {
        "started_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_subjects": n,
        "w_geo_kb": round(bridge_path.stat().st_size / 1024.0, 2),
        "w_geo_nnz": int((W_geo > 0).sum()),
        "perm_invariance_mm": perm_max_mm,
        "cache_mb": round(out_npz.stat().st_size / 1e6, 2),
        "envs": env_audit,
    }
    (OUT_DIR / "step1_multienv_audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[Step 1 MultiEnv] DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
