"""Mission D1 Step 2 — Kinematic Slit Co-Translation Operator (`C_orifice`).

Eliminates differential shear along the inner-oral and palpebral fissure slits:
  1. Replaces `inner_oral_mask = 0.0` (hard pin!) with a linear harmonic co-translation
     matrix `C_orifice [468, 468]` mapping outer vermilion displacements rigidly to
     each inner-oral vertex (same-side upper/lower lip 1-ring harmonic weights, sum_w=1).
  2. Applies analogous crease co-translation for palpebral fissure slit vertices.
  3. Enforces a signed vertical inter-lip opening clamp `gap_y >= 0.015 cm (0.15 mm)`
     between paired upper and lower inner-oral lip vertices so lips never interpenetrate.
  4. Re-projects the K=96 (`U_80 + nasal_16`) open-prior basis through `C_orifice`,
     retrains 5-fold RDF-232 Direct-5023 Stage-2a/2b/2c, and logs raw flip counts,
     5,023-scan RMS, and `lips_philtrum` signed normal bias (target < +0.80 mm).

STRICT SANDBOX: NEVER reads sealed_blind_vault.npz, now_benchmark, or Texas 3DFRD.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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

from common import SEED
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import tri_normals_dot
from run_frontier_hypotheses import (
    precompute_scan_anchors_per_subject,
    tri_hinge_loss_torch,
    vertex_normals_np,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V16_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
OUT_DIR = REPO_ROOT / "artifacts" / "d1_tangent_untangler"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# MediaPipe 468 paired upper/lower inner-oral lip slit indices (canonical ordering)
UPPER_INNER_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER_INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
INNER_ORAL_PAIRS = [
    (191, 95), (80, 88), (81, 178), (82, 87), (13, 14),
    (312, 317), (311, 402), (310, 318), (415, 324),
]

# Outer vermilion border vertices (full normal support)
UPPER_OUTER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 76, 184, 74, 73, 72, 11, 302, 303, 304, 408, 306]
LOWER_OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306]

# Palpebral fissure (eye slit) inner crease vertices (not corners)
LEFT_EYE_UPPER_SLIT = [246, 161, 160, 159, 158, 157, 173]
LEFT_EYE_LOWER_SLIT = [7, 163, 144, 145, 153, 154, 155]
RIGHT_EYE_UPPER_SLIT = [466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_LOWER_SLIT = [249, 390, 373, 374, 380, 381, 382]


def build_adjacency(faces: np.ndarray, n_verts: int = 468) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].update((ib, ic))
        adj[ib].update((ia, ic))
        adj[ic].update((ia, ib))
    return adj


def build_coupled_orifice_matrix(
    tmpl: np.ndarray,
    faces: np.ndarray,
    inner_oral_mask: np.ndarray,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Construct C_orifice [468, 468] mapping outer vermilion/lid displacements to slit verts.

    For each inner-oral vertex u (and mid-lid crease vertex), compute harmonic 1-ring
    (or 2-ring fallback) inverse-distance weights over same-side outer boundary vertices
    with sum_w = 1.0, so slit vertices co-translate rigidly with their outer lip/lid!
    """
    n_v = tmpl.shape[0]
    adj = build_adjacency(faces, n_v)
    C = np.eye(n_v, dtype=np.float32)

    upper_inner_set = set(UPPER_INNER_LIP) - {78, 308}
    lower_inner_set = set(LOWER_INNER_LIP) - {78, 308}
    upper_outer_set = set(UPPER_OUTER_LIP)
    lower_outer_set = set(LOWER_OUTER_LIP)
    # Include all mask-flagged inner oral verts, assigning upper vs lower by template y
    mouth_mid_y = 0.5 * (tmpl[13, 1] + tmpl[14, 1])
    extra_inner = set(int(i) for i in np.where(inner_oral_mask > 0.5)[0]) - {78, 308}
    for v in extra_inner:
        if v not in upper_inner_set and v not in lower_inner_set:
            if tmpl[v, 1] >= mouth_mid_y:
                upper_inner_set.add(v)
            else:
                lower_inner_set.add(v)

    coupled_oral: list[int] = []

    def assign_harmonic(v: int, allowed_outer: set[int]) -> bool:
        # Try 1-ring neighbors in allowed_outer first
        nbrs = [u for u in adj[v] if u in allowed_outer]
        if not nbrs:
            # 2-ring fallback
            two_ring: set[int] = set()
            for u in adj[v]:
                two_ring.update(adj[u])
            nbrs = [u for u in two_ring if u in allowed_outer]
        if not nbrs:
            # Nearest outer vertices by 3D distance fallback (k=3)
            cand = sorted(allowed_outer, key=lambda u: float(np.linalg.norm(tmpl[u] - tmpl[v])))
            nbrs = cand[:3]
        dists = np.array([max(float(np.linalg.norm(tmpl[u] - tmpl[v])), 1e-4) for u in nbrs], dtype=np.float64)
        w = (1.0 / dists)
        w /= w.sum()
        C[v, :] = 0.0
        for u, wu in zip(nbrs, w):
            C[v, u] = float(wu)
        return True

    for v in sorted(upper_inner_set):
        assign_harmonic(v, upper_outer_set)
        coupled_oral.append(v)
    for v in sorted(lower_inner_set):
        assign_harmonic(v, lower_outer_set)
        coupled_oral.append(v)

    # Corners 78 and 308 co-translate strictly with 61 and 291 respectively (commissure lock!)
    for inner_c, outer_c in [(78, 61), (308, 291)]:
        C[inner_c, :] = 0.0
        C[inner_c, outer_c] = 1.0
        coupled_oral.append(inner_c)

    # Mid-lip outer transition ring (76, 77, 183, 184, 306, 307, 407, 408)
    # Soft harmonic coupling (0.45 self + 0.55 outer vermilion) to stop inner-lip edge bunching
    # noted in Step 1 forensics ([183,42,184], [76,77,62], [306,292,307], [407,408,272]).
    upper_transition = [183, 184, 74, 408, 407, 304]
    lower_transition = [77, 90, 180, 307, 320, 404]
    outer_anchor_upper = {42, 41, 40, 39, 37, 0, 267, 269, 270, 271, 272}
    outer_anchor_lower = {62, 76, 146, 91, 181, 84, 17, 314, 405, 321, 375, 292, 306}
    for v, anc in [(u, outer_anchor_upper) for u in upper_transition] + [(u, outer_anchor_lower) for u in lower_transition]:
        nbrs = [u for u in adj[v] if u in anc]
        if not nbrs:
            cand = sorted(anc, key=lambda u: float(np.linalg.norm(tmpl[u] - tmpl[v])))
            nbrs = cand[:2]
        dists = np.array([max(float(np.linalg.norm(tmpl[u] - tmpl[v])), 1e-4) for u in nbrs], dtype=np.float64)
        w = (1.0 / dists)
        w /= w.sum()
        C[v, :] = 0.0
        C[v, v] = 0.45
        for u, wu in zip(nbrs, w):
            C[v, u] += 0.55 * float(wu)

    # Palpebral fissure coupled crease constraint (gentle 0.65 self + 0.35 eyelid rim)
    coupled_eye: list[int] = []
    eye_slit = LEFT_EYE_UPPER_SLIT + LEFT_EYE_LOWER_SLIT + RIGHT_EYE_UPPER_SLIT + RIGHT_EYE_LOWER_SLIT
    eye_slit_set = set(eye_slit)
    for v in eye_slit:
        nbrs = [u for u in adj[v] if u not in eye_slit_set]
        if not nbrs:
            continue
        dists = np.array([max(float(np.linalg.norm(tmpl[u] - tmpl[v])), 1e-4) for u in nbrs], dtype=np.float64)
        w = (1.0 / dists)
        w /= w.sum()
        C[v, :] = 0.0
        C[v, v] = 0.65
        for u, wu in zip(nbrs, w):
            C[v, u] += 0.35 * float(wu)
        coupled_eye.append(v)

    return C, sorted(set(coupled_oral)), sorted(set(coupled_eye))


def apply_lip_opening_clamp(mesh: np.ndarray, min_gap_cm: float = 0.015) -> np.ndarray:
    """Enforce vertical signed gap `y_upper - y_lower >= min_gap_cm (0.15 mm)` for paired inner lip verts."""
    out = mesh.copy()
    for iu, il in INNER_ORAL_PAIRS:
        gap = out[:, iu, 1] - out[:, il, 1]
        short = gap < min_gap_cm
        if np.any(short):
            corr = 0.5 * (min_gap_cm - gap[short])
            out[short, iu, 1] += corr
            out[short, il, 1] -= corr
    return out


class SpectralOpenBasisNet(nn.Module):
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
        c_spec = out[:, : self.k_spec * 3].view(-1, self.k_spec, 3)
        c_nose = out[:, self.k_spec * 3 :]
        d_spec = torch.einsum("nkc,vk->nvc", c_spec, U_80)
        d_nose = torch.einsum("nm,mvc->nvc", c_nose, N_16)
        return d_spec + d_nose


def measure_raw_metrics(
    name: str,
    preds: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    scans_cm: np.ndarray,
    scan_faces_t: torch.Tensor,
    nose_mask: np.ndarray,
    eps: float = 1e-8,
) -> dict:
    n = preds.shape[0]
    e_all = eval_5023_rms_mm(preds, scans_cm, scan_faces_t)
    lips_arr = np.array([0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 84, 91, 181, 267, 269, 270, 291, 314, 321, 405], dtype=np.int64)
    lip_bias = []
    nose_rms = []
    with torch.no_grad():
        for i in range(n):
            p = torch.from_numpy(preds[i].astype(np.float32)).to(DEV)
            sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEV)
            cp, sn, d_cm = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
            nose_rms.append(float(torch.sqrt(torch.mean((d_cm[nose_mask] * 10.0) ** 2)).item()))
            vec = (p[lips_arr] - cp[lips_arr]) * 10.0
            lip_bias.append(float(torch.mean(torch.sum(vec * sn[lips_arr], dim=-1)).item()))

    fl_t = int(sum((tri_normals_dot(preds[i], tmpl, faces) <= eps).sum() for i in range(n)))
    fl_s = int(sum((tri_normals_dot(preds[i], s1[i], faces) <= eps).sum() for i in range(n)))
    fl_b = int(sum((tri_normals_dot(preds[i], b0[i], faces) <= eps).sum() for i in range(n)))
    subj_f = int(sum(
        ((tri_normals_dot(preds[i], tmpl, faces) <= eps)
         | (tri_normals_dot(preds[i], s1[i], faces) <= eps)
         | (tri_normals_dot(preds[i], b0[i], faces) <= eps)).any()
        for i in range(n)
    ))
    return {
        "name": name,
        "raw_5023_mm": round(float(e_all.mean()), 4),
        "nose87_5023_mm": round(float(np.mean(nose_rms)), 4),
        "lips_philtrum_signed_bias_mm": round(float(np.mean(lip_bias)), 4),
        "subjects_with_flips": subj_f,
        "flips_by_ref": {"template": fl_t, "stage1": fl_s, "b0": fl_b},
        "total_ref_flips": fl_t + fl_s + fl_b,
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Mission D1 Step 2 — Coupled Orifice Kinematics] Device={DEV} ({started})", flush=True)

    op = np.load(V16_DIR / "open_prior_5023.npz", allow_pickle=False)
    U_80 = op["U_80"].astype(np.float32)
    N_16 = op["nasal_16_modes"].astype(np.float32)
    inner_oral_mask = op["inner_oral_mask"].astype(np.float32)

    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    wgeo_z = np.load(REPO_ROOT / "artifacts" / "cgf_v13_2_glr" / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    m4_npz = np.load(OPEN_DIR / "m4dmaja_index.npz", allow_pickle=False)
    pre_ck = torch.load(REPO_ROOT / "artifacts" / "agent1_p5_foundation_distill" / "gnm10k_pretrained_trunk.pt", map_location="cpu", weights_only=False)
    raw_v16 = np.load(OUT_DIR / "raw_v16_oof.npz", allow_pickle=False)

    X_w1 = base_npz["X_w1"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)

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

    # 1. Build C_orifice [468, 468] & verify row-stochasticity (rigid co-translation!)
    C_orifice, coupled_oral, coupled_eye = build_coupled_orifice_matrix(tmpl, faces, inner_oral_mask)
    row_sum_err = float(np.max(np.abs(C_orifice.sum(axis=1) - 1.0)))
    assert row_sum_err < 1e-5, f"C_orifice not row-stochastic! max_err={row_sum_err}"
    print(f"  C_orifice built: coupled_oral={len(coupled_oral)} verts, coupled_eye={len(coupled_eye)} verts, row_sum_err={row_sum_err:.2e}", flush=True)

    # Re-project K=96 basis (U_80 + N_16) through C_orifice
    U_80_c = (C_orifice @ U_80).astype(np.float32)
    N_16_c = np.einsum("ij,mjc->mic", C_orifice, N_16).astype(np.float32)

    # Compute coupled features & run 5-fold Direct-5023 Stage-2a/2b/2c
    loo_disp = np.sqrt(np.mean(np.sum((tr_m_loo - tr_m_full[:, None]) ** 2, axis=-1), axis=1))
    loo_stats = np.stack([loo_disp.mean(1), loo_disp.std(1), np.percentile(loo_disp, 90, axis=1)], axis=-1).astype(np.float32)

    m4_lm = m4_npz["landmarks_2d"][: int(m4_npz["train_count"][0])]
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

    # Step 2a: Coupled H0 Mean Normal Debias (no hard pin! co-translated via C_orifice!) + H4
    nrms_w1 = vertex_normals_np(X_w1, faces)
    cp_w1, _ = precompute_scan_anchors_per_subject(X_w1, scans_cm, scan_faces_t)
    dz_w1_n = np.sum((cp_w1 - X_w1) * nrms_w1, axis=-1).astype(np.float32)
    oof_s2a_c = np.zeros_like(X_w1)
    for fi, (tr_i, va_i) in enumerate(folds):
        b_m_raw = dz_w1_n[tr_i].mean(axis=0)
        # Apply C_orifice directly to the 3D mean displacement vector (eliminates slit wall shear!)
        d0_tr = np.einsum("ij,njc->nic", C_orifice, b_m_raw[None, :, None] * nrms_w1[tr_i])
        d0_va = np.einsum("ij,njc->nic", C_orifice, b_m_raw[None, :, None] * nrms_w1[va_i])
        p0_tr = apply_lip_opening_clamp(X_w1[tr_i] + d0_tr, min_gap_cm=0.015)
        p0_va = apply_lip_opening_clamp(X_w1[va_i] + d0_va, min_gap_cm=0.015)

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
        y4_tr = np.zeros((len(tr_i), 4), dtype=np.float32)
        for j, idx in enumerate(tr_i):
            mu_p = p0_tr[j].mean(0)
            pc = p0_tr[j] - mu_p
            cc = cp_w1[idx] - mu_p
            y4_tr[j, 0] = np.clip(float(np.sum(pc * cc) / max(float(np.sum(pc ** 2)), 1e-8)) - 1.0, -0.15, 0.15)
            y4_tr[j, 1:4] = np.clip((cp_w1[idx] - p0_tr[j]).mean(0), -0.8, 0.8)
        mu, sd = Xf_tr.mean(0), np.maximum(Xf_tr.std(0), 1e-5)
        reg = Ridge(alpha=60.0).fit(np.clip((Xf_tr - mu) / sd, -4, 4), y4_tr)
        pv = reg.predict(np.clip((Xf_va - mu) / sd, -4, 4))
        sv = np.clip(pv[:, 0], -0.08, 0.08)[:, None, None]
        tv = np.clip(pv[:, 1:4], -0.5, 0.5)[:, None, :]
        mu_p = p0_va.mean(axis=1, keepdims=True)
        oof_s2a_c[va_i] = apply_lip_opening_clamp(mu_p + (1.0 + sv) * (p0_va - mu_p) + tv, min_gap_cm=0.015)

    # Step 2b & 2c: Coupled K=96 (U_80_c + N_16_c) spectral+nasal regression + lip opening clamp
    cp_s2a, sn_s2a = precompute_scan_anchors_per_subject(oof_s2a_c, scans_cm, scan_faces_t)
    U80c_t = torch.from_numpy(U_80_c).to(DEV)
    N16c_t = torch.from_numpy(N_16_c).to(DEV)
    C_t = torch.from_numpy(C_orifice).to(DEV)
    tmpl_t = torch.from_numpy(tmpl[None]).to(DEV)
    s1_t = torch.from_numpy(s1_v12).to(DEV)
    b0_t = torch.from_numpy(X_b0).to(DEV)

    # Project raw target delta onto uncoupled U_80 then decode strictly through C_orifice-projected U_80_c!
    y_spec80 = np.einsum("vk,nvc->nkc", U_80, (cp_s2a - oof_s2a_c)).reshape(n, 80 * 3)
    oof_s2b_c = np.zeros_like(oof_s2a_c)
    oof_s2c_c = np.zeros_like(oof_s2a_c)

    for fi, (tr_i, va_i) in enumerate(folds):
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
        Xv = np.clip((np.concatenate([d_e0[va_i], z_e0[va_i], loo_stats[va_i]], axis=-1) - mu_x) / sd_x, -5, 5) @ P
        dc = reg.predict(Xv).reshape(-1, 80, 3)
        dv = np.einsum("nkc,vk->nvc", dc, U_80_c)
        # Re-apply C_orifice after soft norm clamp so slit co-translation stays exact!
        dn = np.linalg.norm(dv, axis=-1, keepdims=True)
        dv = np.where(dn > 0.65, dv * (0.65 / np.maximum(dn, 1e-8)), dv)
        dv = np.einsum("ij,njc->nic", C_orifice, dv)
        oof_s2b_c[va_i] = apply_lip_opening_clamp(oof_s2a_c[va_i] + dv, min_gap_cm=0.015)

        torch.manual_seed(SEED + 500 + fi)
        Xtr_t = torch.from_numpy(Xtr_e0 @ P).to(DEV)
        Xva_t = torch.from_numpy(Xv).to(DEV)
        p_tr_b = torch.from_numpy(oof_s2a_c[tr_i]).to(DEV)
        p_va_b = torch.from_numpy(oof_s2a_c[va_i]).to(DEV)
        cp_tr_t = torch.from_numpy(cp_s2a[tr_i]).to(DEV)
        sn_tr_t = torch.from_numpy(sn_s2a[tr_i]).to(DEV)

        net = SpectralOpenBasisNet(in_dim=64, k_spec=80, k_nose=16, hid=48).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=4e-2)
        for _ in range(90):
            net.train()
            d_pred = torch.einsum("ij,njc->nic", C_t, net(Xtr_t, U80c_t, N16c_t) * 0.45)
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
            opt.zero_grad()
            (loss_surf + loss_nose + loss_f20).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            d_va = torch.einsum("ij,njc->nic", C_t, net(Xva_t, U80c_t, N16c_t) * 0.45)
            oof_s2c_c[va_i] = apply_lip_opening_clamp((p_va_b + d_va).cpu().numpy(), min_gap_cm=0.015)

    # Measure Before (raw v16 uncoupled) vs After (coupled orifice C_orifice)
    compare = [
        ("BEFORE_v16_S2a_Uncoupled", raw_v16["oof_s2a_raw"].astype(np.float32)),
        ("AFTER_D1_S2a_Coupled", oof_s2a_c),
        ("BEFORE_v16_S2b_Uncoupled", raw_v16["oof_s2b_raw"].astype(np.float32)),
        ("AFTER_D1_S2b_Coupled", oof_s2b_c),
        ("BEFORE_v16_S2c_Uncoupled", raw_v16["oof_s2c_raw"].astype(np.float32)),
        ("AFTER_D1_S2c_Coupled", oof_s2c_c),
    ]
    rows = []
    for name, arr in compare:
        m = measure_raw_metrics(name, arr, tmpl, s1_v12, X_b0, faces, scans_cm, scan_faces_t, nose_mask)
        rows.append(m)
        print(
            f"  {name:28s}: 5023={m['raw_5023_mm']:.4f} | nose={m['nose87_5023_mm']:.3f} | "
            f"lipBias={m['lips_philtrum_signed_bias_mm']:+.4f} mm | "
            f"subjFlips={m['subjects_with_flips']:3d}/232 | "
            f"refFlips={m['flips_by_ref']['template']}/{m['flips_by_ref']['stage1']}/{m['flips_by_ref']['b0']}",
            flush=True,
        )

    np.savez_compressed(
        OUT_DIR / "d1_coupled_oof.npz",
        C_orifice=C_orifice,
        U_80_c=U_80_c,
        N_16_c=N_16_c,
        oof_s2a_c=oof_s2a_c,
        oof_s2b_c=oof_s2b_c,
        oof_s2c_c=oof_s2c_c,
    )
    out = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "coupled_oral_verts": len(coupled_oral),
        "coupled_eye_verts": len(coupled_eye),
        "row_sum_max_err": row_sum_err,
        "min_lip_gap_mm": 0.15,
        "comparison": rows,
    }
    (OUT_DIR / "d1_coupled_orifice_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Step 2 Complete] Saved d1_coupled_oof.npz & d1_coupled_orifice_results.json in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
