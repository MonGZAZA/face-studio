"""Mission D1 Step 1 — Exact Flip Forensics on Raw CGF-Net v16 OOF Predictions.

Reproduces and caches raw unguarded 5-fold OOF meshes (`oof_s2a_raw`, `oof_s2b_raw`,
`oof_s2c_raw`, `oof_s3_joint_raw`) into `artifacts/d1_tangent_untangler/raw_v16_oof.npz`
and inspects every flipped triangle across all 232 subjects x 898 faces x 3 references
(`Template`, `Stage 1`, `Canonical B0`):
  - Counts by anatomical region (`lips_philtrum`, `orbits_eyes`, `alar_wings`, `nasal_tip`, `other`)
  - Counts by reference mesh
  - Most frequently flipping triangle/vertex indices (to verify slit topology)
  - Normal vs. tangent energy decomposition of anchor pullback error `||X_guarded - X_raw||`

STRICT SANDBOX: NEVER reads sealed_blind_vault.npz, now_benchmark, or Texas 3DFRD.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any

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
sys.path.insert(0, str(REPO_ROOT / "research" / "open_data_pretrain"))

from common import SEED
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import localized_one_ring_relaxation_guard, tri_normals_dot
from run_frontier_hypotheses import (
    precompute_scan_anchors_per_subject,
    tri_hinge_loss_torch,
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


# Canonical MediaPipe 468 region index sets for flip attribution
LIPS_PHILTRUM_IDX = {
    0, 11, 12, 13, 14, 15, 16, 17, 37, 38, 39, 40, 41, 42, 61, 62, 72, 73, 74,
    76, 77, 78, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90, 91, 95, 96, 146, 178,
    179, 180, 181, 183, 184, 185, 191, 267, 268, 269, 270, 271, 272, 291, 292,
    302, 303, 304, 306, 307, 308, 310, 311, 312, 314, 315, 316, 317, 318, 319,
    320, 321, 324, 325, 375, 402, 403, 404, 405, 407, 408, 409, 415,
    164, 165, 167, 391, 393,
}
ORBITS_EYES_IDX = {
    7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173,
    246, 249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390,
    398, 466, 22, 23, 24, 25, 26, 27, 28, 29, 30, 56, 110, 112, 130, 190, 221,
    222, 223, 224, 225, 226, 243, 247, 252, 253, 254, 255, 256, 257, 258, 259,
    260, 286, 339, 341, 359, 414, 441, 442, 443, 444, 445, 446, 463, 467,
}
ALAR_WINGS_IDX = {
    48, 49, 59, 60, 64, 75, 98, 99, 102, 115, 129, 131, 166, 198, 209, 218,
    219, 220, 235, 237, 238, 239, 240, 241, 242, 278, 279, 289, 290, 294, 305,
    327, 328, 331, 344, 358, 360, 392, 420, 429, 438, 439, 440, 455, 457, 458,
    459, 460, 461, 462,
}
NASAL_TIP_IDX = {
    1, 2, 4, 5, 6, 19, 44, 45, 51, 94, 97, 125, 141, 168, 195, 197, 274, 275,
    281, 326, 354, 370,
}


def classify_triangle(tri: np.ndarray) -> str:
    s = set(int(x) for x in tri)
    if s & LIPS_PHILTRUM_IDX:
        return "lips_philtrum"
    if s & ORBITS_EYES_IDX:
        return "orbits_eyes"
    if s & ALAR_WINGS_IDX:
        return "alar_wings"
    if s & NASAL_TIP_IDX:
        return "nasal_tip"
    return "other"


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


def analyze_flips(
    name: str,
    pred: np.ndarray,
    x_guarded: np.ndarray,
    tmpl: np.ndarray,
    s1: np.ndarray,
    b0: np.ndarray,
    faces: np.ndarray,
    scans_cm: np.ndarray,
    scan_faces_t: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, Any]:
    n = pred.shape[0]
    tri_regions = [classify_triangle(f) for f in faces]
    by_ref = {"template": 0, "stage1": 0, "b0": 0}
    by_region: dict[str, int] = {
        "lips_philtrum": 0,
        "orbits_eyes": 0,
        "alar_wings": 0,
        "nasal_tip": 0,
        "other": 0,
    }
    by_ref_region: dict[str, dict[str, int]] = {
        rk: {rg: 0 for rg in by_region} for rk in by_ref
    }
    tri_counter: Counter[int] = Counter()
    vert_counter: Counter[int] = Counter()
    subj_with_flips = 0
    total_unique_flip_pairs = 0

    for i in range(n):
        refs = [("template", tmpl), ("stage1", s1[i]), ("b0", b0[i])]
        any_bad = np.zeros(len(faces), dtype=bool)
        for rk, r in refs:
            bad = tri_normals_dot(pred[i], r, faces) <= eps
            cnt = int(bad.sum())
            by_ref[rk] += cnt
            if cnt > 0:
                for ti in np.where(bad)[0]:
                    rg = tri_regions[int(ti)]
                    by_ref_region[rk][rg] += 1
            any_bad |= bad
        if any_bad.any():
            subj_with_flips += 1
            bad_idx = np.where(any_bad)[0]
            total_unique_flip_pairs += len(bad_idx)
            for ti in bad_idx:
                rg = tri_regions[int(ti)]
                by_region[rg] += 1
                tri_counter[int(ti)] += 1
                for vi in faces[int(ti)]:
                    vert_counter[int(vi)] += 1

    # Decompose pullback error ||X_guarded - X_raw|| into normal vs tangent energy
    nrms_raw = vertex_normals_np(pred, faces)
    diff_cm = x_guarded - pred
    n_comp = np.sum(diff_cm * nrms_raw, axis=-1)
    t_vec = diff_cm - n_comp[..., None] * nrms_raw
    tot_e = float(np.sum(diff_cm ** 2))
    n_e = float(np.sum(n_comp ** 2))
    t_e = float(np.sum(t_vec ** 2))
    raw_rms = float(eval_5023_rms_mm(pred, scans_cm, scan_faces_t).mean())
    grd_rms = float(eval_5023_rms_mm(x_guarded, scans_cm, scan_faces_t).mean())

    # Lipschitz / signed lip bias on lips_philtrum
    lips_arr = np.array([0, 11, 12, 13, 14, 15, 16, 17, 37, 39, 40, 61, 84, 91, 181, 267, 269, 270, 291, 314, 321, 405], dtype=np.int64)
    lip_bias_raw = []
    lip_bias_grd = []
    with torch.no_grad():
        for i in range(n):
            sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEV)
            pr = torch.from_numpy(pred[i, lips_arr].astype(np.float32)).to(DEV)
            pg = torch.from_numpy(x_guarded[i, lips_arr].astype(np.float32)).to(DEV)
            cpr, snr, _ = closest_point_on_scan_gpu(pr, sv, scan_faces_t, chunk=768)
            cpg, sng, _ = closest_point_on_scan_gpu(pg, sv, scan_faces_t, chunk=768)
            lip_bias_raw.append(float(torch.mean(torch.sum(((pr - cpr) * 10.0) * snr, dim=-1)).item()))
            lip_bias_grd.append(float(torch.mean(torch.sum(((pg - cpg) * 10.0) * sng, dim=-1)).item()))

    top_tris = [
        {"tri": int(ti), "verts": [int(v) for v in faces[ti]], "region": tri_regions[ti], "subjects": int(c)}
        for ti, c in tri_counter.most_common(15)
    ]
    top_verts = [{"vert": int(vi), "flip_hits": int(c)} for vi, c in vert_counter.most_common(15)]

    return {
        "name": name,
        "raw_5023_mm": round(raw_rms, 4),
        "guarded_5023_mm": round(grd_rms, 4),
        "guard_penalty_mm": round(grd_rms - raw_rms, 4),
        "subjects_with_flips": subj_with_flips,
        "subjects_total": n,
        "total_unique_flip_tri_subjects": total_unique_flip_pairs,
        "flips_by_ref": by_ref,
        "flips_by_region_unique_tri": by_region,
        "flips_by_ref_and_region": by_ref_region,
        "pullback_energy_split": {
            "total_norm_mm": round(float(np.sqrt(tot_e) * 10.0), 3),
            "normal_energy_pct": round(100.0 * n_e / max(tot_e, 1e-12), 2),
            "tangent_energy_pct": round(100.0 * t_e / max(tot_e, 1e-12), 2),
        },
        "lips_philtrum_signed_bias_mm": {
            "raw": round(float(np.mean(lip_bias_raw)), 4),
            "guarded": round(float(np.mean(lip_bias_grd)), 4),
        },
        "top_15_flipping_triangles": top_tris,
        "top_15_flipping_vertices": top_verts,
    }


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Mission D1 Step 1 — Flip Forensics] Device={DEV} ({started})", flush=True)

    op = np.load(V16_DIR / "open_prior_5023.npz", allow_pickle=False)
    U_80 = op["U_80"].astype(np.float32)
    N_16 = op["nasal_16_modes"].astype(np.float32)
    normal_support = op["normal_support_mask"].astype(np.float32)

    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_open = np.load(OPEN_DIR / "stage2_oof_bank.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    wgeo_z = np.load(REPO_ROOT / "artifacts" / "cgf_v13_2_glr" / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    m4_npz = np.load(OPEN_DIR / "m4dmaja_index.npz", allow_pickle=False)
    pre_ck = torch.load(REPO_ROOT / "artifacts" / "agent1_p5_foundation_distill" / "gnm10k_pretrained_trunk.pt", map_location="cpu", weights_only=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    ff_cache = np.load(V16_DIR / "rdf232_fullface64_rgb.npz", allow_pickle=False)

    oof_v15 = base_npz["oof_safe"].astype(np.float32)
    oof_ftr2 = s2_open["oof_ta"].astype(np.float32)
    X_w1 = base_npz["X_w1"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)

    tmpl = cgf_cache["template"].astype(np.float32)
    faces = cgf_cache["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces).to(DEV)
    L_cot = cgf_cache["L_cot"].astype(np.float32)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    nose_mask = reg_labels == reg_names.index("nose")
    tr_m_loo = cgf_cache["tr_b_m_loo"].astype(np.float32)
    tr_m_full = cgf_cache["tr_b_m_full"].astype(np.float32)
    d_rays = cgf_cache["tr_b_d_rays"].astype(np.float32)
    tr_vis = cgf_cache["tr_b_vis"].astype(np.float32)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)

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

    # 1. Reproduce raw v16 Stage-2a, Stage-2b, Stage-2c identically
    nrms_w1 = vertex_normals_np(X_w1, faces)
    cp_w1, _ = precompute_scan_anchors_per_subject(X_w1, scans_cm, scan_faces_t)
    dz_w1_n = np.sum((cp_w1 - X_w1) * nrms_w1, axis=-1).astype(np.float32)
    oof_s2a_raw = np.zeros_like(X_w1)
    for fi, (tr_i, va_i) in enumerate(folds):
        b_m = dz_w1_n[tr_i].mean(axis=0) * normal_support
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
        oof_s2a_raw[va_i] = mu_p + (1.0 + sv) * (p0_va - mu_p) + tv

    cp_s2a, sn_s2a = precompute_scan_anchors_per_subject(oof_s2a_raw, scans_cm, scan_faces_t)
    U80_t = torch.from_numpy(U_80).to(DEV)
    N16_t = torch.from_numpy(N_16).to(DEV)
    ns_t = torch.from_numpy(normal_support).to(DEV)[None, :, None]
    tmpl_t = torch.from_numpy(tmpl[None]).to(DEV)
    s1_t = torch.from_numpy(s1_v12).to(DEV)
    b0_t = torch.from_numpy(X_b0).to(DEV)

    y_spec80 = np.einsum("vk,nvc->nkc", U_80, (cp_s2a - oof_s2a_raw) * normal_support[None, :, None]).reshape(n, 80 * 3)
    oof_s2b_raw = np.zeros_like(oof_s2a_raw)
    oof_s2c_raw = np.zeros_like(oof_s2a_raw)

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
        dv = np.einsum("nkc,vk->nvc", dc, U_80) * normal_support[None, :, None]
        dn = np.linalg.norm(dv, axis=-1, keepdims=True)
        dv = np.where(dn > 0.65, dv * (0.65 / np.maximum(dn, 1e-8)), dv)
        oof_s2b_raw[va_i] = oof_s2a_raw[va_i] + dv

        torch.manual_seed(SEED + 500 + fi)
        Xtr_t = torch.from_numpy(Xtr_e0 @ P).to(DEV)
        Xva_t = torch.from_numpy(Xv).to(DEV)
        p_tr_b = torch.from_numpy(oof_s2a_raw[tr_i]).to(DEV)
        p_va_b = torch.from_numpy(oof_s2a_raw[va_i]).to(DEV)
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
            opt.zero_grad()
            (loss_surf + loss_nose + loss_f20).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            d_va = net(Xva_t, U80_t, N16_t) * ns_t * 0.45
            oof_s2c_raw[va_i] = (p_va_b + d_va).cpu().numpy()

    # 2. Reproduce raw Stage-3 Joint (FullFace MicroNormalCurvNet + H1 GrazingContour on FTR2)
    luma64 = ff_cache["luma64"].astype(np.float32)
    ck = torch.load(OPEN_DIR / "track_b_micro_normal_fp16.pt", map_location="cpu", weights_only=False)
    micro_net = MicroNormalCurvNet(in_ch=4, hid=24).to(DEV)
    micro_net.load_state_dict({k: v.to(torch.float32).to(DEV) for k, v in ck.items()})
    micro_net.eval()
    f_clean = []
    with torch.no_grad():
        for i in range(n):
            lu = torch.from_numpy(luma64[i])[:, None].to(DEV)
            s5 = micro_net.extract_summary(build_4ch_from_luma(lu))
            f_clean.append(torch.cat([s5.mean(0), s5.std(0)], dim=-1).cpu().numpy())
    X_ff = np.stack(f_clean, axis=0).astype(np.float32)

    L_sym = 0.5 * (L_cot + L_cot.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    U_24 = eigvecs[:, np.argsort(np.abs(eigvals))[:24]].astype(np.float32)
    w_vert = np.ones(468, dtype=np.float32)
    w_vert[np.array([33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 246, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466], dtype=np.int64)] = 0.15

    nrms_b = vertex_normals_np(oof_ftr2, faces)
    cp_b, _ = precompute_scan_anchors_per_subject(oof_ftr2, scans_cm, scan_faces_t)
    dz_b = np.sum((cp_b - oof_ftr2) * nrms_b, axis=-1).astype(np.float32) * w_vert[None]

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

    oof_s3_joint_raw = oof_ftr2.copy()
    for fi, (tr_i, va_i) in enumerate(folds):
        y_tr = np.einsum("vk,nv->nk", U_24, dz_b[tr_i])
        muf, sdf = X_ff[tr_i].mean(0), np.maximum(X_ff[tr_i].std(0), 1e-5)
        reg_f = Ridge(alpha=500.0).fit(np.clip((X_ff[tr_i] - muf) / sdf, -4, 4), y_tr)
        dz_f = np.clip(np.einsum("nk,vk->nv", reg_f.predict(np.clip((X_ff[va_i] - muf) / sdf, -4, 4)), U_24), -0.25, 0.25) * w_vert[None]
        mu1, sd1 = X_h1[tr_i].mean(0), np.maximum(X_h1[tr_i].std(0), 1e-5)
        reg_1 = Ridge(alpha=450.0).fit(np.clip((X_h1[tr_i] - mu1) / sd1, -4, 4), y_tr)
        dz_1 = np.clip(np.einsum("nk,vk->nv", reg_1.predict(np.clip((X_h1[va_i] - mu1) / sd1, -4, 4)), U_24), -0.20, 0.20) * w_vert[None]
        oof_s3_joint_raw[va_i] = oof_ftr2[va_i] + (0.5 * dz_f + 0.5 * dz_1)[..., None] * nrms_b[va_i]

    # Save raw OOF cache
    np.savez_compressed(
        OUT_DIR / "raw_v16_oof.npz",
        oof_s2a_raw=oof_s2a_raw,
        oof_s2b_raw=oof_s2b_raw,
        oof_s2c_raw=oof_s2c_raw,
        oof_s3_joint_raw=oof_s3_joint_raw,
    )

    # Guard each using legacy localized_one_ring_relaxation_guard for exact pullback forensics
    s2a_g, _, _ = localized_one_ring_relaxation_guard(oof_s2a_raw, oof_v15, tmpl, s1_v12, X_b0, faces)
    s2b_g, _, _ = localized_one_ring_relaxation_guard(oof_s2b_raw, s2a_g, tmpl, s1_v12, X_b0, faces)
    s2c_g, _, _ = localized_one_ring_relaxation_guard(oof_s2c_raw, s2a_g, tmpl, s1_v12, X_b0, faces)
    s3j_g, _, _ = localized_one_ring_relaxation_guard(oof_s3_joint_raw, oof_ftr2, tmpl, s1_v12, X_b0, faces)

    reports = []
    for name, raw_arr, grd_arr in [
        ("Stage-2a_Raw_H0_H4_OpenLip", oof_s2a_raw, s2a_g),
        ("Stage-2b_Raw_Spectral80_MultiEnv", oof_s2b_raw, s2b_g),
        ("Stage-2c_Raw_Open96_F20_Neural", oof_s2c_raw, s2c_g),
        ("Stage-3_Joint_FullFace_H1_on_FTR2", oof_s3_joint_raw, s3j_g),
    ]:
        r = analyze_flips(name, raw_arr, grd_arr, tmpl, s1_v12, X_b0, faces, scans_cm, scan_faces_t)
        reports.append(r)
        print(
            f"\n  {name}:\n"
            f"    5023 RMS: raw={r['raw_5023_mm']:.4f} -> guarded={r['guarded_5023_mm']:.4f} (penalty {r['guard_penalty_mm']:+.4f} mm)\n"
            f"    Subjects w/ flips: {r['subjects_with_flips']}/{r['subjects_total']} | unique tri-subj flips={r['total_unique_flip_tri_subjects']}\n"
            f"    By ref: {r['flips_by_ref']}\n"
            f"    By region (unique tri): {r['flips_by_region_unique_tri']}\n"
            f"    Pullback energy: {r['pullback_energy_split']['normal_energy_pct']:.1f}% normal / {r['pullback_energy_split']['tangent_energy_pct']:.1f}% tangent\n"
            f"    lips_philtrum bias: raw={r['lips_philtrum_signed_bias_mm']['raw']:+.4f} mm -> guarded={r['lips_philtrum_signed_bias_mm']['guarded']:+.4f} mm",
            flush=True,
        )
        if r["top_15_flipping_triangles"]:
            print(f"    Top 5 flipping tris: {r['top_15_flipping_triangles'][:5]}", flush=True)

    # Also verify exact baseline reference flip counts for X_b0, s1_v12, tmpl
    ref_sanity = {
        "b0_vs_tmpl": int(sum((tri_normals_dot(X_b0[i], tmpl, faces) <= 1e-8).sum() for i in range(n))),
        "b0_vs_s1": int(sum((tri_normals_dot(X_b0[i], s1_v12[i], faces) <= 1e-8).sum() for i in range(n))),
        "s1_vs_tmpl": int(sum((tri_normals_dot(s1_v12[i], tmpl, faces) <= 1e-8).sum() for i in range(n))),
        "v15_safe_vs_all": [
            int(sum((tri_normals_dot(oof_v15[i], tmpl, faces) <= 1e-8).sum() for i in range(n))),
            int(sum((tri_normals_dot(oof_v15[i], s1_v12[i], faces) <= 1e-8).sum() for i in range(n))),
            int(sum((tri_normals_dot(oof_v15[i], X_b0[i], faces) <= 1e-8).sum() for i in range(n))),
        ],
    }

    out_json = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "ref_sanity": ref_sanity,
        "models": reports,
    }
    (OUT_DIR / "d1_flip_forensics.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n[Step 1 Complete] Saved raw_v16_oof.npz & d1_flip_forensics.json in {out_json['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
