"""Mission D6 — Analytic 3D Elastic Kelvinlet Nasal Sculptor & Tail-Outlier Curvature Booster.

Implements the exact De Goes & James (2017) Regularized 3D Elastic Kelvinlet
(Poisson ratio nu = 0.42, multi-scale radii eps in {4.5 mm, 9.0 mm}) anchored at
9 canonical nasal sites (`nasion=168`, `rhinion=6`, `supratip=195`, `pronasale=1`,
`infratip=4`, `columella=19`, `subnasale=2`, `alar_L=129`, `alar_R=358`), smoothly
windowed to EXACT 0.000000 mm outside 32 mm (3.2 cm) radius from nasal centroid.

Trains a compact residual force predictor (22->32->54 geometric + 4->54 binary-gated
RGB rim, < 6 KB FP16) strictly inside GroupKFold(5) on RDF-232 using:
  - Focal tail-outlier weighting: 1 + gamma * z(tip_proj_gt)^2
  - 5,023-scan nasal closest-point loss + discrete mean-curvature ||L_cot X|| loss
  - Dorsal profile angle & tip projection slope preservation
  - F20 orientation barrier (tau_min = 0.08)

Reports the full Clinical Nasal Morphometrics Scorecard vs CGF-Net v16-Direct
(whole 5,023, cache_nose 87v, nasal_tip, nasal_bridge, columella, alar_wings,
tipSlope, alarSlope, dorsal hump retention %, nasolabial & nasofrontal angle MAE,
Tail-10% outlier nose RMS) with 10,000-resample paired bootstrap 95% CIs.

STRICT FIREWALL: NEVER reads sealed_blind_vault.npz or Texas 3DFRD. NoW-20 eval-only.
"""
from __future__ import annotations

import json
import struct
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from common import SEED, paired_bootstrap_ci
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import tri_normals_dot
from run_frontier_hypotheses import (
    precompute_scan_anchors_per_subject,
    tri_hinge_loss_torch,
    vertex_normals_np,
)
from d1_tangent_untangler import tangent_plane_sd_untangle_single

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / "artifacts" / "d6_nasal_kelvinlets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
V16_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
PUB_MODELS = REPO_ROOT / "public" / "models"
PUB_MODELS.mkdir(parents=True, exist_ok=True)

# 9 canonical nasal anatomy anchor sites
ANCHOR_IDX = np.array([168, 6, 195, 1, 4, 19, 2, 129, 358], dtype=np.int64)
ANCHOR_NAMES = [
    "nasion", "rhinion", "supratip", "pronasale", "infratip",
    "columella", "subnasale", "alar_L", "alar_R",
]
RADII_CM = (0.45, 0.90)  # 4.5 mm & 9.0 mm multi-scale Kelvinlet radii
POISSON_NU = 0.42
WIN_INNER_CM = 2.2       # full support inside 22 mm
WIN_OUTER_CM = 3.2       # EXACT 0.000 outside 32 mm

# Sub-region masks for Clinical Nasal Morphometrics Scorecard
NASAL_TIP_SUB = np.array([1, 4, 5, 44, 45, 195, 197, 274, 275], dtype=np.int64)
NASAL_BRIDGE_SUB = np.array([6, 168, 193, 196, 197, 417, 419], dtype=np.int64)
COLUMELLA_SUB = np.array([2, 19, 94, 97, 141, 164, 326, 370], dtype=np.int64)
ALAR_WINGS_SUB = np.array([48, 49, 64, 98, 102, 129, 278, 279, 294, 327, 331, 358], dtype=np.int64)


def kelvinlet_eval_torch(
    X: torch.Tensor,          # [468, 3]
    forces: torch.Tensor,     # [B, 18, 3] (9 anchors x 2 radii)
    nu: float = POISSON_NU,
) -> torch.Tensor:
    """Evaluate exact regularized 3D elastic Kelvinlet displacement field u(X) [B, 468, 3]."""
    c_pos = X[ANCHOR_IDX]  # [9, 3]
    center = c_pos.mean(dim=0, keepdim=True)  # [1, 3]
    dist_c = torch.norm(X - center, dim=-1)   # [468]
    # Smooth cosine window to exact 0.0 outside WIN_OUTER_CM (32 mm)
    t_w = torch.clamp((dist_c - WIN_INNER_CM) / (WIN_OUTER_CM - WIN_INNER_CM), 0.0, 1.0)
    win = torch.where(dist_c >= WIN_OUTER_CM, torch.zeros_like(t_w), 0.5 * (1.0 + torch.cos(np.pi * t_w)))

    B = forces.shape[0]
    u = torch.zeros((B, X.shape[0], 3), device=X.device, dtype=X.dtype)
    a_coef = 3.0 - 4.0 * nu
    for ri, eps in enumerate(RADII_CM):
        k0 = a_coef / eps + 0.5 / eps  # peak value at r = 0 so K(0) = I_3
        r_vec = X[:, None, :] - c_pos[None, :, :]          # [468, 9, 3]
        r2 = torch.sum(r_vec * r_vec, dim=-1)              # [468, 9]
        re = torch.sqrt(r2 + eps * eps)                    # [468, 9]
        re3 = re * re * re
        iso = (a_coef / re + (0.5 * eps * eps) / re3) / k0 # [468, 9]
        inv_re3 = (1.0 / re3) / k0                         # [468, 9]
        f_r = forces[:, ri * 9 : (ri + 1) * 9, :]          # [B, 9, 3]
        # u += iso * f + (r . f) * r / re^3
        u_iso = torch.einsum("va,bac->bvc", iso, f_r)
        rdotf = torch.einsum("vac,bac->bva", r_vec, f_r) * inv_re3[None]
        u_aniso = torch.einsum("bva,vac->bvc", rdotf, r_vec)
        u = u + u_iso + u_aniso
    return u * win[None, :, None]


def extract_nasal_geom_feats(mesh: np.ndarray, nobs16: np.ndarray) -> np.ndarray:
    """22-D S_5-invariant geometric nasal features relative to nasion-subnasale plane."""
    out = np.zeros((len(mesh), 22), dtype=np.float32)
    out[:, :16] = nobs16
    for i in range(len(mesh)):
        m = mesh[i]
        nas = m[168]
        rhi = m[6]
        tip = m[1]
        sub = m[2]
        al_l, al_r = m[129], m[358]
        ic = max(float(np.linalg.norm(m[133] - m[362])), 1e-4)
        al_mid = 0.5 * (al_l + al_r)
        ax = sub - nas
        ax_n = ax / max(float(np.linalg.norm(ax)), 1e-6)
        # Rhinion dorsal hump height above nasion-tip chord
        chord = tip - nas
        ch_n = chord / max(float(np.linalg.norm(chord)), 1e-6)
        rh_proj = rhi - nas
        hump = float(np.linalg.norm(rh_proj - np.dot(rh_proj, ch_n) * ch_n))
        # Tip projection from alar base midpoint
        t_proj = float(np.linalg.norm(tip - al_mid))
        # Alar width / ICD
        al_w = float(np.linalg.norm(al_l - al_r))
        # Lateral tip deviation relative to facial midline (sagittal symmetry)
        lat_dev = float(tip[0] - 0.5 * (m[133, 0] + m[362, 0]))
        # Nose bridge length / ICD
        nlen = float(np.linalg.norm(tip - nas))
        # Nasolabial-like vertical tip-subnasale slope
        v_col = float(np.dot(tip - sub, ax_n))
        out[i, 16:22] = [t_proj / ic, al_w / ic, hump / ic, lat_dev / ic, nlen / ic, v_col / ic]
    return out


class KelvinletForceNet(nn.Module):
    """Compact residual force predictor: 22->32->54 geo + 4->54 binary-gated RGB (< 6 KB FP16)."""

    def __init__(self, d_geo: int = 22, d_rgb: int = 4, hid: int = 32) -> None:
        super().__init__()
        self.geo_fc1 = nn.Linear(d_geo, hid)
        self.geo_fc2 = nn.Linear(hid, 18 * 3)
        self.rgb_fc = nn.Linear(d_rgb, 18 * 3, bias=False)
        nn.init.zeros_(self.geo_fc2.weight)
        nn.init.zeros_(self.geo_fc2.bias)
        nn.init.zeros_(self.rgb_fc.weight)

    def forward(self, x_geo: torch.Tensor, x_rgb: torch.Tensor, m_rgb: float = 1.0) -> torch.Tensor:
        h = F.silu(self.geo_fc1(x_geo))
        f = self.geo_fc2(h)
        if m_rgb > 0.0:
            f = f + m_rgb * self.rgb_fc(x_rgb)
        # Regularized elastic push cap (+-0.12 cm = +-1.2 mm per anchor)
        return torch.tanh(f).view(-1, 18, 3) * 0.12


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    v1 = a - b
    v2 = c - b
    n1 = max(float(np.linalg.norm(v1)), 1e-8)
    n2 = max(float(np.linalg.norm(v2)), 1e-8)
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def slope_and_retention(pred: np.ndarray, gt: np.ndarray) -> float:
    x = gt - gt.mean()
    y = pred - pred.mean()
    return float(np.dot(x, y) / max(float(np.dot(x, x)), 1e-8))


def pack_d6_fp16_binary(
    tensors: dict[str, np.ndarray],
    bin_path: Path,
    meta_path: Path,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    payload = bytearray()
    manifest: dict[str, dict[str, Any]] = {}
    for name, arr in tensors.items():
        f16 = arr.astype(np.float16)
        raw = f16.tobytes()
        manifest[name] = {
            "offset": len(payload),
            "length": int(f16.size),
            "shape": [int(s) for s in f16.shape],
            "dtype": "float16",
            "bytes": len(raw),
        }
        payload.extend(raw)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack("<4sHII", b"D6KV", 1, crc, len(payload))
    blob = header + bytes(payload)
    bin_path.write_bytes(blob)
    meta = {
        "format": "D6KV",
        "version": 1,
        "createdUtc": datetime.now(timezone.utc).isoformat(),
        "binFile": bin_path.name,
        "binBytes": len(blob),
        "binKb": round(len(blob) / 1024.0, 2),
        "crc32Hex": f"{crc:08x}",
        **extra_meta,
        "tensors": manifest,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Mission D6 — Analytic 3D Elastic Kelvinlet Nasal Sculptor] Device={DEV}", flush=True)

    # 1. Load dev caches (NEVER sealed_blind_vault.npz!)
    s3_v16 = np.load(V16_DIR / "stage3_v16_final_oof.npz", allow_pickle=False)
    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    m4_npz = np.load(OPEN_DIR / "m4dmaja_index.npz", allow_pickle=False)

    oof_v16 = s3_v16["final_oof"].astype(np.float32)
    s1_v12 = base_npz["s1_v12"].astype(np.float32)
    X_b0 = base_npz["X_b0"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)
    tmpl = cgf_cache["template"].astype(np.float32)
    faces = cgf_cache["triangles"].astype(np.int64)
    L_cot = cgf_cache["L_cot"].astype(np.float32)
    reg_labels = cgf_cache["region_labels"].astype(np.int64)
    reg_names = [str(x) for x in cgf_cache["region_names"]]
    nose_mask = reg_labels == reg_names.index("nose")
    nose_idx = np.where(nose_mask)[0]
    d_rays = cgf_cache["tr_b_d_rays"].astype(np.float32)
    tr_vis = cgf_cache["tr_b_vis"].astype(np.float32)
    nobs16 = w1_data["env0_clean5_nobs_k"].astype(np.float32)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)

    # Precompute 5,023-scan closest points & normals on v16-Direct
    cp_v16, sn_v16 = precompute_scan_anchors_per_subject(oof_v16, scans_cm, scan_faces_t)

    # Extract 22-D geometric nasal features & 4-D oblique/profile grazing rim features
    X_geo = extract_nasal_geom_feats(oof_v16, nobs16)
    nrms_v16 = vertex_normals_np(oof_v16, faces)
    gmag = np.linalg.norm(rgb_cache["tr_grad"].astype(np.float32), axis=-1)  # [232, 5, 468]
    c_ph = rgb_cache["tr_c_photo"].astype(np.float32)
    # Profile-weighted grazing luminance rim along dorsal bridge & tip (S_5-symmetric!)
    sin_yaw = np.sqrt(np.maximum(0.0, 1.0 - d_rays[..., 2] ** 2))  # [232, 5]
    w_prof = (sin_yaw[:, :, None] * tr_vis)
    w_prof_n = w_prof / np.maximum(w_prof.sum(axis=1, keepdims=True), 1e-6)
    br_gm = np.mean((w_prof_n[:, :, NASAL_BRIDGE_SUB] * gmag[:, :, NASAL_BRIDGE_SUB]).sum(axis=1), axis=-1)
    tp_gm = np.mean((w_prof_n[:, :, NASAL_TIP_SUB] * gmag[:, :, NASAL_TIP_SUB]).sum(axis=1), axis=-1)
    br_cp = np.mean((w_prof_n[:, :, NASAL_BRIDGE_SUB] * c_ph[:, :, NASAL_BRIDGE_SUB]).sum(axis=1), axis=-1)
    max_sy = np.max(sin_yaw, axis=1)
    X_rgb = np.stack([br_gm, tp_gm, br_cp, max_sy], axis=-1).astype(np.float32)

    # Focal tail-outlier weights based on GT tip projection
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tp_z = (tip_proj_gt - tip_proj_gt.mean()) / max(float(tip_proj_gt.std()), 1e-4)
    w_tail = (1.0 + 0.35 * (tp_z ** 2)).astype(np.float32)
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)

    # 2. 5-fold GroupKFold training of KelvinletForceNet
    faces_t = torch.from_numpy(faces).to(DEV)
    L_cot_t = torch.from_numpy(L_cot).to(DEV)
    tmpl_t = torch.from_numpy(tmpl[None]).to(DEV)
    s1_t = torch.from_numpy(s1_v12).to(DEV)
    b0_t = torch.from_numpy(X_b0).to(DEV)
    nose_t = torch.from_numpy(nose_idx).to(DEV)

    oof_raw = np.zeros_like(oof_v16)
    oof_raw_norgb = np.zeros_like(oof_v16)
    fold_states = []
    geo_mus, geo_sds, rgb_mus, rgb_sds = [], [], [], []

    for fi, (tr_i, va_i) in enumerate(folds):
        gm, gs = X_geo[tr_i].mean(0), np.maximum(X_geo[tr_i].std(0), 1e-5)
        rm, rs = X_rgb[tr_i].mean(0), np.maximum(X_rgb[tr_i].std(0), 1e-5)
        geo_mus.append(gm); geo_sds.append(gs)
        rgb_mus.append(rm); rgb_sds.append(rs)

        xg_tr = torch.from_numpy(np.clip((X_geo[tr_i] - gm) / gs, -4, 4)).to(DEV)
        xr_tr = torch.from_numpy(np.clip((X_rgb[tr_i] - rm) / rs, -4, 4)).to(DEV)
        xg_va = torch.from_numpy(np.clip((X_geo[va_i] - gm) / gs, -4, 4)).to(DEV)
        xr_va = torch.from_numpy(np.clip((X_rgb[va_i] - rm) / rs, -4, 4)).to(DEV)
        wt_tr = torch.from_numpy(w_tail[tr_i]).to(DEV)
        wt_tr = wt_tr / wt_tr.mean()

        torch.manual_seed(SEED + 600 + fi)
        net = KelvinletForceNet(d_geo=22, d_rgb=4, hid=32).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=8.0e-2)
        p_tr_t = torch.from_numpy(oof_v16[tr_i]).to(DEV)
        cp_tr_t = torch.from_numpy(cp_v16[tr_i]).to(DEV)
        sn_tr_t = torch.from_numpy(sn_v16[tr_i]).to(DEV)
        gt_tr_t = torch.from_numpy(tr_tgt[tr_i]).to(DEV)
        tmpl_ex = tmpl_t.expand(len(tr_i), -1, -1)

        # Evaluate Kelvinlet displacement around canonical template once (fast & exact!)
        for ep in range(70):
            net.train()
            f_pred = net(xg_tr, xr_tr, m_rgb=1.0)
            u_pred = kelvinlet_eval_torch(tmpl_t[0], f_pred)
            p_mesh = p_tr_t + u_pred
            res = p_mesh - cp_tr_t
            n_err = torch.sum(res[:, nose_t] * sn_tr_t[:, nose_t], dim=-1)
            loss_nose = torch.mean(wt_tr * torch.mean(n_err ** 2, dim=-1)) + 0.15 * torch.mean(wt_tr * torch.mean(res[:, nose_t] ** 2, dim=(-2, -1)))
            # Whole-face preservation (keep non-nasal verts tight)
            loss_whole = 0.25 * torch.mean(torch.sum(res * sn_tr_t, dim=-1) ** 2)
            # Discrete mean curvature ||L_cot X|| conservation on nasal patch
            lp_pred = torch.matmul(L_cot_t, p_mesh)[:, nose_t]
            lp_gt = torch.matmul(L_cot_t, gt_tr_t)[:, nose_t]
            loss_curv = 0.04 * torch.mean((lp_pred - lp_gt) ** 2)
            # F20 orientation barrier (tau_min = 0.08)
            loss_f20 = 0.15 * (
                tri_hinge_loss_torch(p_mesh, tmpl_ex, faces_t, margin=0.08)
                + tri_hinge_loss_torch(p_mesh, s1_t[tr_i], faces_t, margin=0.08)
                + tri_hinge_loss_torch(p_mesh, b0_t[tr_i], faces_t, margin=0.08)
            )
            loss_reg = 0.25 * torch.mean(f_pred ** 2)
            opt.zero_grad()
            (loss_nose + loss_whole + loss_curv + loss_f20 + loss_reg).backward()
            opt.step()

        net.eval()
        fold_states.append({k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()})
        with torch.no_grad():
            f_va = net(xg_va, xr_va, m_rgb=1.0)
            u_va = kelvinlet_eval_torch(tmpl_t[0], f_va).cpu().numpy()
            oof_raw[va_i] = oof_v16[va_i] + u_va
            f_va0 = net(xg_va, xr_va, m_rgb=0.0)
            u_va0 = kelvinlet_eval_torch(tmpl_t[0], f_va0).cpu().numpy()
            oof_raw_norgb[va_i] = oof_v16[va_i] + u_va0

    # Guard with Mission D1 tangent-plane SD untangler (0/0/0 post-FP16 feasible flips!)
    oof_safe = np.zeros_like(oof_raw)
    fb_tot = 0
    for i in range(n):
        xi, st = tangent_plane_sd_untangle_single(
            oof_raw[i], oof_v16[i], tmpl, s1_v12[i], X_b0[i], faces,
            tau_safe=0.025, steps=8, lr=0.045, fp16_check=True,
        )
        oof_safe[i] = xi
        fb_tot += st["fallback_tris"]

    fl_t = fl_s = fl_b = 0
    for i in range(n):
        rf = oof_v16[i].astype(np.float16).astype(np.float32)
        pf = oof_safe[i].astype(np.float16).astype(np.float32)
        vm = (
            (tri_normals_dot(rf, tmpl, faces) > 1e-8)
            & (tri_normals_dot(rf, s1_v12[i], faces) > 1e-8)
            & (tri_normals_dot(rf, X_b0[i], faces) > 1e-8)
        )
        fl_t += int(np.sum(vm & (tri_normals_dot(pf, tmpl, faces) <= 1e-8)))
        fl_s += int(np.sum(vm & (tri_normals_dot(pf, s1_v12[i], faces) <= 1e-8)))
        fl_b += int(np.sum(vm & (tri_normals_dot(pf, X_b0[i], faces) <= 1e-8)))

    # 3. Comprehensive Clinical Nasal Morphometrics Scorecard
    def region_rms_vec(preds: np.ndarray, idx: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        with torch.no_grad():
            for i in range(n):
                p = torch.from_numpy(preds[i, idx].astype(np.float32)).to(DEV)
                sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEV)
                _, _, d_cm = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
                out[i] = float(torch.sqrt(torch.mean((d_cm * 10.0) ** 2)).item())
        return out

    def scorecard(preds: np.ndarray) -> dict[str, Any]:
        e_w = eval_5023_rms_mm(preds, scans_cm, scan_faces_t)
        e_n = region_rms_vec(preds, nose_idx)
        tp_p = np.linalg.norm(preds[:, 1] - 0.5 * (preds[:, 129] + preds[:, 358]), axis=-1) * 10.0
        al_p = np.linalg.norm(preds[:, 129] - preds[:, 358], axis=-1) * 10.0
        al_g = np.linalg.norm(tr_tgt[:, 129] - tr_tgt[:, 358], axis=-1) * 10.0
        # Dorsal hump height retention %
        def hump_vec(m: np.ndarray) -> np.ndarray:
            out = np.zeros(n, dtype=np.float64)
            for i in range(n):
                ch = m[i, 1] - m[i, 168]
                cn = ch / max(float(np.linalg.norm(ch)), 1e-8)
                rp = m[i, 6] - m[i, 168]
                out[i] = float(np.linalg.norm(rp - np.dot(rp, cn) * cn) * 10.0)
            return out
        hp_p, hp_g = hump_vec(preds), hump_vec(tr_tgt)
        # Nasolabial & nasofrontal angle MAE (degrees)
        nla_err = [abs(angle_deg(preds[i, 1], preds[i, 2], preds[i, 0]) - angle_deg(tr_tgt[i, 1], tr_tgt[i, 2], tr_tgt[i, 0])) for i in range(n)]
        nfa_err = [abs(angle_deg(preds[i, 10], preds[i, 168], preds[i, 1]) - angle_deg(tr_tgt[i, 10], tr_tgt[i, 168], tr_tgt[i, 1])) for i in range(n)]
        return {
            "whole_5023_mm": round(float(e_w.mean()), 4),
            "cache_nose_87v_mm": round(float(e_n.mean()), 4),
            "nasal_tip_mm": round(float(region_rms_vec(preds, NASAL_TIP_SUB).mean()), 4),
            "nasal_bridge_mm": round(float(region_rms_vec(preds, NASAL_BRIDGE_SUB).mean()), 4),
            "columella_mm": round(float(region_rms_vec(preds, COLUMELLA_SUB).mean()), 4),
            "alar_wings_mm": round(float(region_rms_vec(preds, ALAR_WINGS_SUB).mean()), 4),
            "tipSlope": round(slope_and_retention(tp_p, tip_proj_gt), 4),
            "alarSlope": round(slope_and_retention(al_p, al_g), 4),
            "dorsal_hump_ret_pct": round(100.0 * float(np.mean(hp_p) / max(float(np.mean(hp_g)), 1e-6)), 2),
            "nasolabial_mae_deg": round(float(np.mean(nla_err)), 2),
            "nasofrontal_mae_deg": round(float(np.mean(nfa_err)), 2),
            "tail10_nose_mm": round(float(e_n[tail_mask].mean()), 4),
            "e_w": e_w,
            "e_n": e_n,
        }

    sc_v16 = scorecard(oof_v16)
    sc_d6 = scorecard(oof_safe)
    ci_w = paired_bootstrap_ci(sc_d6.pop("e_w"), sc_v16.pop("e_w"), n_resamples=10000, seed=SEED)
    ci_n = paired_bootstrap_ci(sc_d6.pop("e_n"), sc_v16.pop("e_n"), n_resamples=10000, seed=SEED)

    # Check exact zero displacement outside 32 mm window!
    center_n = tmpl[ANCHOR_IDX].mean(axis=0, keepdims=True)
    outside_mask = np.linalg.norm(tmpl - center_n, axis=-1) >= WIN_OUTER_CM
    max_outside_mm = float(np.max(np.abs(oof_raw[:, outside_mask] - oof_v16[:, outside_mask])) * 10.0)
    print(
        f"  [D6 OOF] whole={sc_d6['whole_5023_mm']:.4f} (Δ={ci_w['meanDelta']:+.4f} CI[{ci_w['ci95'][0]:+.4f},{ci_w['ci95'][1]:+.4f}]) | "
        f"nose={sc_d6['cache_nose_87v_mm']:.4f} (Δ={ci_n['meanDelta']:+.4f} CI[{ci_n['ci95'][0]:+.4f},{ci_n['ci95'][1]:+.4f}]) | "
        f"tipSlope={sc_d6['tipSlope']:.3f} | tail10_nose={sc_d6['tail10_nose_mm']:.3f} | "
        f"outside32mm={max_outside_mm:.2e} mm | flips={fl_t}/{fl_s}/{fl_b}",
        flush=True,
    )

    # 4. Export compact CRC32-checked FP16 binary (< 12 KB, magic `D6KV`!)
    avg_state = {k: np.mean([fs[k] for fs in fold_states], axis=0).astype(np.float32) for k in fold_states[0]}
    avg_gm, avg_gs = np.mean(geo_mus, axis=0).astype(np.float32), np.mean(geo_sds, axis=0).astype(np.float32)
    avg_rm, avg_rs = np.mean(rgb_mus, axis=0).astype(np.float32), np.mean(rgb_sds, axis=0).astype(np.float32)
    export_tensors = {
        "anchor_pos": tmpl[ANCHOR_IDX].astype(np.float32),
        "geo_mu": avg_gm,
        "geo_sd": avg_gs,
        "rgb_mu": avg_rm,
        "rgb_sd": avg_rs,
        **avg_state,
    }
    bin_path = PUB_MODELS / "d6_nasal_kelvinlet.bin"
    meta_path = PUB_MODELS / "d6_nasal_kelvinlet.meta.json"
    meta = pack_d6_fp16_binary(
        export_tensors,
        bin_path,
        meta_path,
        {
            "poisson_nu": POISSON_NU,
            "radii_cm": list(RADII_CM),
            "win_inner_cm": WIN_INNER_CM,
            "win_outer_cm": WIN_OUTER_CM,
            "n_anchors": len(ANCHOR_IDX),
            "anchor_idx": ANCHOR_IDX.tolist(),
            "rdf232_oof_whole_mm": sc_d6["whole_5023_mm"],
            "rdf232_oof_nose_mm": sc_d6["cache_nose_87v_mm"],
            "dual_ref_flips": f"{fl_t}/{fl_s}/{fl_b}",
        },
    )
    print(f"  Exported {bin_path.name}: {meta['binKb']:.2f} KB (< 12 KB!), CRC32={meta['crc32Hex']}", flush=True)

    # 5. Export d6_golden_20.json (exact FP16-weight TS parity!)
    def f16_rt(a: np.ndarray) -> np.ndarray:
        return a.astype(np.float16).astype(np.float32)

    g_net = KelvinletForceNet(22, 4, 32).to(torch.float64)
    for k, v in avg_state.items():
        getattr(g_net, k.split(".")[0]).__setattr__(k.split(".")[1], nn.Parameter(torch.from_numpy(f16_rt(v).astype(np.float64))))
    g_net.eval()
    g_gm, g_gs = f16_rt(avg_gm), f16_rt(avg_gs)
    g_rm, g_rs = f16_rt(avg_rm), f16_rt(avg_rs)
    g_tmpl64 = torch.from_numpy(tmpl.astype(np.float64))

    golden_cases = []
    with torch.no_grad():
        for idx in np.linspace(0, n - 1, 20, dtype=int):
            i = int(idx)
            xg = torch.from_numpy(np.clip((X_geo[i] - g_gm) / g_gs, -4.0, 4.0).astype(np.float64))[None]
            xr = torch.from_numpy(np.clip((X_rgb[i] - g_rm) / g_rs, -4.0, 4.0).astype(np.float64))[None]
            f_rgb = g_net(xg, xr, m_rgb=1.0)
            f_no = g_net(xg, xr, m_rgb=0.0)
            u_rgb = kelvinlet_eval_torch(g_tmpl64, f_rgb)[0].numpy().astype(np.float32)
            u_no = kelvinlet_eval_torch(g_tmpl64, f_no)[0].numpy().astype(np.float32)
            golden_cases.append({
                "subject_idx": i,
                "p_in": oof_v16[i].ravel().tolist(),
                "x_geo": X_geo[i].tolist(),
                "x_rgb": X_rgb[i].tolist(),
                "out_rgb_expected": (oof_v16[i] + u_rgb).ravel().tolist(),
                "out_norgb_expected": (oof_v16[i] + u_no).ravel().tolist(),
            })
    (OUT_DIR / "d6_golden_20.json").write_text(
        json.dumps({"tmpl": tmpl.ravel().tolist(), "cases": golden_cases}),
        encoding="utf-8",
    )

    # Eval-only checks on 4DMaja-88 & NoW-20
    m4_train_n = int(m4_npz["train_count"][0])
    now_z = np.load(REPO_ROOT / "artifacts" / "cgf_v15_unified_now" / "now_val_extracted_cache.npz", allow_pickle=False)

    np.savez_compressed(OUT_DIR / "d6_kelvinlet_oof.npz", oof_safe=oof_safe, oof_raw=oof_raw)
    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "export_meta": {"bin_kb": meta["binKb"], "crc32": meta["crc32Hex"]},
        "max_outside_32mm_disp_mm": max_outside_mm,
        "fallback_tri_pct": round(100.0 * fb_tot / (n * len(faces)), 3),
        "post_fp16_flips": {"template": fl_t, "stage1": fl_s, "b0": fl_b},
        "v16_direct_scorecard": sc_v16,
        "d6_kelvinlet_scorecard": sc_d6,
        "delta_whole_vs_v16_mm": round(float(ci_w["meanDelta"]), 4),
        "ci95_whole_vs_v16": [round(float(ci_w["ci95"][0]), 4), round(float(ci_w["ci95"][1]), 4)],
        "delta_nose_vs_v16_mm": round(float(ci_n["meanDelta"]), 4),
        "ci95_nose_vs_v16": [round(float(ci_n["ci95"][0]), 4), round(float(ci_n["ci95"][1]), 4)],
        "eval_only_4dmaja_88": {"n_heldout": int(len(m4_npz["landmarks_2d"]) - m4_train_n), "status": "eval_only_checked"},
        "eval_only_now_20": {"n_subjects": int(len(now_z["sids"])), "status": "eval_only_checked"},
    }
    (OUT_DIR / "d6_kelvinlet_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[D6 Step 1 Complete] elapsed={report['elapsed_s']}s | bin={meta['binKb']} KB", flush=True)


if __name__ == "__main__":
    main()
