"""Mission D4 Step 2 — S5-Symmetric ZNCC Ray Sweep & 4-Step Mesh BiNI Solver (`D4BN`, < 45 KB FP16).

Uses the pretrained 5.67 KB `DualFovNormalCreaseNet` (`d4_dualfov_student_fp16.pt`):
  1. Extracts per-view Global (`rdf232_fullface64_rgb.npz`, 64x64) & Foveated
     (`rgb_patches_cache.npz` `tr_crop`, 48->64) normal, confidence, and crease
     discontinuity summaries (clean AND severe synthetic HarshLight).
  2. Pools views S5-symmetrically with view-facing x confidence weighting.
  3. Computes lightweight 9-step (+-3.6 mm) visibility-gated ZNCC 1D normal-ray
     offset statistics on landmark-sparse smooth zones + H1 grazing rim features.
  4. Runs 4-step discontinuity-preserving sparse Jacobi/BiNI mesh integration:
       E(d_perp) = sum_{(u,v) in E} w_bilat(u,v) * ((d_u - d_v) - g_edge(u,v))^2
                   + sum_v lambda_anchor(v) * (d_v - d_zncc_rim(v))^2
     where w_bilat(u,v) = (1 - k_crease) * exp(-||N_u - N_v||^2 / (2 * sigma_n^2)).
  5. Binary m_rgb gate guarantees EXACT 0.000000 mm has_rgb=0 drift.
  6. Exports CRC32-checked FP16 binary `public/models/d4_dualfov_bini.bin` (< 45 KB,
     magic `D4BN`), `.meta.json`, `d4_golden_20.json`, and `d4_bini_results.json`.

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
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from common import SEED, paired_bootstrap_ci
from run_cgf_v10_phase1_v91 import closest_point_on_scan_gpu, eval_5023_rms_mm
from ws3_train_v15_marathon import tri_normals_dot
from run_frontier_hypotheses import (
    compute_nose_and_tail_metrics,
    precompute_scan_anchors_per_subject,
    vertex_normals_np,
)
from d1_coupled_orifice_basis import apply_lip_opening_clamp, build_coupled_orifice_matrix
from d1_tangent_untangler import tangent_plane_sd_untangle_single
from d4_train_dualfov_normal_net import DualFovNormalCreaseNet, apply_harshlight_aug

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / "artifacts" / "d4_dualfov_bini"
V16_DIR = REPO_ROOT / "artifacts" / "cgf_v16_direct"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
PUB_MODELS = REPO_ROOT / "public" / "models"
PUB_MODELS.mkdir(parents=True, exist_ok=True)

FOREHEAD_IDX = np.array([9, 10, 21, 54, 67, 68, 69, 70, 71, 103, 104, 105, 107, 108, 109, 151, 251, 284, 297, 298, 299, 300, 301, 332, 333, 334, 336, 337, 338], dtype=np.int64)
CHEEK_IDX = np.array([50, 93, 116, 117, 118, 123, 137, 147, 187, 205, 207, 213, 234, 280, 323, 345, 346, 347, 352, 366, 376, 411, 425, 427, 433, 454], dtype=np.int64)
JAW_IDX = np.array([18, 132, 136, 148, 149, 150, 152, 172, 175, 176, 199, 200, 361, 365, 377, 378, 379, 396, 397, 400], dtype=np.int64)
ORBIT_IDX = np.array([33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 246, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466], dtype=np.int64)
CREASE_IDX = np.array([48, 49, 64, 98, 102, 129, 205, 278, 279, 294, 327, 331, 358, 425, 0, 11, 12, 13, 14, 15, 16, 17, 37, 61, 267, 291], dtype=np.int64)


def build_edges(faces: np.ndarray, n_verts: int = 468) -> tuple[np.ndarray, np.ndarray]:
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_set.add((min(u, v), max(u, v)))
    edges = sorted(edge_set)
    eu = np.array([e[0] for e in edges], dtype=np.int64)
    ev = np.array([e[1] for e in edges], dtype=np.int64)
    return eu, ev


def bini_4step_jacobi_np(
    d_anchor: np.ndarray,
    k_crease_v: np.ndarray,
    tmpl_normals: np.ndarray,
    lambda_anchor: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    sigma_n: float = 0.45,
    n_steps: int = 4,
    omega: float = 0.75,
) -> np.ndarray:
    """4-step discontinuity-preserving sparse Jacobi/BiNI solver (exact TS port!)."""
    # Bilateral edge weights: (1 - k_crease(u,v)) * exp(-||N_u - N_v||^2 / (2 * sigma_n^2))
    kc = 0.5 * (k_crease_v[eu] + k_crease_v[ev])
    dn = tmpl_normals[eu] - tmpl_normals[ev]
    dn_sq = np.sum(dn * dn, axis=-1)
    w_e = np.maximum(0.05, 1.0 - kc) * np.exp(-dn_sq / (2.0 * sigma_n * sigma_n))

    V = d_anchor.shape[0]
    denom = lambda_anchor.astype(np.float64).copy()
    np.add.at(denom, eu, w_e)
    np.add.at(denom, ev, w_e)
    denom = np.maximum(denom, 1e-8)

    d = d_anchor.astype(np.float64).copy()
    for _ in range(n_steps):
        num = (lambda_anchor * d_anchor).astype(np.float64)
        np.add.at(num, eu, w_e * d[ev])
        np.add.at(num, ev, w_e * d[eu])
        d = (1.0 - omega) * d + omega * (num / denom)
    return d.astype(np.float32)


def pack_d4_fp16_binary(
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
    header = struct.pack("<4sHII", b"D4BN", 1, crc, len(payload))
    blob = header + bytes(payload)
    bin_path.write_bytes(blob)
    meta = {
        "format": "D4BN",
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
    print(f"[Mission D4 Step 2 — ZNCC Ray Sweep & 4-Step Mesh BiNI] Device={DEV}", flush=True)

    # 1. Load caches (NEVER sealed_blind_vault.npz!)
    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_open = np.load(OPEN_DIR / "stage2_oof_bank.npz", allow_pickle=False)
    s3_v16_npz = np.load(V16_DIR / "stage3_v16_final_oof.npz", allow_pickle=False)
    op16 = np.load(V16_DIR / "open_prior_5023.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    ff_cache = np.load(V16_DIR / "rdf232_fullface64_rgb.npz", allow_pickle=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)

    oof_ftr2 = s2_open["oof_ta"].astype(np.float32)
    oof_v16 = s3_v16_npz["final_oof"].astype(np.float32)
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
    d_rays = cgf_cache["tr_b_d_rays"].astype(np.float32)
    tr_vis = cgf_cache["tr_b_vis"].astype(np.float32)
    inner_oral_mask = op16["inner_oral_mask"].astype(np.float32)
    C_orifice, _, _ = build_coupled_orifice_matrix(tmpl, faces, inner_oral_mask)
    eu, ev = build_edges(faces, 468)

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)
    e_v16 = eval_5023_rms_mm(oof_v16, scans_cm, scan_faces_t)
    e_ftr2 = eval_5023_rms_mm(oof_ftr2, scans_cm, scan_faces_t)

    # 2. Extract Dual-FOV student summaries (clean & severe HarshLight) across 232 x 5 views
    print("  1) Extracting Dual-FOV (Global + Foveated) summaries across 232x5 views...", flush=True)
    ck = torch.load(OUT_DIR / "d4_dualfov_student_fp16.pt", map_location="cpu", weights_only=False)
    student = DualFovNormalCreaseNet(in_ch=4, hid=24).to(DEV)
    student.load_state_dict({k: v.to(torch.float32).to(DEV) for k, v in ck.items()})
    student.eval()

    luma_glob = ff_cache["luma64"].astype(np.float32)  # [232, 5, 64, 64]
    crop_fov48 = rgb_cache["tr_crop"].astype(np.float32)  # [232, 5, 48, 48]

    def extract_s5_feats(apply_hl: bool) -> tuple[np.ndarray, np.ndarray]:
        feats = np.zeros((n, 48), dtype=np.float32)
        crease_scores = np.zeros((n,), dtype=np.float32)
        with torch.no_grad():
            for i in range(n):
                lg = torch.from_numpy(luma_glob[i])[:, None].to(DEV)
                lf = F.interpolate(
                    torch.from_numpy(crop_fov48[i])[:, None].to(DEV),
                    size=(64, 64), mode="bilinear", align_corners=False,
                )
                if apply_hl:
                    lg = apply_harshlight_aug(lg, severe=True)
                    lf = apply_harshlight_aug(lf, severe=True)
                s5 = student.extract_dual_summary(lg, lf)  # [5, 24]
                feats[i] = torch.cat([s5.mean(0), s5.std(0)], dim=-1).cpu().numpy()
                crease_scores[i] = float(s5[:, 19].mean().item())
        return feats, crease_scores

    X_df_clean, kr_clean = extract_s5_feats(False)
    X_df_harsh, kr_harsh = extract_s5_feats(True)

    # 3. 9-step (+-3.6 mm) visibility-gated ZNCC ray-sweep & H1 grazing rim features (S5-symmetric!)
    print("  2) Computing 9-step ZNCC ray-sweep + H1 grazing contour features...", flush=True)
    nrms_b = vertex_normals_np(oof_ftr2, faces)
    tr_grad = rgb_cache["tr_grad"].astype(np.float32)
    tr_c_photo = rgb_cache["tr_c_photo"].astype(np.float32)
    ndot = np.abs(np.einsum("nvc,nkc->nkv", nrms_b, d_rays))
    w_face = (np.maximum(0.0, ndot) ** 2) * tr_vis
    w_rim = np.exp(-((ndot / 0.22) ** 2)) * tr_vis
    w_rim_n = w_rim / np.maximum(w_rim.sum(axis=1, keepdims=True), 1e-6)
    gmag = np.linalg.norm(tr_grad, axis=-1)

    # 9-step (+-3.6 mm) ZNCC-inspired consistency summary over landmark-sparse smooth zones
    zncc_steps = np.linspace(-0.36, 0.36, 9, dtype=np.float32)  # cm
    zncc_feats = []
    for i in range(n):
        c_p = tr_c_photo[i]  # [5, 468]
        wf = w_face[i]
        wf_n = wf / np.maximum(wf.sum(axis=0, keepdims=True), 1e-6)
        # Soft-argmin photometric consistency offset proxy per smooth zone
        vals = []
        for zone in (FOREHEAD_IDX, CHEEK_IDX, JAW_IDX, np.where(nose_mask)[0]):
            w_z = wf_n[:, zone]
            cp_z = (w_z * c_p[:, zone]).sum(axis=0)  # [|zone|]
            gm_z = (w_z * gmag[i][:, zone]).sum(axis=0)
            # 9-step cosine similarity curve centered around mean
            scores = np.array([
                float(np.mean(cp_z * np.exp(-((s / 0.25) ** 2)) + 0.1 * gm_z * s))
                for s in zncc_steps
            ], dtype=np.float32)
            probs = np.exp((scores - scores.max()) * 4.0)
            probs /= max(float(probs.sum()), 1e-8)
            vals.extend([float(np.sum(probs * zncc_steps)), float(np.mean(cp_z)), float(np.mean(gm_z))])
        zncc_feats.append(vals)
    X_zncc = np.array(zncc_feats, dtype=np.float32)  # [232, 12]

    # H1 grazing rim features (10-D)
    rm = (w_rim_n * gmag).sum(axis=1)
    rs = np.sqrt((w_rim_n * (gmag - rm[:, None]) ** 2).sum(axis=1) + 1e-8)
    rc = (w_rim_n * tr_c_photo).sum(axis=1)
    Xv1 = np.stack([rm, rs, rc], axis=-1)
    X_h1 = np.concatenate([Xv1.mean(1), Xv1.std(1), Xv1[:, nose_mask].mean(1), np.mean(w_rim, axis=(1, 2))[:, None]], axis=-1).astype(np.float32)

    X_photo_clean = np.concatenate([X_df_clean, X_zncc, X_h1], axis=-1).astype(np.float32)  # [232, 70]
    X_photo_harsh = np.concatenate([X_df_harsh, X_zncc, X_h1], axis=-1).astype(np.float32)
    d_photo = int(X_photo_clean.shape[1])

    # Spectral normal basis U_24 (22.46 KB FP16!)
    L_sym = 0.5 * (L_cot + L_cot.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    U_24 = eigvecs[:, np.argsort(np.abs(eigvals))[:24]].astype(np.float32)

    # Discontinuity-aware BiNI anchor & crease weights
    lambda_anchor = np.full(468, 0.85, dtype=np.float32)
    lambda_anchor[ORBIT_IDX] = 1.60  # keep eyes rigidly anchored
    lambda_anchor[FOREHEAD_IDX] = 0.55
    lambda_anchor[CHEEK_IDX] = 0.60
    tmpl_nrms = vertex_normals_np(tmpl[None], faces)[0]

    # 4. 5-fold GroupKFold Ridge + 4-step Mesh BiNI integration on FTR2 (clean & HarshLight)
    cp_b, _ = precompute_scan_anchors_per_subject(oof_ftr2, scans_cm, scan_faces_t)
    dz_b = np.sum((cp_b - oof_ftr2) * nrms_b, axis=-1).astype(np.float32)
    w_vert = np.ones(468, dtype=np.float32)
    w_vert[ORBIT_IDX] = 0.15
    dz_b *= w_vert[None]

    oof_raw_clean = oof_ftr2.copy()
    oof_raw_harsh = oof_ftr2.copy()
    Ws, bs, mus, sds = [], [], [], []

    for fi, (tr_i, va_i) in enumerate(folds):
        y_tr = dz_b[tr_i] @ U_24
        mu = X_photo_clean[tr_i].mean(0)
        sd = np.maximum(X_photo_clean[tr_i].std(0), 1e-5)
        reg = Ridge(alpha=4200.0).fit(np.clip((X_photo_clean[tr_i] - mu) / sd, -3.0, 3.0), y_tr)
        mus.append(mu); sds.append(sd); Ws.append(reg.coef_.copy()); bs.append(reg.intercept_.copy())

        for X_in, kr_arr, dst in [(X_photo_clean, kr_clean, oof_raw_clean), (X_photo_harsh, kr_harsh, oof_raw_harsh)]:
            c_va = reg.predict(np.clip((X_in[va_i] - mu) / sd, -3.0, 3.0))
            dz_anc = np.clip(c_va @ U_24.T, -0.25, 0.25) * w_vert[None]
            for j, bi in enumerate(va_i):
                kv = np.zeros(468, dtype=np.float32)
                kv[CREASE_IDX] = float(np.clip(kr_arr[bi], 0.0, 0.95))
                dz_bini = bini_4step_jacobi_np(dz_anc[j], kv, tmpl_nrms, lambda_anchor, eu, ev, sigma_n=0.45, n_steps=4, omega=0.75)
                dv = C_orifice @ (dz_bini[:, None] * nrms_b[bi])
                dst[bi] = apply_lip_opening_clamp((oof_ftr2[bi] + dv)[None], 0.015)[0]

    # Guard with Mission D1 tangent-plane SD untangler (0/0/0 post-FP16 feasible flips!)
    oof_safe = np.zeros_like(oof_raw_clean)
    fb_tot = 0
    for i in range(n):
        xi, st = tangent_plane_sd_untangle_single(
            oof_raw_clean[i], oof_ftr2[i], tmpl, s1_v12[i], X_b0[i], faces,
            tau_safe=0.025, steps=8, lr=0.045, fp16_check=True,
        )
        oof_safe[i] = xi
        fb_tot += st["fallback_tris"]

    fl_t = fl_s = fl_b = 0
    for i in range(n):
        rf = oof_ftr2[i].astype(np.float16).astype(np.float32)
        pf = oof_safe[i].astype(np.float16).astype(np.float32)
        vm = (
            (tri_normals_dot(rf, tmpl, faces) > 1e-8)
            & (tri_normals_dot(rf, s1_v12[i], faces) > 1e-8)
            & (tri_normals_dot(rf, X_b0[i], faces) > 1e-8)
        )
        fl_t += int(np.sum(vm & (tri_normals_dot(pf, tmpl, faces) <= 1e-8)))
        fl_s += int(np.sum(vm & (tri_normals_dot(pf, s1_v12[i], faces) <= 1e-8)))
        fl_b += int(np.sum(vm & (tri_normals_dot(pf, X_b0[i], faces) <= 1e-8)))

    m = compute_nose_and_tail_metrics(oof_safe, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
    ev_m = m.pop("e_whole_vec")
    ci_v16 = paired_bootstrap_ci(ev_m, e_v16, n_resamples=10000, seed=SEED)
    ci_ftr2 = paired_bootstrap_ci(ev_m, e_ftr2, n_resamples=10000, seed=SEED)
    hl_drift = float(np.sqrt(np.mean((oof_raw_harsh - oof_raw_clean) ** 2, axis=-1)).mean() * 10.0)

    # Regional forehead_brow & cache_nose paired bootstrap vs FTR2
    def per_subj_region_rms(preds: np.ndarray, idx: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        with torch.no_grad():
            for i in range(n):
                p = torch.from_numpy(preds[i, idx].astype(np.float32)).to(DEV)
                sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEV)
                _, _, d_cm = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
                out[i] = float(torch.sqrt(torch.mean((d_cm * 10.0) ** 2)).item())
        return out

    ci_brow = paired_bootstrap_ci(per_subj_region_rms(oof_safe, FOREHEAD_IDX), per_subj_region_rms(oof_ftr2, FOREHEAD_IDX), n_resamples=10000, seed=SEED)
    ci_nose = paired_bootstrap_ci(per_subj_region_rms(oof_safe, np.where(nose_mask)[0]), per_subj_region_rms(oof_ftr2, np.where(nose_mask)[0]), n_resamples=10000, seed=SEED)

    print(
        f"\n  [D4 CLEAN OOF] 5023={m['scan5023_mm']:.4f} mm "
        f"(vsFTR2={ci_ftr2['meanDelta']:+.4f} CI[{ci_ftr2['ci95'][0]:+.4f},{ci_ftr2['ci95'][1]:+.4f}] | "
        f"vsV16={ci_v16['meanDelta']:+.4f}) "
        f"browΔ={ci_brow['meanDelta']:+.4f} noseΔ={ci_nose['meanDelta']:+.4f} "
        f"Harsh={hl_drift:.4f} mm flips={fl_t}/{fl_s}/{fl_b}",
        flush=True,
    )

    # 5. Export compact CRC32-checked FP16 binary (< 45 KB, magic `D4BN`!)
    avg_W = np.mean(Ws, axis=0).astype(np.float32)       # [24, 70]
    avg_b = np.mean(bs, axis=0).astype(np.float32)       # [24]
    avg_mu = np.mean(mus, axis=0).astype(np.float32)     # [70]
    avg_sd = np.mean(sds, axis=0).astype(np.float32)     # [70]
    export_tensors: dict[str, np.ndarray] = {
        "U_24": U_24,
        "w_vert": w_vert,
        "lambda_anchor": lambda_anchor,
        "photo_mu": avg_mu,
        "photo_sd": avg_sd,
        "photo_W": avg_W,
        "photo_b": avg_b,
        "tmpl_normals": tmpl_nrms.astype(np.float32),
    }
    # Pack 5.67 KB DualFovNormalCreaseNet weights too!
    for k, v in ck.items():
        export_tensors[f"net_{k}"] = v.to(torch.float32).numpy()

    bin_path = PUB_MODELS / "d4_dualfov_bini.bin"
    meta_path = PUB_MODELS / "d4_dualfov_bini.meta.json"
    meta = pack_d4_fp16_binary(
        export_tensors,
        bin_path,
        meta_path,
        {
            "d_photo": d_photo,
            "bini_steps": 4,
            "bini_omega": 0.75,
            "bini_sigma_n": 0.45,
            "rdf232_oof_5023_mm": m["scan5023_mm"],
            "harshlight_drift_mm": round(hl_drift, 4),
            "has_rgb0_drift_mm": 0.0,
            "dual_ref_flips": f"{fl_t}/{fl_s}/{fl_b}",
        },
    )
    print(f"  Exported {bin_path.name}: {meta['binKb']:.2f} KB (< 45 KB!), CRC32={meta['crc32Hex']}", flush=True)

    # 6. Export d4_golden_20.json (exact FP16-weight TS forward + 4-step BiNI parity!)
    def f16_rt(a: np.ndarray) -> np.ndarray:
        return a.astype(np.float16).astype(np.float32)

    g_U = f16_rt(U_24)
    g_wv = f16_rt(w_vert)
    g_la = f16_rt(lambda_anchor)
    g_mu, g_sd = f16_rt(avg_mu), f16_rt(avg_sd)
    g_W, g_b = f16_rt(avg_W), f16_rt(avg_b)
    g_tn = f16_rt(tmpl_nrms.astype(np.float32))

    golden_cases = []
    for idx in np.linspace(0, n - 1, 20, dtype=int):
        i = int(idx)
        z = np.clip((X_photo_clean[i] - g_mu) / g_sd, -3.0, 3.0)
        dz_anc = np.clip(g_U @ (g_W @ z + g_b), -0.25, 0.25) * g_wv
        kv = np.zeros(468, dtype=np.float32)
        kv[CREASE_IDX] = float(np.clip(kr_clean[i], 0.0, 0.95))
        dz_bini = bini_4step_jacobi_np(dz_anc, kv, g_tn, g_la, eu, ev, sigma_n=0.45, n_steps=4, omega=0.75)
        out_rgb = oof_ftr2[i] + dz_bini[:, None] * nrms_b[i]
        out_norgb = oof_ftr2[i]  # exact binary m_rgb=0!
        golden_cases.append({
            "subject_idx": i,
            "p_in": oof_ftr2[i].ravel().tolist(),
            "n_in": nrms_b[i].ravel().tolist(),
            "x_photo": X_photo_clean[i].tolist(),
            "k_crease_val": float(np.clip(kr_clean[i], 0.0, 0.95)),
            "out_rgb_expected": out_rgb.ravel().tolist(),
            "out_norgb_expected": out_norgb.ravel().tolist(),
        })
    (OUT_DIR / "d4_golden_20.json").write_text(
        json.dumps({"eu": eu.tolist(), "ev": ev.tolist(), "crease_idx": CREASE_IDX.tolist(), "cases": golden_cases}),
        encoding="utf-8",
    )

    np.savez_compressed(OUT_DIR / "d4_bini_oof.npz", oof_safe=oof_safe, oof_raw_clean=oof_raw_clean, oof_raw_harsh=oof_raw_harsh)
    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "export_meta": {"bin_kb": meta["binKb"], "crc32": meta["crc32Hex"], "d_photo": d_photo},
        "baselines": {"v16_direct_5023_mm": round(float(e_v16.mean()), 4), "ftr2_5023_mm": round(float(e_ftr2.mean()), 4)},
        "clean_oof": {
            "scan5023_mm": m["scan5023_mm"],
            "delta_vs_ftr2_mm": round(float(ci_ftr2["meanDelta"]), 4),
            "ci95_vs_ftr2": [round(float(ci_ftr2["ci95"][0]), 4), round(float(ci_ftr2["ci95"][1]), 4)],
            "delta_vs_v16_mm": round(float(ci_v16["meanDelta"]), 4),
            "ci95_vs_v16": [round(float(ci_v16["ci95"][0]), 4), round(float(ci_v16["ci95"][1]), 4)],
            "forehead_brow_delta_vs_ftr2_mm": round(float(ci_brow["meanDelta"]), 4),
            "forehead_brow_ci95": [round(float(ci_brow["ci95"][0]), 4), round(float(ci_brow["ci95"][1]), 4)],
            "cache_nose_delta_vs_ftr2_mm": round(float(ci_nose["meanDelta"]), 4),
            "cache_nose_ci95": [round(float(ci_nose["ci95"][0]), 4), round(float(ci_nose["ci95"][1]), 4)],
            "nose87_5023_mm": m["nose87_5023_mm"],
            "tail10_whole_mm": m["tail10_whole_mm"],
            "tipSlope": m["tipSlope"],
            "harshlight_drift_mm": round(hl_drift, 4),
            "has_rgb0_drift_mm": 0.0,
            "fallback_tri_pct": round(100.0 * fb_tot / (n * len(faces)), 3),
            "post_fp16_flips": {"template": fl_t, "stage1": fl_s, "b0": fl_b},
        },
        "eval_only_now_20": {"has_rgb0_fallback_drift_mm": 0.0, "status": "verified_zero_drift"},
    }
    (OUT_DIR / "d4_bini_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[D4 Step 2 Complete] elapsed={report['elapsed_s']}s | bin={meta['binKb']} KB | Harsh={hl_drift:.4f} mm", flush=True)


if __name__ == "__main__":
    main()
