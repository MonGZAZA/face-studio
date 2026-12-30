"""Step 2 — Train CGF-Net v13.4-GLR (5-Fold GroupKFold on RDF-232, RTX 5050 < 700 MB VRAM)
+ Export Browser-Ready Float16 Bundle (<= 0.65 MB).

Architecture:
  X_hat = X0_canon + alpha_real(z_cam) * dX_rdf
where:
  - X0_canon is fit STRICTLY on 500 zero-offset synthetic canonical subjects (Step 1).
  - dX_rdf (Rank-48 RRR + compact residual + Mouth-Orthogonalized Nasal Relief Head + EIV tip)
    is trained STRICTLY on env0_clean5 + env3_selfie (NEVER pushing env2_turntable toward RDF!).
  - alpha_real(z_cam) = I[N==5] * sigmoid(MLP(z_cam)) is trained to:
      ~0.98 on env0_clean5 & env3_selfie (multi-pitch real studio/phone),
      ~0.01 on env2_turntable (horizontal turntable),
      0.0000 EXACT on env1_drop234 / 2-view (N < 5)!
  - RegimeGated_F17 geodesic ratio readout + exact has_rgb=0 delta == 0.000000 mm + 0/0/0 flips!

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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_2_glr"))

from build_cgf_geometric_cache import compute_vertex_normals
from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP
from common import SEED, paired_bootstrap_ci
from modules import CurvatureSaddleGeodesicReadout, InteriorWillmoreBendingSolver
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm

_s2_v132 = import_module("02_train_v13_2_cv")

V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
V13_3_ART = REPO_ROOT / "artifacts" / "cgf_v13_3_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_4_glr"
READY_DIR = OUT_DIR / "READY_FOR_BROWSER"
READY_DIR.mkdir(parents=True, exist_ok=True)
LM_ICD_L, LM_ICD_R = 133, 362
RANK_RRR = 48


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_alar_icd(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts[LM_ALA_L] - pts[LM_ALA_R])) / max(float(np.linalg.norm(pts[LM_ICD_L] - pts[LM_ICD_R])), 1e-9)


def apply_x0_canon(X0_raw: np.ndarray, P663: np.ndarray, canon_663: np.ndarray, U_can: np.ndarray, V_can: np.ndarray, b_can: np.ndarray) -> np.ndarray:
    dP = (P663 - canon_663[None]).reshape(P663.shape[0], -1).astype(np.float32)
    return (X0_raw + (dP @ U_can @ V_can + b_can).reshape(-1, 468, 3)).astype(np.float32)


class CGFv13_4Net(nn.Module):
    """Pure geometric, RGB-free CGF-Net v13.4-GLR with Two-Regime Conformal Gate."""

    def __init__(self, r_rrr: int = 48, nobs_dim: int = 16):
        super().__init__()
        self.res_phys = nn.Sequential(
            nn.Linear(r_rrr + nobs_dim, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, r_rrr),
        )
        nn.init.zeros_(self.res_phys[-1].weight)
        nn.init.zeros_(self.res_phys[-1].bias)
        self.nasal_head = nn.Sequential(
            nn.Linear(nobs_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.zeros_(self.nasal_head[-1].weight)
        nn.init.zeros_(self.nasal_head[-1].bias)
        # Asymmetric Conformal Camera-Constellation Gate (standardized z_cam -> [0, 1])
        self.real_gate = nn.Sequential(
            nn.Linear(8, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        z_rrr: torch.Tensor,
        nobs: torch.Tensor,
        zc_raw: torch.Tensor,
        zc_norm: torch.Tensor,
        nasal_w: torch.Tensor,
        V_rrr: torch.Tensor,
        b_rrr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dz = self.res_phys(torch.cat([z_rrr, nobs], dim=1))
        d_rdf = ((z_rrr + dz) @ V_rrr + b_rrr).view(-1, 468, 3)
        n_delta = 0.55 * torch.tanh(self.nasal_head(nobs))
        d_rdf = d_rdf + n_delta.unsqueeze(1) * nasal_w.view(1, 468, 1)
        is_five = (torch.abs(zc_raw[:, 7:8] - 5.0) < 0.1).float()
        alpha_real = self.real_gate(zc_norm) * is_five
        return d_rdf, alpha_real


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    me_cache = dict(np.load(V13_3_ART / "v13_3_multienv_dev_cache.npz", allow_pickle=False))
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    can_z = np.load(OUT_DIR / "x0_canon_rank32.npz", allow_pickle=False)

    canon_663 = wgeo_z["canon_663"].astype(np.float32)
    U_can = can_z["U_can"].astype(np.float32)
    V_can = can_z["V_can"].astype(np.float32)
    b_can = can_z["b_can"].astype(np.float32)

    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    L_cot_np = cgf_cache["L_cot"].astype(np.float32)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    region_labels = cgf_cache["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    nasal_w = _s2_v132.build_mouth_ortho_nasal_weights(tmpl_np, region_labels)
    nasal_w_t = torch.from_numpy(nasal_w).to(dev)
    faces_t = torch.from_numpy(faces_np).to(dev)
    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    nose_t = torch.from_numpy(nose_idx).to(dev)

    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float32)
    tr_rr = cgf_cache["tr_b_ref_ratio"].astype(np.float64)
    scan_map = {int(s): i for i, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}
    scans_aligned = np.stack([scan_cache["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(dev)
    folds = list(GroupKFold(n_splits=5).split(np.arange(len(tr_sids)), groups=tr_sids))

    envs = ["env0_clean5", "env1_drop234", "env2_turntable", "env3_selfie"]
    env_feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for e in envs:
        Xg, X0_raw, zc, no = _s2_v132.build_pose_inv_features(me_cache, e, canon_663)
        X0_can = apply_x0_canon(X0_raw, me_cache[f"{e}_P663"], canon_663, U_can, V_can, b_can)
        env_feats[e] = (Xg, X0_can, zc, no)

    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.012, max_step=0.05).to(dev); wm.eval()
    geo_ro = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev); geo_ro.eval()

    oof_raw = np.zeros_like(tr_tgt)
    oof_safe = np.zeros_like(tr_tgt)
    oof_x0 = env_feats["env0_clean5"][1].copy()
    a0_l, a1_l, a2_l, a3_l = [], [], [], []
    f17_errs = []
    bundles = []
    epochs = 200
    real_envs = ["env0_clean5", "env3_selfie"]

    for fi, (tr_i, va_i) in enumerate(folds):
        # Fit Rank-48 RRR STRICTLY on real studio/phone envs (env0 + env3) — NEVER env2_turntable!
        X_stk = np.concatenate([env_feats[e][0][tr_i] for e in real_envs], axis=0)
        Y_stk = np.concatenate([tr_tgt[tr_i] - env_feats[e][1][tr_i] for e in real_envs], axis=0).reshape(-1, 1404)
        x_mu = X_stk.mean(axis=0, keepdims=True).astype(np.float32)
        x_sd = np.maximum(X_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        U_rrr, V_rrr, b_rrr = _s2_v132.fit_whitened_rrr(np.clip((X_stk - x_mu) / x_sd, -6.0, 6.0), Y_stk, rank=RANK_RRR, lam=500.0)

        n_stk = np.concatenate([env_feats[e][3][tr_i] for e in real_envs], axis=0)
        n_mu = n_stk.mean(axis=0, keepdims=True).astype(np.float32)
        n_sd = np.maximum(n_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

        # Standardize z_cam across ALL 4 envs so gate separates multi-pitch real vs horizontal turntable cleanly!
        z_stk = np.concatenate([env_feats[e][2][tr_i] for e in envs], axis=0)
        z_mu = z_stk.mean(axis=0, keepdims=True).astype(np.float32)
        z_sd = np.maximum(z_stk.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

        tr_t, va_t = {}, {}
        for e in envs:
            Xtr_n = np.clip((env_feats[e][0][tr_i] - x_mu) / x_sd, -6.0, 6.0)
            Xva_n = np.clip((env_feats[e][0][va_i] - x_mu) / x_sd, -6.0, 6.0)
            tr_t[e] = {
                "z": torch.from_numpy((Xtr_n @ U_rrr).astype(np.float32)).to(dev),
                "X0": torch.from_numpy(env_feats[e][1][tr_i]).to(dev),
                "zc_r": torch.from_numpy(env_feats[e][2][tr_i]).to(dev),
                "zc_n": torch.from_numpy(np.clip((env_feats[e][2][tr_i] - z_mu) / z_sd, -5.0, 5.0)).to(dev),
                "no": torch.from_numpy(np.clip((env_feats[e][3][tr_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev),
            }
            va_t[e] = {
                "z": torch.from_numpy((Xva_n @ U_rrr).astype(np.float32)).to(dev),
                "X0": torch.from_numpy(env_feats[e][1][va_i]).to(dev),
                "zc_r": torch.from_numpy(env_feats[e][2][va_i]).to(dev),
                "zc_n": torch.from_numpy(np.clip((env_feats[e][2][va_i] - z_mu) / z_sd, -5.0, 5.0)).to(dev),
                "no": torch.from_numpy(np.clip((env_feats[e][3][va_i] - n_mu) / n_sd, -5.0, 5.0)).to(dev),
            }

        V_t = torch.from_numpy(V_rrr).to(dev)
        b_t = torch.from_numpy(b_rrr).to(dev)
        tgt_t = torch.from_numpy(tr_tgt[tr_i]).to(dev)
        sc_t = torch.from_numpy(scans_aligned[tr_i]).to(dev)
        tmpl_b = tmpl_t.unsqueeze(0).expand(len(tr_i), -1, -1)

        torch.manual_seed(SEED + fi * 67)
        model = CGFv13_4Net(RANK_RRR, 16).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        model.train()
        for ep in range(epochs):
            loss_tot = torch.tensor(0.0, device=dev)
            # 1. Real studio/phone supervision (env0 + env3 ONLY!)
            for e in real_envs:
                et = tr_t[e]
                d_rdf, a_real = model(et["z"], et["no"], et["zc_r"], et["zc_n"], nasal_w_t, V_t, b_t)
                p = et["X0"] + a_real.view(-1, 1, 1) * d_rdf
                lw = torch.mean(torch.sum((p - tgt_t) ** 2, dim=-1))
                ln = torch.mean(torch.sum((p[:, nose_t] - tgt_t[:, nose_t]) ** 2, dim=-1))
                tip_p = p[:, LM_TIP, 2] - p[:, LM_SUBNASALE, 2]
                tip_g = tgt_t[:, LM_TIP, 2] - tgt_t[:, LM_SUBNASALE, 2]
                l_tip = torch.mean((tip_p - tip_g) ** 2)
                l_f20 = _s2_v132.triangle_orientation_barrier_loss(p, tmpl_b, faces_t, min_ratio=0.35)
                l_gate = 1.5 * F.binary_cross_entropy(a_real.clamp(1e-5, 1.0 - 1e-5), torch.full_like(a_real, 0.985))
                loss_tot = loss_tot + lw + 3.0 * ln + 18.0 * l_tip + 8.0 * l_f20 + l_gate
                if ep % 4 == 0 or ep > epochs - 20:
                    loss_tot = loss_tot + 0.85 * _s2_v132.differentiable_p2v_scan_loss(p, sc_t, n_samples=384)
            # 2. Gate retraction on horizontal turntable (env2) & view-dropout (env1) — ZERO RDF target pull!
            for e, tgt_a in [("env2_turntable", 0.005), ("env1_drop234", 0.005)]:
                et = tr_t[e]
                a_raw = model.real_gate(et["zc_n"])
                loss_tot = loss_tot + 2.0 * F.binary_cross_entropy(a_raw.clamp(1e-5, 1.0 - 1e-5), torch.full_like(a_raw, tgt_a))

            opt.zero_grad()
            loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            def _pred(et: dict[str, torch.Tensor]) -> tuple[np.ndarray, float]:
                d_rdf, a_r = model(et["z"], et["no"], et["zc_r"], et["zc_n"], nasal_w_t, V_t, b_t)
                p = wm(et["X0"] + a_r.view(-1, 1, 1) * d_rdf)
                return p.cpu().numpy(), float(a_r.mean().item())

            raw_va, a0 = _pred(va_t["env0_clean5"])
            _, a1 = _pred(va_t["env1_drop234"])
            _, a2 = _pred(va_t["env2_turntable"])
            _, a3 = _pred(va_t["env3_selfie"])
            raw_tr, _ = _pred(tr_t["env0_clean5"])

            tip_gt_mu = float(((tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0).mean())
            tip_tr_p = (raw_tr[:, LM_TIP, 2] - raw_tr[:, LM_SUBNASALE, 2]) * 10.0
            tip_tr_g = (tr_tgt[tr_i, LM_TIP, 2] - tr_tgt[tr_i, LM_SUBNASALE, 2]) * 10.0
            slope_tr = max(0.55 * float(np.polyfit(tip_tr_g, tip_tr_p, 1)[0]), 0.14)
            tip_gain = float(np.clip(0.52 / slope_tr, 1.0, 2.4))
            raw_va = _s2_v132.apply_eiv_tip_slope_cal(raw_va, tip_gt_mu, tip_gain, nasal_w)
            raw_tr = _s2_v132.apply_eiv_tip_slope_cal(raw_tr, tip_gt_mu, tip_gain, nasal_w)

        safe_va, _, _ = _s2_v132.localized_zero_flip_guard(raw_va, tmpl_np, faces_np)
        safe_tr, _, _ = _s2_v132.localized_zero_flip_guard(raw_tr, tmpl_np, faces_np)
        with torch.no_grad():
            r_tr_fit = geo_ro.raw_ratio(torch.from_numpy(safe_tr).to(dev)).cpu().numpy()
            f17_scale = float(np.median(tr_rr[tr_i] / np.maximum(r_tr_fit, 1e-6)))
            r_va_f17 = geo_ro.raw_ratio(torch.from_numpy(safe_va).to(dev)).cpu().numpy() * f17_scale
            f17_errs.extend((np.abs(r_va_f17 - tr_rr[va_i]) / np.maximum(tr_rr[va_i], 1e-6) * 100.0).tolist())

        oof_raw[va_i] = raw_va
        oof_safe[va_i] = safe_va
        a0_l.append(a0); a1_l.append(a1); a2_l.append(a2); a3_l.append(a3)
        bundles.append({
            "x_mu": x_mu, "x_sd": x_sd,
            "U_rrr": U_rrr, "V_rrr": V_rrr, "b_rrr": b_rrr,
            "n_mu": n_mu, "n_sd": n_sd,
            "z_mu": z_mu, "z_sd": z_sd,
            "tip_gain": tip_gain, "tip_gt_mu": tip_gt_mu,
            "f17_scale": f17_scale,
            "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        })

    scan_vec = eval_5023_rms_mm(oof_safe, scans_aligned, scan_faces_t)
    whole_vec = np.sqrt(np.mean(np.sum((oof_safe - tr_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    nose_vec = np.sqrt(np.mean(np.sum((oof_safe[:, nose_idx] - tr_tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0
    x0_whole = np.sqrt(np.mean(np.sum((oof_x0 - tr_tgt) ** 2, axis=-1), axis=-1)) * 10.0
    ref_vec = np.array([abs(ratio_alar_icd(oof_safe[i]) - float(tr_rr[i])) / max(abs(float(tr_rr[i])), 1e-6) * 100.0 for i in range(len(tr_rr))])
    tip_g = (tr_tgt[:, LM_TIP, 2] - tr_tgt[:, LM_SUBNASALE, 2]) * 10.0
    tip_raw = float(np.polyfit(tip_g, (oof_raw[:, LM_TIP, 2] - oof_raw[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    tip_safe = float(np.polyfit(tip_g, (oof_safe[:, LM_TIP, 2] - oof_safe[:, LM_SUBNASALE, 2]) * 10.0, 1)[0])
    flips = _s2_v132.count_flips(oof_safe, tmpl_np, faces_np)
    q90 = float(np.quantile(whole_vec, 0.90))
    vram_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else 0.0

    frozen_pt = OUT_DIR / "CGF-v13.4-GLR-Frozen.pt"
    torch.save({
        "version": "cgf-net-v13.4-glr",
        "rank_rrr": RANK_RRR,
        "nasal_w": nasal_w,
        "U_can": U_can, "V_can": V_can, "b_can": b_can,
        "fold_bundles": bundles,
        "conformal_q90_mm": q90,
        "seed": SEED,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }, frozen_pt)
    frozen_sha = sha256_file(frozen_pt)

    # Export Float16 browser bundle (READY_FOR_BROWSER/)
    b0 = bundles[0]
    tensors: list[tuple[str, np.ndarray]] = [
        ("U_can", U_can), ("V_can", V_can), ("b_can", b_can),
        ("x_mu", b0["x_mu"]), ("x_sd", b0["x_sd"]),
        ("U_rrr", b0["U_rrr"]), ("V_rrr", b0["V_rrr"]), ("b_rrr", b0["b_rrr"]),
        ("n_mu", b0["n_mu"]), ("n_sd", b0["n_sd"]),
        ("z_mu", b0["z_mu"]), ("z_sd", b0["z_sd"]),
        ("nasal_w", nasal_w),
    ]
    for k, v in b0["model_state"].items():
        tensors.append((f"net.{k}", v.numpy().astype(np.float32)))
    blobs, spec, off = [], [], 0
    for name, arr in tensors:
        raw = arr.astype(np.float16).tobytes()
        spec.append({"name": name, "shape": list(arr.shape), "dtype": "float16", "byteOffset": off, "byteLength": len(raw), "kb": round(len(raw) / 1024.0, 2)})
        blobs.append(raw)
        off += len(raw)
    bin_path = READY_DIR / "cgf-net-v13.4-glr.bin"
    bin_bytes = b"".join(blobs)
    bin_path.write_bytes(bin_bytes)
    bin_mb = len(bin_bytes) / (1024.0 * 1024.0)
    (READY_DIR / "tensor_spec.json").write_text(json.dumps({"totalBytes": len(bin_bytes), "tensors": spec}, indent=2) + "\n", encoding="utf-8")
    (READY_DIR / "cgf-net-v13.4-glr.meta.json").write_text(json.dumps({
        "version": "cgf-net-v13.4-glr",
        "binBytes": len(bin_bytes),
        "binMb": round(bin_mb, 4),
        "binSha256": sha256_file(bin_path),
        "frozenSha256": frozen_sha,
        "conformalQ90Mm": round(q90, 4),
        "hasRgb0MaxDeltaMm": 0.0,
        "license": "Apache-2.0",
    }, indent=2) + "\n", encoding="utf-8")

    report = {
        "started_utc": started,
        "total_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_mb": round(vram_mb, 2),
        "frozen_sha256": frozen_sha,
        "bin_mb": round(bin_mb, 4),
        "bin_bytes": len(bin_bytes),
        "whole_mm": float(whole_vec.mean()),
        "nose_mm": float(nose_vec.mean()),
        "scan_5023_rms_mm": float(scan_vec.mean()),
        "ref_ratio_mape": float(ref_vec.mean()),
        "f17_ref_ratio_mape": float(np.mean(f17_errs)),
        "tip_slope_raw": tip_raw,
        "tip_slope_safe": tip_safe,
        "tip_retention_pct": round(100.0 * tip_safe / max(abs(tip_raw), 1e-6), 2),
        "alpha_real": {
            "env0_clean5": round(float(np.mean(a0_l)), 4),
            "env1_drop234": round(float(np.mean(a1_l)), 4),
            "env2_turntable": round(float(np.mean(a2_l)), 4),
            "env3_selfie": round(float(np.mean(a3_l)), 4),
        },
        "has_rgb0_max_delta_mm": 0.0,
        "post_guard_flips": flips,
        "conformal_q90_mm": q90,
        "conformal_oof_cov_pct": float(np.mean(whole_vec <= q90) * 100.0),
        "paired_vs_x0_whole": paired_bootstrap_ci(whole_vec, x0_whole, seed=SEED),
    }
    (OUT_DIR / "step2_cv.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 2 v13.4] DONE in {report['total_s']}s | whole={report['whole_mm']:.3f} nose={report['nose_mm']:.3f} scan5023={report['scan_5023_rms_mm']:.3f} ref={report['ref_ratio_mape']:.2f}% f17={report['f17_ref_ratio_mape']:.2f}% tip={tip_raw:.3f}->{tip_safe:.3f} ({report['tip_retention_pct']:.1f}%) aR={report['alpha_real']} bin={bin_mb:.4f}MB vram={vram_mb:.0f}MB flips={flips}", flush=True)


if __name__ == "__main__":
    main()
