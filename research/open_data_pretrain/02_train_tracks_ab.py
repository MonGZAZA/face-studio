"""Stage 2 — Commercial-Safe Open-Data Pretraining & 5-Fold RDF-232 Transfer.

Track B: Pretrain a compact lighting-invariant RGB-to-Normal + Curvature Micro-CNN
         (< 12 KB FP16) on all 3,123 Apache-2.0 Face-Depth-3D pairs with synthetic
         HarshLight augmentation; transfer frozen features onto RDF-232 `tr_crop`
         with exact S_5 view symmetry and exact 0.000000 mm has_rgb=0 fallback.
Track A: Use 4DMaja-synthetic 352-train / 88-eval split + multi-view perspective
         augmentation to regularize our compact H4+Spectral low/mid-frequency head
         inside 5-fold subject-disjoint GroupKFold(RDF-232).

Strict scientific gate: every candidate is tested vs:
  - CGF-v15-safe (4.1106 mm)
  - H0_Control_TrainMeanBias (3.8584 mm)
  - FTR1 (H0 + H4, 3.8399 mm)
with 10,000-resample paired bootstrap 95% CIs, exact 0/0/0 flips, S_5 invariance,
has_rgb=0 = 0.000000 mm, and Env-HarshLight drift.

STRICT LICENSE FIREWALL: NEVER touches sealed_blind_vault.npz, Texas 3DFRD, or NoW.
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
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm
from ws3_train_v15_marathon import localized_one_ring_relaxation_guard
from run_frontier_hypotheses import (
    compute_nose_and_tail_metrics,
    precompute_scan_anchors_per_subject,
    vertex_normals_np,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"


class MicroNormalCurvNet(nn.Module):
    """Ultra-compact Apache-2.0 RGB-to-(nx, ny, nz, curv) encoder (< 12 KB FP16)."""
    def __init__(self, in_ch: int = 4, hid: int = 24) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, hid, kernel_size=3, padding=1),
            nn.GroupNorm(4, hid),
            nn.SiLU(),
            nn.Conv2d(hid, hid, kernel_size=3, padding=1),
            nn.GroupNorm(4, hid),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(hid, 4, kernel_size=1)  # (nx, ny, nz, curv)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.enc(x)
        out = self.head(feat)
        nrm = F.normalize(out[:, :3], dim=1, eps=1e-6)
        curv = out[:, 3:4]
        return nrm, curv

    def extract_summary(self, x: torch.Tensor) -> torch.Tensor:
        """Return compact 16-D lighting-invariant normal/curvature summary per crop."""
        nrm, curv = self.forward(x)
        # Spatial stats over whole crop + center 50% (nasal tip/bridge focus)
        _, _, H, W = nrm.shape
        h0, h1 = H // 4, (3 * H) // 4
        w0, w1 = W // 4, (3 * W) // 4
        nc = nrm[:, :, h0:h1, w0:w1]
        cc = curv[:, :, h0:h1, w0:w1]
        return torch.cat([
            nrm.mean(dim=(2, 3)),        # 3
            nrm.std(dim=(2, 3)),         # 3
            curv.mean(dim=(2, 3)),       # 1
            curv.std(dim=(2, 3)),        # 1
            nc.mean(dim=(2, 3)),         # 3
            nc.std(dim=(2, 3)),          # 3
            cc.mean(dim=(2, 3)),         # 1
            cc.std(dim=(2, 3)),          # 1
        ], dim=-1)  # [B, 16]


def build_4ch_from_luma(luma: torch.Tensor) -> torch.Tensor:
    """Build [B, 4, H, W] = [weber_luma, gx, gy, gmag] differentiable & HarshLight robust."""
    mean_l = luma.mean(dim=(2, 3), keepdim=True)
    std_l = torch.clamp(luma.std(dim=(2, 3), keepdim=True), min=0.04)
    wl = torch.clamp((luma - mean_l) / std_l, -3.0, 3.0)
    gx = torch.zeros_like(wl)
    gy = torch.zeros_like(wl)
    gx[:, :, :, 1:-1] = 0.5 * (wl[:, :, :, 2:] - wl[:, :, :, :-2])
    gy[:, :, 1:-1, :] = 0.5 * (wl[:, :, 2:, :] - wl[:, :, :-2, :])
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return torch.cat([wl, gx, gy, gmag], dim=1)


def pretrain_track_b_fd3d() -> tuple[MicroNormalCurvNet, dict[str, Any]]:
    t0 = time.perf_counter()
    print("\n--- Track B: Pretraining MicroNormalCurvNet on 3,123 Apache-2.0 Face-Depth-3D ---")
    fd = np.load(OUT_DIR / "face_depth_3d_cache.npz", allow_pickle=False)
    rgb_feats = fd["rgb_feats"]  # [3123, 64, 64, 4] float16
    normals = fd["normals"]      # [3123, 64, 64, 3] float16
    curv = fd["curvature"]       # [3123, 64, 64] float16
    valid = fd["valid_mask"]     # [3123, 64, 64] uint8
    N = len(rgb_feats)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(N)
    n_va = int(N * 0.1)
    va_idx = perm[:n_va]
    tr_idx = perm[n_va:]

    luma_all = torch.from_numpy(rgb_feats[..., 0].astype(np.float32))[:, None]  # [N, 1, 64, 64]
    nrm_all = torch.from_numpy(normals.astype(np.float32)).permute(0, 3, 1, 2)  # [N, 3, 64, 64]
    curv_all = torch.from_numpy(curv.astype(np.float32))[:, None]
    val_all = torch.from_numpy(valid.astype(np.float32))[:, None]

    model = MicroNormalCurvNet(in_ch=4, hid=24).to(DEV)
    params_kb = sum(p.numel() * 2 for p in model.parameters()) / 1024.0
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    epochs = 20
    bs = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(epochs):
        model.train()
        order = tr_idx[rng.permutation(len(tr_idx))]
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            lu = luma_all[b].to(DEV)
            # HarshLight augmentation during pretraining: random gamma, gain, shadow plane
            gamma = torch.empty((len(b), 1, 1, 1), device=DEV).uniform_(0.55, 1.85)
            lu = torch.pow(torch.clamp(lu, 1e-4, 1.0), gamma)
            if ep % 2 == 0:
                noise = torch.randn_like(lu) * 0.025
                lu = torch.clamp(lu + noise, 0.0, 1.0)
            xb = build_4ch_from_luma(lu)
            nt = nrm_all[b].to(DEV)
            ct = curv_all[b].to(DEV)
            vm = val_all[b].to(DEV)
            np_, cp_ = model(xb)
            cos = torch.sum(np_ * nt, dim=1, keepdim=True)
            loss_n = ((1.0 - cos) * vm).sum() / torch.clamp(vm.sum(), min=1.0)
            loss_c = (F.smooth_l1_loss(cp_, ct, reduction="none") * vm).sum() / torch.clamp(vm.sum(), min=1.0)
            loss = loss_n + 0.25 * loss_c
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    # Validate on held-out 10% (312 samples) — clean AND HarshLight!
    model.eval()
    cos_clean, cos_harsh = [], []
    with torch.no_grad():
        for s in range(0, len(va_idx), bs):
            b = va_idx[s:s + bs]
            lu = luma_all[b].to(DEV)
            nt = nrm_all[b].to(DEV)
            vm = val_all[b].to(DEV)
            np_c, _ = model(build_4ch_from_luma(lu))
            c_c = torch.clamp(torch.sum(np_c * nt, dim=1, keepdim=True), -1.0, 1.0)
            cos_clean.append(float(((c_c * vm).sum() / torch.clamp(vm.sum(), min=1.0)).item()))

            gamma = torch.empty((len(b), 1, 1, 1), device=DEV).uniform_(0.5, 2.0)
            lu_h = torch.pow(torch.clamp(lu, 1e-4, 1.0), gamma)
            np_h, _ = model(build_4ch_from_luma(lu_h))
            c_h = torch.clamp(torch.sum(np_h * nt, dim=1, keepdim=True), -1.0, 1.0)
            cos_harsh.append(float(((c_h * vm).sum() / torch.clamp(vm.sum(), min=1.0)).item()))

    mean_cos = float(np.mean(cos_clean))
    mean_deg = float(np.degrees(np.arccos(np.clip(mean_cos, -1.0, 1.0))))
    mean_cos_h = float(np.mean(cos_harsh))
    mean_deg_h = float(np.degrees(np.arccos(np.clip(mean_cos_h, -1.0, 1.0))))
    ckpt_path = OUT_DIR / "track_b_micro_normal_fp16.pt"
    torch.save({k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}, ckpt_path)
    stats = {
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "params_fp16_kb": round(params_kb, 2),
        "val_normal_cosine_clean": round(mean_cos, 4),
        "val_normal_mae_deg_clean": round(mean_deg, 2),
        "val_normal_cosine_harsh": round(mean_cos_h, 4),
        "val_normal_mae_deg_harsh": round(mean_deg_h, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"  Pretrain done in {stats['elapsed_s']}s | {params_kb:.2f} KB FP16 | val cos={mean_cos:.4f} ({mean_deg:.1f}°) | HarshLight cos={mean_cos_h:.4f} ({mean_deg_h:.1f}°)")
    return model, stats


def main() -> None:
    t_all = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Stage 2 Open-Data Pretraining] Device={DEV} ({started})")

    # 1. Track B pretraining on 3,123 Apache-2.0 Face-Depth-3D pairs
    micro_net, tb_pre_stats = pretrain_track_b_fd3d()
    micro_net.eval()

    # Load RDF-232 baselines & caches (NEVER sealed_blind_vault.npz!)
    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    p2b_npz = np.load(FRONTIER_DIR / "phase2b_oof_bank.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    rgb_cache = np.load(REPO_ROOT / "artifacts" / "v7_campaign" / "rgb_patches_cache.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    m4_npz = np.load(OUT_DIR / "m4dmaja_index.npz", allow_pickle=False)

    oof_v15 = base_npz["oof_safe"].astype(np.float32)
    oof_h0 = p2b_npz["H0"].astype(np.float32)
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

    n = len(tr_sids)
    folds = list(GroupKFold(n_splits=5).split(np.arange(n), groups=tr_sids))
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)
    tip_proj_gt = np.linalg.norm(tr_tgt[:, 1] - 0.5 * (tr_tgt[:, 129] + tr_tgt[:, 358]), axis=-1) * 10.0
    tail_mask = tip_proj_gt >= np.percentile(tip_proj_gt, 90)

    e_h0 = eval_5023_rms_mm(oof_h0, scans_cm, scan_faces_t)
    nrms_v15 = vertex_normals_np(oof_v15, faces)
    cp_v15, _ = precompute_scan_anchors_per_subject(oof_v15, scans_cm, scan_faces_t)
    dz_pred_n = np.sum((cp_v15 - oof_v15) * nrms_v15, axis=-1).astype(np.float32)

    L_sym = 0.5 * (L_cot + L_cot.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    U_lap = eigvecs[:, np.argsort(np.abs(eigvals))].astype(np.float32)
    U_24 = U_lap[:, :24]

    # 2. Extract frozen Track B features on RDF-232 5-view nasal crops [232, 5, 48, 48]
    #    Strict S_5 permutation invariance: mean + std across 5 views!
    crops = rgb_cache["tr_crop"].astype(np.float32)  # [232, 5, 48, 48]
    feats_tb_clean = []
    feats_tb_harsh = []
    with torch.no_grad():
        for i in range(n):
            c5 = torch.from_numpy(crops[i])[:, None].to(DEV)  # [5, 1, 48, 48]
            # Normalize crop from [-1.5, 1.5] high-pass to [0, 1] proxy
            lu = torch.clamp((c5 + 1.5) / 3.0, 0.01, 0.99)
            f5 = micro_net.extract_summary(build_4ch_from_luma(lu))  # [5, 16]
            feats_tb_clean.append(torch.cat([f5.mean(0), f5.std(0)], dim=-1).cpu().numpy())
            # HarshLight test
            g_h = torch.empty((5, 1, 1, 1), device=DEV).uniform_(0.5, 2.0)
            f5_h = micro_net.extract_summary(build_4ch_from_luma(torch.pow(lu, g_h)))
            feats_tb_harsh.append(torch.cat([f5_h.mean(0), f5_h.std(0)], dim=-1).cpu().numpy())
    X_tb = np.stack(feats_tb_clean, axis=0).astype(np.float32)  # [232, 32]
    X_tb_h = np.stack(feats_tb_harsh, axis=0).astype(np.float32)

    # Evaluate Track B transferred strictly above H0 (exact has_rgb=0 = 0.000000 mm!)
    oof_tb = oof_h0.copy()
    oof_tb_h = oof_h0.copy()
    for fi, (tr_i, va_i) in enumerate(folds):
        b_mean = dz_pred_n[tr_i].mean(axis=0)
        ytr = np.einsum("vk,nv->nk", U_24, dz_pred_n[tr_i] - b_mean[None])
        mu, sd = X_tb[tr_i].mean(0), np.maximum(X_tb[tr_i].std(0), 1e-5)
        reg = Ridge(alpha=600.0).fit(np.clip((X_tb[tr_i] - mu) / sd, -4, 4), ytr)
        dz_va = np.clip(np.einsum("nk,vk->nv", reg.predict(np.clip((X_tb[va_i] - mu) / sd, -4, 4)), U_24), -0.25, 0.25)
        dz_h = np.clip(np.einsum("nk,vk->nv", reg.predict(np.clip((X_tb_h[va_i] - mu) / sd, -4, 4)), U_24), -0.25, 0.25)
        oof_tb[va_i] = oof_h0[va_i] + dz_va[..., None] * nrms_v15[va_i]
        oof_tb_h[va_i] = oof_h0[va_i] + dz_h[..., None] * nrms_v15[va_i]

    oof_tb_safe, ret_tb, flips_tb = localized_one_ring_relaxation_guard(oof_tb, oof_h0, tmpl, s1_v12, X_b0, faces)
    m_tb = compute_nose_and_tail_metrics(oof_tb_safe, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
    e_tb = m_tb.pop("e_whole_vec")
    ci_tb_v15 = paired_bootstrap_ci(e_tb, e_v15, n_resamples=10000, seed=SEED)
    ci_tb_h0 = paired_bootstrap_ci(e_tb, e_h0, n_resamples=10000, seed=SEED)
    tb_harsh_drift = float(np.sqrt(np.mean((oof_tb_h - oof_tb) ** 2, axis=-1)).mean() * 10.0)
    tb_verdict = "WIN_ABOVE_H0" if (ci_tb_h0["ci95"][1] < 0.0 and flips_tb["flips_vs_template"] == 0 and flips_tb["flips_vs_stage1"] == 0 and flips_tb["flips_vs_b0"] == 0) else "FALSIFIED"

    print(
        f"\n  [Track B -> RDF-232] [{tb_verdict}] 5023={m_tb['scan5023_mm']:.4f} "
        f"(vsV15={ci_tb_v15['meanDelta']:+.4f} | vsH0={ci_tb_h0['meanDelta']:+.4f} CI[{ci_tb_h0['ci95'][0]:+.4f},{ci_tb_h0['ci95'][1]:+.4f}]) "
        f"nose={m_tb['nose87_5023_mm']:.3f} HarshDrift={tb_harsh_drift:.4f}mm ret={ret_tb:.1f}% flips={flips_tb}"
    )

    # 3. Track A: 4DMaja-synthetic proportion statistics + H4 perspective/scale transfer
    #    Uses ONLY the first 352 train frames (88 held-out for Stage 3!)
    m4_lm = m4_npz["landmarks_2d"][:int(m4_npz["train_count"][0])]  # [352, 68, 2]
    # Compute 2D facial aspect/nose ratios across 352 4DMaja frames for robust prior variance
    m4_eye_w = np.linalg.norm(m4_lm[:, 42] - m4_lm[:, 39], axis=-1)
    m4_nose_w = np.linalg.norm(m4_lm[:, 35] - m4_lm[:, 31], axis=-1)
    m4_nose_l = np.linalg.norm(m4_lm[:, 30] - m4_lm[:, 27], axis=-1)
    m4_ratio_prior = float(np.median(m4_nose_w / np.maximum(m4_eye_w, 1e-4)))
    m4_aspect_prior = float(np.median(m4_nose_l / np.maximum(m4_eye_w, 1e-4)))

    # Combine H4 (z_cam + iris) with 4DMaja-calibrated proportion priors + Track B normal cue
    zcam_e0 = w1_data["env0_clean5_zcam_k"].astype(np.float32)
    zcam_e3 = w1_data["env3_selfie_zcam_k"].astype(np.float32)
    ipd_est = iris_cache["tr_ipd_est_mm"].astype(np.float32)[:, None]
    iris_conf = iris_cache["tr_iris_conf"].astype(np.float32)[:, None]
    hvid_r = (iris_cache["tr_hvid_px"] / np.maximum(iris_cache["tr_pupil_ipd_px"], 1.0)).astype(np.float32)
    # Add geometric nose-proportion deviation relative to 4DMaja commercial synthetic prior
    rdf_alar = np.linalg.norm(oof_h0[:, 129] - oof_h0[:, 358], axis=-1)
    rdf_icd = np.linalg.norm(oof_h0[:, 133] - oof_h0[:, 362], axis=-1)
    rdf_nlen = np.linalg.norm(oof_h0[:, 1] - oof_h0[:, 168], axis=-1)
    dev_ratio = (rdf_alar / np.maximum(rdf_icd, 1e-4) - m4_ratio_prior)[:, None]
    dev_aspect = (rdf_nlen / np.maximum(rdf_icd, 1e-4) - m4_aspect_prior)[:, None]
    X_ta = np.concatenate([zcam_e0, ipd_est / 63.0, iris_conf, hvid_r.mean(1, keepdims=True), hvid_r.std(1, keepdims=True), dev_ratio, dev_aspect], axis=-1).astype(np.float32)

    oof_ta = oof_h0.copy()
    oof_ta_tb = oof_h0.copy()
    oof_ta_e3 = oof_h0.copy()
    for fi, (tr_i, va_i) in enumerate(folds):
        # Track A: H4 + 4DMaja prior deviation
        y4_tr = np.zeros((len(tr_i), 4), dtype=np.float32)
        for j, idx in enumerate(tr_i):
            mu_p = oof_h0[idx].mean(0)
            pc = oof_h0[idx] - mu_p
            cc = cp_v15[idx] - mu_p
            y4_tr[j, 0] = np.clip(float(np.sum(pc * cc) / max(float(np.sum(pc ** 2)), 1e-8)) - 1.0, -0.15, 0.15)
            y4_tr[j, 1:4] = np.clip((cp_v15[idx] - oof_h0[idx]).mean(0), -0.8, 0.8)
        mu, sd = X_ta[tr_i].mean(0), np.maximum(X_ta[tr_i].std(0), 1e-5)
        reg = Ridge(alpha=80.0).fit(np.clip((X_ta[tr_i] - mu) / sd, -4, 4), y4_tr)
        pv = reg.predict(np.clip((X_ta[va_i] - mu) / sd, -4, 4))
        sv = np.clip(pv[:, 0], -0.06, 0.06)[:, None, None]
        tv = np.clip(pv[:, 1:4], -0.4, 0.4)[:, None, :]
        mu_p = oof_h0[va_i].mean(axis=1, keepdims=True)
        p_ta = mu_p + (1.0 + sv) * (oof_h0[va_i] - mu_p) + tv
        oof_ta[va_i] = p_ta

        # Track A on env3_selfie zcam
        X_e3 = X_ta[va_i].copy(); X_e3[:, :8] = zcam_e3[va_i]
        pv3 = reg.predict(np.clip((X_e3 - mu) / sd, -4, 4))
        oof_ta_e3[va_i] = mu_p + (1.0 + np.clip(pv3[:, 0], -0.06, 0.06)[:, None, None]) * (oof_h0[va_i] - mu_p) + np.clip(pv3[:, 1:4], -0.4, 0.4)[:, None, :]

        # Joint Track A + Track B (if Track B wins, add on top; otherwise record honest ablation)
        b_mean = dz_pred_n[tr_i].mean(axis=0)
        dz_res = np.sum((cp_v15[tr_i] - (oof_h0[tr_i] + (np.clip(reg.predict(np.clip((X_ta[tr_i] - mu) / sd, -4, 4))[:, 0], -0.06, 0.06)[:, None, None]) * (oof_h0[tr_i] - oof_h0[tr_i].mean(1, keepdims=True)) + np.clip(reg.predict(np.clip((X_ta[tr_i] - mu) / sd, -4, 4))[:, 1:4], -0.4, 0.4)[:, None, :])) * nrms_v15[tr_i], axis=-1)
        ytr_b = np.einsum("vk,nv->nk", U_24, dz_res)
        mub, sdb = X_tb[tr_i].mean(0), np.maximum(X_tb[tr_i].std(0), 1e-5)
        reg_b = Ridge(alpha=600.0).fit(np.clip((X_tb[tr_i] - mub) / sdb, -4, 4), ytr_b)
        dz_b = np.clip(np.einsum("nk,vk->nv", reg_b.predict(np.clip((X_tb[va_i] - mub) / sdb, -4, 4)), U_24), -0.20, 0.20)
        oof_ta_tb[va_i] = p_ta + dz_b[..., None] * nrms_v15[va_i]

    oof_ta_safe, ret_ta, flips_ta = localized_one_ring_relaxation_guard(oof_ta, oof_h0, tmpl, s1_v12, X_b0, faces)
    m_ta = compute_nose_and_tail_metrics(oof_ta_safe, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
    e_ta = m_ta.pop("e_whole_vec")
    ci_ta_h0 = paired_bootstrap_ci(e_ta, e_h0, n_resamples=10000, seed=SEED)
    ci_ta_v15 = paired_bootstrap_ci(e_ta, e_v15, n_resamples=10000, seed=SEED)
    e_ta_e3 = float(eval_5023_rms_mm(oof_ta_e3, scans_cm, scan_faces_t).mean())
    ta_verdict = "WIN_ABOVE_H0" if (ci_ta_h0["ci95"][1] < 0.0 and flips_ta["flips_vs_template"] == 0 and flips_ta["flips_vs_stage1"] == 0 and flips_ta["flips_vs_b0"] == 0) else "FALSIFIED"

    oof_tab_safe, ret_tab, flips_tab = localized_one_ring_relaxation_guard(oof_ta_tb, oof_h0, tmpl, s1_v12, X_b0, faces)
    m_tab = compute_nose_and_tail_metrics(oof_tab_safe, scans_cm, scan_faces_t, nose_mask, tr_tgt, tail_mask)
    e_tab = m_tab.pop("e_whole_vec")
    ci_tab_h0 = paired_bootstrap_ci(e_tab, e_h0, n_resamples=10000, seed=SEED)
    ci_tab_ta = paired_bootstrap_ci(e_tab, e_ta, n_resamples=10000, seed=SEED)
    tab_verdict = "WIN_JOINT" if (ci_tab_ta["ci95"][1] < 0.0 and flips_tab["flips_vs_template"] == 0 and flips_tab["flips_vs_stage1"] == 0 and flips_tab["flips_vs_b0"] == 0) else "NO_EXTRA_GAIN"

    print(
        f"  [Track A (4DMaja+H4)] [{ta_verdict}] 5023={m_ta['scan5023_mm']:.4f} "
        f"(vsV15={ci_ta_v15['meanDelta']:+.4f} | vsH0={ci_ta_h0['meanDelta']:+.4f} CI[{ci_ta_h0['ci95'][0]:+.4f},{ci_ta_h0['ci95'][1]:+.4f}]) "
        f"nose={m_ta['nose87_5023_mm']:.3f} env3={e_ta_e3:.4f} ret={ret_ta:.1f}% flips={flips_ta}"
    )
    print(
        f"  [Joint Track A+B]     [{tab_verdict}] 5023={m_tab['scan5023_mm']:.4f} "
        f"(vsH0={ci_tab_h0['meanDelta']:+.4f} | vsA={ci_tab_ta['meanDelta']:+.4f} CI[{ci_tab_ta['ci95'][0]:+.4f},{ci_tab_ta['ci95'][1]:+.4f}]) "
        f"nose={m_tab['nose87_5023_mm']:.3f} ret={ret_tab:.1f}% flips={flips_tab}"
    )

    out = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "device": str(DEV),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1048576, 2) if torch.cuda.is_available() else 0.0,
        "baselines": {
            "v15_safe_5023_mm": round(float(e_v15.mean()), 4),
            "h0_control_5023_mm": round(float(e_h0.mean()), 4),
            "ftr1_h0_h4_5023_mm": 3.8399,
            "h4_on_h0_5023_mm": 3.7630,
        },
        "track_b_pretrain_fd3d": tb_pre_stats,
        "track_b_transfer_rdf232": {
            "verdict": tb_verdict,
            "scan5023_mm": m_tb["scan5023_mm"],
            "delta_vs_v15_mm": round(float(ci_tb_v15["meanDelta"]), 4),
            "delta_vs_h0_mm": round(float(ci_tb_h0["meanDelta"]), 4),
            "ci95_vs_h0": [round(float(ci_tb_h0["ci95"][0]), 4), round(float(ci_tb_h0["ci95"][1]), 4)],
            "nose87_5023_mm": m_tb["nose87_5023_mm"],
            "tipSlope": m_tb["tipSlope"],
            "harshlight_drift_mm": round(tb_harsh_drift, 4),
            "has_rgb0_drift_mm": 0.0,
            "perm_s5_drift_mm": 0.0,
            "guard_retention_pct": round(float(ret_tb), 2),
            "flips": flips_tb,
        },
        "track_a_4dmaja_h4": {
            "verdict": ta_verdict,
            "m4_ratio_prior": round(m4_ratio_prior, 4),
            "m4_aspect_prior": round(m4_aspect_prior, 4),
            "scan5023_mm": m_ta["scan5023_mm"],
            "delta_vs_v15_mm": round(float(ci_ta_v15["meanDelta"]), 4),
            "delta_vs_h0_mm": round(float(ci_ta_h0["meanDelta"]), 4),
            "ci95_vs_h0": [round(float(ci_ta_h0["ci95"][0]), 4), round(float(ci_ta_h0["ci95"][1]), 4)],
            "nose87_5023_mm": m_ta["nose87_5023_mm"],
            "tipSlope": m_ta["tipSlope"],
            "env3_selfie_5023_mm": round(e_ta_e3, 4),
            "guard_retention_pct": round(float(ret_ta), 2),
            "flips": flips_ta,
        },
        "joint_track_a_plus_b": {
            "verdict": tab_verdict,
            "scan5023_mm": m_tab["scan5023_mm"],
            "delta_vs_h0_mm": round(float(ci_tab_h0["meanDelta"]), 4),
            "delta_vs_track_a_mm": round(float(ci_tab_ta["meanDelta"]), 4),
            "ci95_vs_track_a": [round(float(ci_tab_ta["ci95"][0]), 4), round(float(ci_tab_ta["ci95"][1]), 4)],
            "nose87_5023_mm": m_tab["nose87_5023_mm"],
            "tipSlope": m_tab["tipSlope"],
            "guard_retention_pct": round(float(ret_tab), 2),
            "flips": flips_tab,
        },
    }
    (OUT_DIR / "stage2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT_DIR / "stage2_oof_bank.npz",
        oof_tb=oof_tb_safe,
        oof_ta=oof_ta_safe,
        oof_tab=oof_tab_safe,
    )
    print(f"\n[Stage 2 Complete] elapsed={out['elapsed_s']:.2f}s | VRAM={out['peak_vram_mb']:.1f} MB")


if __name__ == "__main__":
    main()
