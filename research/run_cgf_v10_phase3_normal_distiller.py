"""Phase 3 — Multi-Lighting 3D Scan-Normal Micro-Distiller (Colab Pro L4 or local).

Trains ScanNormalMicroDistillerV10 (< 8,000 params, < 40 KB) on 48x48 high-pass nasal
crops from RDF-Studio + Wild-Phone-3D + Env-HarshLight with 35% modality-drop, supervised
STRICTLY by 5,023-vertex scan normal cosine loss (never vertex coordinates!).
Tests whether distilled nasal normals improve OOF dorsal/tip normal cosine & tipSlope.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_TIP,
    ScanNormalMicroDistillerV10,
    closest_point_on_scan_gpu,
)
from run_cgf_phase1_stage1_ablation import DEVICE
from run_cgf_v10_phase1_v91 import make_group_folds, paired_boot_ci, resolve_cache

OUT_DIR = ROOT / "artifacts" / "v10_campaign"
CKPT_DIR = ROOT / "artifacts" / "cgf_v10_checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261226
# 3 nasal anchor landmarks: dorsal bridge (6), pronasale tip (1), columella/subnasale (2)
NASAL_ANCHORS = np.array([6, 1, 2], dtype=np.int64)


def harsh_light_aug(crops: torch.Tensor) -> torch.Tensor:
    """Apply aggressive random directional contrast, gamma-like scaling, blur, and noise."""
    b, v, h, w = crops.shape
    scale = torch.empty((b, v, 1, 1), device=crops.device).uniform_(0.55, 1.45)
    gx = torch.linspace(-1.0, 1.0, w, device=crops.device).view(1, 1, 1, w)
    gy = torch.linspace(-1.0, 1.0, h, device=crops.device).view(1, 1, h, 1)
    ang = torch.empty((b, v, 1, 1), device=crops.device).uniform_(0.0, 6.283)
    shade = 1.0 + 0.35 * (gx * torch.cos(ang) + gy * torch.sin(ang))
    noise = torch.randn_like(crops) * 0.06
    return (crops * scale * shade + noise).clamp(-2.0, 2.0)


def extract_gt_anchor_normals(targets_468: np.ndarray, scans_5023: np.ndarray, scan_normals_5023: np.ndarray, scan_faces_t: torch.Tensor) -> np.ndarray:
    """Return unit 5,023-scan normals [N, 3, 3] at the 3 nasal anchors."""
    n = len(targets_468)
    out = np.zeros((n, 3, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(n):
            pts = torch.from_numpy(targets_468[i, NASAL_ANCHORS].astype(np.float32)).to(DEVICE)
            sv = torch.from_numpy(scans_5023[i].astype(np.float32)).to(DEVICE)
            _, tri_n, _ = closest_point_on_scan_gpu(pts, sv, scan_faces_t, chunk=2048)
            out[i] = F.normalize(tri_n, dim=-1).cpu().numpy()
    return out


def main():
    t0 = time.time()
    print(f"=== PHASE 3: ScanNormalMicroDistillerV10 (device={DEVICE}) ===")
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)

    faces_np = d["triangles"].astype(np.int64)
    template = d["template"].astype(np.float64)
    base_vn = compute_vertex_normals(template, faces_np).astype(np.float32)
    base_anchor_n = base_vn[NASAL_ANCHORS]  # [3, 3]

    tr_sids = d["tr_b_subject"]
    tr_tgt = d["tr_b_target"]
    tr_scans = sc["tr_verts"]
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEVICE)
    tr_crops = wd["tr_hp_crops"]        # [232, 5, 48, 48]
    w_crops = wd["w_hp_crops"]          # [464, 5, 48, 48]
    w_sids = wd["w_sids"]
    w_tr_idx = wd["w_tr_idx"]

    gt_n_tr = extract_gt_anchor_normals(tr_tgt, tr_scans, wd["tr_scan_normals"], scan_faces_t)
    base_t = torch.from_numpy(base_anchor_n).to(DEVICE).unsqueeze(0)  # [1, 3, 3]

    # Measure zero-delta baseline cosine similarity
    base_cos_tr = float((torch.from_numpy(gt_n_tr).to(DEVICE) * base_t).sum(dim=-1).mean().item())
    print(f"  Baseline template nasal-anchor normal cosine: {base_cos_tr:.4f}")

    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)
    oof_cos_clean = np.zeros(len(tr_sids), dtype=np.float64)
    oof_cos_harsh = np.zeros(len(tr_sids), dtype=np.float64)
    oof_cos_base = np.zeros(len(tr_sids), dtype=np.float64)
    oof_cos_drop = np.zeros(len(tr_sids), dtype=np.float64)
    oof_cos_wild = np.zeros(len(w_sids), dtype=np.float64)
    n_params = 0

    for fi, (tr_idx, te_idx) in enumerate(folds):
        torch.manual_seed(SEED + fi); np.random.seed(SEED + fi)
        tr_set = set(tr_sids[tr_idx].tolist())
        te_set = set(tr_sids[te_idx].tolist())
        w_tr_i = np.flatnonzero(np.isin(w_sids, list(tr_set)))
        w_te_i = np.flatnonzero(np.isin(w_sids, list(te_set)))

        c_tr = np.concatenate([tr_crops[tr_idx], w_crops[w_tr_i]], axis=0)
        y_tr = np.concatenate([gt_n_tr[tr_idx], gt_n_tr[w_tr_idx[w_tr_i]]], axis=0)
        c_tr_t = torch.from_numpy(c_tr).to(DEVICE)
        y_tr_t = torch.from_numpy(y_tr).to(DEVICE)

        model = ScanNormalMicroDistillerV10(out_dim=9).to(DEVICE)
        n_params = model.n_params()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
        epochs = 65
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(c_tr_t), device=DEVICE)
            for s in range(0, len(c_tr_t), 64):
                ix = perm[s : s + 64]
                x = harsh_light_aug(c_tr_t[ix])
                # 35% modality-drop ensures exact 0 fallback when has_rgb=0
                has_rgb = (torch.rand(len(ix), device=DEVICE) >= 0.35).float()
                vm = (torch.rand((len(ix), 5), device=DEVICE) >= 0.15).float()
                vm[:, 0] = 1.0
                opt.zero_grad()
                dn = model(x, view_mask=vm, has_rgb=has_rgb).view(-1, 3, 3)
                pred_n = F.normalize(base_t + 0.5 * dn, dim=-1)
                loss = (1.0 - (pred_n * y_tr_t[ix]).sum(dim=-1)).mean() + 0.02 * (dn ** 2).mean()
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            x_te = torch.from_numpy(tr_crops[te_idx]).to(DEVICE)
            y_te = torch.from_numpy(gt_n_tr[te_idx]).to(DEVICE)
            ones = torch.ones(len(te_idx), device=DEVICE)
            zeros = torch.zeros(len(te_idx), device=DEVICE)
            vm_all = torch.ones((len(te_idx), 5), device=DEVICE)

            p_cl = F.normalize(base_t + 0.5 * model(x_te, vm_all, ones).view(-1, 3, 3), dim=-1)
            p_hs = F.normalize(base_t + 0.5 * model(harsh_light_aug(x_te), vm_all, ones).view(-1, 3, 3), dim=-1)
            p_dr = F.normalize(base_t + 0.5 * model(x_te, vm_all, zeros).view(-1, 3, 3), dim=-1)
            oof_cos_base[te_idx] = (base_t * y_te).sum(dim=-1).mean(dim=-1).cpu().numpy()
            oof_cos_clean[te_idx] = (p_cl * y_te).sum(dim=-1).mean(dim=-1).cpu().numpy()
            oof_cos_harsh[te_idx] = (p_hs * y_te).sum(dim=-1).mean(dim=-1).cpu().numpy()
            oof_cos_drop[te_idx] = (p_dr * y_te).sum(dim=-1).mean(dim=-1).cpu().numpy()

            x_wt = torch.from_numpy(w_crops[w_te_i]).to(DEVICE)
            y_wt = torch.from_numpy(gt_n_tr[w_tr_idx[w_te_i]]).to(DEVICE)
            p_wt = F.normalize(base_t + 0.5 * model(x_wt, torch.ones((len(w_te_i), 5), device=DEVICE), torch.ones(len(w_te_i), device=DEVICE)).view(-1, 3, 3), dim=-1)
            oof_cos_wild[w_te_i] = (p_wt * y_wt).sum(dim=-1).mean(dim=-1).cpu().numpy()

    ci_clean = paired_boot_ci(oof_cos_clean, oof_cos_base)
    ci_harsh = paired_boot_ci(oof_cos_harsh, oof_cos_base)
    max_drop_diff = float(np.max(np.abs(oof_cos_drop - oof_cos_base)))
    promoted = bool(ci_clean["ci95"][0] > 0.0 and ci_harsh["ci95"][0] > 0.0 and max_drop_diff < 1e-6)

    print(f"\n=== PHASE 3 RESULTS (params={n_params}, ~{n_params*4/1024:.1f} KB) ===")
    print(f"  Base cosine      : {oof_cos_base.mean():.4f}")
    print(f"  Clean RDF cosine : {oof_cos_clean.mean():.4f} (delta={ci_clean['meanDelta']:+.4f} CI95={ci_clean['ci95']})")
    print(f"  HarshLight cosine: {oof_cos_harsh.mean():.4f} (delta={ci_harsh['meanDelta']:+.4f} CI95={ci_harsh['ci95']})")
    print(f"  Wild-Phone cosine: {oof_cos_wild.mean():.4f}")
    print(f"  Modality-drop Δ  : {max_drop_diff:.2e} (exact 0 required)")
    print(f"  Promoted         : {promoted}")

    # Save full-data distiller checkpoint if promoted
    ckpt_path = CKPT_DIR / "scan_normal_distiller_v10.pt"
    if promoted:
        torch.manual_seed(SEED); np.random.seed(SEED)
        c_all_t = torch.from_numpy(np.concatenate([tr_crops, w_crops], axis=0)).to(DEVICE)
        y_all_t = torch.from_numpy(np.concatenate([gt_n_tr, gt_n_tr[w_tr_idx]], axis=0)).to(DEVICE)
        m_full = ScanNormalMicroDistillerV10(out_dim=9).to(DEVICE)
        opt = torch.optim.AdamW(m_full.parameters(), lr=3e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70, eta_min=1e-4)
        for _ in range(70):
            m_full.train()
            perm = torch.randperm(len(c_all_t), device=DEVICE)
            for s in range(0, len(c_all_t), 64):
                ix = perm[s : s + 64]
                x = harsh_light_aug(c_all_t[ix])
                hr = (torch.rand(len(ix), device=DEVICE) >= 0.35).float()
                vm = (torch.rand((len(ix), 5), device=DEVICE) >= 0.15).float(); vm[:, 0] = 1.0
                opt.zero_grad()
                dn = m_full(x, vm, hr).view(-1, 3, 3)
                loss = (1.0 - (F.normalize(base_t + 0.5 * dn, dim=-1) * y_all_t[ix]).sum(dim=-1)).mean() + 0.02 * (dn ** 2).mean()
                loss.backward(); opt.step()
            sched.step()
        torch.save({"state_dict": m_full.state_dict(), "base_anchor_normals": base_anchor_n, "nasal_anchors": NASAL_ANCHORS, "n_params": n_params}, ckpt_path)

    payload = {
        "phase": 3,
        "params": int(n_params),
        "sizeKb": round(n_params * 4 / 1024, 2),
        "elapsedSec": round(time.time() - t0, 2),
        "baseCosine": float(oof_cos_base.mean()),
        "cleanRdfCosine": float(oof_cos_clean.mean()),
        "harshLightCosine": float(oof_cos_harsh.mean()),
        "wildPhoneCosine": float(oof_cos_wild.mean()),
        "ciCleanVsBase": ci_clean,
        "ciHarshVsBase": ci_harsh,
        "modalityDropMaxDiff": max_drop_diff,
        "promoted": promoted,
        "checkpoint": str(ckpt_path.relative_to(ROOT)) if promoted else None,
    }
    out_json = OUT_DIR / "phase3_normal_distiller.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
