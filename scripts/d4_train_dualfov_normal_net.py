"""Mission D4 Step 1 — Dual-FOV Lighting-Invariant Normal & Crease Student (`< 24 KB` FP16).

Trains a shared-stem / dual-branch depthwise-separable CNN on all 3,123 Apache-2.0
`Face-Depth-3D` RGB+Depth pairs (90/10 train/val split) under aggressive synthetic
`HarshLight` shading (directional shadow half-planes, gamma [0.45, 2.2], specular
nose highlights, gain & Gaussian noise):
  - Global Branch (64x64 full face): predicts canonical normals (nx, ny, nz) + c_glob
  - Foveated Branch (central [16:48, 16:48] -> 64x64): predicts high-acuity normals +
    c_fov + anisotropic crease discontinuity map `k_crease in (0, 1)`.

STRICT LICENSE FIREWALL: commercial-safe ONLY (Apache-2.0 Face-Depth-3D).
NEVER reads sealed_blind_vault.npz, NoW, or Texas 3DFRD.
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
import torch.nn.functional as F

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "agent1_landmarker_showdown"))
from common import SEED

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OPEN_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
OUT_DIR = REPO_ROOT / "artifacts" / "d4_dualfov_bini"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_4ch_from_luma(luma: torch.Tensor) -> torch.Tensor:
    """Build HarshLight-robust [B, 4, H, W] = [weber_luma, gx, gy, gmag]."""
    mean_l = luma.mean(dim=(2, 3), keepdim=True)
    std_l = torch.clamp(luma.std(dim=(2, 3), keepdim=True), min=0.04)
    wl = torch.clamp((luma - mean_l) / std_l, -3.0, 3.0)
    gx = torch.zeros_like(wl)
    gy = torch.zeros_like(wl)
    gx[:, :, :, 1:-1] = 0.5 * (wl[:, :, :, 2:] - wl[:, :, :, :-2])
    gy[:, :, 1:-1, :] = 0.5 * (wl[:, :, 2:, :] - wl[:, :, :-2, :])
    gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return torch.cat([wl, gx, gy, gmag], dim=1)


def apply_harshlight_aug(lu: torch.Tensor, severe: bool = True) -> torch.Tensor:
    """Directional shadow half-plane + gamma [0.45, 2.2] + specular highlight + gain/noise."""
    B, _, H, W = lu.shape
    dev = lu.device
    lo, hi = (0.45, 2.2) if severe else (0.6, 1.8)
    gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(lo, hi)
    out = torch.pow(torch.clamp(lu, 1e-4, 1.0), gamma)

    # Directional shadow half-plane (smooth sigmoid ramp across random angle)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=dev),
        torch.linspace(-1.0, 1.0, W, device=dev),
        indexing="ij",
    )
    ang = torch.empty((B, 1, 1), device=dev).uniform_(0.0, 2.0 * np.pi)
    plane = torch.cos(ang) * xx[None] + torch.sin(ang) * yy[None]
    bias = torch.empty((B, 1, 1), device=dev).uniform_(-0.35, 0.35)
    strength = torch.empty((B, 1, 1), device=dev).uniform_(0.35, 0.78)
    shadow = 1.0 - strength * torch.sigmoid(4.0 * (plane - bias))
    out = out * shadow[:, None]

    # Specular nose highlight blob near center
    spec_cx = torch.empty((B, 1, 1), device=dev).uniform_(-0.25, 0.25)
    spec_cy = torch.empty((B, 1, 1), device=dev).uniform_(-0.20, 0.20)
    spec_amp = torch.empty((B, 1, 1), device=dev).uniform_(0.0, 0.35)
    r2 = (xx[None] - spec_cx) ** 2 + (yy[None] - spec_cy) ** 2
    out = out + (spec_amp * torch.exp(-r2 / 0.04))[:, None]

    # Gain & subtle Gaussian sensor noise
    gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.80, 1.25)
    noise = torch.randn_like(out) * 0.02
    return torch.clamp(out * gain + noise, 0.0, 1.0)


class DepthwiseSepBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c_in, c_in, kernel_size=3, padding=1, groups=c_in, bias=True)
        self.pw = nn.Conv2d(c_in, c_out, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.pw(self.dw(x)))


class DualFovNormalCreaseNet(nn.Module):
    """Shared-stem / dual-branch depthwise-separable CNN (< 12 KB FP16)."""

    def __init__(self, in_ch: int = 4, hid: int = 24) -> None:
        super().__init__()
        self.stem1 = DepthwiseSepBlock(in_ch, hid)
        self.stem2 = DepthwiseSepBlock(hid, hid)
        self.glob_dw = DepthwiseSepBlock(hid, hid)
        self.glob_head = nn.Conv2d(hid, 4, kernel_size=1)   # (nx, ny, nz, c_glob_logit)
        self.fov_dw = DepthwiseSepBlock(hid, hid)
        self.fov_head = nn.Conv2d(hid, 5, kernel_size=1)    # (nx, ny, nz, c_fov_logit, k_crease_logit)

    def forward_global(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.glob_dw(self.stem2(self.stem1(x)))
        o = self.glob_head(h)
        nrm = F.normalize(o[:, :3], dim=1, eps=1e-6)
        conf = torch.sigmoid(o[:, 3:4])
        return nrm, conf

    def forward_foveated(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.fov_dw(self.stem2(self.stem1(x)))
        o = self.fov_head(h)
        nrm = F.normalize(o[:, :3], dim=1, eps=1e-6)
        conf = torch.sigmoid(o[:, 3:4])
        crease = torch.sigmoid(o[:, 4:5])
        return nrm, conf, crease

    def extract_dual_summary(
        self,
        luma_glob: torch.Tensor,
        luma_fov: torch.Tensor,
    ) -> torch.Tensor:
        """Compact 24-D S5-poolable summary per view: [global(10) + foveated(14)]."""
        ng, cg = self.forward_global(build_4ch_from_luma(luma_glob))
        nf, cf, kr = self.forward_foveated(build_4ch_from_luma(luma_fov))
        # Weighted normal means (confidence-weighted) + stds + mean crease/conf
        w_g = cg / torch.clamp(cg.sum(dim=(2, 3), keepdim=True), min=1e-4)
        ng_m = (ng * w_g).sum(dim=(2, 3))
        ng_s = ng.std(dim=(2, 3))
        cg_m = cg.mean(dim=(2, 3))
        cg_s = cg.std(dim=(2, 3))
        # Also global forehead/upper band (rows 0..24) mean nz
        w_f = cf / torch.clamp(cf.sum(dim=(2, 3), keepdim=True), min=1e-4)
        nf_m = (nf * w_f).sum(dim=(2, 3))
        nf_s = nf.std(dim=(2, 3))
        cf_m = cf.mean(dim=(2, 3))
        kr_m = kr.mean(dim=(2, 3))
        kr_hi = kr.amax(dim=(2, 3))  # peak crease sharpness
        # Forehead, cheek, chin directional stats (3 scalars)
        fore_nz = ng[:, 2:3, :24, 16:48].mean(dim=(2, 3))
        cheek_nx = ng[:, 0:1, 24:48, :20].mean(dim=(2, 3)) - ng[:, 0:1, 24:48, 44:].mean(dim=(2, 3))
        chin_ny = ng[:, 1:2, 44:, 20:44].mean(dim=(2, 3))
        return torch.cat([
            ng_m, ng_s, cg_m, cg_s,           # 8
            fore_nz, cheek_nx, chin_ny,       # 3
            nf_m, nf_s, cf_m, kr_m, kr_hi,    # 9
            ng[:, 2:3].mean(dim=(2, 3)),      # 1
            nf[:, 2:3].mean(dim=(2, 3)),      # 1
            kr.std(dim=(2, 3)),               # 1
            cf.std(dim=(2, 3)),               # 1
        ], dim=-1)  # [B, 24]


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"[Mission D4 Step 1 — Dual-FOV Normal & Crease Student] Device={DEV}", flush=True)

    fd = np.load(OPEN_DIR / "face_depth_3d_cache.npz", allow_pickle=False)
    rgb_feats = fd["rgb_feats"]   # [3123, 64, 64, 4]
    normals = fd["normals"]       # [3123, 64, 64, 3]
    curv = fd["curvature"]        # [3123, 64, 64]
    valid = fd["valid_mask"]      # [3123, 64, 64]
    N = len(rgb_feats)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(N)
    n_va = int(N * 0.1)
    va_idx = perm[:n_va]
    tr_idx = perm[n_va:]

    luma_all = torch.from_numpy(rgb_feats[..., 0].astype(np.float32))[:, None]
    nrm_all = torch.from_numpy(normals.astype(np.float32)).permute(0, 3, 1, 2)
    curv_all = torch.from_numpy(curv.astype(np.float32))[:, None]
    val_all = torch.from_numpy(valid.astype(np.float32))[:, None]

    # Crease ground-truth target: top-quantile curvature ridges in [0, 1]
    c_abs = torch.abs(curv_all)
    c_thr = torch.quantile(c_abs.reshape(N, -1), 0.78, dim=1).view(N, 1, 1, 1)
    crease_all = torch.clamp((c_abs / torch.clamp(c_thr, min=1e-3)) - 0.5, 0.0, 1.0)

    # Foveated central crop [16:48, 16:48] -> upsampled 64x64
    def crop_fov(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t[:, :, 16:48, 16:48], size=(64, 64), mode="bilinear", align_corners=False)

    model = DualFovNormalCreaseNet(in_ch=4, hid=24).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    fp16_kb = (n_params * 2) / 1024.0
    print(f"  Params={n_params} | FP16 size={fp16_kb:.2f} KB (< 24 KB!)", flush=True)
    assert fp16_kb < 24.0, f"Student exceeds 24 KB FP16 budget: {fp16_kb:.2f} KB"

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-3)
    epochs = 22
    bs = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for ep in range(epochs):
        model.train()
        order = tr_idx[rng.permutation(len(tr_idx))]
        for s in range(0, len(order), bs):
            b = order[s : s + bs]
            lu_g = apply_harshlight_aug(luma_all[b].to(DEV), severe=(ep >= 4))
            lu_f = crop_fov(apply_harshlight_aug(luma_all[b].to(DEV), severe=(ep >= 4)))
            nt_g = nrm_all[b].to(DEV)
            vm_g = val_all[b].to(DEV)
            nt_f = F.normalize(crop_fov(nt_g), dim=1, eps=1e-6)
            vm_f = (crop_fov(vm_g) > 0.5).float()
            kr_t = crop_fov(crease_all[b].to(DEV))

            ng, cg = model.forward_global(build_4ch_from_luma(lu_g))
            nf, cf, kr = model.forward_foveated(build_4ch_from_luma(lu_f))

            cos_g = torch.sum(ng * nt_g, dim=1, keepdim=True)
            cos_f = torch.sum(nf * nt_f, dim=1, keepdim=True)
            err_g = (1.0 - cos_g).detach()
            err_f = (1.0 - cos_f).detach()
            # Confidence learns exp(-2 * normal_err)
            loss_g = ((1.0 - cos_g) * vm_g).sum() / torch.clamp(vm_g.sum(), min=1.0)
            loss_cg = (F.smooth_l1_loss(cg, torch.exp(-2.0 * err_g), reduction="none") * vm_g).sum() / torch.clamp(vm_g.sum(), min=1.0)
            loss_f = ((1.0 - cos_f) * vm_f).sum() / torch.clamp(vm_f.sum(), min=1.0)
            loss_cf = (F.smooth_l1_loss(cf, torch.exp(-2.0 * err_f), reduction="none") * vm_f).sum() / torch.clamp(vm_f.sum(), min=1.0)
            loss_kr = (F.smooth_l1_loss(kr, kr_t, reduction="none") * vm_f).sum() / torch.clamp(vm_f.sum(), min=1.0)

            loss = loss_g + loss_f + 0.25 * (loss_cg + loss_cf) + 0.40 * loss_kr
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    # Validate on held-out 10% (312 pairs): clean AND severe HarshLight
    model.eval()
    g_clean, g_harsh, f_clean, f_harsh, k_mae = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(va_idx), bs):
            b = va_idx[s : s + bs]
            lu_c = luma_all[b].to(DEV)
            lu_h = apply_harshlight_aug(lu_c, severe=True)
            nt_g = nrm_all[b].to(DEV)
            vm_g = val_all[b].to(DEV)
            nt_f = F.normalize(crop_fov(nt_g), dim=1, eps=1e-6)
            vm_f = (crop_fov(vm_g) > 0.5).float()
            kr_t = crop_fov(crease_all[b].to(DEV))

            ng_c, _ = model.forward_global(build_4ch_from_luma(lu_c))
            ng_h, _ = model.forward_global(build_4ch_from_luma(lu_h))
            nf_c, _, kr_c = model.forward_foveated(build_4ch_from_luma(crop_fov(lu_c)))
            nf_h, _, _ = model.forward_foveated(build_4ch_from_luma(crop_fov(lu_h)))

            g_clean.append(float(((torch.sum(ng_c * nt_g, 1, keepdim=True) * vm_g).sum() / vm_g.sum().clamp(min=1.0)).item()))
            g_harsh.append(float(((torch.sum(ng_h * nt_g, 1, keepdim=True) * vm_g).sum() / vm_g.sum().clamp(min=1.0)).item()))
            f_clean.append(float(((torch.sum(nf_c * nt_f, 1, keepdim=True) * vm_f).sum() / vm_f.sum().clamp(min=1.0)).item()))
            f_harsh.append(float(((torch.sum(nf_h * nt_f, 1, keepdim=True) * vm_f).sum() / vm_f.sum().clamp(min=1.0)).item()))
            k_mae.append(float(((torch.abs(kr_c - kr_t) * vm_f).sum() / vm_f.sum().clamp(min=1.0)).item()))

    # Save FP16 checkpoint
    ck_fp16 = {k: v.detach().to(torch.float16).cpu() for k, v in model.state_dict().items()}
    ck_path = OUT_DIR / "d4_dualfov_student_fp16.pt"
    torch.save(ck_fp16, ck_path)

    metrics = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "device": str(DEV),
        "n_params": n_params,
        "fp16_kb": round(fp16_kb, 2),
        "val_n": int(len(va_idx)),
        "global_val_cos_clean": round(float(np.mean(g_clean)), 4),
        "global_val_cos_harsh": round(float(np.mean(g_harsh)), 4),
        "foveated_val_cos_clean": round(float(np.mean(f_clean)), 4),
        "foveated_val_cos_harsh": round(float(np.mean(f_harsh)), 4),
        "crease_val_mae": round(float(np.mean(k_mae)), 4),
        "checkpoint": str(ck_path.relative_to(REPO_ROOT)),
    }
    (OUT_DIR / "d4_student_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"\n[D4 Step 1 Complete] FP16={fp16_kb:.2f} KB | "
        f"Global cos clean={metrics['global_val_cos_clean']:.4f} / harsh={metrics['global_val_cos_harsh']:.4f} | "
        f"Fov cos clean={metrics['foveated_val_cos_clean']:.4f} / harsh={metrics['foveated_val_cos_harsh']:.4f} | "
        f"Crease MAE={metrics['crease_val_mae']:.4f} | elapsed={metrics['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
