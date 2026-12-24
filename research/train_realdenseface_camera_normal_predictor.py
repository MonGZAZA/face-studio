"""Train a small camera-conditioned normal predictor on RealDenseFace.

This is a local-data feasibility experiment, not a Skullptor reproduction. It
uses only RGB, RGB-derived FaRL masks, and camera rotations as inputs; rendered
scan normals are targets. The official 13-subject split is scored once after
early stopping on a subject-disjoint subset of the 243 training identities.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path("research-data/skullptor-realdenseface")
OUTPUT = Path("research-data/skullptor-normal-estimator")
SIZE = 256
SEED = 20280112


class FaceViews(Dataset):
    def __init__(self, subject_dirs, augment=False):
        self.rows = [(subject_dir, view) for subject_dir in subject_dirs for view in range(5)]
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        subject_dir, view = self.rows[index]
        base = subject_dir / "neutral"
        with Image.open(base / "textured" / f"{view:02d}.png") as image:
            rgb_image = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        if self.augment:
            rgb_image = ImageEnhance.Brightness(rgb_image).enhance(random.uniform(.85, 1.15))
            rgb_image = ImageEnhance.Contrast(rgb_image).enhance(random.uniform(.85, 1.15))
            rgb_image = ImageEnhance.Color(rgb_image).enhance(random.uniform(.9, 1.1))
        rgb = np.asarray(rgb_image, dtype=np.float32) / 255.
        with Image.open(base / "masks" / f"{view:02d}.png") as image:
            mask = np.asarray(image.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST), dtype=np.float32) / 255.
        with Image.open(base / "normals" / f"{view:02d}.png") as image:
            normal_encoded = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR),
                                        dtype=np.float32) / 255.
        normal = normal_encoded * 2 - 1
        camera = np.load(base / "camera_params.npy", allow_pickle=True).item()
        mvs = camera["mvs"]
        rotation = np.asarray(mvs[view, :3, :3], dtype=np.float32)
        rot_image = np.broadcast_to(rotation.reshape(1, 1, 9), (SIZE, SIZE, 9))
        x = np.concatenate((rgb, mask[:, :, None], rot_image), axis=2)
        x_t = torch.from_numpy(x.copy()).permute(2, 0, 1)
        normal_t = torch.from_numpy(normal.copy()).permute(2, 0, 1)
        normal_t = F.normalize(normal_t, dim=0, eps=1e-8)
        mask_t = torch.from_numpy((normal_encoded.max(axis=2) > 0).astype(np.float32))[None]
        return x_t, normal_t, mask_t, subject_dir.name


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        groups = 8 if out_ch >= 8 else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.GroupNorm(groups, out_ch), nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.GroupNorm(groups, out_ch), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CameraNormalUNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.enc0 = ConvBlock(13, width)
        self.enc1 = ConvBlock(width, width * 2)
        self.enc2 = ConvBlock(width * 2, width * 4)
        self.enc3 = ConvBlock(width * 4, width * 6)
        self.pool = nn.AvgPool2d(2)
        self.dec2 = ConvBlock(width * 10, width * 4)
        self.dec1 = ConvBlock(width * 6, width * 2)
        self.dec0 = ConvBlock(width * 3, width)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat((F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), 1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), 1))
        d0 = self.dec0(torch.cat((F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0), 1))
        return F.normalize(self.out(d0), dim=1, eps=1e-8)


def subject_score(pred, target, mask):
    dot = (pred * target).sum(dim=1).clamp(-1, 1)
    angle = torch.rad2deg(torch.acos(dot))
    return float((angle * mask[:, 0]).sum().item() / mask.sum().clamp(min=1).item())


def epoch_pass(model, loader, optimizer, device, train: bool):
    model.train(train)
    loss_sum, mask_sum, angle_sum = 0., 0., 0.
    for x, target, mask, _ in loader:
        x, target, mask = x.to(device, non_blocking=True), target.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        if train:
            x[:, :3] = (x[:, :3] - .5) * random.uniform(.95, 1.05) + .5
        with torch.set_grad_enabled(train):
            pred = model(x)
            dot = (pred * target).sum(dim=1, keepdim=True).clamp(-1, 1)
            loss = (((1 - dot) + .05 * (pred - target).abs().mean(dim=1, keepdim=True)) * mask).sum() / mask.sum().clamp(min=1)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        count = mask.sum().item()
        angle = torch.rad2deg(torch.acos(dot.detach()))
        angle_sum += (angle * mask).sum().item()
        mask_sum += count
        loss_sum += loss.item() * count
    return {"loss": loss_sum / max(mask_sum, 1), "mean_angular_error_deg": angle_sum / max(mask_sum, 1)}


@torch.inference_mode()
def evaluate_subjects(model, subject_dirs, device):
    loader = DataLoader(FaceViews(subject_dirs, augment=False), batch_size=4, shuffle=False, num_workers=0)
    model.eval()
    totals = {}
    for x, target, mask, subject_names in loader:
        x, target, mask = x.to(device), target.to(device), mask.to(device)
        pred = model(x)
        dots = (pred * target).sum(dim=1).clamp(-1, 1)
        angles = torch.rad2deg(torch.acos(dots))
        for i, sid in enumerate(subject_names):
            if sid not in totals:
                totals[sid] = [0., 0., 0]
            totals[sid][0] += (angles[i] * mask[i, 0]).sum().item()
            totals[sid][1] += mask[i, 0].sum().item()
            totals[sid][2] += 1
    return {sid: {"mean_angular_error_deg": s[0] / max(s[1], 1), "valid_pixels": int(s[1]), "views": int(s[2])}
            for sid, s in totals.items()}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dirs = sorted([p for p in ROOT.glob("atrain-*") if p.is_dir()], key=lambda p: int(p.name.split("-")[-1]))
    val_dirs = sorted([p for p in ROOT.glob("zvalidation-*") if p.is_dir()], key=lambda p: int(p.name.split("-")[-1]))
    fit_dirs = [p for p in train_dirs if int(p.name.split("-")[-1]) % 5 != 0]
    early_dirs = [p for p in train_dirs if int(p.name.split("-")[-1]) % 5 == 0]
    train_loader = DataLoader(FaceViews(fit_dirs, augment=True), batch_size=4, shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda")
    early_loader = DataLoader(FaceViews(early_dirs, augment=False), batch_size=4, shuffle=False,
                              num_workers=0, pin_memory=device.type == "cuda")
    model = CameraNormalUNet(width=16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=3)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, 61):
        tr = epoch_pass(model, train_loader, optimizer, device, train=True)
        ev = epoch_pass(model, early_loader, optimizer, device, train=False)
        scheduler.step(ev["mean_angular_error_deg"])
        history.append({"epoch": epoch, "train": tr, "early_stop": ev, "lr": optimizer.param_groups[0]["lr"]})
        print(f"epoch {epoch:02d}: train {tr['mean_angular_error_deg']:.3f} deg; "
              f"early-stop {ev['mean_angular_error_deg']:.3f} deg", flush=True)
        if ev["mean_angular_error_deg"] < best - 1e-4:
            best = ev["mean_angular_error_deg"]
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), OUTPUT / "camera_normal_unet_best.pt")
        else:
            stale += 1
        if stale >= 9:
            break
    model.load_state_dict(torch.load(OUTPUT / "camera_normal_unet_best.pt", map_location=device, weights_only=True))
    internal_scores = evaluate_subjects(model, early_dirs, device)
    official_scores = evaluate_subjects(model, val_dirs, device)
    report = {"method": "small U-Net trained from scratch for camera-conditioned world-space normals",
              "not_skullptor_reproduction": True, "target": "scan-rendered normals with RGB-derived FaRL input masks",
              "input": "RGB, RGB-only FaRL mask, and flattened world-to-camera rotation matrix broadcast spatially",
              "train_subjects": len(fit_dirs), "early_stop_subjects": len(early_dirs),
              "official_validation_subjects": len(val_dirs), "best_epoch": best_epoch,
              "internal_early_stop_macro_subject_angle_deg": float(np.mean([x["mean_angular_error_deg"] for x in internal_scores.values()])),
              "official_validation_macro_subject_angle_deg": float(np.mean([x["mean_angular_error_deg"] for x in official_scores.values()])),
              "internal_per_subject": internal_scores, "official_validation_per_subject": official_scores,
              "history": history}
    (OUTPUT / "camera_normal_unet_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "internal_per_subject", "official_validation_per_subject")}, indent=2))


if __name__ == "__main__":
    main()
