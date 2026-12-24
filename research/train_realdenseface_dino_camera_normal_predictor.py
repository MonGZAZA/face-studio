"""Train a frozen Pixel3DMM-DINO feature decoder for camera-conditioned normals.

Only the frozen DINO image encoder is taken from the official Pixel3DMM UV
checkpoint. The normal decoder is trained from scratch on RealDenseFace scan
normal maps; held-out validation subjects do not enter decoder fitting.
"""
from __future__ import annotations

import json
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_realdenseface_camera_normal_predictor import FaceViews, ROOT, SEED


OUTPUT = Path("research-data/skullptor-normal-estimator")
CHECKPOINT = Path("research-data/dense-weights/uv.ckpt")
FEATURES = OUTPUT / "realdenseface-dino-vitb16-normal-features-fp16.npy"
SIZE = 256


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = 8 if out_channels >= 8 else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class DinoNormalDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.block16 = ConvBlock(768 + 10, 256)
        self.block32 = ConvBlock(256, 128)
        self.block64 = ConvBlock(128, 64)
        self.block128 = ConvBlock(64, 32)
        self.block256 = ConvBlock(32, 16)
        self.head = nn.Conv2d(16, 3, 1)

    def forward(self, features, aux):
        x = self.block16(torch.cat((features, aux), dim=1))
        for size, block in ((32, self.block32), (64, self.block64),
                            (128, self.block128), (256, self.block256)):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            x = block(x)
        return F.normalize(self.head(x), dim=1, eps=1e-8)


def camera_aux(x: torch.Tensor) -> torch.Tensor:
    mask = F.interpolate(x[:, 3:4], size=(16, 16), mode="bilinear", align_corners=False)
    rotations = x[:, 4:13, :1, :1].expand(-1, -1, 16, 16)
    return torch.cat((mask, rotations), dim=1)


def prepare_encoder(device: torch.device):
    repo = Path("research-data/pixel3dmm").resolve()
    os.environ["PIXEL3DMM_CODE_BASE"] = str(repo)
    os.environ["PIXEL3DMM_PREPROCESSED_DATA"] = str(Path("research-data/pixel3dmm-preprocessed").resolve())
    os.environ["PIXEL3DMM_TRACKING_OUTPUT"] = str(Path("research-data/pixel3dmm-tracking").resolve())
    sys.path.insert(0, str(repo / "src"))
    sys.path.insert(0, "research")
    from run_dense_benchmark import load_pixel_checkpoint

    warnings.filterwarnings("ignore")
    model = load_pixel_checkpoint(CHECKPOINT)
    encoder = model.net.img_encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    del model
    return encoder


def feature_cache(subject_dirs, device):
    dataset = FaceViews(subject_dirs, augment=False)
    shape = (len(dataset), 768, 16, 16)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if FEATURES.exists():
        cached = np.load(FEATURES, mmap_mode="r")
        if cached.shape != shape or cached.dtype != np.float16:
            raise ValueError(f"DINO feature cache has unexpected shape or dtype: {cached.shape}, {cached.dtype}")
        return dataset, cached

    encoder = prepare_encoder(device)
    cache = np.lib.format.open_memmap(FEATURES, mode="w+", dtype=np.float16, shape=shape)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    offset = 0
    with torch.inference_mode():
        for x, _, _, _ in loader:
            rgb = x[:, :3].to(device)
            tokens = encoder(rgb)
            if tokens.shape[1:] != (256, 768):
                raise ValueError(f"Expected DINO-B/16 256x768 patch tokens, got {tuple(tokens.shape)}")
            grid = tokens.reshape(len(tokens), 16, 16, 768).permute(0, 3, 1, 2).contiguous()
            cache[offset:offset + len(tokens)] = grid.cpu().numpy().astype(np.float16)
            offset += len(tokens)
            if offset % 200 < len(tokens) or offset == len(dataset):
                print(f"cached DINO features for {offset}/{len(dataset)} views", flush=True)
    cache.flush()
    del encoder, cache
    return dataset, np.load(FEATURES, mmap_mode="r")


class CachedViews(Dataset):
    def __init__(self, base: FaceViews, features: np.ndarray, indices: list[int]):
        self.base = base
        self.features = features
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        x, target, mask, name = self.base[index]
        feature = torch.from_numpy(np.asarray(self.features[index], dtype=np.float32).copy())
        return feature, camera_aux(x[None])[0], target, mask, name


def loss_and_angle(pred, target, mask):
    dot = (pred * target).sum(dim=1, keepdim=True).clamp(-1, 1)
    loss_map = (1 - dot) + .05 * (pred - target).abs().mean(dim=1, keepdim=True)
    loss = (loss_map * mask).sum() / mask.sum().clamp(min=1)
    angles = torch.rad2deg(torch.acos(dot.detach()))
    angle = (angles * mask).sum() / mask.sum().clamp(min=1)
    return loss, angle


def run_epoch(model, loader, optimizer, device, train: bool):
    model.train(train)
    loss_total = angle_total = mask_total = 0.
    with torch.set_grad_enabled(train):
        for features, aux, target, mask, _ in loader:
            features, aux = features.to(device), aux.to(device)
            target, mask = target.to(device), mask.to(device)
            pred = model(features, aux)
            loss, angle = loss_and_angle(pred, target, mask)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            count = float(mask.sum().item())
            loss_total += float(loss.item()) * count
            angle_total += float(angle.item()) * count
            mask_total += count
    return {"loss": loss_total / max(mask_total, 1),
            "mean_angular_error_deg": angle_total / max(mask_total, 1)}


@torch.inference_mode()
def score_subjects(model, loader, device):
    model.eval()
    totals = {}
    for features, aux, target, mask, names in loader:
        pred = model(features.to(device), aux.to(device))
        target, mask = target.to(device), mask.to(device)
        dots = (pred * target).sum(dim=1).clamp(-1, 1)
        angles = torch.rad2deg(torch.acos(dots))
        for i, name in enumerate(names):
            item = totals.setdefault(name, [0., 0.])
            item[0] += float((angles[i] * mask[i, 0]).sum().item())
            item[1] += float(mask[i, 0].sum().item())
    return {name: {"meanAngularErrorDeg": total / max(count, 1), "validPixels": int(count)}
            for name, (total, count) in totals.items()}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The frozen DINO normal experiment requires the configured CUDA environment")
    train_dirs = sorted((p for p in ROOT.glob("atrain-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    validation_dirs = sorted((p for p in ROOT.glob("zvalidation-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    all_dirs = train_dirs + validation_dirs
    dataset, features = feature_cache(all_dirs, device)
    rows_per_subject = 5
    train_subject_ids = [p.name for p in train_dirs]
    validation_subject_ids = [p.name for p in validation_dirs]
    train_indices = [i * rows_per_subject + view for i in range(len(train_dirs)) for view in range(rows_per_subject)]
    validation_offset = len(train_dirs) * rows_per_subject
    validation_indices = [validation_offset + i * rows_per_subject + view
                          for i in range(len(validation_dirs)) for view in range(rows_per_subject)]
    fit_subject_mask = [int(p.name.split("-")[-1]) % 5 != 0 for p in train_dirs]
    fit_indices, early_indices = [], []
    for i, is_fit in enumerate(fit_subject_mask):
        target = fit_indices if is_fit else early_indices
        target.extend(train_indices[i * rows_per_subject:(i + 1) * rows_per_subject])
    train_set = CachedViews(dataset, features, fit_indices)
    early_set = CachedViews(dataset, features, early_indices)
    val_set = CachedViews(dataset, features, validation_indices)
    train_loader = DataLoader(train_set, batch_size=4, shuffle=True, num_workers=0, pin_memory=True)
    early_loader = DataLoader(early_set, batch_size=4, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, num_workers=0)

    model = DinoNormalDecoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=3)
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    for epoch in range(1, 61):
        train_score = run_epoch(model, train_loader, optimizer, device, True)
        early_score = run_epoch(model, early_loader, optimizer, device, False)
        scheduler.step(early_score["mean_angular_error_deg"])
        history.append({"epoch": epoch, "train": train_score, "earlyStop": early_score,
                        "learningRate": optimizer.param_groups[0]["lr"]})
        print(f"epoch {epoch:02d}: train {train_score['mean_angular_error_deg']:.3f} deg; "
              f"early-stop {early_score['mean_angular_error_deg']:.3f} deg", flush=True)
        if early_score["mean_angular_error_deg"] < best - 1e-4:
            best, best_epoch, stale = early_score["mean_angular_error_deg"], epoch, 0
            torch.save(model.state_dict(), OUTPUT / "dino_camera_normal_decoder_best.pt")
        else:
            stale += 1
        if stale >= 9:
            break

    model.load_state_dict(torch.load(OUTPUT / "dino_camera_normal_decoder_best.pt", map_location=device, weights_only=True))
    early_scores = score_subjects(model, early_loader, device)
    validation_scores = score_subjects(model, val_loader, device)
    report = {"method": "frozen Pixel3DMM official DINO ViT-B/16 patch features plus a trained camera-conditioned normal decoder",
              "checkpoint": str(CHECKPOINT), "featureCache": str(FEATURES),
              "trainSubjects": len(fit_indices) // 5, "earlyStopSubjects": len(early_indices) // 5,
              "validationSubjects": len(validation_indices) // 5, "bestEpoch": best_epoch,
              "earlyStopMacroSubjectAngleDeg": float(np.mean([v["meanAngularErrorDeg"] for v in early_scores.values()])),
              "validationMacroSubjectAngleDeg": float(np.mean([v["meanAngularErrorDeg"] for v in validation_scores.values()])),
              "earlyStopPerSubject": early_scores, "validationPerSubject": validation_scores,
              "history": history,
              "protocol": "All five views of each subject; train fit subjects selected by ID modulo 5; early-stop subjects are disjoint; official 13-subject validation used only for final scoring.",
              "limitations": ["Normal angular error is a proxy; the decoded normals have not yet been used in mesh reconstruction.",
                              "Frozen Pixel3DMM encoder is a pretrained prior, not a released Pixel3DMM FLAME reconstruction result."]}
    (OUTPUT / "dino_camera_normal_predictor_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "earlyStopPerSubject", "validationPerSubject")}, indent=2))


if __name__ == "__main__":
    main()
