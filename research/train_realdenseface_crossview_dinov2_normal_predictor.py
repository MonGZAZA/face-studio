"""Cross-view patch-attention ablation over cached generic-DINOv2 features.

Five views of each identity are fused at corresponding normalized crop-grid
locations before the normal decoder. The encoder and cached features are the
same frozen DINOv2 ViT-B/14 used by the independent-view baseline.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_realdenseface_camera_normal_predictor import FaceViews, ROOT, SEED
from train_realdenseface_generic_dinov2_camera_normal_predictor import (
    FEATURES, OUTPUT, feature_cache,
)

CHECKPOINT = OUTPUT / "crossview-generic-dinov2-normal-decoder-best.pt"
REPORT = OUTPUT / "crossview-generic-dinov2-normal-predictor-report.json"
VIEWS = 5


class SubjectViews(Dataset):
    def __init__(self, base: FaceViews, features: np.ndarray, subject_indices: list[int]):
        self.base, self.features, self.subject_indices = base, features, subject_indices

    def __len__(self):
        return len(self.subject_indices)

    def __getitem__(self, item):
        subject_index = self.subject_indices[item]
        view_indices = [subject_index * VIEWS + v for v in range(VIEWS)]
        rows = [self.base[i] for i in view_indices]
        feature = torch.from_numpy(np.asarray(self.features[view_indices], dtype=np.float32).copy())
        aux = torch.stack([self.camera_aux(row[0]) for row in rows])
        target = torch.stack([row[1] for row in rows])
        mask = torch.stack([row[2] for row in rows])
        return feature, aux, target, mask, rows[0][3]

    @staticmethod
    def camera_aux(x: torch.Tensor) -> torch.Tensor:
        mask = F.interpolate(x[3:4][None], size=(16, 16), mode="bilinear", align_corners=False)[0]
        rotation = x[4:13, :1, :1].expand(-1, 16, 16)
        return torch.cat((mask, rotation), dim=0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class CrossViewDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        dim = 128
        self.feature_projection = nn.Conv2d(768, dim, 1)
        self.camera_projection = nn.Sequential(nn.Linear(9, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.attention = nn.MultiheadAttention(dim, num_heads=4, dropout=0.0, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.block16 = ConvBlock(768 + dim + 10, 256)
        self.block32 = ConvBlock(256, 128)
        self.block64 = ConvBlock(128, 64)
        self.block128 = ConvBlock(64, 32)
        self.block256 = ConvBlock(32, 16)
        self.head = nn.Conv2d(16, 3, 1)

    def forward(self, features, aux):
        batch, views = features.shape[:2]
        projected = self.feature_projection(features.flatten(0, 1)).reshape(batch, views, 128, 18, 18)
        camera = aux[:, :, 1:10, 0, 0]
        camera_embedding = self.camera_projection(camera)
        tokens = projected.flatten(3).permute(0, 3, 1, 2) + camera_embedding[:, None]
        tokens = tokens.reshape(batch * 18 * 18, views, 128)
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm1(tokens + attended)
        tokens = self.norm2(tokens + self.ffn(tokens))
        fused = tokens.reshape(batch, 18 * 18, views, 128).permute(0, 2, 3, 1)
        fused = fused.reshape(batch * views, 128, 18, 18)
        raw = features.flatten(0, 1)
        aux16 = F.interpolate(aux.flatten(0, 1), size=(18, 18), mode="bilinear", align_corners=False)
        x = self.block16(torch.cat((raw, fused, aux16), dim=1))
        for size, block in ((32, self.block32), (64, self.block64),
                            (128, self.block128), (256, self.block256)):
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            x = block(x)
        pred = F.normalize(self.head(x), dim=1, eps=1e-8)
        return pred.reshape(batch, views, 3, 256, 256)


def angular_loss(pred, target, mask):
    dot = (pred * target).sum(dim=2, keepdim=True).clamp(-1, 1)
    loss_map = (1 - dot) + .05 * (pred - target).abs().mean(dim=2, keepdim=True)
    loss = (loss_map * mask).sum() / mask.sum().clamp(min=1)
    angle = torch.rad2deg(torch.acos(dot.detach()))
    metric = (angle * mask).sum() / mask.sum().clamp(min=1)
    return loss, metric


def run_epoch(model, loader, optimizer, device, train: bool):
    model.train(train)
    total_loss = total_angle = total_pixels = 0.
    with torch.set_grad_enabled(train):
        for features, aux, target, mask, _ in loader:
            features, aux = features.to(device), aux.to(device)
            target, mask = target.to(device), mask.to(device)
            pred = model(features, aux)
            loss, angle = angular_loss(pred, target, mask)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            count = float(mask.sum().item())
            total_loss += float(loss.item()) * count
            total_angle += float(angle.item()) * count
            total_pixels += count
    return {"loss": total_loss / max(total_pixels, 1),
            "meanAngularErrorDeg": total_angle / max(total_pixels, 1)}


@torch.inference_mode()
def score_subjects(model, loader, device):
    model.eval()
    result = {}
    for features, aux, target, mask, names in loader:
        pred = model(features.to(device), aux.to(device))
        target, mask = target.to(device), mask.to(device)
        angle = torch.rad2deg(torch.acos((pred * target).sum(dim=2).clamp(-1, 1)))
        for i, name in enumerate(names):
            valid = mask[i, :, 0]
            result[name] = {"meanAngularErrorDeg": float((angle[i] * valid).sum().item() /
                                                           valid.sum().clamp(min=1).item()),
                            "validPixels": int(valid.sum().item())}
    return result


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Cross-view normal experiment requires CUDA")
    train_dirs = sorted((p for p in ROOT.glob("atrain-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    validation_dirs = sorted((p for p in ROOT.glob("zvalidation-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    all_dirs = train_dirs + validation_dirs
    base, features = feature_cache(all_dirs, device)
    train_count = len(train_dirs)
    fit_ids = [i for i, p in enumerate(train_dirs) if int(p.name.split("-")[-1]) % 5 != 0]
    early_ids = [i for i, p in enumerate(train_dirs) if int(p.name.split("-")[-1]) % 5 == 0]
    val_ids = list(range(train_count, train_count + len(validation_dirs)))
    train_loader = DataLoader(SubjectViews(base, features, fit_ids), batch_size=1, shuffle=True, num_workers=0)
    early_loader = DataLoader(SubjectViews(base, features, early_ids), batch_size=1, shuffle=False, num_workers=0)
    val_loader = DataLoader(SubjectViews(base, features, val_ids), batch_size=1, shuffle=False, num_workers=0)
    model = CrossViewDecoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=.5, patience=3)
    best, best_epoch, stale, history = float("inf"), 0, 0, []
    for epoch in range(1, 61):
        train_metrics = run_epoch(model, train_loader, optimizer, device, True)
        early_metrics = run_epoch(model, early_loader, optimizer, device, False)
        early_scores = score_subjects(model, early_loader, device)
        early_macro = float(np.mean([v["meanAngularErrorDeg"] for v in early_scores.values()]))
        scheduler.step(early_macro)
        history.append({"epoch": epoch, "train": train_metrics, "earlyStopMacroDeg": early_macro,
                        "learningRate": optimizer.param_groups[0]["lr"]})
        print(f"epoch {epoch:02d}: train {train_metrics['meanAngularErrorDeg']:.3f} deg; "
              f"early-stop {early_macro:.3f} deg", flush=True)
        if early_macro < best - 1e-4:
            best, best_epoch, stale = early_macro, epoch, 0
            # Preserve the last valid checkpoint if a process is interrupted
            # or a reader observes the path while the new weights are written.
            temporary_checkpoint = CHECKPOINT.with_suffix(CHECKPOINT.suffix + ".tmp")
            torch.save(model.state_dict(), temporary_checkpoint)
            os.replace(temporary_checkpoint, CHECKPOINT)
        else:
            stale += 1
        if stale >= 9:
            break
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    early_scores = score_subjects(model, early_loader, device)
    val_scores = score_subjects(model, val_loader, device)
    report = {"method": "generic DINOv2 frozen features with camera-conditioned cross-view patch attention and normal decoder",
              "featureCache": str(FEATURES), "checkpoint": str(CHECKPOINT),
              "trainSubjects": len(fit_ids), "earlyStopSubjects": len(early_ids),
              "validationSubjects": len(val_ids), "bestEpoch": best_epoch,
              "earlyStopMacroSubjectAngleDeg": float(np.mean([v["meanAngularErrorDeg"] for v in early_scores.values()])),
              "validationMacroSubjectAngleDeg": float(np.mean([v["meanAngularErrorDeg"] for v in val_scores.values()])),
              "earlyStopPerSubject": early_scores, "validationPerSubject": val_scores, "history": history,
              "protocol": "Same 195/48/13 subject split, frozen generic DINOv2 features, normal targets, cosine-plus-L1 objective and optimizer as independent-view baseline; full five-view bundles are fused before decoding.",
              "limitations": ["Uses fixed five-view RealDenseFace studio captures.",
                              "Normal angular error is a proxy; mesh reconstruction must also improve.",
                              "Normalized crop-grid attention is not explicit 3D correspondence."]}
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "earlyStopPerSubject", "validationPerSubject")}, indent=2))


if __name__ == "__main__":
    main()
