"""Train a camera-conditioned normal decoder on generic DINOv2 features.

The frozen encoder uses the public DINOv2 ViT-B/14 LVD-142M checkpoint,
without Pixel3DMM's face-data fine-tuning. This gives a cleaner transfer test
for the same RealDenseFace-Ava256 subject-held-out normal prediction task.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_realdenseface_camera_normal_predictor import FaceViews, ROOT, SEED
from train_realdenseface_dino_camera_normal_predictor import (
    DinoNormalDecoder, camera_aux, run_epoch, score_subjects,
)


OUTPUT = Path("research-data/skullptor-normal-estimator")
FEATURES = OUTPUT / "realdenseface-generic-dinov2-vitb14-lvd142m-features-fp16.npy"
CHECKPOINT = OUTPUT / "generic-dinov2-vitb14-normal-decoder-best.pt"
REPORT = OUTPUT / "generic-dinov2-vitb14-normal-predictor-report.json"
MODEL_ID = "timm/vit_base_patch14_dinov2.lvd142m"


class CachedViews18(torch.utils.data.Dataset):
    def __init__(self, base: FaceViews, features: np.ndarray, indices: list[int]):
        self.base, self.features, self.indices = base, features, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        x, target, mask, name = self.base[index]
        feature = torch.from_numpy(np.asarray(self.features[index], dtype=np.float32).copy())
        aux = camera_aux(x[None])
        aux = F.interpolate(aux, size=(18, 18), mode="bilinear", align_corners=False)[0]
        return feature, aux, target, mask, name


def load_encoder(device: torch.device):
    import timm

    model = timm.create_model(
        "vit_base_patch14_dinov2.lvd142m", pretrained=True,
        dynamic_img_size=True, num_classes=0,
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def feature_cache(subject_dirs, device):
    dataset = FaceViews(subject_dirs, augment=False)
    shape = (len(dataset), 768, 18, 18)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if FEATURES.exists():
        cached = np.load(FEATURES, mmap_mode="r")
        if cached.shape != shape or cached.dtype != np.float16:
            raise ValueError(f"Unexpected generic DINOv2 feature cache: {cached.shape}, {cached.dtype}")
        return dataset, cached

    encoder = load_encoder(device)
    cache = np.lib.format.open_memmap(FEATURES, mode="w+", dtype=np.float16, shape=shape)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    mean = torch.tensor((.485, .456, .406), device=device)[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device=device)[None, :, None, None]
    offset = 0
    with torch.inference_mode():
        for x, _, _, _ in loader:
            rgb = x[:, :3].to(device)
            rgb = F.interpolate(rgb, size=(252, 252), mode="bicubic", align_corners=False)
            tokens = encoder.forward_features((rgb - mean) / std)
            if tokens.shape[1:] != (325, 768):
                raise ValueError(f"Expected 324 patches and one class token, got {tuple(tokens.shape)}")
            grid = tokens[:, 1:, :].reshape(len(tokens), 18, 18, 768).permute(0, 3, 1, 2).contiguous()
            cache[offset:offset + len(tokens)] = grid.cpu().numpy().astype(np.float16)
            offset += len(tokens)
            if offset % 200 < len(tokens) or offset == len(dataset):
                print(f"cached generic DINOv2 features for {offset}/{len(dataset)} views", flush=True)
    cache.flush()
    del encoder, cache
    return dataset, np.load(FEATURES, mmap_mode="r")


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Generic DINOv2 normal experiment requires the configured CUDA environment")

    train_dirs = sorted((p for p in ROOT.glob("atrain-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    validation_dirs = sorted((p for p in ROOT.glob("zvalidation-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[-1]))
    all_dirs = train_dirs + validation_dirs
    dataset, features = feature_cache(all_dirs, device)
    rows_per_subject = 5
    train_indices = [i * rows_per_subject + view for i in range(len(train_dirs)) for view in range(rows_per_subject)]
    validation_offset = len(train_dirs) * rows_per_subject
    validation_indices = [validation_offset + i * rows_per_subject + view
                          for i in range(len(validation_dirs)) for view in range(rows_per_subject)]
    fit_indices, early_indices = [], []
    for i, subject in enumerate(train_dirs):
        target = fit_indices if int(subject.name.split("-")[-1]) % 5 != 0 else early_indices
        target.extend(train_indices[i * rows_per_subject:(i + 1) * rows_per_subject])

    train_set = CachedViews18(dataset, features, fit_indices)
    early_set = CachedViews18(dataset, features, early_indices)
    val_set = CachedViews18(dataset, features, validation_indices)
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
            torch.save(model.state_dict(), CHECKPOINT)
        else:
            stale += 1
        if stale >= 9:
            break

    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    early_scores = score_subjects(model, early_loader, device)
    validation_scores = score_subjects(model, val_loader, device)
    report = {
        "method": "frozen generic DINOv2 ViT-B/14 LVD-142M features plus a trained camera-conditioned normal decoder",
        "modelId": MODEL_ID, "featureCache": str(FEATURES), "decoderCheckpoint": str(CHECKPOINT),
        "trainSubjects": len(fit_indices) // 5, "earlyStopSubjects": len(early_indices) // 5,
        "validationSubjects": len(validation_indices) // 5, "bestEpoch": best_epoch,
        "earlyStopMacroSubjectAngleDeg": float(np.mean([v["meanAngularErrorDeg"] for v in early_scores.values()])),
        "validationMacroSubjectAngleDeg": float(np.mean([v["meanAngularErrorDeg"] for v in validation_scores.values()])),
        "earlyStopPerSubject": early_scores, "validationPerSubject": validation_scores,
        "history": history,
        "protocol": "Same fixed 195/48/13 subject split, decoder, loss, optimizer, and early-stopping protocol as the scratch and Pixel3DMM-DINO experiments.",
        "pretrainingCaveat": "No Pixel3DMM face-specific fine-tuning is used. LVD-142M is a large curated image corpus; exact image-level overlap with RealDenseFace is not established.",
        "limitations": ["Normal angular error is a proxy; decoded normals must be tested through the mesh stage.",
                        "The 13-subject validation cohort is small and studio-captured."],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "earlyStopPerSubject", "validationPerSubject")}, indent=2))


if __name__ == "__main__":
    main()
