"""Frozen-split diagnostics for the locally trained camera normal estimator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_realdenseface_camera_normal_predictor import (
    CameraNormalUNet,
    FaceViews,
    OUTPUT,
    ROOT,
)


def summarize(errors: np.ndarray) -> dict:
    return {
        "pixels": int(len(errors)),
        "mean_deg": float(np.mean(errors)),
        "median_deg": float(np.median(errors)),
        "p90_deg": float(np.quantile(errors, 0.90)),
        "within_10deg_percent": float(np.mean(errors <= 10) * 100),
        "within_20deg_percent": float(np.mean(errors <= 20) * 100),
        "within_30deg_percent": float(np.mean(errors <= 30) * 100),
    }


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = sorted(ROOT.glob("zvalidation-*") , key=lambda p: int(p.name.split("-")[-1]))
    model = CameraNormalUNet(width=16).to(device)
    model.load_state_dict(torch.load(OUTPUT / "camera_normal_unet_best.pt", map_location=device, weights_only=True))
    model.eval()
    loader = DataLoader(FaceViews(subjects, augment=False), batch_size=4, shuffle=False, num_workers=0)
    subject_errors: dict[str, list[np.ndarray]] = {}
    view_rows = []
    for x, target, mask, names in loader:
        prediction = model(x.to(device))
        target = target.to(device)
        dots = (prediction * target).sum(1).clamp(-1, 1)
        angles = torch.rad2deg(torch.acos(dots)).cpu().numpy()
        valid = mask[:, 0].numpy() > 0
        for index, name in enumerate(names):
            sid = str(name)
            view = len(subject_errors.setdefault(sid, []))
            errors = angles[index][valid[index]]
            subject_errors[sid].append(errors)
            view_rows.append({"subject": sid, "view": view, **summarize(errors)})
    per_subject = {sid: summarize(np.concatenate(rows)) for sid, rows in subject_errors.items()}
    macro = {metric: float(np.mean([row[metric] for row in per_subject.values()]))
             for metric in ("mean_deg", "median_deg", "p90_deg", "within_10deg_percent",
                            "within_20deg_percent", "within_30deg_percent")}
    pooled = summarize(np.concatenate([errors for rows in subject_errors.values() for errors in rows]))
    report = {
        "method": "camera-conditioned U-Net, selected epoch 59 on training-only split",
        "split": "official RealDenseFace validation; 13 identities x five views",
        "target": "scan-rendered world-space normals; scan silhouette used for scoring only",
        "runtime_mask_input": "FaRL mask from RGB, no scan silhouette intersection",
        "macro_subject_metrics": macro,
        "pooled_pixel_metrics": pooled,
        "per_subject": per_subject,
        "per_view": view_rows,
    }
    path = OUTPUT / "camera_normal_unet_validation_diagnostics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(path), "macro_subject_metrics": macro,
                      "pooled_pixel_metrics": pooled}, indent=2))


if __name__ == "__main__":
    main()
