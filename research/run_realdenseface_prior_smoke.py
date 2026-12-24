"""Run the released RealDenseFace dense-prior predictor without FLAME fitting.

This is an asset/inference audit, not a reconstruction benchmark. It verifies
that the released predictor can produce per-UV coordinates, relative depth and
log-variance maps on a Face Studio image. The FLAME model required for the
official Gauss--Newton fit is deliberately not substituted here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("research-data/RealDenseFace"))
    parser.add_argument("--weights", type=Path, default=Path("research-data/RealDenseFace/weights/realdenseface/vits.pth"))
    parser.add_argument("--output", type=Path, default=Path("research-data/realdenseface-prior-smoke.npz"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from models.realdenseface import RealDenseFace  # type: ignore

    image_bgr = cv2.imread(str(args.image))
    if image_bgr is None:
        raise FileNotFoundError(args.image)
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    side = min(w, h) * 0.9
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    x0, y0 = int(round(cx - side * 0.5)), int(round(cy - side * 0.5))
    x1, y1 = int(round(cx + side * 0.5)), int(round(cy + side * 0.5))
    pad = np.zeros((int(round(side)), int(round(side)), 3), dtype=np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    crop = cv2.resize(pad, (512, 512), interpolation=cv2.INTER_LINEAR)

    config = yaml.safe_load((repo / "configs/model/vits.yaml").read_text(encoding="utf-8"))
    config["dino_pretrained"] = False
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = RealDenseFace(**config).to(device).eval()
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.build_inference_cache()
    tensor = torch.from_numpy(crop).to(device=device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    with torch.inference_mode():
        coords, coord_log_var, depth, depth_log_var = model((tensor - mean) / std)
    arrays = {
        "coords": coords[0].detach().cpu().numpy().astype(np.float32),
        "coord_log_var": coord_log_var[0].detach().cpu().numpy().astype(np.float32),
        "depth": depth[0].detach().cpu().numpy().astype(np.float32),
        "depth_log_var": depth_log_var[0].detach().cpu().numpy().astype(np.float32),
        "crop_bbox_xyxy": np.array([x0, y0, x1, y1], dtype=np.float32),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    summary = {
        "input": str(args.image),
        "device": str(device),
        "output": str(args.output),
        "coordinate_shape": list(arrays["coords"].shape),
        "depth_shape": list(arrays["depth"].shape),
        "coordinate_range": [float(arrays["coords"].min()), float(arrays["coords"].max())],
        "depth_range": [float(arrays["depth"].min()), float(arrays["depth"].max())],
        "flame_fit": "not run: official flame2023.pkl is not present",
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

