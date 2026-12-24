"""Run the official Pixel3DMM normal predictor on one benchmark crop.

This checks checkpoint loading and normal-map inference only. It does not
claim a full Pixel3DMM FLAME fit or a geometry accuracy result.
"""
from __future__ import annotations

import json
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main() -> None:
    repo = Path("research-data/pixel3dmm").resolve()
    prep = Path("research-data/pixel3dmm-preprocessed").resolve()
    track = Path("research-data/pixel3dmm-tracking").resolve()
    prep.mkdir(parents=True, exist_ok=True)
    track.mkdir(parents=True, exist_ok=True)
    os.environ["PIXEL3DMM_CODE_BASE"] = str(repo)
    os.environ["PIXEL3DMM_PREPROCESSED_DATA"] = str(prep)
    os.environ["PIXEL3DMM_TRACKING_OUTPUT"] = str(track)
    sys.path.insert(0, str(repo / "src"))

    from pixel3dmm.lightning.p3dmm_system import system

    source = Path("research-data/dense-benchmark/uvfacefusion/all/input/001_0.png")
    checkpoint = repo / "pretrained_weights/normals.ckpt"
    expected_sha256 = "e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da"
    sha256 = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
    checkpoint_sha256 = sha256.hexdigest()
    if checkpoint_sha256 != expected_sha256:
        raise RuntimeError(f"checkpoint SHA-256 mismatch: {checkpoint_sha256}")
    image = np.asarray(Image.open(source).convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(image)[None, None].cuda()
    mask = torch.ones((1, 1, 512, 512), dtype=torch.long, device="cuda")

    # This official checkpoint includes a trusted OmegaConf object. PyTorch
    # 2.6 otherwise rejects it under weights_only=True.
    original_load = torch.load

    def trusted_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    torch.load = trusted_load
    print("Loading official Pixel3DMM normals checkpoint", flush=True)
    model = system.load_from_checkpoint(checkpoint, strict=False, map_location="cuda")
    model.eval().cuda()
    with torch.inference_mode():
        outputs, confidence = model.net({"tar_rgb": rgb, "tar_msk": mask})

    if "normals" not in outputs:
        raise RuntimeError(f"normal map missing; output keys: {list(outputs)}")
    normal = outputs["normals"][0, 0].detach().float().cpu().numpy()
    norm_lengths = np.linalg.norm(normal, axis=0)
    # Match the visualization convention used by the official inference script.
    normal_tensor = outputs["normals"][0, 0].detach().float().cpu()
    normal_tensor = normal_tensor / torch.linalg.vector_norm(normal_tensor, dim=0, keepdim=True).clamp_min(1e-8)
    normal_rgb = ((normal_tensor + 1) / 2).clamp(0, 1)
    normal_rgb = torch.stack((normal_rgb[0], 1 - normal_rgb[2], 1 - normal_rgb[1]), dim=-1)
    normal_png = Path("research-data/pixel3dmm-normals-smoke.png")
    Image.fromarray((normal_rgb.numpy() * 255).astype(np.uint8)).save(normal_png)
    result = {
        "source": str(source),
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": checkpoint_sha256,
        "prediction_type": "normals",
        "output_shapes": {k: list(v.shape) for k, v in outputs.items()},
        "normal_vector_norm_mean": float(norm_lengths.mean()),
        "normal_vector_norm_p05": float(np.quantile(norm_lengths, 0.05)),
        "normal_vector_norm_p95": float(np.quantile(norm_lengths, 0.95)),
        "confidence_shape": list(confidence.shape) if hasattr(confidence, "shape") else type(confidence).__name__,
        "normal_map_visualization": str(normal_png),
        "official_flame_fit": False,
        "note": "Normal-map inference smoke check only; not a mesh accuracy comparison.",
    }
    output = Path("research-data/pixel3dmm-normals-smoke.json")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
