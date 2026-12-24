"""Run the official Pixel3DMM UV-prior network on one Face Studio image.

This intentionally stops after dense-prior inference. It does not claim a full
Pixel3DMM reconstruction because the licensed FLAME assets and normal
checkpoint are separate requirements.
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image


def main() -> None:
    repo = Path("research-data/pixel3dmm").resolve()
    prep = Path("research-data/pixel3dmm-preprocessed").resolve()
    track = Path("research-data/pixel3dmm-tracking").resolve()
    prep.mkdir(parents=True, exist_ok=True); track.mkdir(parents=True, exist_ok=True)
    os.environ["PIXEL3DMM_CODE_BASE"] = str(repo)
    os.environ["PIXEL3DMM_PREPROCESSED_DATA"] = str(prep)
    os.environ["PIXEL3DMM_TRACKING_OUTPUT"] = str(track)
    sys.path.insert(0, str(repo / "src"))
    from pixel3dmm.lightning.p3dmm_system import system

    print("Loading official Pixel3DMM UV checkpoint", flush=True)
    # PyTorch 2.6 changed torch.load's default to weights_only=True. The
    # trusted upstream checkpoint contains an OmegaConf config object, so the
    # official Lightning loader needs the legacy deserialization mode.
    original_load = torch.load
    def trusted_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_load(*args, **kwargs)
    torch.load = trusted_load
    # The checkpoint stores the release configuration (vit_base / embedding
    # dimension 768); using the current example base.yaml (vit-small / 256)
    # would silently create a different network and produce shape mismatches.
    model = system.load_from_checkpoint(repo / "pretrained_weights/uv.ckpt",
                                        strict=False, map_location="cuda")
    model.eval().cuda()
    source = Path("research-data/dense-benchmark/uvfacefusion/all/input/001_0.png")
    image = np.asarray(Image.open(source).convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
    rgb = torch.from_numpy(image)[None, None].cuda()
    mask = torch.ones((1, 1, 512, 512), dtype=torch.long, device="cuda")
    with torch.inference_mode():
        outputs, confidence = model.net({"tar_rgb": rgb, "tar_msk": mask})
    summary = {key: list(value.shape) for key, value in outputs.items()}
    print({"source": str(source), "outputs": summary,
           "confidence": list(confidence.shape) if hasattr(confidence, "shape") else type(confidence).__name__}, flush=True)
    for key, value in outputs.items():
        np.save(Path("research-data") / f"pixel3dmm-{key}.npy", value.detach().cpu().numpy())
    Path("research-data/pixel3dmm-prior-smoke.json").write_text(json.dumps({
        "checkpoint": str(repo / "pretrained_weights/uv.ckpt"),
        "source": str(source), "prediction_type": "uv_map",
        "outputs": summary, "official_flame_fit": False,
        "note": "Official Pixel3DMM UV-prior network inference succeeded; this is not a full FLAME reconstruction.",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
