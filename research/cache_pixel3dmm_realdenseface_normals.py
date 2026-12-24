"""Cache official Pixel3DMM normal predictions for registered RealDenseFace crops.

Inputs are the existing 512px RGB crops used by the two-view corrector. The
network receives an all-ones mask, so no scan-derived mask is exposed at
inference. Output normals are area-downsampled and renormalized to 128px for
sampling alongside the registered scan point/normal maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "validation", "all"), default="all")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", type=Path,
                        default=Path("research-data/pixel3dmm-realdenseface-normals-128.npz"))
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")

    repo = ROOT / "research-data/pixel3dmm"
    checkpoint = repo / "pretrained_weights/normals.ckpt"
    expected = "e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da"
    checkpoint_hash = sha256(checkpoint)
    if checkpoint_hash != expected:
        raise RuntimeError(f"Pixel3DMM normal checkpoint SHA mismatch: {checkpoint_hash}")
    prep = ROOT / "research-data/pixel3dmm-preprocessed"
    track = ROOT / "research-data/pixel3dmm-tracking"
    prep.mkdir(parents=True, exist_ok=True)
    track.mkdir(parents=True, exist_ok=True)
    os.environ["PIXEL3DMM_CODE_BASE"] = str(repo)
    os.environ["PIXEL3DMM_PREPROCESSED_DATA"] = str(prep)
    os.environ["PIXEL3DMM_TRACKING_OUTPUT"] = str(track)
    sys.path.insert(0, str(repo / "src"))
    from pixel3dmm.lightning.p3dmm_system import system

    image_root = ROOT / "research-data/skullptor-realdenseface"
    correspondence = np.load(
        ROOT / "research-data/skullptor-normal-estimator/projected-mesh-view-correspondences.npz",
        allow_pickle=False,
    )
    subject_dirs = []
    for split, split_code, prefix in (("train", 0, "atrain-"), ("validation", 1, "zvalidation-")):
        if args.split not in ("all", split):
            continue
        subject_ids = sorted(set(int(s) for s, code in zip(
            correspondence["subject_ids"], correspondence["split_code"], strict=True
        ) if int(code) == split_code))
        for subject in subject_ids:
            folder = image_root / f"{prefix}{subject}"
            views = [folder / "neutral" / "textured" / f"{view:02d}.png" for view in range(5)]
            if not all(path.is_file() for path in views):
                raise FileNotFoundError(f"Missing one or more five-view crops for {folder.name}")
            subject_dirs.append((split, subject, views))

    rows = [(split, subject, view, path)
            for split, subject, views in subject_dirs for view, path in enumerate(views)]
    for _, _, _, path in rows:
        with Image.open(path) as image:
            if image.size != (512, 512):
                raise ValueError(f"Expected the established 512x512 crop: {path} has {image.size}")

    # The upstream checkpoint stores trusted OmegaConf metadata. This is the
    # same explicit load override used by the already-run local smoke check.
    original_load = torch.load
    def trusted_load(*load_args, **load_kwargs):
        load_kwargs["weights_only"] = False
        return original_load(*load_args, **load_kwargs)
    torch.load = trusted_load
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("This normal-cue cache is configured for the available CUDA environment")
    print(f"Loading Pixel3DMM normals checkpoint; {len(rows)} images", flush=True)
    model = system.load_from_checkpoint(checkpoint, strict=False, map_location=device)
    model.eval().to(device)

    cache = np.empty((len(rows), 128, 128, 3), dtype=np.float16)
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = np.stack([
                np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
                for _, _, _, path in rows[start:start + args.batch_size]
            ])
            # Pixel3DMM's wrapper receives [batch, time, height, width, RGB].
            rgb = torch.from_numpy(batch).to(device=device, dtype=torch.float32)[:, None] / 255.0
            mask = torch.ones((len(batch), 1, 512, 512), dtype=torch.long, device=device)
            output, _ = model.net({"tar_rgb": rgb, "tar_msk": mask})
            normal = output["normals"][:, 0]
            normal = F.avg_pool2d(normal, kernel_size=4, stride=4)
            normal = F.normalize(normal, dim=1, eps=1e-8)
            cache[start:start + len(batch)] = normal.permute(0, 2, 3, 1).float().cpu().numpy().astype(np.float16)
            if (start // args.batch_size) % 25 == 0 or start + len(batch) == len(rows):
                print(f"cached {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)

    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        normals=cache,
        split=np.asarray([r[0] for r in rows], dtype="U10"),
        subject=np.asarray([r[1] for r in rows], dtype=np.int32),
        view=np.asarray([r[2] for r in rows], dtype=np.int8),
    )
    metadata = {
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpointSha256": checkpoint_hash,
        "inputRoot": str(image_root.relative_to(ROOT)),
        "inputCrop": "existing 512x512 neutral/textured crops, views 00-04",
        "inputMask": "all ones; no scan-derived or manual mask supplied to the predictor",
        "outputShape": list(cache.shape),
        "outputDtype": "float16 unit normals, area-downsampled from 512 to 128",
        "rows": len(rows),
        "subjects": len(subject_dirs),
        "splitCounts": {name: sum(r[0] == name for r in rows) for name in ("train", "validation")},
        "output": str(output_path.relative_to(ROOT)),
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
