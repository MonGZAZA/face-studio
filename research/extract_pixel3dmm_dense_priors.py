"""Run released Pixel3DMM UV/normal predictors on frozen two-view captures."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
P3DMM = DATA / "external" / "pixel3dmm"
CAPTURE_SETS = {
    "train": DATA / "realdenseface-two-view-train",
    "validation": DATA / "realdenseface-two-view-validation",
    "3dmdlab": DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all",
}
UVFACEFUSION_RUNS = {
    "train": DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-two-view-train-all",
    "validation": DATA / "dense-benchmark" / "uvfacefusion" / "realdenseface-two-view-validation-all",
    "3dmdlab": DATA / "dense-benchmark" / "uvfacefusion" / "3dmdlab-real-all",
}
OUT = DATA / "pixel3dmm-realdenseface-squarecrop-priors"
CHECKPOINT_NAMES = {"normals": "normals.ckpt", "uv_map": "uv.ckpt"}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_network(kind: str):
    os.environ["PIXEL3DMM_CODE_BASE"] = str(P3DMM)
    os.environ["PIXEL3DMM_PREPROCESSED_DATA"] = str(OUT / "preprocessed")
    os.environ["PIXEL3DMM_TRACKING_OUTPUT"] = str(OUT / "tracking")
    sys.path.insert(0, str(P3DMM / "src"))

    import torch
    from omegaconf import OmegaConf
    from pixel3dmm.lightning.p3dmm_system import system

    checkpoint = P3DMM / "pretrained_weights" / CHECKPOINT_NAMES[kind]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing released Pixel3DMM checkpoint: {checkpoint}")
    # The released Lightning checkpoint embeds an OmegaConf config. PyTorch
    # 2.6+ defaults to weights_only=True, which rejects that metadata. This is
    # the checksum-verified authors' checkpoint, so load its trusted config.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = payload.get("hyper_parameters", {}).get("cfg")
    if cfg is None:
        cfg = OmegaConf.load(P3DMM / "configs" / "base.yaml")
    model = system(cfg)
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    unexpected_relevant = [key for key in unexpected
                           if not key.startswith(("flame.", "flame_generic.", "flame2020.", "net_cam."))]
    unused_network_keys = ("net.dir_norm_uv.", "net.uv_enc_mlp.")
    missing_relevant = [key for key in missing
                        if (key.startswith("net.") and not key.startswith(unused_network_keys))
                        or key == "vertex_weight_mask"]
    if unexpected_relevant:
        raise RuntimeError(f"Unexpected Pixel3DMM predictor keys: {unexpected_relevant[:8]}")
    if missing_relevant:
        raise RuntimeError(f"Missing Pixel3DMM predictor keys: {missing_relevant[:8]}")
    del payload
    model.net.eval()
    model.net.cuda()
    return model, torch


def infer(model, torch, path: Path, kind: str) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    x = torch.from_numpy(rgb).cuda()[None, None]
    with torch.inference_mode():
        direct, _ = model.net({"tar_rgb": x})
        mirrored, _ = model.net({"tar_rgb": torch.flip(x, dims=[3])})
        direct = direct[kind]
        mirrored = torch.flip(mirrored[kind], dims=[4])
        if kind == "uv_map":
            mirrored[:, :, 0] = -mirrored[:, :, 0] + 2 * 0.0075
        else:
            mirrored[:, :, 0] = -mirrored[:, :, 0]
        result = ((direct + mirrored) * 0.5)[0, 0].permute(1, 2, 0).cpu().numpy()
    if result.shape != (512, 512, 2 if kind == "uv_map" else 3):
        raise RuntimeError(f"Unexpected {kind} output shape {result.shape} for {path}")
    if not np.isfinite(result).all():
        raise RuntimeError(f"Non-finite {kind} prediction for {path}")
    return result.astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinds", nargs="+", choices=("normals", "uv_map"),
                        default=("normals", "uv_map"))
    parser.add_argument("--splits", nargs="+", choices=tuple(CAPTURE_SETS),
                        default=tuple(CAPTURE_SETS))
    args = parser.parse_args()
    manifest_rows = {}
    for split in args.splits:
        if split == "3dmdlab":
            manifest = json.loads((CAPTURE_SETS[split] / "inputs.json").read_text(encoding="utf-8"))
            photos = ((int(sid), int(view), digest) for sid, view, digest in manifest["input_images"])
            for sid, view, digest in photos:
                source = CAPTURE_SETS[split] / "input" / f"{sid:03d}_{view}.png"
                if file_hash(source) != digest:
                    raise RuntimeError(f"Frozen 3dMDLab input hash mismatch: {sid}/{view}")
                image = UVFACEFUSION_RUNS[split] / "preprocessed" / "mv_image" / f"{sid:03d}_{view}.png"
                manifest_rows[(split, sid, view)] = (image, {"sha256": digest, "originalView": view})
        else:
            manifest_path = CAPTURE_SETS[split] / "input-manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for row in manifest["rows"]:
                sid = int(row["subject"])
                for photo in row["photos"]:
                    view = int(photo["view"])
                    source = CAPTURE_SETS[split] / "captures" / str(sid) / f"{view}.png"
                    if file_hash(source) != photo["sha256"]:
                        raise RuntimeError(f"Frozen two-view input hash mismatch: {split}/{sid}/{view}")
                    image = UVFACEFUSION_RUNS[split] / "preprocessed" / "mv_image" / f"{sid:03d}_{view}.png"
                    manifest_rows[(split, sid, view)] = (image, photo)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"method": "Pixel3DMM released normal and UV screen-space predictors",
               "source": "https://github.com/SimonGiebenhain/pixel3dmm",
               "outputResolution": [512, 512], "storageDtype": "float16",
               "inputs": {}, "predictions": {}}
    for kind in args.kinds:
        model, torch = load_network(kind)
        written = 0
        for (split, sid, view), (image, photo) in sorted(manifest_rows.items()):
            target = OUT / kind / split / str(sid) / f"{view}.npz"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                pred = infer(model, torch, image, kind)
                np.savez_compressed(target, prediction=pred)
            written += 1
        summary["predictions"][kind] = {"checkpoint": str((P3DMM / "pretrained_weights" / CHECKPOINT_NAMES[kind]).relative_to(ROOT)),
                                        "count": written}
        del model
        gc.collect()
        torch.cuda.empty_cache()

    for (split, sid, view), (image, photo) in manifest_rows.items():
        summary["inputs"][f"{split}/{sid}/{view}"] = {
            "sourceSha256": photo["sha256"], "modelCropSha256": file_hash(image),
            "originalView": photo["originalView"]}
    path = OUT / "manifest.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path), "inputs": len(manifest_rows),
                      "predictions": summary["predictions"]}, indent=2))


if __name__ == "__main__":
    main()
