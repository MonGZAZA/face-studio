"""Cache 128x128 FaRL nose-class masks for the RealDenseFace training images.

These are pseudo-labels from the RGB views, not scan-derived annotations.
The cache is used only as image-plane supervision; registered scans remain
the source for 3D training targets and evaluation.
"""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUTPUT = DATA / "farl-realdenseface-nose-masks.npz"
REPORT = DATA / "farl-realdenseface-nose-masks.json"
CHECKPOINT = DATA / "dense-torch-cache" / "hub" / "checkpoints" / "face_parsing.farl.celebm.main_ema_181500_jit.pt"
RESOLUTION = 128


def main() -> None:
    import facer
    from train_realdenseface_topology_regularized_corrector import load_records

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required by the cached FaRL parser")
    records, _, _, _ = load_records()
    subjects = sorted(int(r["subject"]) for r in records if r["split"] == "train")
    detector = facer.face_detector("retinaface/mobilenet", device=device)
    parser = facer.face_parser("farl/celebm/448", device=device, model_path=str(CHECKPOINT))
    original_unify = parser.unify_image_dtype

    def tolerate_roundoff(self, images):
        if isinstance(images, torch.Tensor) and images.is_floating_point() and images.numel():
            maximum = float(images.detach().max())
            if 1.0 < maximum <= 1.01:
                images = images.clamp(0, 1)
            elif 1.01 < maximum <= 255:
                images = images / 255.0
        return original_unify(images)

    parser.unify_image_dtype = types.MethodType(tolerate_roundoff, parser)
    mask_array = np.zeros((len(subjects), 5, RESOLUTION, RESOLUTION), dtype=np.uint8)
    rows = []
    for si, subject in enumerate(subjects):
        prefix = "atrain"
        image_dir = DATA / "skullptor-realdenseface" / f"{prefix}-{subject}" / "neutral" / "textured"
        images = sorted(image_dir.glob("*.png"))
        if len(images) != 5:
            raise FileNotFoundError(f"Expected five train views for subject {subject}: {image_dir}")
        for view, path in enumerate(images):
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device)
            with torch.inference_mode():
                found = detector(tensor)
                count = len(found["image_ids"])
                if count < 1:
                    raise ValueError(f"FaRL found no face: {path}")
                if count > 1:
                    rects = found["rects"]
                    areas = (rects[:, 2] - rects[:, 0]).clamp(min=0) * (rects[:, 3] - rects[:, 1]).clamp(min=0)
                    selected = int(areas.argmax().item())
                    found = {key: (value[selected:selected + 1]
                                   if isinstance(value, torch.Tensor) and value.ndim and len(value) == count
                                   else value) for key, value in found.items()}
                parsed = parser(tensor, found)
                names = parsed["seg"]["label_names"]
                if "nose" not in names:
                    raise ValueError(f"FaRL parser has no nose label: {names}")
                nose = parsed["seg"]["logits"].argmax(dim=1, keepdim=True) == names.index("nose")
                reduced = F.interpolate(nose.float(), size=(RESOLUTION, RESOLUTION), mode="nearest")[0, 0]
            mask_array[si, view] = reduced.cpu().numpy().astype(np.uint8)
            rows.append({"subject": subject, "view": view,
                         "imageSha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "detectedFaces": int(count), "nosePixels128": int(mask_array[si, view].sum())})
            del tensor, found, parsed
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"prepared FaRL nose masks {si + 1}/{len(subjects)}", flush=True)
    np.savez_compressed(OUTPUT, subjects=np.asarray(subjects, dtype=np.int32), masks=mask_array)
    checkpoint_hash = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    REPORT.write_text(json.dumps({"method": "FaRL CelebM/448 nose-class pseudo-labels, nearest-resized to 128x128",
                                  "split": "RealDenseFace training identities only",
                                  "subjects": len(subjects), "views": len(rows),
                                  "maskCache": str(OUTPUT.relative_to(ROOT)),
                                  "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
                                  "checkpointSha256": checkpoint_hash, "rows": rows}, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "report": str(REPORT), "subjects": len(subjects),
                      "views": len(rows), "checkpointSha256": checkpoint_hash}, indent=2))


if __name__ == "__main__":
    main()
