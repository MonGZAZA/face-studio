"""Save inference-time FaRL face masks for the staged Skullptor RGB views.

Masks use only each RGB image and FaRL segmentation; rendered scan normals are
not used to create them. The scan-derived normals remain scoring/training data.
"""
from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def main() -> None:
    root = Path("research-data")
    output = root / "skullptor-realdenseface"
    import facer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = facer.face_detector("retinaface/mobilenet", device=device)
    parser = facer.face_parser(
        "farl/celebm/448", device=device,
        model_path=str(root / "dense-torch-cache" / "hub" / "checkpoints" /
                       "face_parsing.farl.celebm.main_ema_181500_jit.pt"))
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
    dirs = sorted(path for path in output.iterdir() if path.is_dir() and
                  (path.name.startswith("atrain-") or path.name.startswith("zvalidation-")))
    records = []
    for index, subject_dir in enumerate(dirs, start=1):
        rgb_dir = subject_dir / "neutral" / "textured"
        mask_dir = subject_dir / "neutral" / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        for image_path in sorted(rgb_dir.glob("*.png")):
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device)
            with torch.inference_mode():
                found = detector(tensor)
                count = len(found["image_ids"])
                if count < 1:
                    raise ValueError(f"FaRL found no face for {image_path}")
                selected = 0
                if count > 1:
                    rects = found["rects"]
                    areas = (rects[:, 2] - rects[:, 0]).clamp(min=0) * (rects[:, 3] - rects[:, 1]).clamp(min=0)
                    selected = int(areas.argmax().item())
                    found = {key: (value[selected:selected + 1]
                                   if isinstance(value, torch.Tensor) and value.ndim and len(value) == count
                                   else value) for key, value in found.items()}
                parsed = parser(tensor, found)
                labels = parsed["seg"]["logits"].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            visible = ~np.isin(labels, (0, 3, 14, 15, 16))
            destination = mask_dir / image_path.name
            Image.fromarray(visible.astype(np.uint8) * 255, mode="L").save(destination)
            records.append({"subject_dir": subject_dir.name, "view": image_path.stem,
                            "input_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                            "mask_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                            "visible_pixels": int(visible.sum()), "detected_faces": count,
                            "selected_face_index": selected})
        print(f"prepared inference masks {index}/{len(dirs)}", flush=True)
    report = {"method": "FaRL CelebAMask-HQ parser on RGB only; classes 0, 3, 14, 15, 16 excluded",
              "subjects": len(dirs), "views": len(records), "records": records}
    destination = output / "runtime-mask-manifest.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(destination), "subjects": len(dirs), "views": len(records)}, indent=2))


if __name__ == "__main__":
    main()
