"""Compare FaRL-generated visible scan masks with available Ava-256 labels."""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import nvdiffrast.torch as dr

from prepare_skullptor_realdenseface import (
    DATA, OUT, RESOLUTION, render_world_normals, vertex_normals, cv2_resize_nearest,
)


def main() -> None:
    input_manifest = json.loads((DATA / "realdenseface-av256-train" / "input-manifest.json").read_text())
    refs = json.loads((DATA / "realdenseface-av256-train" / "reference-ratios.json").read_text())["subjects"]
    faces = np.load(OUT / "flame_faces_5023.npy").astype(np.int32)
    ctx = dr.RasterizeCudaContext()
    rows, cache = [], {}

    for row in input_manifest["rows"]:
        sid, source = str(row["subject"]), row["source_subject"]
        archive_path = DATA / "RealDenseFace-Ava256" / "Images" / f"{source}.tar"
        if not archive_path.is_file():
            continue
        registration_path = DATA / "RealDenseFace-Ava256" / "registrations" / f"{source}.npz"
        if source not in cache:
            with np.load(registration_path) as registration:
                frame_ids = np.asarray(registration["frame_ids"]).astype(str)
                match = np.flatnonzero(frame_ids == str(row["source_frame"]))
                if len(match) != 1:
                    raise ValueError(f"Expected one mesh for {source}/{row['source_frame']}")
                vertices = np.asarray(registration["vertices_world"][int(match[0])], dtype=np.float32)
            cache[source] = (vertices, vertex_normals(vertices, faces))
        vertices, normals = cache[source]
        archive = tarfile.open(archive_path, "r")
        for view, photo in enumerate(row["photos"]):
            image_path = DATA / "realdenseface-av256-train" / "captures" / sid / f"{view}.png"
            with Image.open(image_path) as image:
                width, height = image.size
            ext = np.asarray(photo["extrinsics"], dtype=np.float32)
            rendered, _ = render_world_normals(ctx, vertices, faces, normals,
                                                photo["intrinsics"], ext, width, height)
            scan = np.any(rendered != 0, axis=2)
            member = photo["image_member"].replace("images/", "segmentations/", 1).rsplit(".", 1)[0] + ".png"
            seg_file = archive.extractfile(member)
            if seg_file is None:
                raise FileNotFoundError(f"{member} in {archive_path}")
            seg_bytes = seg_file.read()
            with Image.open(__import__("io").BytesIO(seg_bytes)) as seg_image:
                labels = np.asarray(seg_image, dtype=np.uint8)
            crop = min(width, height)
            left, top = (width - crop) // 2, (height - crop) // 2
            ava = np.isin(cv2_resize_nearest(labels[top:top + crop, left:left + crop], RESOLUTION), (2, 6, 7))
            target = ava & scan
            normal_path = OUT / f"atrain-{sid}" / "neutral" / "normals" / f"{view:02d}.png"
            predicted = np.any(np.asarray(Image.open(normal_path)) != 0, axis=2)
            tp = int(np.count_nonzero(target & predicted))
            fp = int(np.count_nonzero(~target & predicted & scan))
            fn = int(np.count_nonzero(target & ~predicted))
            union = tp + fp + fn
            rows.append({"subject": sid, "source_subject": source, "view": view,
                         "ava_segmentation_sha256": hashlib.sha256(seg_bytes).hexdigest(),
                         "iou": tp / union if union else 1.0,
                         "precision": tp / (tp + fp) if tp + fp else 0.0,
                         "recall": tp / (tp + fn) if tp + fn else 0.0,
                         "target_pixels": int(target.sum()), "predicted_scan_pixels": tp + fp})
        archive.close()

    if not rows:
        raise SystemExit("No locally staged official Ava-256 segmentations match the selected train subjects")
    metrics = {key: float(np.mean([row[key] for row in rows])) for key in ("iou", "precision", "recall")}
    report = {"method": "FaRL pseudo-mask versus official Ava-256 labels, both intersected with rendered registered-scan silhouette",
              "class_ids": {"ava_target": [2, 6, 7], "farl_predicted": [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 18]},
              "subjects": len({row["source_subject"] for row in rows}), "views": len(rows),
              "macro_view_metrics": metrics, "per_view": rows}
    target = OUT / "visibility-mask-audit.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(target), "subjects": report["subjects"], "views": len(rows),
                      "macro_view_metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
