"""Prepare calibrated RealDenseFace RGB/scan-normal pairs for Skullptor training.

The generated targets are scan-derived vertex normals rendered through each
official camera. Images and targets are center-cropped and resized to 512 px,
matching the public Skullptor training resolution. This is data preparation
only; it does not use held-out validation labels to fit a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import nvdiffrast.torch as dr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
OUT = DATA / "skullptor-realdenseface"
FLAME_FACES = OUT / "flame_faces_5023.npy"
FLAME_FACES_SOURCE = ROOT / "work" / "DAD-3DHeads" / "model_training" / "model" / "static" / "flame_mesh_faces.pt"
RESOLUTION = 512


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(out, faces[:, corner], face_n)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)


def render_world_normals(ctx, vertices, faces, normals, K, extrinsics, width, height):
    """Rasterize smooth world-space scan normals in the exact 512-square crop."""
    R = np.asarray(extrinsics, dtype=np.float32)[:, :3]
    t = np.asarray(extrinsics, dtype=np.float32)[:, 3]
    K = np.asarray(K, dtype=np.float32)
    crop = min(width, height)
    left = (width - crop) // 2
    top = (height - crop) // 2
    scale = RESOLUTION / crop
    fx, fy = K[0, 0] * scale, K[1, 1] * scale
    cx, cy = (K[0, 2] - left) * scale, (K[1, 2] - top) * scale

    camera = (R @ vertices.T).T + t
    z = camera[:, 2]
    safe_z = np.maximum(z, 1e-4)
    x_ndc = 2.0 * (fx * camera[:, 0] / safe_z + cx) / RESOLUTION - 1.0
    y_ndc = 1.0 - 2.0 * (fy * camera[:, 1] / safe_z + cy) / RESOLUTION
    near, far = 1.0, 5000.0
    z_ndc = (far + near) / (far - near) - (2 * far * near) / ((far - near) * safe_z)
    clip = np.stack([x_ndc * safe_z, y_ndc * safe_z, z_ndc * safe_z, safe_z], axis=1)

    clip_t = torch.from_numpy(clip[None]).cuda()
    faces_t = torch.from_numpy(np.asarray(faces, dtype=np.int32)).cuda()
    normals_t = torch.from_numpy(normals[None]).cuda()
    rast, _ = dr.rasterize(ctx, clip_t, faces_t, resolution=[RESOLUTION, RESOLUTION])
    interp, _ = dr.interpolate(normals_t, rast, faces_t)
    interp = torch.nn.functional.normalize(interp, dim=-1)
    mask = rast[..., 3:4] > 0
    encoded = torch.where(mask, (interp + 1.0) * 0.5, torch.zeros_like(interp))
    pixels = int(mask.sum().item())
    if pixels < 5000:
        raise ValueError(f"Rendered scan covers only {pixels} pixels at {RESOLUTION}x{RESOLUTION}")
    return (encoded[0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8), pixels


def camera_rows(split: str, row: dict, refs: dict, cameras: dict) -> list[dict]:
    if split == "train":
        return row["photos"]
    ref = refs[str(row["subject"])]
    source = ref["source_subject"]
    selected = []
    view_rows = ref.get("camera_views")
    camera_rows = view_rows if view_rows else [{"camera_id": camera_id} for camera_id in ref["camera_ids"]]
    for view, camera_row in enumerate(camera_rows):
        camera_id = camera_row["camera_id"]
        camera = cameras[source][str(camera_id)]
        extrinsics = np.column_stack((np.asarray(camera["R"]), np.asarray(camera["t"]))).tolist()
        selected.append({"view": view, "camera_id": str(camera_id),
                         "image_member": camera_row.get("image_member"),
                         "intrinsics": camera["K"], "extrinsics": extrinsics})
    return selected


def prepare(split: str, limit: int | None, visibility_source: str) -> dict:
    manifest_path = DATA / f"realdenseface-av256-{split}" / "input-manifest.json"
    reference_path = DATA / f"realdenseface-av256-{split}" / "reference-ratios.json"
    capture_root = DATA / f"realdenseface-av256-{split}" / "captures"
    refs = json.loads(reference_path.read_text(encoding="utf-8"))["subjects"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cameras = json.loads((DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json").read_text(encoding="utf-8")) if split == "validation" else {}
    rows = manifest["rows"][:limit] if limit else manifest["rows"]
    if not FLAME_FACES.exists():
        if not FLAME_FACES_SOURCE.exists():
            raise FileNotFoundError(f"Need the 5023-vertex FLAME face topology: {FLAME_FACES_SOURCE}")
        full_faces = torch.load(FLAME_FACES_SOURCE, map_location="cpu", weights_only=True).numpy()
        if full_faces.max() >= 5023:
            raise ValueError("Source FLAME face topology does not match the 5023-vertex registrations")
        FLAME_FACES.parent.mkdir(parents=True, exist_ok=True)
        np.save(FLAME_FACES, full_faces.astype(np.int32))
    faces = np.load(FLAME_FACES).astype(np.int32)
    ctx = dr.RasterizeCudaContext()
    detector = parser = None
    if visibility_source == "farl":
        import facer
        device = torch.device("cuda")
        detector = facer.face_detector("retinaface/mobilenet", device=device)
        parser = facer.face_parser(
            "farl/celebm/448", device=device,
            model_path=str(DATA / "dense-torch-cache" / "hub" / "checkpoints" /
                           "face_parsing.farl.celebm.main_ema_181500_jit.pt"))
        import types
        original_unify = parser.unify_image_dtype
        def tolerate_grid_sample_roundoff(self, images):
            if isinstance(images, torch.Tensor) and images.is_floating_point() and images.numel():
                maximum = float(images.detach().max())
                if 1.0 < maximum <= 1.01:
                    images = images.clamp(0, 1)
                elif 1.01 < maximum <= 255:
                    images = images / 255.0
            return original_unify(images)
        parser.unify_image_dtype = types.MethodType(tolerate_grid_sample_roundoff, parser)
    prepared = []

    for row in rows:
        sid = str(row["subject"])
        ref = refs[sid]
        source = ref["source_subject"]
        registration_path = DATA / "RealDenseFace-Ava256" / "registrations" / f"{source}.npz"
        with np.load(registration_path) as reg:
            frame_ids = np.asarray(reg["frame_ids"]).astype(str)
            matches = np.flatnonzero(frame_ids == str(ref["source_frame"]))
            if len(matches) != 1:
                raise ValueError(f"Expected one registered mesh for {source}/{ref['source_frame']}, found {len(matches)}")
            vertices = np.asarray(reg["vertices_world"][int(matches[0])], dtype=np.float32)
        if vertices.shape[0] != int(faces.max()) + 1:
            raise ValueError(f"Mesh topology mismatch for {source}: {vertices.shape[0]} vertices, faces max {faces.max()}")
        normals = vertex_normals(vertices, faces)
        cams = camera_rows(split, row, refs, cameras)
        if len(cams) != 5:
            raise ValueError(f"Expected five views for {split}/{sid}, got {len(cams)}")

        # Prefix validation subject names so the official sorted dataset loader
        # can reserve its final validation entries after all training entries.
        split_subject = f"{'zvalidation' if split == 'validation' else 'atrain'}-{sid}"
        sample_dir = OUT / split_subject / "neutral"
        image_dir, normal_dir = sample_dir / "textured", sample_dir / "normals"
        image_dir.mkdir(parents=True, exist_ok=True)
        normal_dir.mkdir(parents=True, exist_ok=True)
        marker = sample_dir / "visibility-source.json"
        expected_hashes = [hashlib.sha256((capture_root / sid / f"{i}.png").read_bytes()).hexdigest()
                           for i in range(5)] if visibility_source == "farl" else None
        if marker.is_file() and visibility_source == "farl":
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved.get("source") == "farl/celebm/448-faceparts-v2" and saved.get("input_sha256") == expected_hashes \
                    and all((normal_dir / f"{i:02d}.png").is_file() for i in range(5)):
                prepared.append(saved["summary"])
                print(f"reused {split} subject {sid}/{len(rows)}", flush=True)
                continue
        mvs = []
        hashes = []
        segmentation_hashes = []
        coverage = []
        multi_face_views = []
        archive = None
        if visibility_source == "ava256":
            archive_path = DATA / "RealDenseFace-Ava256" / "Images" / f"{source}.tar"
            archive = tarfile.open(archive_path, "r")
        for view, cam in enumerate(cams):
            image_path = capture_root / sid / f"{view}.png"
            if not image_path.exists():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as im:
                width, height = im.size
                crop = min(width, height)
                left, top = (width - crop) // 2, (height - crop) // 2
                rgb = im.convert("RGB").crop((left, top, left + crop, top + crop)).resize(
                    (RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS)
                rgb.save(image_dir / f"{view:02d}.png")
            ext = np.asarray(cam["extrinsics"], dtype=np.float32)
            if ext.shape != (3, 4):
                raise ValueError(f"Bad extrinsic shape {ext.shape} for {split}/{sid}/{view}")
            mat = np.eye(4, dtype=np.float32)
            mat[:3, :] = ext
            mvs.append(mat)
            image_member = cam.get("image_member")
            if not image_member:
                image_member = f"images/{ref['source_frame']}/{cam['camera_id']}.jpg"
            crop = min(width, height)
            left, top = (width - crop) // 2, (height - crop) // 2
            if visibility_source == "ava256":
                segmentation_member = image_member.replace("images/", "segmentations/", 1).rsplit(".", 1)[0] + ".png"
                seg_file = archive.extractfile(segmentation_member)
                if seg_file is None:
                    raise FileNotFoundError(f"Missing segmentation {segmentation_member} in {archive_path}")
                seg_bytes = seg_file.read()
                with Image.open(__import__("io").BytesIO(seg_bytes)) as seg_image:
                    seg = np.asarray(seg_image, dtype=np.uint8)
                seg_crop = cv2_resize_nearest(seg[top:top + crop, left:left + crop], RESOLUTION)
                # Ava-256 class 2 is body/skin; classes 6 and 7 are the lips.
                visible_face = np.isin(seg_crop, (2, 6, 7))
                segmentation_hashes.append(hashlib.sha256(seg_bytes).hexdigest())
            else:
                with Image.open(image_path) as image_for_parser:
                    image_array = np.asarray(image_for_parser.convert("RGB"))
                image_tensor = torch.from_numpy(image_array.copy()).permute(2, 0, 1)[None].to("cuda")
                with torch.inference_mode():
                    faces_found = detector(image_tensor)
                    count_faces = len(faces_found["image_ids"])
                    if count_faces < 1:
                        raise ValueError(f"FaRL found no face for {split}/{sid}/view{view}")
                    if count_faces > 1:
                        rects = faces_found["rects"]
                        areas = (rects[:, 2] - rects[:, 0]).clamp(min=0) * (rects[:, 3] - rects[:, 1]).clamp(min=0)
                        selected_face = int(areas.argmax().item())
                        faces_found = {key: (value[selected_face:selected_face + 1]
                                             if isinstance(value, torch.Tensor) and value.ndim and len(value) == count_faces
                                             else value) for key, value in faces_found.items()}
                        multi_face_views.append(view)
                    parsed = parser(image_tensor, faces_found)
                    labels = parsed["seg"]["logits"].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
                seg_crop = cv2_resize_nearest(labels[top:top + crop, left:left + crop], RESOLUTION)
                # FaRL CelebAMask-HQ labels: retain skin, facial parts, ears,
                # and neck; exclude background, cloth, hair, glasses, and hats.
                visible_face = ~np.isin(seg_crop, (0, 3, 14, 15, 16))
                segmentation_hashes.append(hashlib.sha256(seg_crop.tobytes()).hexdigest())
            nm, _ = render_world_normals(ctx, vertices, faces, normals, cam["intrinsics"], ext, width, height)
            scan_mask = np.any(nm != 0, axis=2)
            nm[~visible_face] = 0
            pixels = int((scan_mask & visible_face).sum())
            if pixels < 500:
                raise ValueError(f"Only {pixels} visible scan-normal pixels for {split}/{sid}/view{view}")
            Image.fromarray(nm, mode="RGB").save(normal_dir / f"{view:02d}.png")
            hashes.append(hashlib.sha256(image_path.read_bytes()).hexdigest())
            coverage.append(pixels)
        if archive is not None:
            archive.close()
        np.save(sample_dir / "camera_params.npy", {"mvs": np.stack(mvs)})
        prepared.append({"subject": sid, "source_subject": source, "source_frame": ref["source_frame"],
                         "camera_ids": [c["camera_id"] for c in cams], "input_sha256": hashes,
                         "segmentation_sha256": segmentation_hashes,
                         "normal_foreground_pixels": coverage,
                         "multi_face_views_largest_selected": multi_face_views,
                         "normal_maps": [str((normal_dir / f"{i:02d}.png").relative_to(OUT)) for i in range(5)]})
        if visibility_source == "farl":
            marker.write_text(json.dumps({"source": "farl/celebm/448-faceparts-v2", "input_sha256": hashes,
                         "summary": prepared[-1]}, indent=2) + "\n", encoding="utf-8")
        print(f"prepared {split} subject {sid}/{len(rows)}", flush=True)

    ctx = None
    return {"split": split, "subjects": len(prepared), "views_per_subject": 5,
            "resolution": RESOLUTION, "normal_source": "registered RealDenseFace mesh rendered with official calibrated cameras",
            "visibility_source": visibility_source,
            "visibility_mask_classes": [2, 6, 7] if visibility_source == "ava256" else [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 18],
            "rows": prepared}


def cv2_resize_nearest(image: np.ndarray, size: int) -> np.ndarray:
    import cv2
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "validation", "both"], default="both")
    parser.add_argument("--limit-subjects", type=int, help="Prepare only the first N subjects in each split")
    parser.add_argument("--visibility-source", choices=["ava256", "farl"], default="ava256")
    args = parser.parse_args()
    splits = ["train", "validation"] if args.split == "both" else [args.split]
    summaries = [prepare(split, args.limit_subjects, args.visibility_source) for split in splits]
    out = OUT / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "skullptor-realdenseface-v1", "summaries": summaries}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "splits": [(x["split"], x["subjects"]) for x in summaries]}, indent=2))


if __name__ == "__main__":
    main()
