"""Wave 1: full-resolution multi-scale, mirror-equivariant MediaPipe TTA on 3DWF RGB."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

BRIDGE = Path("/content/drive/MyDrive/face-studio-colab")
ROOT = Path("/content/workspace")
DATA = ROOT / "data/external_bench/3dwf"
OUT = ROOT / "artifacts/agent2_colab_explorer"
PAYLOAD_NAME = "agent2_wave1_3dwf_tta_payload.zip"
SCALES = (0.85, 1.0, 1.15)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def require_l4() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Wave 1 TTA must run on the Colab NVIDIA L4 worker")
    props = torch.cuda.get_device_properties(0)
    info = {"gpu": torch.cuda.get_device_name(0), "vramGiB": props.total_memory / 1024**3}
    if "L4" not in info["gpu"] or info["vramGiB"] < 20:
        raise RuntimeError(f"Expected NVIDIA L4 with 22 GiB, got {info}")
    return info


def install_mediapipe():
    if importlib.util.find_spec("mediapipe") is None:
        print("BOOTSTRAP pip install -q mediapipe Pillow", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mediapipe", "Pillow"], check=True)
    import mediapipe as mp
    from PIL import Image, ImageOps
    return mp, Image, ImageOps


def stage_payload() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "3dwf"
    if mode == "rdf11":
        manifest_name = "agent2_wave1_rdf11_tta_payload_manifest.json"
        payload_name = "agent2_wave1_rdf11_tta_payload.zip"
    elif mode == "rdf232":
        payload_name = "agent2_wave1_rdf232_tta_payload.zip"
    elif mode == "3dwf":
        manifest_name = "agent2_wave1_3dwf_tta_payload_manifest.json"
        payload_name = PAYLOAD_NAME
    else:
        raise ValueError(f"Unknown Wave 1 dataset mode: {mode}")
    path = BRIDGE / "data" / payload_name
    if mode == "rdf232":
        expected = "55c35e606095a9b51b38d08e05bf83fc6893baf7582ce52b3a86f9a6d4369723"
    else:
        manifest_name = ("agent2_wave1_rdf11_tta_payload_manifest.json" if mode == "rdf11"
                         else "agent2_wave1_3dwf_tta_payload_manifest.json")
        manifest_path = BRIDGE / "data" / manifest_name
        manifest_deadline = time.monotonic() + 300
        while not manifest_path.is_file() and time.monotonic() < manifest_deadline:
            print(f"Waiting for Drive manifest visibility: {manifest_name}", flush=True)
            time.sleep(5)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Drive manifest did not appear within 300s: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        item = next(row for row in manifest["packages"] if row["name"] == payload_name)
        expected = item["sha256"]
    deadline = time.monotonic() + (1800 if mode == "rdf232" else 300)
    while time.monotonic() < deadline:
        if path.is_file() and digest(path) == expected:
            break
        print("Waiting for exact Drive SHA-256 sync of TTA payload", flush=True)
        time.sleep(5)
    else:
        raise RuntimeError(f"Wave 1 Drive payload did not match its expected SHA-256: {payload_name}")
    with zipfile.ZipFile(path) as archive:
        archive.extractall(ROOT)
    print(f"Verified and unpacked {payload_name} sha256={expected}", flush=True)


def transformed_image(image, scale: float, flip: bool, Image, ImageOps):
    width, height = image.size
    scaled_w = max(1, round(width * scale))
    scaled_h = max(1, round(height * scale))
    resized = image.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
    offset_x = (width - scaled_w) // 2
    offset_y = (height - scaled_h) // 2
    canvas = Image.new("RGB", (width, height), (127, 127, 127))
    canvas.paste(resized, (offset_x, offset_y))
    if flip:
        canvas = ImageOps.mirror(canvas)
    return canvas, offset_x, offset_y


def detect_one(landmarker, mp, image, mirror: np.ndarray, scale: float, flip: bool, Image, ImageOps) -> np.ndarray | None:
    width, height = image.size
    view, offset_x, offset_y = transformed_image(image, scale, flip, Image, ImageOps)
    rgb = np.asarray(view, dtype=np.uint8)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
        return None
    points = np.asarray([(p.x, p.y, p.z) for p in result.face_landmarks[0][:478]], dtype=np.float32)
    if flip:
        mesh = points[:468][mirror].copy()
        mesh[:, 0] = 1.0 - mesh[:, 0]
        iris = points[468:].copy()
        iris[:, 0] = 1.0 - iris[:, 0]
        points = np.concatenate((mesh, iris), axis=0)
    points[:, 0] = (points[:, 0] * width - offset_x) / scale / width
    points[:, 1] = (points[:, 1] * height - offset_y) / scale / height
    points[:, 2] /= scale
    return points


def main() -> int:
    gpu = require_l4()
    mode = sys.argv[1] if len(sys.argv) > 1 else "3dwf"
    if mode == "rdf11":
        DATA = ROOT / "data/external_bench/agent2_rdf11"
        manifest_name = "input_manifest.json"
        mirror_name = "mirror_map_468.json"
        prefix = "agent2_wave1_flip_tta_rdf11"
        dataset_name = "RDF-11"
    elif mode == "3dwf":
        DATA = ROOT / "data/external_bench/3dwf"
        manifest_name = "five_view_auxiliary_manifest.json"
        mirror_name = "mirror_map_468.json"
        prefix = "agent2_wave1_flip_tta_3dwf"
        dataset_name = "3DWF"
    elif mode == "rdf232":
        DATA = ROOT / "data/external_bench/agent2_rdf232"
        manifest_name = "input_manifest.json"
        mirror_name = "mirror_map_468.json"
        prefix = "agent2_wave1_flip_tta_rdf232"
        dataset_name = "RDF-232 training cohort; detector stage only"
    else:
        raise ValueError(f"Unknown Wave 1 dataset mode: {mode}")
    stage_payload()
    mp, Image, ImageOps = install_mediapipe()
    manifest = json.loads((DATA / manifest_name).read_text(encoding="utf-8"))
    mirror_record = json.loads((DATA / mirror_name).read_text(encoding="utf-8"))
    mirror = np.asarray(mirror_record["indices"], dtype=np.int64)
    if mirror.shape != (468,) or not np.array_equal(mirror[mirror], np.arange(468)):
        raise ValueError("Expected an exact involutive 468-point canonical mirror map")
    subject_count = len(manifest["rows"])
    if not subject_count or any(len(row["views"]) != 5 for row in manifest["rows"]):
        raise ValueError("Expected evaluation subjects with five RGB views each")

    model = ROOT / "public/models/face_landmarker.task"
    model_hash = digest(model)
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        output_facial_transformation_matrixes=False,
    )
    raw = np.full((subject_count, 5, 478, 3), np.nan, dtype=np.float32)
    tta = np.full_like(raw, np.nan)
    view_sizes = np.zeros((subject_count, 5, 2), dtype=np.int32)
    view_rows = []
    started = time.monotonic()
    n_baseline_failed = 0
    incomplete_augmentations = 0
    no_symmetric_pair = 0

    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as landmarker:
        for subject_index, row in enumerate(manifest["rows"]):
            subject_rows = []
            for view_index, item in enumerate(row["views"]):
                path = DATA / item["rgb"]
                with Image.open(path) as handle:
                    image = handle.convert("RGB")
                width, height = image.size
                view_sizes[subject_index, view_index] = (width, height)
                variants: dict[tuple[float, bool], np.ndarray] = {}
                for scale in SCALES:
                    for flip in (False, True):
                        variants[(scale, flip)] = detect_one(landmarker, mp, image, mirror, scale, flip,
                                                             Image, ImageOps)
                baseline = variants[(1.0, False)]
                good = [value for value in variants.values() if value is not None]
                paired_scales = [scale for scale in SCALES
                                 if variants[(scale, False)] is not None and variants[(scale, True)] is not None]
                if baseline is None:
                    n_baseline_failed += 1
                    subject_rows.append({"view": view_index, "baselineDetected": False,
                                         "detectedVariants": len(good), "pairedScales": paired_scales})
                    continue
                if len(good) != len(SCALES) * 2:
                    incomplete_augmentations += 1
                raw[subject_index, view_index] = baseline
                mesh_variants = np.stack([variants[(scale, flip)][:468] for scale in paired_scales
                                          for flip in (False, True)]) if paired_scales else baseline[None, :468]
                if not paired_scales:
                    no_symmetric_pair += 1
                iris_values = [variants[(scale, False)][468:] for scale in SCALES
                               if variants[(scale, False)] is not None]
                iris_variants = np.stack(iris_values) if iris_values else baseline[None, 468:]
                fused = np.empty((478, 3), dtype=np.float32)
                fused[:468] = np.median(mesh_variants, axis=0)
                # Iris landmarks use unflipped multiscale detections; only the
                # 468-point mesh has an exact canonical mirror map.
                fused[468:] = np.median(iris_variants, axis=0)
                tta[subject_index, view_index] = fused
                span_px = max(float(np.ptp(baseline[:468, 0]) * width), 1e-6)
                shift_px = np.linalg.norm(fused[:468, :2] - baseline[:468, :2], axis=1) * width
                variant_error = [
                    float(np.sqrt(np.mean(np.sum((value[:468, :2] - baseline[:468, :2]) ** 2, axis=1))) * width)
                    for value in good
                ]
                subject_rows.append({
                    "view": view_index,
                    "baselineDetected": True,
                    "allSixDetected": len(good) == len(SCALES) * 2,
                    "detectedVariants": len(good),
                    "pairedScales": paired_scales,
                    "usedBaselineFallback": not bool(paired_scales),
                    "baselineToTtaMeanShiftPx": float(shift_px.mean()),
                    "baselineToTtaRmsShiftPx": float(np.sqrt(np.mean(shift_px ** 2))),
                    "baselineToTtaMeanShiftPercentFaceWidth": float(shift_px.mean() / span_px * 100),
                    "detectedVariantMeanRmsDisagreementPx": float(np.mean(variant_error)),
                })
            view_rows.append({"identity": row["identity"], "views": subject_rows})
            if (subject_index + 1) % 10 == 0:
                print(f"TTA detected {subject_index + 1}/{subject_count} subjects; baseline failures={n_baseline_failed}; incomplete augmentations={incomplete_augmentations}", flush=True)

    valid = np.isfinite(raw).all(axis=(2, 3)) & np.isfinite(tta).all(axis=(2, 3))
    displacement = np.linalg.norm(tta[:, :, :468, :2] - raw[:, :, :468, :2], axis=-1)
    displacement_px = displacement * view_sizes[:, :, 0, None]
    per_view = displacement_px[valid]
    result = {
        "status": "COMPLETE" if n_baseline_failed == 0 else "PARTIAL",
        "experiment": prefix,
        "dataset": dataset_name,
        "subjects": subject_count,
        "viewsPerSubject": 5,
        "validViews": int(valid.sum()),
        "failedViews": n_baseline_failed,
        "incompleteAugmentationViews": incomplete_augmentations,
        "viewsWithoutAnyCompleteFlipPair": no_symmetric_pair,
        "method": "full-resolution RGB; 0.85/1.00/1.15 center scale; original and horizontal mirror; inverse image transform; exact canonical 468-point MIRROR_MAP; componentwise median. Iris points use unflipped scales only.",
        "inferenceUsesCameraCalibrationOrCameraIds": False,
        "metricBoundary": "TTA detector self-consistency only; not a 2D accuracy or 3D reconstruction gain claim.",
        "mirrorMapSource": mirror_record["source"],
        "mirrorMapSize": int(len(mirror)),
        "mirrorMapInvolutionVerified": bool(np.array_equal(mirror[mirror], np.arange(468))),
        "faceLandmarkerSha256": model_hash,
        "scaleValues": list(SCALES),
        "variantsPerImage": len(SCALES) * 2,
        "fullSixVariantViews": int(sum(1 for s in view_rows for r in s["views"] if r.get("allSixDetected"))),
        "meanBaselineToTtaRmsShiftPx": float(np.mean([r["baselineToTtaRmsShiftPx"] for s in view_rows for r in s["views"] if r.get("baselineDetected")])),
        "meanDetectedVariantRmsDisagreementPx": float(np.mean([r["detectedVariantMeanRmsDisagreementPx"] for s in view_rows for r in s["views"] if r.get("baselineDetected")])),
        "medianPerLandmarkTtaShiftPx": float(np.median(per_view)) if len(per_view) else None,
        "elapsedSeconds": float(time.monotonic() - started),
        "gpu": gpu,
        "rows": view_rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT / f"{prefix}_result.json"
    npz_path = OUT / f"{prefix}_landmarks.npz"
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with npz_path.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, identity=np.asarray([row["identity"] for row in manifest["rows"]]),
                            raw_l4=raw, tta=tta, view_sizes=view_sizes)
    npz_path.with_suffix(".partial").replace(npz_path)
    print(json.dumps({key: result[key] for key in ("status", "subjects", "validViews", "failedViews",
                                                    "meanBaselineToTtaRmsShiftPx",
                                                    "meanDetectedVariantRmsDisagreementPx", "fullSixVariantViews", "elapsedSeconds", "gpu")},
                     indent=2), flush=True)
    print(json_path, flush=True)
    return 0 if n_baseline_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
