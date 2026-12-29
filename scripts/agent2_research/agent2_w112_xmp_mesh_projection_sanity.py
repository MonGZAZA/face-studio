"""W112: test documented XMP-to-LOD2 projection conventions against RGB foreground."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path('/content/workspace')
WORK = ROOT / 'agent2_w112_xmp_projection_sanity'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w112_xmp_mesh_projection_sanity_result.json'
REPO = 'digitalrealitylab/HSRD-100'
PREFIX = 'data/HSR0040/HSR0040-Body-004'
CAMERA_STEM = 'HSR0040-Body-004_A17'
TASK = ROOT / 'agent2_w107_hsrd_pilot/pose_landmarker_full.task'


def download(url: str, path: Path, expected: int) -> dict:
    h = hashlib.sha256()
    n = 0
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req, timeout=300) as src, path.open('wb') as dst:
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
            h.update(chunk)
            n += len(chunk)
    if n != expected:
        raise RuntimeError(f'expected {expected} bytes, got {n}')
    return {'bytes': n, 'sha256': h.hexdigest()}


def tag(text: str, name: str) -> str:
    m = re.search(rf'xcr:{name}="([^"]+)"', text)
    if not m:
        raise RuntimeError(f'missing XMP attribute {name}')
    return m.group(1)


def vector(text: str, name: str, n: int) -> np.ndarray:
    m = re.search(rf'<xcr:{name}>([^<]+)</xcr:{name}>', text)
    if not m:
        raise RuntimeError(f'missing XMP element {name}')
    values = np.fromstring(m.group(1), sep=' ')
    if len(values) != n:
        raise RuntimeError(f'{name} expected {n} values, got {len(values)}')
    return values


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W112 requires Colab Pro NVIDIA L4')
    start = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}/tree/main/{PREFIX}?recursive=true&expand=true', timeout=90) as r:
        tree = json.loads(r.read())
    photo = next(x for x in tree if x.get('path', '').endswith('-Photos.zip') and (x.get('size') or 0) > 1000)
    scan = next(x for x in tree if x.get('path', '').endswith('-Scan-LOD2.zip') and (x.get('size') or 0) > 1000)
    pz, sz = WORK / 'agent2_photos.zip', WORK / 'agent2_scan.zip'
    p_hash = ({'bytes': pz.stat().st_size, 'reusedColabScratch': True} if pz.exists() and pz.stat().st_size == int(photo['size'])
              else download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{photo["path"]}', pz, int(photo['size'])))
    s_hash = ({'bytes': sz.stat().st_size, 'reusedColabScratch': True} if sz.exists() and sz.stat().st_size == int(scan['size'])
              else download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{scan["path"]}', sz, int(scan['size'])))
    with zipfile.ZipFile(pz) as z:
        image_bytes = z.read(next(x for x in z.infolist() if x.filename.casefold() == (CAMERA_STEM + '.jpg').casefold()))
        xmp = z.read(next(x for x in z.infolist() if x.filename.casefold() == (CAMERA_STEM + '.xmp').casefold())).decode('utf-8')
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    with zipfile.ZipFile(sz) as z:
        obj = next(x for x in z.infolist() if x.filename.lower().endswith('.obj'))
        xyz = []
        with z.open(obj) as stream:
            for raw in stream:
                if raw.startswith(b'v '):
                    vals = raw.decode('ascii', errors='ignore').split()
                    if len(vals) >= 4:
                        xyz.append([float(vals[1]), float(vals[2]), float(vals[3])])
    points = np.asarray(xyz, dtype=np.float64)
    R = vector(xmp, 'Rotation', 9).reshape(3, 3)
    C = vector(xmp, 'Position', 3)
    focal35 = float(tag(xmp, 'FocalLength35mm'))
    ppu = float(tag(xmp, 'PrincipalPointU'))
    ppv = float(tag(xmp, 'PrincipalPointV'))
    fpx = focal35 / 36.0 * width
    cx = width * (0.5 + ppu)
    cy = height * (0.5 + ppv)

    if not TASK.exists():
        raise RuntimeError('MediaPipe PoseLandmarker asset missing from Colab workspace')
    scale = min(1.0, 1600 / max(width, height))
    detector_image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
    options = vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),
        running_mode=vision.RunningMode.IMAGE, num_poses=1, output_segmentation_masks=True)
    with vision.PoseLandmarker.create_from_options(options) as detector:
        det = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(detector_image, cv2.COLOR_BGR2RGB)))
    if not det.pose_landmarks:
        raise RuntimeError('Image-only head landmarks unavailable')
    if det.segmentation_masks:
        mask_small = np.asarray(det.segmentation_masks[0].numpy_view(), dtype=np.float32)
        mask = cv2.resize(mask_small, (width, height), interpolation=cv2.INTER_LINEAR) >= 0.5
    else:
        mask = np.zeros((height, width), dtype=bool)
    landmarks = det.pose_landmarks[0]
    head_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    lx = np.array([landmarks[i].x * width for i in head_ids])
    ly = np.array([landmarks[i].y * height for i in head_ids])
    head_box = [float(lx.min()), float(ly.min()), float(lx.max()), float(ly.max())]
    # Include the head outline beyond MediaPipe's sparse facial landmarks.
    margin_x = max(20.0, (head_box[2] - head_box[0]) * 0.8)
    margin_y = max(20.0, (head_box[3] - head_box[1]) * 0.8)
    head_box = [max(0.0, head_box[0] - margin_x), max(0.0, head_box[1] - margin_y),
                min(float(width), head_box[2] + margin_x), min(float(height), head_box[3] + margin_y)]

    variants = []
    transforms = {
        'R_transpose_world_minus_camera_center': (points - C) @ R,
        'R_world_minus_camera_center': (points - C) @ R.T,
    }
    for name, cam in transforms.items():
        for sx, sy, szz in [(1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1),
                           (1, 1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, -1)]:
            q = cam * np.array([sx, sy, szz])[None, :]
            positive = q[:, 2] > 1e-5
            u = np.full(len(q), np.nan); v = np.full(len(q), np.nan)
            u[positive] = fpx * q[positive, 0] / q[positive, 2] + cx
            v[positive] = fpx * q[positive, 1] / q[positive, 2] + cy
            inside = positive & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            ix = np.clip(np.rint(np.nan_to_num(u)).astype(np.int64), 0, width - 1)
            iy = np.clip(np.rint(np.nan_to_num(v)).astype(np.int64), 0, height - 1)
            in_head_box = inside & (u >= head_box[0]) & (u <= head_box[2]) & (v >= head_box[1]) & (v <= head_box[3])
            fg = inside & mask[iy, ix]
            if inside.any():
                bb = [float(np.nanmin(u[inside])), float(np.nanmin(v[inside])),
                      float(np.nanmax(u[inside])), float(np.nanmax(v[inside]))]
                fg_fraction = float(fg.sum() / inside.sum())
            else:
                bb, fg_fraction = None, 0.0
            variants.append({'rotationInterpretation': name, 'axisSigns': [sx, sy, szz],
                'positiveDepthVertexFraction': float(positive.mean()), 'inFrameVertexFraction': float(inside.mean()),
                'projectedBoundsPx': bb, 'foregroundAgreementAmongInFrameVertices': fg_fraction,
                'headBoxAgreementAmongInFrameVertices': float(in_head_box.sum() / inside.sum()) if inside.any() else 0.0})
    variants.sort(key=lambda x: (x['headBoxAgreementAmongInFrameVertices'], x['foregroundAgreementAmongInFrameVertices'], x['inFrameVertexFraction']), reverse=True)
    result = {
        'experiment': 'agent2_w112_xmp_mesh_projection_sanity', 'status': 'COMPLETE',
        'gpu': torch.cuda.get_device_name(0), 'posePrefix': PREFIX, 'cameraImage': CAMERA_STEM,
        'imageShape': [height, width], 'xmp': {'posePrior': tag(xmp, 'PosePrior'), 'coordinates': tag(xmp, 'Coordinates'),
            'calibrationPrior': tag(xmp, 'CalibrationPrior'), 'distortionModel': tag(xmp, 'DistortionModel'),
            'focalLength35mm': focal35, 'intrinsicsProjectionUsed': 'f_px=focalLength35mm/36*imageWidth; principal point as image-center plus normalized XMP offset; distortion omitted in this coarse test'},
        'scanObj': {'name': obj.filename, 'vertices': len(points)},
        'imageOnlyPoseDetected': True, 'imageOnlySegmentationAvailable': bool(det.segmentation_masks),
        'imageOnlyForegroundMaskFraction': float(mask.mean()),
        'imageOnlyHeadBoxPx': head_box,
        'candidateConventionScores': variants,
        'photoArchive': p_hash, 'scanArchive': s_hash, 'archivesRemovedAfterInspection': True,
        'runtimeSec': round(time.monotonic() - start, 2),
        'claimBoundary': 'coarse convention sanity only; no optimized camera fit, no model input calibration, no scan-accuracy result',
    }
    pz.unlink(missing_ok=True); sz.unlink(missing_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
