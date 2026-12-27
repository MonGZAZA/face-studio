"""Extract compact DINOv2-Small landmark-aligned features from RDF RGB views."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
MODEL_ID = 'facebook/dinov2-small'
PATCH_SIDE = 16  # 224-pixel input / 14-pixel DINOv2 patch
FEATURE_DIM = 64
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def square_face_crop(rgb: np.ndarray, landmarks: np.ndarray):
    height, width = rgb.shape[:2]
    xy = np.asarray(landmarks, dtype=np.float32)[:, :2] * (width, height)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    side = max(float(np.max(hi - lo)) * 1.35, 16.0)
    center = (lo + hi) * 0.5
    left, top = center - side * 0.5
    crop = Image.fromarray(rgb).crop((int(np.floor(left)), int(np.floor(top)),
                                      int(np.ceil(left + side)), int(np.ceil(top + side))))
    crop = crop.resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(((arr - MEAN) / STD).transpose(2, 0, 1).copy())
    loc = (xy - np.asarray((left, top), dtype=np.float32)) / side
    return tensor, np.clip(loc, 0.0, 1.0)


def sample_patch_features(grid: np.ndarray, xy: np.ndarray) -> np.ndarray:
    h, w, dim = grid.shape
    px = np.clip(xy[:, 0] * (w - 1), 0, w - 1)
    py = np.clip(xy[:, 1] * (h - 1), 0, h - 1)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = (px - x0)[:, None], (py - y0)[:, None]
    return ((1 - ax) * (1 - ay) * grid[y0, x0] + ax * (1 - ay) * grid[y0, x1] +
            (1 - ax) * ay * grid[y1, x0] + ax * ay * grid[y1, x1]).reshape(len(xy), dim)


def main() -> int:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('DINOv2 feature extraction requires Colab NVIDIA L4')
    started = time.monotonic()
    gpu = {'name': torch.cuda.get_device_name(0),
           'vramGiB': torch.cuda.get_device_properties(0).total_memory / 1024**3}
    print(f'Loading {MODEL_ID} on {gpu["name"]}', flush=True)
    model = AutoModel.from_pretrained(MODEL_ID).eval().to('cuda')
    if int(model.config.hidden_size) != 384 or int(model.config.patch_size) != 14:
        raise ValueError(f'Unexpected DINOv2-Small config: {model.config}')
    rng = np.random.default_rng(261228)
    projection = np.asarray(
        rng.standard_normal((384, FEATURE_DIM), dtype=np.float32) / np.sqrt(FEATURE_DIM),
        dtype=np.float32)
    projection_t = torch.as_tensor(projection, device='cuda')
    cohorts = ('rdf232', 'rdf11')
    records = []
    for cohort in cohorts:
        base_name = f'agent2_wave1_flip_tta_{cohort}_landmarks.npz'
        with np.load(ART / base_name, allow_pickle=False) as source:
            ids = source['identity'].astype(str).tolist()
            raw = source['raw_l4'].astype(np.float32)
        data_root = ROOT / 'data/external_bench' / f'agent2_{cohort}'
        manifest = json.loads((data_root / 'input_manifest.json').read_text(encoding='utf-8'))
        if ids != [str(row['identity']) for row in manifest['rows']] or raw.shape[1:] != (5, 478, 3):
            raise ValueError(f'{cohort} landmark and RGB manifest order/shape mismatch')
        images, coords, metadata = [], [], []
        for subject_index, subject_row in enumerate(manifest['rows']):
            for view in subject_row['views']:
                view_id = int(view['viewIndex'])
                with Image.open(data_root / view['rgb']) as image:
                    rgb = np.asarray(image.convert('RGB'))
                tensor, face_xy = square_face_crop(rgb, raw[subject_index, view_id, :468])
                images.append(tensor)
                coords.append(face_xy)
                metadata.append({'cohort': cohort, 'identity': str(subject_row['identity']),
                                 'subject': int(subject_row['subject']), 'viewIndex': view_id})
        extracted = np.zeros((len(images), 468, FEATURE_DIM), dtype=np.float16)
        with torch.inference_mode():
            for start in range(0, len(images), 8):
                batch = torch.stack(images[start:start + 8]).to('cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hidden = model(pixel_values=batch).last_hidden_state[:, 1:, :].float()
                if hidden.shape[1] != PATCH_SIDE * PATCH_SIDE:
                    raise ValueError(f'Unexpected DINOv2 patch grid: {tuple(hidden.shape)}')
                projected = hidden @ projection_t
                patch_maps = projected.cpu().numpy().reshape(-1, PATCH_SIDE, PATCH_SIDE, FEATURE_DIM)
                for offset, grid in enumerate(patch_maps):
                    extracted[start + offset] = sample_patch_features(grid, coords[start + offset]).astype(np.float16)
                if (start + len(patch_maps)) % 80 == 0 or start + len(patch_maps) == len(images):
                    print(f'DINOv2 {cohort}: {min(start + len(patch_maps), len(images))}/{len(images)} views', flush=True)
                del batch, hidden, projected
        records.append((metadata, extracted))

    all_meta = [row for metadata, _ in records for row in metadata]
    all_features = np.concatenate([features for _, features in records], axis=0)
    ART.mkdir(parents=True, exist_ok=True)
    output = ART / 'agent2_wave2_dinov2_small_landmark_features.npz'
    with output.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, features=all_features,
                            cohort=np.asarray([row['cohort'] for row in all_meta], dtype=str),
                            identity=np.asarray([row['identity'] for row in all_meta], dtype=str),
                            subject=np.asarray([row['subject'] for row in all_meta], dtype=np.int32),
                            viewIndex=np.asarray([row['viewIndex'] for row in all_meta], dtype=np.int8),
                            patchSide=np.asarray(PATCH_SIDE, dtype=np.int16),
                            featureDim=np.asarray(FEATURE_DIM, dtype=np.int16),
                            projection=np.asarray(projection, dtype=np.float32))
    output.with_suffix('.partial').replace(output)
    result = {'status': 'COMPLETE', 'model': MODEL_ID, 'checkpointUse': 'frozen inference only',
              'feature': 'per-view DINOv2-Small patch embeddings bilinearly sampled at raw MediaPipe-468 landmarks after a square face crop; fixed seed-261228 random projection 384 to 64 dimensions',
              'cohorts': {cohort: {'subjects': len(meta) // 5, 'views': len(meta)} for cohort, (meta, _) in zip(cohorts, records)},
              'featureShape': list(all_features.shape), 'storageDtype': 'float16',
              'cameraCalibrationOrIdsUsed': False, 'scanTargetsUsedForExtraction': False,
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started,
              'claimBoundary': 'Feature extraction only. Any supervised residual mapper must fit and tune within RDF-232 subject-disjoint folds; RDF-11 remains evaluation-only.'}
    (ART / 'agent2_wave2_dinov2_small_extract_result.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
