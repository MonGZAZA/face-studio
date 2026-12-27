"""Evaluate the RDF-232-trained tiny DINO student on locked RDF-11."""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path('/content/workspace')
sys.path.insert(0, str(ROOT / 'research'))
from agent2_wave1_tta_surface_l4 import guard_proposal
from cgf_net import closest_point_on_scan_gpu

ART = ROOT / 'artifacts/agent2_colab_explorer'
WEIGHTS = ART / 'agent2_wave2_dinov2_student_64x64_weights.npz'
DRIVE_WEIGHTS = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave2_dinov2_student_64x64_weights.npz')
OUT = ART / 'agent2_wave2_dinov2_student_locked_rdf11_result.json'
PRED = ART / 'agent2_wave2_dinov2_student_locked_rdf11_predictions.npz'
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class TinyFiveViewStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(15, 15, 3, stride=2, padding=1, groups=15, bias=False),
            nn.Conv2d(15, 24, 1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, 3, stride=2, padding=1, groups=24, bias=False),
            nn.Conv2d(24, 32, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32, bias=False),
            nn.Conv2d(32, 32, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(32, 32), nn.ReLU(inplace=True), nn.Linear(32, 468 * 3),
        )

    def forward(self, image):
        return self.encoder(image).reshape(-1, 468, 3)


def face_crop(rgb, points):
    h, w = rgb.shape[:2]
    xy = np.asarray(points, dtype=np.float32)[:, :2] * (w, h)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    side = max(float(np.max(hi - lo)) * 1.35, 16.0)
    center = (lo + hi) * 0.5
    left, top = center - side * 0.5
    crop = Image.fromarray(rgb).crop((int(np.floor(left)), int(np.floor(top)),
                                      int(np.ceil(left + side)), int(np.ceil(top + side))))
    arr = np.asarray(crop.resize((64, 64), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)


def ratio(points):
    return np.linalg.norm(points[..., 0, :] - points[..., 1, :], axis=-1) / np.maximum(
        np.linalg.norm(points[..., 2, :] - points[..., 3, :], axis=-1), 1e-12)


def ape(prediction, reference):
    return 100.0 * np.abs(prediction / np.maximum(reference, 1e-12) - 1.0)


def bootstrap(candidate, raw, seed):
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(raw, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(len(delta), size=(10_000, len(delta)))].mean(axis=1)
    ci = np.quantile(means, (0.025, 0.975))
    return {'pairedDeltaCandidateMinusRaw': float(delta.mean()), 'ci95': [float(ci[0]), float(ci[1])],
            'subjects': len(delta), 'bootstrapResamples': 10_000}


def scan_rms(meshes, scans, scan_faces):
    values = np.zeros(len(meshes), dtype=np.float64)
    with torch.no_grad():
        for index, (mesh, scan) in enumerate(zip(meshes, scans)):
            p = torch.as_tensor(mesh, dtype=torch.float32, device=DEVICE)
            s = torch.as_tensor(scan, dtype=torch.float32, device=DEVICE)
            _, _, distance = closest_point_on_scan_gpu(p, s, scan_faces, chunk=768)
            values[index] = float(torch.sqrt(torch.mean(distance * distance)).item() * 10.0)
            print(f'Student locked exact scan scoring {index + 1}/{len(meshes)}', flush=True)
    return values


def main():
    started = time.monotonic()
    if DEVICE.type != 'cuda' or 'L4' not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError('Locked student evaluation requires Colab NVIDIA L4')
    gpu = {'name': torch.cuda.get_device_name(DEVICE),
           'vramGiB': torch.cuda.get_device_properties(DEVICE).total_memory / 1024**3}
    if not WEIGHTS.is_file() and DRIVE_WEIGHTS.is_file():
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DRIVE_WEIGHTS, WEIGHTS)
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f'RDF-232 trained student weights missing: {WEIGHTS}')
    model = TinyFiveViewStudent().to(DEVICE)
    with np.load(WEIGHTS, allow_pickle=False) as z:
        state = {key: torch.from_numpy(z[key].copy()) for key in z.files}
    model.load_state_dict(state, strict=True)
    model.eval()
    params = sum(p.numel() for p in model.parameters())

    cache = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
    manifest_path = ROOT / 'data/external_bench/agent2_rdf11/input_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    base_path = ART / 'agent2_wave1_flip_tta_rdf11_landmarks.npz'
    with np.load(base_path, allow_pickle=False) as z:
        ids = z['identity'].astype(str).tolist()
        raw_lm = z['raw_l4'].astype(np.float32)
    if ids != [str(row['identity']) for row in manifest['rows']] or raw_lm.shape != (11, 5, 478, 3):
        raise ValueError('Locked RDF-11 manifest and five-view raw landmarks are misaligned')
    crops = np.empty((len(ids), 15, 64, 64), dtype=np.float32)
    data_root = ROOT / 'data/external_bench/agent2_rdf11'
    for i, row in enumerate(manifest['rows']):
        for view in row['views']:
            v = int(view['viewIndex'])
            with Image.open(data_root / view['rgb']) as image:
                rgb = np.asarray(image.convert('RGB'))
            crops[i, v * 3:(v + 1) * 3] = face_crop(rgb, raw_lm[i, v, :468])
    with torch.inference_mode():
        delta = model(torch.as_tensor(crops, dtype=torch.float32, device=DEVICE)).cpu().numpy() / 10.0
    length = np.linalg.norm(delta, axis=-1, keepdims=True)
    delta *= np.minimum(1.0, 0.15 / np.maximum(length, 1e-12))

    va_ids = cache['va_b_subject'].astype(int)
    subject_ids = np.asarray([int(identity.rsplit('_', 1)[1]) for identity in ids], dtype=int)
    if not np.array_equal(subject_ids, va_ids):
        raise ValueError('Locked student input IDs do not match RDF-11 geometric cache')
    with np.load(ART / 'agent2_wave1_flip_tta_rdf11_surface_predictions.npz', allow_pickle=False) as z:
        surface_ids, raw = z['subject'].astype(int), z['CGF_v9_raw'].astype(np.float32)
    if not np.array_equal(surface_ids, va_ids):
        raise ValueError('Locked CGF-v9 baseline rows do not match RDF-11')
    with np.load(ART / 'agent2_wave1_flip_tta_rdf11_fuseshape.npz', allow_pickle=False) as z:
        faces = z['triangles'].astype(np.int64)
    candidate, guard = guard_proposal(raw + delta, raw, faces)
    target = cache['va_b_target'].astype(np.float32)
    labels = cache['region_labels'].astype(int)
    refs = cache['va_b_ref_ratio'].astype(np.float64)
    raw_ratio, candidate_ratio = ratio(raw[:, ANCHORS]), ratio(candidate[:, ANCHORS])
    target_ratio = ratio(target[:, ANCHORS])
    mm = lambda x: x * 10.0
    raw_metrics = {
        'wholeRmseMm': np.sqrt(np.mean(np.sum((mm(raw - target)) ** 2, axis=-1), axis=1)),
        'noseRmseMm': np.sqrt(np.mean(np.sum((mm(raw - target)[:, labels == 3]) ** 2, axis=-1), axis=1)),
        'refRatioApePercent': ape(raw_ratio, refs), 'baryRefApePercent': ape(raw_ratio, target_ratio),
    }
    candidate_metrics = {
        'wholeRmseMm': np.sqrt(np.mean(np.sum((mm(candidate - target)) ** 2, axis=-1), axis=1)),
        'noseRmseMm': np.sqrt(np.mean(np.sum((mm(candidate - target)[:, labels == 3]) ** 2, axis=-1), axis=1)),
        'refRatioApePercent': ape(candidate_ratio, refs), 'baryRefApePercent': ape(candidate_ratio, target_ratio),
    }
    scans_cache = np.load(ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz', allow_pickle=False)
    scan_ids = scans_cache['va_sids'].astype(int)
    positions = {int(sid): i for i, sid in enumerate(scan_ids)}
    if set(positions) != set(va_ids.tolist()):
        raise ValueError('Registered locked RDF-11 5023 scans are incomplete')
    scans = np.stack([scans_cache['va_verts'][positions[int(sid)]] for sid in va_ids]).astype(np.float32)
    scan_faces = torch.as_tensor(scans_cache['faces'].astype(np.int64), device=DEVICE)
    raw_metrics['predTo5023TriangleRmseMm'] = scan_rms(raw, scans, scan_faces)
    candidate_metrics['predTo5023TriangleRmseMm'] = scan_rms(candidate, scans, scan_faces)
    paired = {key: bootstrap(candidate_metrics[key], raw_metrics[key], 261241) for key in raw_metrics}
    rows = [{'subject': int(va_ids[i]), 'refRatio': float(refs[i]), 'baryRef': float(target_ratio[i]),
             'rawTgtRatio': float(raw_ratio[i]), 'studentTgtRatio': float(candidate_ratio[i]),
             'raw': {k: float(v[i]) for k, v in raw_metrics.items()},
             'studentGuarded': {k: float(v[i]) for k, v in candidate_metrics.items()}}
            for i in range(len(va_ids))]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave2_dinov2_student_locked_rdf11',
              'dataset': 'RDF-11 locked evaluation only; student trained on RDF-232 cross-fitted DINO teacher residuals',
              'subjects': len(va_ids), 'parameterCount': params, 'inputCrop': [64, 64],
              'trainingUsesRdf11Targets': False, 'pairedStudentMinusRaw': paired,
              'topologyGuard': guard, 'retainedTriangleFlips': guard['retainedTriangleFlips'],
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started, 'rows': rows,
              'claimBoundary': 'Locked accuracy and topology evaluation only; browser TypeScript port and latency remain unmeasured.'}
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, subject=va_ids, raw=raw, student_guarded=candidate,
                            student_delta=delta, ref_ratio=refs, bary_ref=target_ratio)
    PRED.with_suffix('.partial').replace(PRED)
    print(json.dumps({'status': result['status'], 'parameterCount': params,
                      'pairedStudentMinusRaw': paired, 'retainedTriangleFlips': result['retainedTriangleFlips'],
                      'elapsedSeconds': result['elapsedSeconds']}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
