"""W159 Pixel3DMM canonical-frame five-view consistency on Colab Pro L4."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path('/content/workspace')
DATA = ROOT / 'agent2_wave5_rdf232_data'
PARTS = Path('/content/drive/MyDrive/face-studio-colab/data')
CODE = ROOT / '.cache/agent2_w158/pixel3dmm'
MODEL = ROOT / '.cache/agent2_w158/normals.ckpt'
MODEL_URL = 'https://huggingface.co/SimonGiebenhain/Pixel3dmm/resolve/main/normals.ckpt'
MODEL_BYTES = 1_469_022_184
MODEL_SHA256 = 'e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da'
OFFICIAL_CODE = 'https://github.com/SimonGiebenhain/pixel3dmm.git'
FACE_TASK_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
W156_BASELINE = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_w156_david_pose_canonical_normal_consistency.json')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w159_pixel3dmm_five_view_normal_consistency.json'
PROGRESS = ROOT / 'artifacts/agent2_colab_explorer/agent2_w159_pixel3dmm_five_view_normal_consistency_progress.json'
SEED = 20261229
VIEWS = 5
LANDMARKS = 468
SIDE_FACTOR = 1.8


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require_l4():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W159 requires the Colab Pro NVIDIA L4 worker.')
    p = torch.cuda.get_device_properties(0)
    return {'gpuName': p.name, 'vramGiB': round(p.total_memory / 1024**3, 2),
            'cudaVersion': torch.version.cuda}


def ensure_model():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL.is_file():
        tmp = MODEL.with_suffix('.ckpt.part')
        request = urllib.request.Request(MODEL_URL, headers={'User-Agent': 'FaceStudioResearch/1.0'})
        with urllib.request.urlopen(request, timeout=180) as response, tmp.open('wb') as dst:
            if int(response.headers.get('Content-Length', '0')) != MODEL_BYTES:
                raise RuntimeError('Pixel3DMM checkpoint size header failed frozen contract')
            while block := response.read(8 << 20):
                dst.write(block)
        if tmp.stat().st_size != MODEL_BYTES or sha256(tmp) != MODEL_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError('Pixel3DMM checkpoint failed frozen size/hash contract')
        tmp.replace(MODEL)
    if MODEL.stat().st_size != MODEL_BYTES or sha256(MODEL) != MODEL_SHA256:
        raise RuntimeError('Staged Pixel3DMM checkpoint failed frozen size/hash contract')


def ensure_code():
    if not (CODE / 'src/pixel3dmm/lightning/p3dmm_system.py').is_file():
        CODE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--depth', '1', OFFICIAL_CODE, str(CODE)], check=True, timeout=180)
    return subprocess.check_output(['git', '-C', str(CODE), 'rev-parse', 'HEAD'], text=True).strip()


def ensure_packages():
    required = {'pytorch_lightning': 'pytorch-lightning>=2.2,<3', 'timm': 'timm>=1.0,<2',
                'omegaconf': 'omegaconf>=2.3,<3', 'environs': 'environs>=11,<15',
                'einops': 'einops>=0.8,<1'}
    missing = [pkg for mod, pkg in required.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-input', '--retries', '1', '--timeout', '60', *missing],
                       check=True, timeout=600)
        importlib.invalidate_caches()
    try:
        mp = importlib.import_module('mediapipe')
    except ModuleNotFoundError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-input', '--retries', '1', '--timeout', '45', 'mediapipe'],
                       check=True, timeout=300)
        importlib.invalidate_caches()
        mp = importlib.import_module('mediapipe')
    if not hasattr(mp, 'tasks') or not hasattr(mp.tasks, 'vision'):
        raise RuntimeError(f'MediaPipe {getattr(mp, "__version__", "unknown")} lacks Tasks Vision API')
    return mp


def yaw_from_landmarks(lm_px: np.ndarray) -> float:
    span = max(abs(float(lm_px[263, 0] - lm_px[33, 0])), 1e-5)
    return float(np.clip((float(lm_px[1, 0]) - (lm_px[33, 0] + lm_px[263, 0]) * .5) / span * 105., -75., 75.))


def pick_five(items):
    order = sorted(range(len(items)), key=lambda i: (items[i]['yaw'], items[i]['rgbHash']))
    targets = np.quantile([items[i]['yaw'] for i in order], np.linspace(0., 1., VIEWS))
    chosen = []
    for target in targets:
        candidates = [i for i in order if i not in chosen]
        chosen.append(min(candidates, key=lambda i: (abs(items[i]['yaw'] - target), items[i]['rgbHash'])))
    return chosen


def crop_rgb_and_points(bgr: np.ndarray, lm_norm: np.ndarray):
    h, w = bgr.shape[:2]
    xy = lm_norm[:, :2].astype(np.float64) * np.asarray([w, h])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    side = int(math.ceil(SIDE_FACTOR * float(max(hi[0] - lo[0], hi[1] - lo[1]))))
    if side < 16:
        raise RuntimeError('MediaPipe face box too small for frozen crop')
    cx, cy = (lo + hi) * .5
    x0, y0 = int(math.floor(cx - side * .5)), int(math.floor(cy - side * .5))
    x1, y1 = x0 + side, y0 + side
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - w), max(0, y1 - h)
    padded = cv2.copyMakeBorder(bgr, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
    crop = padded[y0 + pt:y1 + pt, x0 + pl:x1 + pl]
    if crop.shape[:2] != (side, side):
        raise RuntimeError(f'Crop construction failed: {crop.shape}, expected {side}')
    crop_rgb = cv2.cvtColor(cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    px = (xy[:, 0] - x0) * (512. / side)
    py = (xy[:, 1] - y0) * (512. / side)
    points = np.stack([np.rint(px), np.rint(py)], axis=1).astype(np.int64)
    if np.any(points < 0) or np.any(points >= 512):
        raise RuntimeError('Landmark escaped the frozen Pixel3DMM crop')
    return crop_rgb, points, {'sidePx': side, 'sideFactor': SIDE_FACTOR,
                              'faceBoxPx': [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]}


def run_normals(model, crop_rgb: np.ndarray):
    x = torch.from_numpy(crop_rgb.astype(np.float32) / 255.)[None, None].to('cuda')
    xm = torch.flip(x, dims=[3])
    with torch.inference_mode():
        a, _ = model.net({'tar_rgb': x})
        b, _ = model.net({'tar_rgb': xm})
    if 'normals' not in a or 'normals' not in b:
        raise RuntimeError('Pixel3DMM output lacks the normals channel')
    na = a['normals'][0, 0]
    nb = torch.flip(b['normals'][0, 0], dims=[2]).clone()
    nb[0] *= -1
    n = ((na + nb) * .5).permute(1, 2, 0).float()
    n = torch.nn.functional.normalize(n, dim=-1, eps=1e-8)
    if n.shape != (512, 512, 3) or not torch.isfinite(n).all():
        raise RuntimeError(f'Invalid Pixel3DMM normal output: {tuple(n.shape)}')
    return n.cpu().numpy()


def pairwise_score(vectors: np.ndarray, perms=None) -> float:
    vals = []
    for i in range(VIEWS):
        ai = vectors[i] if perms is None else vectors[i, perms[i]]
        for j in range(i + 1, VIEWS):
            bj = vectors[j] if perms is None else vectors[j, perms[j]]
            dots = np.clip(np.einsum('ij,ij->i', ai, bj), -1., 1.)
            vals.append(float(np.degrees(np.arccos(dots)).mean()))
    return float(np.mean(vals))


def within_view_rms(vectors: np.ndarray) -> float:
    means = vectors.mean(axis=1)
    means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    dots = np.clip(np.einsum('vli,vi->vl', vectors, means), -1., 1.)
    return float(np.sqrt(np.mean(np.degrees(np.arccos(dots)) ** 2)))


def bootstrap(delta: np.ndarray, seed: int):
    d = np.asarray(delta, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(10_000, len(d)))
    ci = np.quantile(d[idx].mean(axis=1), [.025, .975])
    return {'meanCandidateMinusControlDegrees': float(d.mean()),
            'ci95': [float(ci[0]), float(ci[1])], 'subjects': int(len(d)),
            'bootstrapResamples': 10_000}


def main():
    started = time.time()
    gpu = require_l4()
    ensure_model()
    code_rev = ensure_code()
    mp = ensure_packages()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    baseline = json.loads(W156_BASELINE.read_text())
    selected_by_sid = {int(x['subject']): list(map(int, x['selectedViews']))
                       for x in baseline['selectedPhotoAudit']}
    baseline_by_sid = {int(x['subject']): x['meanPairwiseDegrees'] for x in baseline['subjectResults']}
    subjects = [int(x['subject']) for x in manifest['rows']]
    if len(subjects) != 232 or set(subjects) != set(selected_by_sid) or set(subjects) != set(baseline_by_sid):
        raise RuntimeError('W159 source manifest and W156 exact-photo baseline do not align at 232 subjects')
    task = PARTS / 'agent2_face_landmarker.task'
    if not task.is_file() or sha256(task) != FACE_TASK_SHA256:
        raise RuntimeError('W159 FaceLandmarker model is absent or checksum-invalid')
    detector = mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=False, output_facial_transformation_matrixes=False))
    os.environ['PIXEL3DMM_CODE_BASE'] = str(CODE)
    os.environ['PIXEL3DMM_PREPROCESSED_DATA'] = str(ROOT / '.cache/agent2_w159/preprocessed')
    os.environ['PIXEL3DMM_TRACKING_OUTPUT'] = str(ROOT / '.cache/agent2_w159/tracking')
    sys.path.insert(0, str(CODE / 'src'))
    from pixel3dmm.lightning.p3dmm_system import system as P3DMMSystem
    model = P3DMMSystem.load_from_checkpoint(str(MODEL), strict=False, weights_only=False).cuda()
    model.net.eval()

    rows = {int(x['subject']): x for x in manifest['rows']}
    subject_results, selected_audit = [], []
    for si, sid in enumerate(subjects):
        photo_by_view = {int(x['view']): x for x in rows[sid]['photos']}
        views = []
        for view_id in selected_by_sid[sid]:
            if view_id not in photo_by_view:
                raise RuntimeError(f'{sid}: W156 selected photo {view_id} missing from manifest')
            image_path = DATA / 'captures' / str(sid) / f'{view_id}.png'
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(image_path)
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            detection = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not detection.face_landmarks:
                raise RuntimeError(f'{sid}/{view_id}: MediaPipe face not detected')
            lm = np.asarray([[p.x, p.y, p.z] for p in detection.face_landmarks[0][:LANDMARKS]], dtype=np.float32)
            if lm.shape != (LANDMARKS, 3) or not np.isfinite(lm).all():
                raise RuntimeError(f'{sid}/{view_id}: invalid normalized landmarks')
            crop, points, crop_meta = crop_rgb_and_points(bgr, lm)
            normal_map = run_normals(model, crop)
            samples = normal_map[points[:, 1], points[:, 0]]
            samples /= np.maximum(np.linalg.norm(samples, axis=1, keepdims=True), 1e-12)
            if samples.shape != (LANDMARKS, 3) or not np.isfinite(samples).all():
                raise RuntimeError(f'{sid}/{view_id}: invalid sampled Pixel3DMM normals')
            views.append({'viewId': view_id, 'normalSamples': samples,
                          'sourceShape': [h, w], 'crop': crop_meta,
                          'yawDeg': yaw_from_landmarks(lm * np.asarray([w, h, w], dtype=np.float32))})
        if len(views) != VIEWS or len({v['viewId'] for v in views}) != VIEWS:
            raise RuntimeError(f'{sid}: W159 did not obtain five distinct source photos')
        vectors = np.stack([v['normalSamples'] for v in views])
        rng = np.random.default_rng(SEED + sid * 9973)
        perms = [rng.permutation(LANDMARKS) for _ in range(VIEWS)]
        matched = pairwise_score(vectors)
        shuffled = pairwise_score(vectors, perms)
        dispersion = within_view_rms(vectors)
        base = baseline_by_sid[sid]
        subject_results.append({'subject': sid, 'matchedMeanPairwiseDegrees': matched,
                                'perViewSpatialShuffleDegrees': shuffled,
                                'matchedMinusSpatialShuffleDegrees': matched - shuffled,
                                'minusW156RawDegrees': matched - float(base['raw']),
                                'minusW156AssumedCanonicalDegrees': matched - float(base['canonical']),
                                'withinViewRmsDispersionDegrees': dispersion,
                                'normalDirectionResultantLength': float(np.linalg.norm(vectors.mean(axis=(0, 1)))),
                                'minimumValidSamplesPerView': min(int(np.isfinite(v).all(axis=1).sum()) for v in vectors)})
        selected_audit.append({'subject': sid, 'selectedViews': [v['viewId'] for v in views],
                               'sourceShapes': [v['sourceShape'] for v in views],
                               'cropSidePx': [v['crop']['sidePx'] for v in views],
                               'selectedYawDeg': [v['yawDeg'] for v in views]})
        if (si + 1) % 20 == 0 or si + 1 == len(subjects):
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            PROGRESS.write_text(json.dumps({'status': 'IN_PROGRESS', 'processedSubjects': si + 1,
                                            'expectedSubjects': 232}, indent=2) + '\n')
            print(f'W159 Pixel3DMM five-view inference {si + 1}/232', flush=True)
    detector.close()

    d_spatial = np.asarray([x['matchedMinusSpatialShuffleDegrees'] for x in subject_results])
    d_raw = np.asarray([x['minusW156RawDegrees'] for x in subject_results])
    d_canon = np.asarray([x['minusW156AssumedCanonicalDegrees'] for x in subject_results])
    dispersion = np.asarray([x['withinViewRmsDispersionDegrees'] for x in subject_results])
    support = sum(x['minimumValidSamplesPerView'] == LANDMARKS for x in subject_results)
    gates = {'fiveDistinctPhotosAnd468SamplesAtLeast90Percent': support >= math.ceil(.90 * len(subject_results)),
             'matchedBeatsSpatialShuffle': bootstrap(d_spatial, SEED)['ci95'][1] < 0,
             'matchedBeatsW156AssumedCanonical': bootstrap(d_canon, SEED + 1)['ci95'][1] < 0,
             'withinViewDirectionDispersionAbove5Degrees': float(dispersion.mean()) > 5.0}
    result = {
        'experiment': 'agent2_w159_pixel3dmm_five_view_normal_consistency',
        'status': 'consistency_gate_passed' if all(gates.values()) else 'consistency_gate_failed',
        'gpu': gpu, 'torch': torch.__version__, 'pixel3dmmCodeCommit': code_rev,
        'checkpoint': {'bytes': MODEL.stat().st_size, 'sha256': sha256(MODEL),
                       'storage': 'Colab ephemeral workspace only; not collected'},
        'subjects': len(subject_results), 'completeFiveViewSubjects': support,
        'photoSelection': 'exact W156 selected source view IDs; originally chosen by image-only yaw quantiles and SHA tie-break',
        'inputContract': 'five distinct RGB photos; no camera IDs, extrinsics, depth, or scan targets',
        'preprocessing': {'crop': 'MediaPipe 468-point bbox center; square side 1.8x max bbox extent; replicated border; resize 512x512 RGB float32 [0,1]',
                          'mask': 'not passed to Pixel3DMM network; network forward consumes tar_rgb',
                          'limitation': 'Face Studio adaptation; not official Pixel3DMM MICA/parser crop preprocessing'},
        'normalFrame': 'FLAME coordinates per official Pixel3DMM README; no Face Studio pose rotation applied',
        'meanMatchedPairwiseDisagreementDegrees': float(np.mean([x['matchedMeanPairwiseDegrees'] for x in subject_results])),
        'meanSpatialShuffleDisagreementDegrees': float(np.mean([x['perViewSpatialShuffleDegrees'] for x in subject_results])),
        'matchedMinusSpatialShuffle': bootstrap(d_spatial, SEED),
        'matchedMinusW156Raw': bootstrap(d_raw, SEED + 2),
        'matchedMinusW156AssumedCanonical': bootstrap(d_canon, SEED + 1),
        'meanWithinViewRmsDispersionDegrees': float(dispersion.mean()),
        'meanNormalDirectionResultantLength': float(np.mean([x['normalDirectionResultantLength'] for x in subject_results])),
        'gates': gates, 'selectedPhotoAudit': selected_audit, 'subjectResults': subject_results,
        'elapsedSeconds': round(time.time() - started, 3),
        'claimBoundary': 'RDF-232 development consistency only; crop adaptation differs from official MICA/parser preprocessing; no scan accuracy, mesh, locked/external cohort, or production claim'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    PROGRESS.write_text(json.dumps({'status': result['status'], 'processedSubjects': 232,
                                    'expectedSubjects': 232, 'gates': gates}, indent=2) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
