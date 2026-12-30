"""W95: exploratory DenseMarks inference and canonical-anchor feasibility."""
from __future__ import annotations

import hashlib, importlib, json, math, os, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path('/content/workspace')
DATA = ROOT / 'data/external_bench/realdenseface_ava256_validation'
MP_MODEL = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_face_landmarker.task')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
W92 = OUT / 'agent2_w92_uncalibrated_five_view_selection_feasibility_result.json'
RESULT = OUT / 'agent2_w95_densemarks_multiview_feasibility_result.json'
PROGRESS = OUT / 'agent2_w95_densemarks_multiview_feasibility_progress.json'
SEED = 20261295
N_BOOT = 10000


def save_progress(**kw):
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps({'experiment': 'agent2_w95_densemarks_multiview_feasibility', **kw}, indent=2) + '\n')


def require_l4():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W95 requires Colab Pro NVIDIA L4')
    p = torch.cuda.get_device_properties(0)
    return {'gpuName': torch.cuda.get_device_name(0), 'vramGiB': round(p.total_memory / 1024**3, 2)}


def ensure_module(module, package):
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--retries', '1', '--timeout', '30', package], check=True, timeout=240)
        importlib.invalidate_caches()
        return importlib.import_module(module)


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-W95/1.0'})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, 'wb') as f:
        while True:
            b = r.read(1024 * 1024)
            if not b:
                break
            f.write(b)


def github_main_sha(owner, repo):
    req = urllib.request.Request(f'https://api.github.com/repos/{owner}/{repo}/commits/main',
                                 headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'FaceStudio-Agent2-W95/1.0'})
    with urllib.request.urlopen(req, timeout=45) as r:
        return json.loads(r.read())['sha']


def bootstrap_model():
    from huggingface_hub import HfApi, hf_hub_download
    info = HfApi().model_info('diddone/densemarks')
    if getattr(info, 'gated', False):
        raise RuntimeError('DenseMarks checkpoint is gated; stopping without access request')
    revision = info.sha
    code_revision = github_main_sha('diddone', 'densemarks')
    src_root = Path('/content/densemarks_w95')
    dinov3 = src_root / 'third_party_dinov3'
    if not dinov3.exists():
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/facebookresearch/dinov3.git', str(dinov3)], check=True, timeout=300)
    hubconf = dinov3 / 'hubconf.py'
    lines = hubconf.read_text().splitlines()
    prefixes = ('from dinov3.hub.segmentors', 'from dinov3.hub.classifiers', 'from dinov3.hub.detectors', 'from dinov3.hub.dinotxt', 'from dinov3.hub.depthers')
    hubconf.write_text('\n'.join(('# ' + line if line.startswith(prefixes) else line) for line in lines) + '\n')
    dense_py = src_root / 'dense_marks_model.py'
    download(f'https://raw.githubusercontent.com/diddone/densemarks/{code_revision}/dense_marks_model.py', dense_py)
    assets = src_root / 'assets'
    for name in ('mediapipe_indices_of_fixed_landmarks.npy', 'fixed_positions_of_landmarks_in_cube.npy'):
        download(f'https://raw.githubusercontent.com/diddone/densemarks/{code_revision}/assets/{name}', assets / name)
    model_info = HfApi().model_info('diddone/densemarks', revision=revision, files_metadata=True)
    weight_file = hf_hub_download('diddone/densemarks', 'model.safetensors', revision=revision, local_files_only=False)
    sys.path.insert(0, str(src_root))
    from dense_marks_model import DenseMarksModel
    model = DenseMarksModel(weight_file).to('cuda').eval()
    # Fail closed if upstream loading printed warnings but left any parameter uninitialized.
    state = model.state_dict()
    if not state or any(not torch.isfinite(v).all().item() for v in state.values() if v.is_floating_point()):
        raise RuntimeError('DenseMarks model state is empty or non-finite after checkpoint load')
    idx = np.load(assets / 'mediapipe_indices_of_fixed_landmarks.npy', allow_pickle=False).astype(np.int64)
    target = np.load(assets / 'fixed_positions_of_landmarks_in_cube.npy', allow_pickle=False).astype(np.float32)
    if idx.shape != (79,) or target.shape != (79, 3) or idx.min() < 0 or idx.max() >= 468:
        raise RuntimeError(f'Unexpected published anchor asset shapes/range: {idx.shape}, {target.shape}')
    return model, idx, target, {'checkpointRepo': 'diddone/densemarks', 'checkpointRevision': revision,
                                'checkpointBytes': Path(weight_file).stat().st_size,
                                'codeRevision': code_revision, 'dinov3Revision': subprocess.check_output(['git', '-C', str(dinov3), 'rev-parse', 'HEAD'], text=True).strip(),
                                'checkpointLicense': 'CC BY-NC 4.0', 'codeLicense': 'MIT'}


def crop_rgb(rgb, lm):
    h, w = rgb.shape[:2]
    xy = lm[:, :2] * np.asarray([w, h], dtype=np.float32)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    side = max(float((hi - lo).max()) * 1.35, 2.0)
    cx, cy = (lo + hi) * .5
    x0, y0 = int(math.floor(cx - side / 2)), int(math.floor(cy - side / 2))
    x1, y1 = x0 + int(math.ceil(side)), y0 + int(math.ceil(side))
    # PIL crop pads areas outside the source image with black.
    image = Image.fromarray(rgb).crop((x0, y0, x1, y1)).resize((512, 512), Image.Resampling.BILINEAR)
    pts = (xy - np.asarray([x0, y0], dtype=np.float32)) * (512.0 / (x1 - x0))
    return np.asarray(image), pts


def sample_anchors(uvw, points):
    h, w = uvw.shape[-2:]
    grid = torch.as_tensor(points, dtype=torch.float32, device='cuda').view(1, 1, -1, 2)
    grid[..., 0] = grid[..., 0] * (2.0 / max(w - 1, 1)) - 1.0
    grid[..., 1] = grid[..., 1] * (2.0 / max(h - 1, 1)) - 1.0
    vals = torch.nn.functional.grid_sample(uvw, grid, mode='bilinear', padding_mode='border', align_corners=True)
    return vals[0, :, 0, :].T.detach().cpu().numpy()


def bootstrap_ci(subject_values):
    x = np.asarray(subject_values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        boot[b] = x[rng.integers(0, len(x), size=len(x))].mean()
    return [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]


def main():
    started = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    save_progress(status='IN_PROGRESS', stage='preflight')
    gpu = require_l4()
    if not DATA.is_dir() or not W92.is_file() or not MP_MODEL.is_file():
        raise FileNotFoundError('W95 requires staged validation data, W92 selection JSON, and MediaPipe task model')
    mp = ensure_module('mediapipe', 'mediapipe==1.5.0')
    ensure_module('transformers', 'transformers==4.57.6')
    ensure_module('safetensors', 'safetensors')
    ensure_module('huggingface_hub', 'huggingface_hub')
    model, anchor_idx, target, model_meta = bootstrap_model()
    w92 = json.loads(W92.read_text())
    selected = [r for r in w92['perFrame'] if len(r.get('yawQuantileCameraIdsForAuditOnly', [])) == 5]
    by_subject = {}
    for row in selected:
        by_subject.setdefault(row['subject'], []).append(row)
    if len(by_subject) != 13:
        raise RuntimeError(f'Expected 13 W92 validation subjects; found {len(by_subject)}')
    frame_plan = []
    for sid, rows in sorted(by_subject.items()):
        rows = sorted(rows, key=lambda r: r['frameId'])
        for q in (0.0, .5, 1.0):
            frame_plan.append((sid, rows[int(round(q * (len(rows) - 1))) ]))
    if len(frame_plan) != 39:
        raise RuntimeError(f'Expected 39 selected frames, got {len(frame_plan)}')

    detector = mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MP_MODEL)), running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1, output_face_blendshapes=False, output_facial_transformation_matrixes=False))
    image_rows, frame_rows, subject_rows = [], [], []
    decoded = detected = inferred = failed = 0
    latencies = []
    torch.cuda.reset_peak_memory_stats()
    try:
        for fi, (sid, fr) in enumerate(frame_plan):
            want = set(fr['yawQuantileCameraIdsForAuditOnly'])
            tar_path = DATA / 'Images' / f'{sid}.tar'
            chosen = {}
            with tarfile.open(tar_path, 'r:') as tf:
                for member in tf:
                    parts = member.name.split('/')
                    if member.isfile() and len(parts) == 3 and parts[0] == 'images' and parts[1] == fr['frameId'] and Path(parts[2]).stem in want:
                        f = tf.extractfile(member)
                        if f is not None:
                            chosen[Path(parts[2]).stem] = f.read()
            if set(chosen) != want:
                raise RuntimeError(f'{sid}/{fr["frameId"]}: W92 selected image members absent: {sorted(want-set(chosen))}')
            frame_image_records = []
            for camera_id in fr['yawQuantileCameraIdsForAuditOnly']:
                encoded = chosen[camera_id]; decoded += 1
                bgr = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    failed += 1; continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                det = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not det.face_landmarks:
                    failed += 1; continue
                lm = np.asarray([[v.x, v.y, v.z] for v in det.face_landmarks[0]], dtype=np.float32)[:468]
                if lm.shape != (468, 3) or not np.isfinite(lm).all():
                    failed += 1; continue
                detected += 1
                crop, points = crop_rgb(rgb, lm)
                tensor = torch.from_numpy(crop.copy()).permute(2, 0, 1).unsqueeze(0).to('cuda', dtype=torch.float32)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    uvw = model(tensor)
                torch.cuda.synchronize(); latency = time.perf_counter() - t0
                latencies.append(latency); inferred += 1
                if tuple(uvw.shape) != (1, 3, 512, 512) or not torch.isfinite(uvw).all().item():
                    raise RuntimeError(f'Invalid DenseMarks output shape/values: {tuple(uvw.shape)}')
                predicted = sample_anchors(uvw, points[anchor_idx])
                good = (points[anchor_idx, 0] >= 0) & (points[anchor_idx, 0] <= 511) & (points[anchor_idx, 1] >= 0) & (points[anchor_idx, 1] <= 511)
                err = np.linalg.norm(predicted - target, axis=1)
                perm = np.random.default_rng(SEED + int(hashlib.sha256(f'{sid}/{fr["frameId"]}/{camera_id}'.encode()).hexdigest()[:8], 16)).permutation(79)
                null = np.linalg.norm(predicted - target[perm], axis=1)
                image_rec = {'subject': sid, 'frameId': fr['frameId'], 'cameraIdForAuditOnly': camera_id,
                             'anchorMaeL2': float(err[good].mean()) if good.any() else None,
                             'shuffledAnchorMaeL2': float(null[good].mean()) if good.any() else None,
                             'anchorsInCrop': int(good.sum()), 'uvwMin': float(uvw.min().item()), 'uvwMax': float(uvw.max().item()),
                             'latencySec': latency, 'rgbSha256': hashlib.sha256(encoded).hexdigest()}
                image_rows.append(image_rec); frame_image_records.append((predicted, good, image_rec))
                del tensor, uvw
            if frame_image_records:
                masks = [x[1] for x in frame_image_records]
                common = np.logical_and.reduce(masks)
                if common.any():
                    stack = np.stack([x[0] for x in frame_image_records])
                    spread = np.linalg.norm(stack[:, common] - stack[:, common].mean(axis=0, keepdims=True), axis=2).mean()
                else:
                    spread = float('nan')
                frame_rows.append({'subject': sid, 'frameId': fr['frameId'], 'viewsInferred': len(frame_image_records), 'crossViewAnchorSpreadL2': float(spread)})
            if (fi + 1) % 3 == 0:
                save_progress(status='IN_PROGRESS', stage='inference', framesProcessed=fi+1, framesExpected=39,
                              decodedImages=decoded, detectedImages=detected, inferredImages=inferred, failures=failed,
                              peakReservedGiB=round(torch.cuda.max_memory_reserved()/1024**3, 4))
                print(f'W95 frames {fi+1}/39; inferred {inferred}/195', flush=True)
    finally:
        detector.close()
    for sid in sorted(by_subject):
        rows = [x for x in image_rows if x['subject'] == sid and x['anchorMaeL2'] is not None]
        subject_rows.append({'subject': sid, 'imagesScored': len(rows),
                             'anchorMaeL2': float(np.mean([x['anchorMaeL2'] for x in rows])) if rows else None,
                             'shuffledAnchorMaeL2': float(np.mean([x['shuffledAnchorMaeL2'] for x in rows])) if rows else None})
    complete = [x for x in subject_rows if x['anchorMaeL2'] is not None and x['shuffledAnchorMaeL2'] is not None]
    peak_reserved = torch.cuda.max_memory_reserved()/1024**3
    support = inferred / 195 >= .90 and len(frame_rows) == 39 and len(complete) == 13 and peak_reserved < 21
    deltas = np.asarray([x['anchorMaeL2'] - x['shuffledAnchorMaeL2'] for x in complete], dtype=np.float64)
    result = {'campaign': 'agent2_face_studio_3d_accuracy', 'experiment': 'agent2_w95_densemarks_multiview_feasibility',
        'status': 'feasibility_complete' if support else 'support_gate_failed', 'gpu': gpu, 'model': model_meta,
        'dataset': 'RealDenseFace-Ava256 validation; learned registered FLAME target is not consumed',
        'selectedSubjects': len(by_subject), 'selectedFrames': len(frame_plan), 'expectedImages': 195,
        'decodedImages': decoded, 'detectedImages': detected, 'inferredImages': inferred, 'failedImages': failed,
        'supportRate': inferred/195, 'supportGate90PercentPass': support, 'subjectClusterBootstrapResamples': N_BOOT,
        'seed': SEED, 'pairedAnchorMinusShuffledL2': {'mean': float(deltas.mean()) if len(deltas) else None,
            'ci95': bootstrap_ci(deltas) if len(deltas) == 13 else None, 'subjects': len(deltas),
            'interpretation': 'negative favors published row-aligned canonical anchors'},
        'latencySec': {'median': float(np.median(latencies)) if latencies else None, 'p95': float(np.quantile(latencies,.95)) if latencies else None},
        'peakAllocatedGiB': round(torch.cuda.max_memory_allocated()/1024**3, 4), 'peakReservedGiB': round(peak_reserved, 4),
        'memoryGateBelow21GiBPass': bool(peak_reserved < 21), 'runtimeSec': round(time.time()-started, 3),
        'perSubject': subject_rows, 'perFrame': frame_rows, 'perImage': image_rows,
        'claimBoundary': 'Published learned canonical-anchor feasibility and inference runtime only. The fixed anchors are not independent 3D truth; no Face Studio reconstruction, continuous-surface RMS, triangle-flip, or physical-scan claim.'}
    RESULT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    save_progress(status='COMPLETE' if support else 'SUPPORT_GATE_FAILED', framesProcessed=len(frame_rows), framesExpected=39,
                  decodedImages=decoded, detectedImages=detected, inferredImages=inferred, failures=failed,
                  peakReservedGiB=round(peak_reserved, 4), result=str(RESULT))
    print(json.dumps({k:v for k,v in result.items() if k not in ('perImage','perFrame')}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
