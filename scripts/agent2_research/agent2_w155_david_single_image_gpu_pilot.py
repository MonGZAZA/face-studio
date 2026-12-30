"""One-image DAViD Base CUDA feasibility pilot; model stays on Colab ephemeral disk."""
from __future__ import annotations

import hashlib
import importlib
import json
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
MODEL_URL = 'https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/normal-model-vitb16_384.onnx'
MODEL = ROOT / '.cache/agent2_w155/normal-model-vitb16_384.onnx'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w155_david_single_image_gpu_pilot.json'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def get_runtime():
    try:
        ort = importlib.import_module('onnxruntime')
    except ModuleNotFoundError:
        print('Installing CUDA 13-compatible ONNX Runtime GPU 1.30.0 on Colab only.', flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-input', '--retries', '1', '--timeout', '60',
                        'onnxruntime-gpu==1.30.0'], check=True, timeout=300)
        importlib.invalidate_caches()
        ort = importlib.import_module('onnxruntime')
    return ort


def get_model():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if MODEL.is_file():
        return 'reused_ephemeral_colab_model'
    partial = MODEL.with_suffix(MODEL.suffix + '.part')
    partial.unlink(missing_ok=True)
    request = urllib.request.Request(MODEL_URL, method='GET', headers={'User-Agent': 'FaceStudioResearch/1.0'})
    total = 0
    with urllib.request.urlopen(request, timeout=90) as response, partial.open('wb') as dst:
        expected = int(response.headers.get('Content-Length', '0'))
        if expected <= 0 or expected > 600_000_000:
            raise RuntimeError(f'Unexpected DAViD Base Content-Length: {expected}')
        while block := response.read(8 << 20):
            dst.write(block)
            total += len(block)
            if total % (64 << 20) < (8 << 20):
                print(f'DAViD model download: {total}/{expected} bytes', flush=True)
    if total != expected:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f'DAViD model size mismatch: got {total}, expected {expected}')
    partial.replace(MODEL)
    return 'downloaded_from_official_microsoft_david_blob_to_colab_ephemeral_disk'


def prepare(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape[:2]
    if h < w:
        d = w - h
        image = cv2.copyMakeBorder(image, d // 2, d - d // 2, 0, 0, cv2.BORDER_REPLICATE)
    elif w < h:
        d = h - w
        image = cv2.copyMakeBorder(image, 0, 0, d // 2, d - d // 2, cv2.BORDER_REPLICATE)
    image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
    return np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))[None]


def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W155 pilot requires the Colab Pro NVIDIA L4.')
    manifest = json.loads((DATA / 'manifest.json').read_text())
    subject = manifest['rows'][0]
    view = int(subject['photos'][0]['view'])
    image = DATA / 'captures' / str(subject['subject']) / f'{view}.png'
    if not image.is_file():
        raise FileNotFoundError(f'W5 pilot image missing: {image}')
    stage = get_model()
    model_hash = sha256(MODEL)
    if not MODEL.stat().st_size > 300_000_000:
        raise RuntimeError('Downloaded file is too small for the official DAViD Base model.')
    ort = get_runtime()
    if hasattr(ort, 'preload_dlls'):
        ort.preload_dlls()
    providers = ort.get_available_providers()
    if 'CUDAExecutionProvider' not in providers:
        raise RuntimeError(f'ONNX Runtime CUDA provider unavailable: {providers}')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(MODEL), sess_options=options,
                                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    input_info = session.get_inputs()[0]
    tensor = prepare(image)
    start = time.perf_counter()
    output = session.run(None, {input_info.name: tensor})[0]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if output.ndim != 4 or output.shape[0] != 1 or output.shape[1] != 3 or not np.isfinite(output).all():
        raise RuntimeError(f'DAViD returned invalid normal tensor: shape={output.shape}')
    norms = np.linalg.norm(output[0], axis=0)
    result = {
        'experiment': 'agent2_w155_david_single_image_gpu_pilot',
        'status': 'inference_feasibility_passed',
        'gpu': torch.cuda.get_device_name(0),
        'cuda': torch.version.cuda,
        'onnxruntimeVersion': ort.__version__,
        'availableProviders': providers,
        'sessionProviders': session.get_providers(),
        'model': {'url': MODEL_URL, 'bytes': MODEL.stat().st_size, 'sha256': model_hash,
                  'stage': stage, 'storage': 'Colab ephemeral workspace only; not collected to Windows or Drive'},
        'input': {'subject': int(subject['subject']), 'sourceView': view,
                  'shape': list(tensor.shape), 'format': 'BGR float32 [0,1], replicated-border square crop'},
        'output': {'shape': list(output.shape), 'finite': bool(np.isfinite(output).all()),
                   'normMean': float(norms.mean()), 'normMedian': float(np.median(norms)),
                   'normalizationNeeded': True},
        'inferenceSecondsFirstCall': float(elapsed),
        'claimBoundary': 'one-image inference and CUDA provider feasibility only; no orientation calibration, cross-view consistency, scan score, or accuracy result',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
