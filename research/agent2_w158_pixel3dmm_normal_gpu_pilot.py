"""W158 one-image Pixel3DMM normal inference feasibility on Colab Pro L4 only."""
from __future__ import annotations

import hashlib
import importlib
import json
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
MODEL = ROOT / '.cache/agent2_w158/normals.ckpt'
CODE = ROOT / '.cache/agent2_w158/pixel3dmm'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w158_pixel3dmm_normal_gpu_pilot.json'
MODEL_URL = 'https://huggingface.co/SimonGiebenhain/Pixel3dmm/resolve/main/normals.ckpt'
EXPECTED_BYTES = 1_469_022_184
EXPECTED_SHA256 = 'e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da'
OFFICIAL_CODE = 'https://github.com/SimonGiebenhain/pixel3dmm.git'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require_l4():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W158 requires the Colab Pro NVIDIA L4 worker.')
    p = torch.cuda.get_device_properties(0)
    return {'gpuName': p.name, 'vramGiB': round(p.total_memory / 1024**3, 2),
            'cudaVersion': torch.version.cuda}


def get_model():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if MODEL.is_file():
        if MODEL.stat().st_size != EXPECTED_BYTES or digest(MODEL) != EXPECTED_SHA256:
            raise RuntimeError('Existing Colab Pixel3DMM checkpoint failed frozen size/hash contract')
        return 'reused_verified_colab_ephemeral_checkpoint'
    tmp = MODEL.with_suffix('.ckpt.part')
    tmp.unlink(missing_ok=True)
    request = urllib.request.Request(MODEL_URL, headers={'User-Agent': 'FaceStudioResearch/1.0'})
    count = 0
    with urllib.request.urlopen(request, timeout=180) as response, tmp.open('wb') as dst:
        length = int(response.headers.get('Content-Length', '0'))
        if length != EXPECTED_BYTES:
            raise RuntimeError(f'Unexpected official checkpoint Content-Length: {length}')
        while block := response.read(8 << 20):
            dst.write(block)
            count += len(block)
            if count and count % (256 << 20) < (8 << 20):
                print(f'W158 normal checkpoint download {count}/{EXPECTED_BYTES}', flush=True)
    if tmp.stat().st_size != EXPECTED_BYTES or digest(tmp) != EXPECTED_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError('Pixel3DMM checkpoint failed frozen size/hash contract')
    tmp.replace(MODEL)
    return 'downloaded_from_author_huggingface_repository_to_colab_ephemeral_disk'


def get_code():
    if not (CODE / 'scripts/network_inference.py').is_file():
        CODE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--depth', '1', OFFICIAL_CODE, str(CODE)], check=True, timeout=180)
    rev = subprocess.check_output(['git', '-C', str(CODE), 'rev-parse', 'HEAD'], text=True).strip()
    if not (CODE / 'src/pixel3dmm/lightning/p3dmm_system.py').is_file():
        raise RuntimeError('Official Pixel3DMM code checkout is incomplete')
    return rev


def ensure_imports():
    packages = {
        'pytorch_lightning': 'pytorch-lightning>=2.2,<3',
        'timm': 'timm>=1.0,<2',
        'omegaconf': 'omegaconf>=2.3,<3',
        'environs': 'environs>=11,<15',
        'einops': 'einops>=0.8,<1',
    }
    missing = [spec for mod, spec in packages.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print('W158 Colab-only missing runtime packages: ' + ', '.join(missing), flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-input', '--retries', '1', '--timeout', '60', *missing],
                       check=True, timeout=600)
        importlib.invalidate_caches()


def main():
    started = time.perf_counter()
    gpu = require_l4()
    model_stage = get_model()
    code_rev = get_code()
    ensure_imports()
    os.environ['PIXEL3DMM_CODE_BASE'] = str(CODE)
    os.environ['PIXEL3DMM_PREPROCESSED_DATA'] = str(ROOT / '.cache/agent2_w158/preprocessed')
    os.environ['PIXEL3DMM_TRACKING_OUTPUT'] = str(ROOT / '.cache/agent2_w158/tracking')
    sys.path.insert(0, str(CODE / 'src'))
    from pixel3dmm.lightning.p3dmm_system import system as P3DMMSystem

    manifest = json.loads((DATA / 'manifest.json').read_text())
    row = manifest['rows'][0]
    photo = row['photos'][0]
    sid, view = int(row['subject']), int(photo['view'])
    image_path = DATA / 'captures' / str(sid) / f'{view}.png'
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path)
    rgb = cv2.cvtColor(cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    # Runtime-only smoke input: official inference normally receives a preprocessed face crop and
    # parser mask. Use an all-foreground mask here and make no accuracy claim.
    tar_rgb = torch.from_numpy(rgb.astype(np.float32) / 255.)[None, None].to('cuda')
    tar_mask = torch.ones((1, 1, 512, 512), dtype=torch.long, device='cuda')
    batch = {'tar_rgb': tar_rgb, 'tar_msk': tar_mask}
    mirrored = {'tar_rgb': torch.flip(tar_rgb, dims=[3]), 'tar_msk': torch.flip(tar_mask, dims=[3])}
    # PyTorch 2.6+ defaults to weights_only=True. Pixel3DMM's official Lightning
    # checkpoint stores its OmegaConf hyperparameters, so explicitly permit full
    # deserialization only after the author artifact's frozen SHA/size passed.
    model = P3DMMSystem.load_from_checkpoint(str(MODEL), strict=False, weights_only=False)
    model = model.cuda()
    model.net.eval()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pred, _ = model.net(batch)
        pred_mirror, _ = model.net(mirrored)
        if 'normals' not in pred:
            raise RuntimeError(f'Pixel3DMM output lacks normals: {list(pred)}')
        normals = (pred['normals'] + torch.flip(pred_mirror['normals'], dims=[4])
                   * torch.tensor([-1., 1., 1.], device='cuda')[None, None, :, None, None]) * 0.5
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    x = normals.detach().float()
    if x.ndim != 5 or x.shape[:3] != (1, 1, 3) or x.shape[-2:] != (512, 512):
        raise RuntimeError(f'Unexpected Pixel3DMM normal output shape: {tuple(x.shape)}')
    if not torch.isfinite(x).all():
        raise RuntimeError('Pixel3DMM normal output contains non-finite values')
    norms = torch.linalg.vector_norm(x, dim=2)
    result = {
        'experiment': 'agent2_w158_pixel3dmm_normal_gpu_pilot',
        'status': 'one_image_l4_inference_passed_runtime_only',
        'gpu': gpu, 'torch': torch.__version__, 'checkpoint': {
            'bytes': MODEL.stat().st_size, 'sha256': digest(MODEL), 'staging': model_stage,
            'source': MODEL_URL, 'storage': 'Colab ephemeral workspace only; not collected'},
        'officialCodeCommit': code_rev,
        'input': {'subject': sid, 'viewId': view, 'shape': list(tar_rgb.shape),
                  'note': '512-square resized source photo; all-foreground mask; runtime smoke only, not official face-crop/parser preprocessing'},
        'output': {'shape': list(x.shape), 'finite': True,
                   'normalNormMean': float(norms.mean().item()),
                   'normalNormMedian': float(norms.median().item()),
                   'coordinateFrame': 'FLAME coordinate system per official Pixel3DMM README'},
        'inferenceSecondsTwoPassFlipTTA': float(elapsed),
        'claimBoundary': 'single-image load and GPU inference feasibility only; no faithful preprocessing validation, cross-view consistency, scan score, accuracy, or production result'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
