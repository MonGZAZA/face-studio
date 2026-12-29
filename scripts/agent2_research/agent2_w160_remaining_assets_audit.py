"""Verify official W160 VGGT and Pixel3DMM UV assets and model-card terms on Colab."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import urllib.request

import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w160_remaining_assets_audit.json'
WEIGHTS = ROOT / '.cache/agent2_w160/weights'
ASSETS = {
    'vggt_weights.pt': {
        'url': 'https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt?download=true',
        'bytes': 5_026_874_952,
        'sha256': 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0',
        'repo': 'facebook/VGGT-1B',
    },
    'uv.ckpt': {
        'url': 'https://huggingface.co/SimonGiebenhain/Pixel3dmm/resolve/main/uv.ckpt?download=true',
        'bytes': 2_246_794_577,
        'sha256': 'dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8',
        'repo': 'SimonGiebenhain/Pixel3dmm',
    },
}
CHUNK = 32 * 1024 * 1024


def request(url: str, headers: dict | None = None, timeout: int = 60):
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudioResearch/1.0', **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def fetch_chunk(name: str, asset: dict, start: int, end: int, folder: Path):
    target = folder / f'{start:012d}.part'
    expected = end - start + 1
    if target.is_file() and target.stat().st_size == expected:
        return target
    error = None
    for _ in range(4):
        try:
            with request(asset['url'], {'Range': f'bytes={start}-{end}'}, 120) as response:
                content_range = response.headers.get('Content-Range', '')
                body = response.read()
                if response.status != 206 or not content_range.startswith(f'bytes {start}-{end}/') or len(body) != expected:
                    raise RuntimeError(f'{name}: invalid range {response.status} {content_range!r} bytes={len(body)}')
            temp = target.with_suffix('.tmp')
            temp.write_bytes(body)
            temp.replace(target)
            return target
        except Exception as exc:
            error = exc
    raise RuntimeError(f'{name} range {start}-{end} failed: {error}')


def digest_file(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while block := source.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch_asset(name: str, asset: dict):
    target = WEIGHTS / name
    if target.is_file() and target.stat().st_size == asset['bytes'] and digest_file(target) == asset['sha256']:
        return {'name': name, 'bytes': target.stat().st_size, 'sha256': asset['sha256'], 'verified': True,
                'downloadedThisRun': False, 'colabOnly': True}
    with request(asset['url'], {'Range': 'bytes=0-0'}, 30) as response:
        probe = {'status': response.status, 'contentRange': response.headers.get('Content-Range'),
                 'contentType': response.headers.get('Content-Type'), 'byteCount': len(response.read())}
    if probe['status'] != 206 or probe['contentRange'] != f"bytes 0-0/{asset['bytes']}" or probe['byteCount'] != 1:
        raise RuntimeError(f'{name} failed frozen range probe: {probe}')
    folder = WEIGHTS / f'{name}.chunks'
    folder.mkdir(parents=True, exist_ok=True)
    ranges = [(start, min(start + CHUNK, asset['bytes']) - 1)
              for start in range(0, asset['bytes'], CHUNK)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(fetch_chunk, name, asset, start, end, folder) for start, end in ranges]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 16 == 0 or i == len(futures):
                print(f'W160 {name}: {i}/{len(futures)} byte ranges verified', flush=True)
    pending = target.with_suffix('.assembling')
    with pending.open('wb') as output:
        for start, _ in ranges:
            with (folder / f'{start:012d}.part').open('rb') as source:
                shutil.copyfileobj(source, output, 8 << 20)
    size = pending.stat().st_size
    digest = digest_file(pending)
    if size != asset['bytes'] or digest != asset['sha256']:
        raise RuntimeError(f'{name} failed asset identity: bytes={size} sha256={digest}')
    pending.replace(target)
    return {'name': name, 'bytes': size, 'sha256': digest, 'verified': True,
            'downloadedThisRun': True, 'colabOnly': True, 'rangeProbe': probe}


def fetch_text(url: str):
    try:
        with request(url, timeout=30) as response:
            content = response.read(300_000).decode('utf-8', 'replace')
        license_lines = [line.strip() for line in content.splitlines()
                         if re.search(r'^(license|license_name|license_link):', line, re.I)]
        return {'url': url, 'status': 'read', 'licenseFields': license_lines[:12],
                'sha256': hashlib.sha256(content.encode()).hexdigest(),
                'excerpt': '\n'.join(content.splitlines()[:28])[:4500]}
    except Exception as exc:
        return {'url': url, 'status': 'unavailable', 'error': f'{type(exc).__name__}: {str(exc)[:220]}'}


def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W160 remaining asset audit requires the Colab Pro L4')
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    results = [fetch_asset(name, asset) for name, asset in ASSETS.items()]
    cards = {
        'VGGT': fetch_text('https://huggingface.co/facebook/VGGT-1B/raw/main/README.md'),
        'Pixel3DMM': fetch_text('https://huggingface.co/SimonGiebenhain/Pixel3dmm/raw/main/README.md'),
    }
    repo = ROOT / '.cache/agent2_w160/UVFaceFusion'
    license_text = (repo / 'LICENSE').read_text(errors='replace') if (repo / 'LICENSE').is_file() else None
    props = torch.cuda.get_device_properties(0)
    result = {'experiment': 'agent2_w160_remaining_assets_audit', 'status': 'complete',
              'gpu': {'name': props.name, 'vramGiB': round(props.total_memory / 1024**3, 2),
                      'freeWorkspaceGiB': round(shutil.disk_usage(ROOT).free / 1024**3, 2)},
              'assets': results, 'modelCards': cards,
              'uvfacefusionLicense': {'path': str(repo / 'LICENSE'),
                                      'sha256': hashlib.sha256(license_text.encode()).hexdigest() if license_text else None,
                                      'excerpt': license_text[:1800] if license_text else None},
              'boundary': 'official pretrained-asset integrity and license metadata audit only; no inference or scan metric'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
