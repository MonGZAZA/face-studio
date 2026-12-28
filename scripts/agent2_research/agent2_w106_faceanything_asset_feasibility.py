"""W106 metadata-only feasibility: raw RGB availability and a tiny HSRD HEAD probe."""
from __future__ import annotations
import csv, io, json, shutil, time, urllib.error, urllib.request
from pathlib import Path
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w106_faceanything_asset_feasibility_result.json'
MANIFEST = 'https://huggingface.co/datasets/digitalrealitylab/HSRD-100/raw/main/manifest/files.csv'
SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.mp4', '.mov', '.avi', '.mkv'}

def request(url: str, method: str = 'GET'):
    req = urllib.request.Request(url, method=method,
        headers={'User-Agent': 'FaceStudio-Agent2-research/1.0'})
    return urllib.request.urlopen(req, timeout=90)

def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W106 requires the Colab Pro NVIDIA L4')
    t0 = time.monotonic()
    image_files = []
    scanned_roots = []
    for root in (ROOT / 'research-data', ROOT / 'data', ROOT / 'artifacts'):
        if not root.exists():
            continue
        scanned_roots.append(str(root))
        for p in root.rglob('*'):
            if p.is_file() and p.suffix.lower() in SUFFIXES:
                image_files.append((p.suffix.lower(), p.stat().st_size))
    by_ext = {}
    for ext, size in image_files:
        slot = by_ext.setdefault(ext, {'count': 0, 'bytes': 0})
        slot['count'] += 1
        slot['bytes'] += size

    with request(MANIFEST) as response:
        manifest_text = response.read().decode('utf-8')
    rows = list(csv.DictReader(io.StringIO(manifest_text)))
    types = {}
    for row in rows:
        types[row.get('type', '<missing>')] = types.get(row.get('type', '<missing>'), 0) + 1
    probes = []
    for needle in ('-Scan-LOD2.zip', '-Reality_Capture.zip', '-Photos.zip'):
        match = next((r for r in rows if needle.lower() in r.get('path', '').lower()), None)
        if not match:
            probes.append({'kind': needle, 'manifestPathFound': False})
            continue
        url = 'https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main/' + match['path']
        item = {'kind': needle, 'manifestPath': match['path']}
        try:
            with request(url, 'HEAD') as response:
                h = response.headers
                item.update({'httpStatus': response.status,
                    'contentLength': h.get('Content-Length'),
                    'linkedSize': h.get('X-Linked-Size'),
                    'contentType': h.get('Content-Type')})
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            item['headError'] = f'{type(exc).__name__}: {exc}'
        probes.append(item)

    workspace_usage = shutil.disk_usage(ROOT)
    drive = Path('/content/drive/MyDrive/face-studio-colab')
    drive_usage = shutil.disk_usage(drive) if drive.exists() else None
    result = {'status': 'COMPLETE', 'experiment': 'agent2_w106_faceanything_asset_feasibility',
        'gpu': torch.cuda.get_device_name(0), 'vramGiB': torch.cuda.get_device_properties(0).total_memory/1024**3,
        'workspaceDisk': {'freeBytes': workspace_usage.free, 'totalBytes': workspace_usage.total},
        'bridgeDisk': ({'freeBytes': drive_usage.free, 'totalBytes': drive_usage.total} if drive_usage else None),
        'rawRgbVideoInventory': {'roots': scanned_roots, 'count': len(image_files), 'byExtension': by_ext},
        'hsrdManifest': {'bytesRead': len(manifest_text.encode()), 'rowCount': len(rows), 'typeCounts': types},
        'singleArchiveHeadProbes': probes, 'payloadBytesDownloaded': 0,
        'runtimeSec': round(time.monotonic()-t0, 2),
        'claimBoundary': 'metadata and HEAD only; no image, mesh, checkpoint, or dataset archive downloaded'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)

if __name__ == '__main__':
    main()
