"""W111: inspect one HSRD RGB/XMP and LOD2 OBJ pair for evaluator feasibility."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import torch

ROOT = Path('/content/workspace')
WORK = ROOT / 'agent2_w111_hsrd_registration_probe'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w111_hsrd_registration_metadata_probe_result.json'
REPO = 'digitalrealitylab/HSRD-100'
PREFIX = 'data/HSR0040/HSR0040-Body-004'


def download(url: str, path: Path, expected: int) -> dict:
    digest = hashlib.sha256()
    size = 0
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req, timeout=300) as src, path.open('wb') as dst:
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if size != expected:
        raise RuntimeError(f'expected {expected} bytes, got {size} for {path.name}')
    return {'bytes': size, 'sha256': digest.hexdigest()}


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W111 requires Colab Pro NVIDIA L4')
    start = time.monotonic()
    url = f'https://huggingface.co/api/datasets/{REPO}/tree/main/{PREFIX}?recursive=true&expand=true'
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req, timeout=90) as response:
        tree = json.loads(response.read())
    photo = next(x for x in tree if x.get('path', '').endswith('-Photos.zip') and (x.get('size') or 0) > 1000)
    scan = next(x for x in tree if x.get('path', '').endswith('-Scan-LOD2.zip') and (x.get('size') or 0) > 1000)
    WORK.mkdir(parents=True, exist_ok=True)
    photo_zip = WORK / 'agent2_photos.zip'
    scan_zip = WORK / 'agent2_scan_lod2.zip'
    p_hash = download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{photo["path"]}', photo_zip, int(photo['size']))
    s_hash = download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{scan["path"]}', scan_zip, int(scan['size']))

    with zipfile.ZipFile(photo_zip) as archive:
        xmp_members = [x for x in archive.infolist() if x.filename.lower().endswith('.xmp')]
        jpg_names = {Path(x.filename).stem.casefold(): x for x in archive.infolist()
                     if Path(x.filename).suffix.lower() in {'.jpg', '.jpeg'}}
        chosen_stem = 'HSR0040-Body-004_A12'.casefold()
        matching = next((x for x in xmp_members if Path(x.filename).stem.casefold() == chosen_stem), None)
        xmp = archive.read(matching).decode('utf-8', errors='replace') if matching else ''
        rgb = jpg_names.get(chosen_stem)
        photo_probe = {
            'rgbFound': rgb is not None,
            'rgbArchiveName': rgb.filename if rgb else None,
            'rgbBytes': rgb.file_size if rgb else None,
            'xmpFoundForSameBasename': matching is not None,
            'xmpArchiveName': matching.filename if matching else None,
            'xmpBytes': len(xmp.encode('utf-8')),
            'xmpText': xmp[:12000],
            'xmpLinesWithCameraPoseTerms': [line.strip() for line in xmp.splitlines()
                if any(term in line.casefold() for term in ('camera', 'focal', 'pose', 'position', 'rotation', 'transform', 'calibration'))][:100],
        }

    with zipfile.ZipFile(scan_zip) as archive:
        obj_info = next(x for x in archive.infolist() if x.filename.lower().endswith('.obj'))
        vertices = 0
        faces = 0
        mins = [float('inf')] * 3
        maxs = [float('-inf')] * 3
        sample_lines = []
        with archive.open(obj_info) as stream:
            for raw in stream:
                line = raw.decode('utf-8', errors='replace').strip()
                if len(sample_lines) < 30:
                    sample_lines.append(line)
                if line.startswith('v '):
                    vals = line.split()
                    try:
                        xyz = [float(vals[1]), float(vals[2]), float(vals[3])]
                    except (ValueError, IndexError):
                        continue
                    vertices += 1
                    mins = [min(a, b) for a, b in zip(mins, xyz)]
                    maxs = [max(a, b) for a, b in zip(maxs, xyz)]
                elif line.startswith('f '):
                    faces += 1
        scan_probe = {'objName': obj_info.filename, 'objBytes': obj_info.file_size,
                      'vertexCount': vertices, 'faceCount': faces,
                      'vertexBounds': {'min': mins, 'max': maxs}, 'headerLines': sample_lines}

    result = {
        'experiment': 'agent2_w111_hsrd_registration_metadata_probe',
        'status': 'COMPLETE',
        'gpu': torch.cuda.get_device_name(0),
        'posePrefix': PREFIX,
        'photoArchive': {**p_hash, 'path': photo['path']},
        'scanArchive': {**s_hash, 'path': scan['path']},
        'photoProbe': photo_probe,
        'scanProbe': scan_probe,
        'archivesRemovedAfterInspection': True,
        'payloadRemainsOnColabOnly': True,
        'runtimeSec': round(time.monotonic() - start, 2),
        'claimBoundary': 'one-pose format/metadata probe; XMP fields are not yet verified as scan-aligned camera calibration; no model inference or accuracy score',
    }
    photo_zip.unlink(missing_ok=True)
    scan_zip.unlink(missing_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
