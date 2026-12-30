"""Freeze W160 ten-subject inputs and audit pinned code/runtime on Colab L4."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

ROOT = Path('/content/workspace')
DATA = ROOT / 'agent2_wave5_rdf232_data'
BASELINE = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_w156_david_pose_canonical_normal_consistency.json')
UVFF = ROOT / '.cache/agent2_w160/UVFaceFusion'
PIXEL = ROOT / '.cache/agent2_w158/pixel3dmm'
CAPTURE = ROOT / '.cache/agent2_w160/w160-pilot-capture'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w160_runtime_preflight.json'
UVFF_REV = 'f2b55d6f85393fe9a562fba89418c93b4dce9f5b'
PIXEL_REV = 'fcd1fa973c7715b02a8948dfc679dff53cf85924'


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def ensure_clone(url: str, path: Path, revision: str):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--filter=blob:none', url, str(path)], check=True, timeout=240)
    subprocess.run(['git', '-C', str(path), 'fetch', '--depth=1', 'origin', revision], check=True, timeout=180)
    subprocess.run(['git', '-C', str(path), 'checkout', '--detach', revision], check=True, timeout=120)
    found = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if found != revision:
        raise RuntimeError(f'Pinned revision mismatch for {path}: {found}')
    return found


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W160 runtime preflight requires Colab Pro NVIDIA L4')
    if not DATA.is_dir() or not BASELINE.is_file():
        raise FileNotFoundError('W160 staged RGB or frozen W156 baseline missing')
    uv_rev = ensure_clone('https://github.com/grignarder/UVFaceFusion.git', UVFF, UVFF_REV)
    px_rev = ensure_clone('https://github.com/SimonGiebenhain/pixel3dmm.git', PIXEL, PIXEL_REV)
    audit = json.loads(BASELINE.read_text())
    picks = {int(row['subject']): list(map(int, row['selectedViews'])) for row in audit['selectedPhotoAudit']}
    staged = json.loads((DATA / 'manifest.json').read_text())
    rows = {int(row['subject']): row for row in staged['rows']}
    sids = sorted(set(rows) & set(picks))[:10]
    if len(sids) != 10:
        raise RuntimeError(f'Expected ten frozen pilot subjects, got {len(sids)}')
    CAPTURE.mkdir(parents=True, exist_ok=True)
    photo_records = []
    manifest_rows = []
    for sid in sids:
        if len(picks[sid]) != 5 or len(set(picks[sid])) != 5:
            raise RuntimeError(f'{sid}: W156 selection is not five unique views')
        chosen = []
        for index, view_id in enumerate(picks[sid]):
            source = DATA / 'captures' / str(sid) / f'{view_id}.png'
            if not source.is_file():
                raise FileNotFoundError(source)
            target = CAPTURE / 'captures' / str(sid) / f'{index}.png'
            if target.is_symlink() or target.exists():
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(source)
            chosen.append({'sourceViewId': view_id, 'pilotIndex': index,
                           'bytes': source.stat().st_size, 'sha256': sha256(source)})
        photo_records.append({'subject': sid, 'views': chosen})
        manifest_rows.append({'subject': sid, 'photos': [{'view': i} for i in range(5)]})
    capture_manifest = {'view_count': 5, 'rows': manifest_rows,
                        'selection_source': 'W156 exact selectedViews; no scan outcomes used',
                        'subjects': sids}
    (CAPTURE / 'input-manifest.json').write_text(json.dumps(capture_manifest, indent=2) + '\n')
    modules = ['numpy', 'PIL', 'cv2', 'torchvision', 'open3d', 'nvdiffrast', 'facer', 'timm',
               'pytorch_lightning', 'omegaconf', 'environs', 'einops', 'kornia', 'trimesh',
               'tqdm', 'transformers', 'huggingface_hub', 'safetensors']
    package_state = {name: bool(importlib.util.find_spec(name)) for name in modules}
    reqs = {}
    for label, folder in [('UVFaceFusion', UVFF), ('Pixel3DMM', PIXEL)]:
        candidates = [folder / 'requirements.txt', folder / 'environment.yml', folder / 'pyproject.toml']
        reqs[label] = {str(path.name): path.read_text(errors='replace')[:12000]
                       for path in candidates if path.is_file()}
    props = torch.cuda.get_device_properties(0)
    report = {'experiment': 'agent2_w160_runtime_preflight', 'status': 'complete',
              'gpu': {'name': props.name, 'vramGiB': round(props.total_memory / 1024**3, 2),
                      'python': sys.version.split()[0], 'torch': torch.__version__,
                      'cuda': torch.version.cuda},
              'code': {'uvfacefusionRevision': uv_rev, 'pixel3dmmRevision': px_rev},
              'pilot': {'subjects': sids, 'count': len(sids), 'viewCount': 5,
                        'photoAudit': photo_records, 'captureManifest': str(CAPTURE / 'input-manifest.json')},
              'packagesPresent': package_state, 'requirements': reqs,
              'freeWorkspaceGiB': round(shutil.disk_usage(ROOT).free / 1024**3, 2),
              'boundary': 'input staging and runtime inventory only; no model inference or scan metrics'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
