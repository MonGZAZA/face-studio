"""Bounded Colab inventory for DAViD/Skullptor assets; never downloads files."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path('/content/workspace')
DRIVE = Path('/content/drive/MyDrive/face-studio-colab')
NAMES = {
    'normal-model-vitb16_384.onnx',
    'normal-model-vitl16_384.onnx',
    'multi-task-model-vitl16_384.onnx',
    'skullptor.pth',
    'skullptor.pt',
    'skullptor.onnx',
}
ROOTS = [
    ROOT / '.data/david_models', ROOT / 'models', ROOT / 'public/models',
    ROOT / 'artifacts/agent2_colab_explorer', ROOT / 'data',
    ROOT / 'work/skullptor/.data/david_models',
    ROOT / 'research-data/skullptor-realdenseface',
    DRIVE / 'data', DRIVE / 'models', DRIVE / 'artifacts',
    Path('/content/nvme_cache'),
]
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w155_david_asset_contract_audit.json'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def main():
    found = {}
    scanned_roots = []
    for base in ROOTS:
        if not base.exists():
            continue
        scanned_roots.append(str(base))
        for current, dirs, files in os.walk(base):
            depth = len(Path(current).relative_to(base).parts)
            dirs[:] = [d for d in dirs if d not in {'.git', 'node_modules', '__pycache__'}]
            if depth >= 4:
                dirs[:] = []
            for filename in files:
                if filename.lower() not in NAMES:
                    continue
                path = Path(current) / filename
                found[str(path)] = {
                    'name': filename,
                    'bytes': path.stat().st_size,
                    'sha256': digest(path),
                }
    result = {
        'experiment': 'agent2_w155_david_asset_contract_audit',
        'status': 'assets_found' if found else 'no_exact_candidate_asset_staged',
        'scannedBoundedRoots': scanned_roots,
        'matches': list(found.values()),
        'preparedRealDenseFaceExists': (ROOT / 'research-data/skullptor-realdenseface/manifest.json').is_file(),
        'officialContext': {
            'DAViDBaseLicense': 'MIT',
            'DAViDBasePublishedSizeMB': 428.42,
            'DAViDNormalInput': 'single RGB image; output is a per-image surface-normal map',
            'SkullptorCameraRequirement': 'known camera parameters are required by the published multi-view pipeline',
            'SkullptorCustomCheckpoint': 'trained on private data; README says it cannot be redistributed',
        },
        'noNetworkDownloadPerformed': True,
        'claimBoundary': 'Path inventory only; no model was loaded and no normal accuracy or cross-view consistency was measured.',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
