"""List first-level HumanStereoPreview folders after W66 ingest."""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path('/content/workspace')
DEST = Path('/content/nvme_cache/agent2_humanstereo_preview')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w66_subject_folder_audit.json'


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W66 folder audit requires the Colab NVIDIA L4 worker.')
    folders = []
    for folder in sorted((p for p in DEST.iterdir() if p.is_dir()), key=lambda p: p.name):
        if folder.name == '.cache':
            continue
        count = sum(1 for path in folder.rglob('*') if path.is_file() and '.cache' not in path.parts)
        folders.append({'name': folder.name, 'fileCount': count})
    report = {
        'campaign': 'agent2_face_studio_3d_accuracy',
        'experiment': 'agent2_w66_subject_folder_audit',
        'destination': str(DEST),
        'topLevelFolderCount': len(folders),
        'topLevelFolders': folders,
        'gpuName': torch.cuda.get_device_name(0),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
