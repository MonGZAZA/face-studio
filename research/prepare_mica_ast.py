"""Prepare the frozen AST-Face five-photo manifest for the official MICA runner.

The dense benchmark already stores the exact PNGs sent to UVFaceFusion and
VGGTFace. This creates hard links (or copies when hard links are unavailable)
under the MICA runner's expected capture layout and records SHA-256 hashes.
No image is regenerated or reprocessed here.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'research-data' / 'dense-benchmark' / 'uvfacefusion' / 'all' / 'input'
DEST = ROOT / 'research-data' / 'mica-ast'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256(target) != sha256(source):
            raise ValueError(f'Existing target differs: {target}')
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    rows = []
    files = sorted(SOURCE.glob('*_*.png'))
    grouped: dict[int, dict[int, Path]] = {}
    for path in files:
        subject_text, view_text = path.stem.split('_', 1)
        grouped.setdefault(int(subject_text), {})[int(view_text)] = path
    for subject in sorted(grouped):
        views = grouped[subject]
        if sorted(views) != [0, 1, 2, 3, 4]:
            raise ValueError(f'Subject {subject} does not have exactly five views: {sorted(views)}')
        photos = []
        for view in range(5):
            source = views[view]
            target = DEST / 'captures' / str(subject) / f'{view}.png'
            link_or_copy(source, target)
            photos.append({'view': view, 'sha256': sha256(target), 'source': str(source.relative_to(ROOT))})
        rows.append({'subject': subject, 'photos': photos})
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / 'input-manifest.json').write_text(json.dumps({
        'dataset': 'AST-Face frozen dense-benchmark input PNGs',
        'source': str(SOURCE.relative_to(ROOT)),
        'subjects': len(rows),
        'rows': rows,
    }, indent=2) + '\n')
    print(json.dumps({'subjects': len(rows), 'images': len(rows) * 5, 'destination': str(DEST)}, indent=2))


if __name__ == '__main__':
    main()
