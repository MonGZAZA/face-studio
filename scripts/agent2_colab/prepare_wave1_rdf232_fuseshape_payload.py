"""Stage RDF-232 TTA landmarks with read-only production fuseShape sources."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/agent2_colab_explorer'
BRIDGE = Path(r'G:\My Drive\face-studio-colab')
NAME = 'agent2_wave1_rdf232_fuseshape_payload.zip'
INPUT = ART / 'agent2_wave1_flip_tta_rdf232_landmarks.npz'
SOURCES = ('src/reconstruct/fusion.ts', 'src/reconstruct/align.ts', 'src/reconstruct/math.ts',
           'src/reconstruct/mesh.ts', 'src/cameraModel.ts', 'src/core/landmarks.ts',
           'src/data/canonicalFace.ts')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if not INPUT.is_file():
        raise FileNotFoundError(INPUT)
    payload = ART / NAME
    with zipfile.ZipFile(payload, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        archive.write(INPUT, 'artifacts/agent2_colab_explorer/agent2_wave1_flip_tta_rdf232_landmarks.npz')
        for relative in SOURCES:
            archive.write(ROOT / relative, relative)
    drive = BRIDGE / 'data' / NAME
    shutil.copy2(payload, drive)
    if sha256(payload) != sha256(drive):
        raise IOError('RDF-232 fuseShape payload SHA-256 mismatch')
    record = {'name': NAME, 'bytes': payload.stat().st_size, 'sha256': sha256(payload),
              'localPath': str(payload), 'drivePath': str(drive)}
    local = ART / 'agent2_wave1_rdf232_fuseshape_payload_manifest.json'
    local.write_text(json.dumps({'experiment': 'agent2_w1_tta_fuseshape_rdf232_b0_oof',
                                 'packages': [record]}, indent=2) + '\n', encoding='utf-8')
    remote = BRIDGE / 'data' / local.name
    shutil.copy2(local, remote)
    if sha256(local) != sha256(remote):
        raise IOError('RDF-232 fuseShape metadata SHA-256 mismatch')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
