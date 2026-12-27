"""Stage RDF-232 RGB only for Colab TTA; no targets or camera metadata are included."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'research-data/realdenseface-av256-train'
CACHE = ROOT / 'research-data/cgf-geometric-cache.npz'
DATA_ROOT = ROOT / 'data/external_bench/agent2_rdf232'
ART = ROOT / 'artifacts/agent2_colab_explorer'
BRIDGE = Path(r'G:\My Drive\face-studio-colab')
PAYLOAD = 'agent2_wave1_rdf232_tta_payload.zip'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    source_manifest = json.loads((SOURCE / 'input-manifest.json').read_text(encoding='utf-8'))
    with np.load(CACHE, allow_pickle=False) as cache:
        cache_ids = cache['tr_b_subject'].astype(int).tolist()
    source_rows = {int(row['subject']): row for row in source_manifest['rows']}
    if len(cache_ids) != 232 or not set(cache_ids).issubset(source_rows):
        raise ValueError('RDF-232 cache identities do not map to the official training RGB manifest')
    if len(source_rows) != 243 or len(set(source_rows) - set(cache_ids)) != 11:
        raise ValueError('Expected the official 243-row training RGB manifest with 11 identities excluded from RDF-232')

    manifest = {'dataset': 'RDF-232', 'split': 'official train; subject-disjoint GroupKFold when reporting learned-model OOF',
                'rgbOnlyPayload': True, 'cameraMetadataExcluded': True, 'targetsExcluded': True,
                'subjects': len(cache_ids), 'viewCount': 5, 'rows': []}
    images = []
    for sid in cache_ids:
        row = source_rows[sid]
        if len(row['photos']) != 5:
            raise ValueError(f'RDF subject {sid} does not have five photos')
        views = []
        for vi in range(5):
            source = SOURCE / 'captures' / str(sid) / f'{vi}.png'
            if not source.is_file():
                raise FileNotFoundError(source)
            relative = f'rgb/subject_{sid:03d}/{vi}.png'
            images.append((source, relative))
            views.append({'rgb': relative, 'viewIndex': vi})
        manifest['rows'].append({'identity': f'rdf232_{sid:03d}', 'subject': sid, 'views': views})

    canonical = (ROOT / 'src/data/canonicalFace.ts').read_text(encoding='utf-8')
    match = re.search(r'MIRROR_MAP = new Uint16Array\(\[(.*?)\]\);', canonical, re.S)
    if not match:
        raise ValueError('Canonical mirror map missing')
    mirror = [int(x) for x in re.findall(r'\d+', match.group(1))]
    if len(mirror) != 468 or any(mirror[mirror[i]] != i for i in range(468)):
        raise ValueError('Canonical mirror map must be an involutive 468-point permutation')

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_ROOT / 'input_manifest.json'
    mirror_path = DATA_ROOT / 'mirror_map_468.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    mirror_path.write_text(json.dumps({'source': 'src/data/canonicalFace.ts MIRROR_MAP', 'indices': mirror}), encoding='utf-8')
    ART.mkdir(parents=True, exist_ok=True)
    payload = ART / PAYLOAD
    with zipfile.ZipFile(payload, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
        archive.write(manifest_path, 'data/external_bench/agent2_rdf232/input_manifest.json')
        archive.write(mirror_path, 'data/external_bench/agent2_rdf232/mirror_map_468.json')
        archive.write(ROOT / 'public/models/face_landmarker.task', 'public/models/face_landmarker.task')
        for source, relative in images:
            archive.write(source, (Path('data/external_bench/agent2_rdf232') / relative).as_posix())

    remote = BRIDGE / 'data' / PAYLOAD
    shutil.copy2(payload, remote)
    if sha256(payload) != sha256(remote):
        raise IOError('RDF-232 TTA payload hash mismatch after Drive copy')
    record = {'name': PAYLOAD, 'bytes': payload.stat().st_size, 'sha256': sha256(payload),
              'localPath': str(payload), 'drivePath': str(remote)}
    local_metadata = ART / 'agent2_wave1_rdf232_tta_payload_manifest.json'
    local_metadata.write_text(json.dumps({'dataset': 'RDF-232', 'rgbOnlyPayload': True,
                                          'subjects': 232, 'viewsPerSubject': 5,
                                          'packages': [record]}, indent=2) + '\n', encoding='utf-8')
    remote_metadata = BRIDGE / 'data' / local_metadata.name
    shutil.copy2(local_metadata, remote_metadata)
    if sha256(local_metadata) != sha256(remote_metadata):
        raise IOError('RDF-232 TTA metadata hash mismatch after Drive copy')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
