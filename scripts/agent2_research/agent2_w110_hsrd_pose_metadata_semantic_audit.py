"""W110: read tiny public HSRD pose metadata to find cross-subject pose matches."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import torch

ROOT = Path('/content/workspace')
IN = ROOT / 'artifacts/agent2_colab_explorer/agent2_w109_hsrd_all_pose_pairing_audit_result.json'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w110_hsrd_pose_metadata_semantic_audit_result.json'
REPO = 'digitalrealitylab/HSRD-100'


def read_json(path: str) -> tuple[int, dict]:
    url = f'https://huggingface.co/datasets/{REPO}/resolve/main/{path}'
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req, timeout=45) as response:
        body = response.read()
        return len(body), json.loads(body)


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W110 requires Colab Pro NVIDIA L4')
    start = time.monotonic()
    source = json.loads(IN.read_text(encoding='utf-8'))
    rows = []
    for i, rec in enumerate(source['records'], 1):
        row = {'posePrefix': rec['posePrefix'], 'photoBytes': (rec.get('photo') or {}).get('bytes'),
               'scanLod2Bytes': (rec.get('scanLod2') or {}).get('bytes')}
        try:
            pose_path = next(x['path'] for x in rec.get('metadata', []) if x['path'].endswith('/pose_meta.json'))
            n, payload = read_json(pose_path)
            row.update({'poseMetaPath': pose_path, 'poseMetaBytes': n, 'poseMetadata': payload})
        except (StopIteration, urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            row['poseMetadataError'] = f'{type(exc).__name__}: {exc}'
        rows.append(row)
        if i % 20 == 0:
            print(f'Pose metadata {i}/{len(source["records"])}', flush=True)
    result = {
        'experiment': 'agent2_w110_hsrd_pose_metadata_semantic_audit',
        'status': 'COMPLETE',
        'gpu': torch.cuda.get_device_name(0),
        'sourcePosePaths': len(source['records']),
        'readCount': sum('poseMetadata' in x for x in rows),
        'errorCount': sum('poseMetadataError' in x for x in rows),
        'records': rows,
        'downloadedPayloadBytes': 0,
        'runtimeSec': round(time.monotonic() - start, 2),
        'claimBoundary': 'tiny public metadata JSON only; pose comparability and photo/scan alignment are not inferred until metadata fields are inspected',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2), flush=True)
    if rows:
        print('POSE_METADATA_EXAMPLE=' + json.dumps(rows[0].get('poseMetadata'), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
