"""W109: audit exact HSRD photo/LOD2 pairing and bytes across all 100 poses."""
from __future__ import annotations

import csv
import io
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w109_hsrd_all_pose_pairing_audit_result.json'
REPO = 'digitalrealitylab/HSRD-100'
MANIFEST = f'https://huggingface.co/datasets/{REPO}/raw/main/manifest/files.csv'
TREE = f'https://huggingface.co/api/datasets/{REPO}/tree/main'


def get(url: str) -> tuple[dict, bytes]:
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return dict(response.headers), response.read()


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W109 requires Colab Pro NVIDIA L4')
    start = time.monotonic()
    _, manifest_bytes = get(MANIFEST)
    rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode('utf-8'))))
    pose_prefixes = sorted({
        row['path'].split('/source/')[0]
        for row in rows
        if row.get('type', '').lower() == 'photos' and '/source/' in row.get('path', '')
    })
    records = []
    for index, prefix in enumerate(pose_prefixes, 1):
        # This endpoint rejects `limit`; each per-pose subtree is small enough
        # to fit in its default response page.
        url = f'{TREE}/{prefix}?recursive=true&expand=true'
        rec = {'posePrefix': prefix}
        try:
            headers, body = get(url)
            entries = json.loads(body)
            files = [x for x in entries if x.get('type') == 'file']
            photo = next((x for x in files if x.get('path', '').endswith('-Photos.zip')), None)
            lod2 = next((x for x in files if x.get('path', '').endswith('-Scan-LOD2.zip')), None)
            metadata = [x for x in files if x.get('path', '').endswith(('/person_meta.json', '/pose_meta.json'))]
            rec.update({
                'httpStatus': 200,
                'entryCount': len(entries),
                'photo': ({'path': photo['path'], 'bytes': photo.get('size')} if photo else None),
                'scanLod2': ({'path': lod2['path'], 'bytes': lod2.get('size')} if lod2 else None),
                'metadata': [{'path': x['path'], 'bytes': x.get('size')} for x in metadata],
                'pageLink': headers.get('Link'),
            })
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError) as exc:
            rec['error'] = f'{type(exc).__name__}: {exc}'
        records.append(rec)
        if index % 10 == 0:
            print(f'Path audit {index}/{len(pose_prefixes)}', flush=True)

    grouped = {}
    for rec in records:
        match = re.match(r'(.+?)-Body-(\d+)$', rec['posePrefix'].rsplit('/', 1)[-1])
        person = match.group(1) if match else 'UNPARSED'
        pose = match.group(2) if match else 'UNPARSED'
        slot = grouped.setdefault(person, {'poseIds': [], 'completePoseIds': [], 'photoBytes': 0, 'scanLod2Bytes': 0})
        slot['poseIds'].append(pose)
        if rec.get('photo') and rec.get('scanLod2'):
            slot['completePoseIds'].append(pose)
            slot['photoBytes'] += rec['photo'].get('bytes') or 0
            slot['scanLod2Bytes'] += rec['scanLod2'].get('bytes') or 0
    for slot in grouped.values():
        slot['poseIds'].sort()
        slot['completePoseIds'].sort()

    common_complete_pose_ids = sorted(set.intersection(*[
        set(x['completePoseIds']) for x in grouped.values()
    ])) if grouped else []
    selected = []
    if common_complete_pose_ids:
        chosen_pose = common_complete_pose_ids[0]
        selected = [r for r in records if r['posePrefix'].endswith(f'-Body-{chosen_pose}')]
    result = {
        'experiment': 'agent2_w109_hsrd_all_pose_pairing_audit',
        'status': 'COMPLETE',
        'gpu': torch.cuda.get_device_name(0),
        'vramGiB': torch.cuda.get_device_properties(0).total_memory / 1024**3,
        'repository': REPO,
        'manifestBytesRead': len(manifest_bytes),
        'manifestPhotoRows': len(pose_prefixes),
        'posePathAuditCount': len(records),
        'peopleCount': len(grouped),
        'people': grouped,
        'commonCompletePoseIds': common_complete_pose_ids,
        'selectedCommonPoseId': common_complete_pose_ids[0] if common_complete_pose_ids else None,
        'selectedCrossIdentityPhotoBytes': sum((x.get('photo') or {}).get('bytes') or 0 for x in selected),
        'selectedCrossIdentityScanLod2Bytes': sum((x.get('scanLod2') or {}).get('bytes') or 0 for x in selected),
        'selectedPoseRecords': selected,
        'records': records,
        'downloadedPayloadBytes': 0,
        'runtimeSec': round(time.monotonic() - start, 2),
        'claimBoundary': 'path-scoped Hub metadata only; verifies archive names and sizes, not archive contents, RGB-to-scan registration, facial crop, or reconstruction accuracy',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
