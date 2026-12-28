"""Audit public Zenodo records for accessible paired face RGB/3D datasets."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'requests'], check=True)
    import requests

import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
QUERIES = (
    '3D face', 'face mesh', 'facial mesh', 'face scan', 'facial scan',
    'head scan', 'head mesh', '4D facial', 'face texture', '3D facial',
    'face sequence', 'multi-view face', 'face reconstruction', 'face benchmark')
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
VIDEO_EXT = {'.mp4', '.mov', '.avi', '.mkv'}
GEOMETRY_EXT = {'.obj', '.ply', '.stl', '.off', '.glb', '.gltf', '.fbx', '.npy', '.npz', '.pcd'}
CONTAINER_EXT = {'.zip', '.tar', '.gz', '.7z', '.rar'}


def search(session, query):
    errors = []
    for attempt in range(3):
        try:
            response = session.get(
                'https://zenodo.org/api/records',
                params={'q': f'resource_type.type:dataset AND "{query}"',
                        'size': 25, 'sort': 'mostrecent'},
                timeout=(20, 60))
            if response.status_code in (401, 403):
                return {'restricted': True, 'status': response.status_code,
                        'message': response.text[:300]}
            response.raise_for_status()
            return {'data': response.json()}
        except Exception as exc:
            errors.append(str(exc))
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    return {'error': errors[-1] if errors else 'unknown request failure'}


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave32 public registry audit must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-public-dataset-audit/1.2'})
    records, failures = {}, []
    for query in QUERIES:
        response = search(session, query)
        if 'data' not in response:
            failures.append({'query': query, **response})
            print(f'Zenodo search unavailable: {query}; {response}', flush=True)
            continue
        hits = response['data'].get('hits', {}).get('hits', [])
        for hit in hits:
            record_id = str(hit.get('id', ''))
            if record_id:
                row = records.setdefault(record_id, {'queryHits': []})
                row['queryHits'].append(query)
                row['raw'] = hit
        print(f'Zenodo query complete: {query}; records={len(records)}', flush=True)
        time.sleep(.4)

    audited = []
    for record_id, wrapper in records.items():
        hit = wrapper['raw']
        meta = hit.get('metadata') or {}
        files = hit.get('files') or []
        image_files, video_files, geometry_files, containers = [], [], [], []
        for item in files:
            key = item.get('key', '')
            ext = Path(key).suffix.lower()
            entry = {'path': key, 'sizeBytes': item.get('size'),
                     'checksum': item.get('checksum')}
            if ext in IMAGE_EXT:
                image_files.append(entry)
            elif ext in VIDEO_EXT:
                video_files.append(entry)
            elif ext in GEOMETRY_EXT:
                geometry_files.append(entry)
            elif ext in CONTAINER_EXT:
                containers.append(entry)
        desc = meta.get('description') or ''
        title = meta.get('title') or ''
        summary = ' '.join([title, desc, str(meta.get('subjects') or [])]).lower()
        license_meta = meta.get('license') or {}
        if isinstance(license_meta, dict):
            license_id = license_meta.get('id')
        else:
            license_id = license_meta
        total_bytes = sum(item.get('size') or 0 for item in files)
        has_pair_signal = bool((geometry_files and (image_files or video_files)) or
                               (containers and any(word in summary for word in
                                ('mesh', 'scan', '3d face', '3d head'))))
        candidate = bool(has_pair_signal and any(word in summary for word in
                         ('face', 'facial', 'head')))
        audited.append({
            'recordId': record_id,
            'doi': meta.get('doi') or hit.get('doi'),
            'url': hit.get('links', {}).get('html'),
            'title': title,
            'queryHits': wrapper['queryHits'],
            'publicationDate': meta.get('publication_date'),
            'resourceType': (meta.get('resource_type') or {}).get('type'),
            'accessRight': meta.get('access_right'),
            'license': license_id,
            'creators': [x.get('name') for x in (meta.get('creators') or [])[:12]],
            'description': desc[:5000],
            'fileCount': len(files), 'knownTotalBytes': total_bytes,
            'imageFiles': image_files[:40], 'videoFiles': video_files[:40],
            'geometryFiles': geometry_files[:40], 'containerFiles': containers[:40],
            'possiblePairedImageGeometry': has_pair_signal,
            'candidateForSourceReview': candidate,
            'payloadDownloaded': False,
            'decisionCaveat': 'Metadata and archive names do not establish synchronized multi-view RGB, registered scan correspondence, identity count, or rights of all embedded files.'})

    candidates = [row for row in audited if row['candidateForSourceReview']]
    result = {
        'experiment': 'agent2_wave32_zenodo_public_catalog_access_audit',
        'queries': list(QUERIES), 'uniqueRecordsFound': len(records),
        'recordsInspected': len(audited), 'candidateCount': len(candidates),
        'candidateRecords': candidates, 'auditedRecords': audited,
        'queryFailures': failures, 'payloadDownloads': 0,
        'gpuName': torch.cuda.get_device_name(0), 'runtimeSec': time.time() - started,
        'protocol': 'public Zenodo records API search; inspect access-right metadata, license, direct file inventory and paired RGB/geometry signals; no dataset payload download; promising archives require source-level and five-view eligibility review',
        'texas3dfrdExcluded': True, 'researchOnly': True}
    path = OUT / 'agent2_wave32_zenodo_public_catalog_audit_result.json'
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({'summary': {key: result[key] for key in
          ('uniqueRecordsFound', 'recordsInspected', 'candidateCount',
           'queryFailures', 'payloadDownloads', 'gpuName', 'runtimeSec')},
          'candidates': candidates}, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
