"""Audit newer and previously missed public HF face/3D dataset metadata."""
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
    'FaceHD-100', 'FaceHD 100', 'Uniss-MDF', 'UNISS MDF', 'FaMoS', 'TEMPEH',
    'REALY face benchmark', 'HeadSpace face', 'LYHM face scan', '3D face scan',
    'multiview face', 'multi-view face', '3d face dataset', '3D head scan',
    'face mesh dataset', 'face reconstruction dataset', 'RGB-D face scan',
    'registered face mesh', 'dense face correspondence', '3D face video',
    'mobile 3D face', 'synchronized RGB 3D face', 'FaceScape', 'RenderMe',
    'H3DS', 'MimicMe face', '3DFAW', 'BU-3DFE', 'FaceWarehouse',
    '3D facial landmarks mesh', 'multiview head capture', 'portrait 3D scan')
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.mp4', '.mov'}
GEOM_EXT = {'.obj', '.ply', '.stl', '.off', '.glb', '.gltf', '.fbx', '.npz', '.npy', '.pcd'}
CONTAINER_EXT = {'.zip', '.tar', '.gz', '.7z', '.rar'}


def get_json(session, url, params=None):
    errors = []
    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=(15, 50))
            if response.status_code in (401, 403):
                return {'status': response.status_code, 'restricted': True,
                        'message': response.text[:300]}
            if response.status_code == 404:
                return {'status': 404, 'missing': True}
            response.raise_for_status()
            return {'status': response.status_code, 'data': response.json()}
        except Exception as exc:
            errors.append(str(exc))
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return {'status': None, 'error': errors[-1] if errors else 'unknown request failure'}


def classify_files(siblings):
    images, geometry, containers, total = [], [], [], 0
    for item in siblings:
        name = item.get('rfilename', '')
        ext = Path(name).suffix.lower()
        size = item.get('size')
        if size is None:
            size = (item.get('lfs') or {}).get('size')
        if isinstance(size, int):
            total += size
        entry = {'path': name, 'sizeBytes': size}
        if ext in IMAGE_EXT:
            images.append(entry)
        elif ext in GEOM_EXT:
            geometry.append(entry)
        elif ext in CONTAINER_EXT:
            containers.append(entry)
    return images, geometry, containers, total


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave31 public metadata audit must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-public-dataset-audit/1.1'})
    found, query_errors = {}, []
    for query in QUERIES:
        response = get_json(session, 'https://huggingface.co/api/datasets',
                            {'search': query, 'limit': 50, 'full': 'true'})
        if response.get('restricted') or 'data' not in response:
            query_errors.append({'query': query, **{k: v for k, v in response.items() if k != 'data'}})
            continue
        for item in response['data']:
            repo = item.get('id')
            if repo:
                found.setdefault(repo, {'searchHits': []})['searchHits'].append(query)
        print(f'HF search complete: {query}; cumulative repositories={len(found)}', flush=True)
        time.sleep(.15)

    repos = sorted(found, key=lambda x: (len(found[x]['searchHits']), x), reverse=True)[:400]
    audited, gated, inaccessible = [], [], []
    for index, repo in enumerate(repos, 1):
        response = get_json(session, f'https://huggingface.co/api/datasets/{repo}', {'blobs': 'true'})
        if response.get('restricted'):
            gated.append({'repoId': repo, 'searchHits': found[repo]['searchHits'],
                          'accessStatus': f'HTTP_{response["status"]}', 'downloadAttempted': False})
            continue
        if 'data' not in response:
            inaccessible.append({'repoId': repo, 'searchHits': found[repo]['searchHits'],
                                 'accessStatus': response.get('status'), 'error': response.get('error'),
                                 'downloadAttempted': False})
            continue
        data = response['data']
        siblings = data.get('siblings') or []
        images, geometry, containers, total = classify_files(siblings)
        card = data.get('cardData') or {}
        tags = data.get('tags') or []
        license_tag = card.get('license') or next(
            (tag.split(':', 1)[1] for tag in tags if tag.startswith('license:')), None)
        file_text = ' '.join(item['path'] for item in images[:60] + geometry[:60] + containers[:60]).lower()
        searchable = (repo + ' ' + str(card) + ' ' + ' '.join(tags) + ' ' + file_text).lower()
        multi_view = any(term in searchable for term in
                         ('multi-view', 'multiview', 'multi view', 'synchronized', 'synchronised',
                          'camera', 'video', 'views', 'capture', 'sequence'))
        candidate = bool(not data.get('gated', False) and geometry and (images or containers)
                         and any(term in searchable for term in ('face', 'head', 'portrait')))
        audited.append({
            'repoId': repo, 'url': f'https://huggingface.co/datasets/{repo}',
            'searchHits': found[repo]['searchHits'], 'downloads': data.get('downloads'),
            'likes': data.get('likes'), 'lastModified': data.get('lastModified'),
            'gated': data.get('gated', False), 'private': data.get('private', False),
            'license': license_tag, 'tags': tags[:80], 'fileCount': len(siblings),
            'knownTotalBytes': total, 'imageFiles': images[:60], 'geometryFiles': geometry[:60],
            'containerFiles': containers[:60], 'possibleMultiViewSignal': multi_view,
            'hasSeparateImageAndGeometryFiles': bool(images and geometry),
            'candidateForFiveViewAudit': candidate, 'accessStatus': 'public_metadata_accessible',
            'payloadDownloaded': False})
        if data.get('gated', False):
            gated.append({'repoId': repo, 'searchHits': found[repo]['searchHits'],
                          'accessStatus': f'gated={data.get("gated")}', 'downloadAttempted': False})
        if index % 25 == 0:
            print(f'HF metadata audited: {index}/{len(repos)}', flush=True)
        time.sleep(.12)

    candidates = [item for item in audited if item['candidateForFiveViewAudit']]
    result = {
        'experiment': 'agent2_wave31_hf_extended_public_access_audit',
        'queries': list(QUERIES), 'uniqueRepositoriesFound': len(found),
        'repositoriesDetailed': len(audited), 'repositoryAuditCap': 400,
        'candidateCount': len(candidates), 'candidates': candidates,
        'auditedRepositories': audited, 'gatedRepositoriesSkipped': gated,
        'inaccessibleOrFailedRepositories': inaccessible, 'queryErrors': query_errors,
        'payloadDownloads': 0, 'gpuName': torch.cuda.get_device_name(0),
        'runtimeSec': time.time() - started,
        'protocol': 'anonymous public Hugging Face metadata search for new and previously missed dataset leads; inspect access, license tags, file inventory, geometry and image signals; no payload downloads; gate candidates for separate source/license and synchronized-view review',
        'scopeCaveat': 'HF names, metadata tags and file suffixes do not prove dataset provenance, rights, synchronized RGB or ground-truth geometry; review primary source terms before staging',
        'texas3dfrdExcluded': True, 'researchOnly': True}
    output = OUT / 'agent2_wave31_hf_extended_access_audit_result.json'
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({'summary': {key: result[key] for key in
          ('uniqueRepositoriesFound', 'repositoriesDetailed', 'candidateCount',
           'gatedRepositoriesSkipped', 'inaccessibleOrFailedRepositories',
           'queryErrors', 'runtimeSec', 'gpuName')}, 'candidates': candidates}, indent=2), flush=True)


if __name__ == '__main__':
    main()
