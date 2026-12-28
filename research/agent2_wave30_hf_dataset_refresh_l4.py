"""Refresh public Hugging Face 3D face dataset access and license metadata."""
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
    '3D face scan', 'multiview face', 'multi-view face', '3d face dataset',
    '3D head scan', 'face mesh', 'face reconstruction dataset', '3D facial landmarks',
    'FaceScape', 'Multiface', '3dMD', 'Pan Shot face', 'DAD-3DHeads', 'AST-Face',
    'FaceWarehouse', 'BU-3DFE', '3DFAW', 'H3DS', 'RenderMe', 'HeadNeRF',
    'FLAME head', 'portrait scan', 'RGB 3D face', 'dense face correspondence')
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


def sizes_and_media(siblings):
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
        raise RuntimeError('Wave30 metadata audit must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-public-dataset-audit/1.0'})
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

    repos = sorted(found, key=lambda x: (len(found[x]['searchHits']), x), reverse=True)[:300]
    audited, gated, inaccessible = [], [], []
    for ri, repo in enumerate(repos, 1):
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
        gated_value = data.get('gated', False)
        siblings = data.get('siblings') or []
        images, geometry, containers, total = sizes_and_media(siblings)
        card = data.get('cardData') or {}
        tags = data.get('tags') or []
        license_tag = card.get('license') or next((t.split(':', 1)[1] for t in tags if t.startswith('license:')), None)
        text = ' '.join([repo, str(card), ' '.join(tags), ' '.join(x['path'] for x in images[:50]),
                         ' '.join(x['path'] for x in geometry[:50]), ' '.join(x['path'] for x in containers[:50])]).lower()
        view_terms = ('multi-view', 'multiview', 'multi view', 'synchronized', 'synchronised',
                      'camera', 'video', 'views', 'capture')
        license_open = bool(license_tag and any(x in str(license_tag).lower() for x in
                           ('cc0', 'cc-by', 'cc_by', 'apache-2.0', 'mit', 'bsd-3-clause', 'cc-by-nc')))
        candidate = bool(not gated_value and geometry and (images or containers) and
                         any(term in text for term in ('face', 'head', 'portrait')))
        record = {
            'repoId': repo, 'url': f'https://huggingface.co/datasets/{repo}',
            'searchHits': found[repo]['searchHits'], 'downloads': data.get('downloads'),
            'likes': data.get('likes'), 'lastModified': data.get('lastModified'),
            'gated': gated_value, 'private': data.get('private', False),
            'license': license_tag, 'licenseOpenHint': license_open,
            'tags': tags[:80], 'fileCount': len(siblings), 'knownTotalBytes': total,
            'imageFiles': images[:60], 'geometryFiles': geometry[:60],
            'containerFiles': containers[:60],
            'possibleMultiViewSignal': any(term in text for term in view_terms),
            'hasSeparateImageAndGeometryFiles': bool(images and geometry),
            'candidateForFiveViewAudit': candidate,
            'accessStatus': 'public_metadata_accessible', 'payloadDownloaded': False}
        audited.append(record)
        if gated_value:
            gated.append({'repoId': repo, 'searchHits': found[repo]['searchHits'],
                          'accessStatus': f'gated={gated_value}', 'downloadAttempted': False})
        if ri % 25 == 0:
            print(f'HF metadata audited: {ri}/{len(repos)}', flush=True)
        time.sleep(.12)

    candidates = [r for r in audited if r['candidateForFiveViewAudit']]
    result = {
        'experiment': 'agent2_wave30_hf_public_dataset_refresh',
        'queries': list(QUERIES), 'uniqueRepositoriesFound': len(found),
        'repositoriesDetailed': len(audited), 'repositoryAuditCap': 300,
        'candidateCount': len(candidates), 'candidates': candidates,
        'auditedRepositories': audited, 'gatedRepositoriesSkipped': gated,
        'inaccessibleOrFailedRepositories': inaccessible, 'queryErrors': query_errors,
        'payloadDownloads': 0, 'gpuName': torch.cuda.get_device_name(0),
        'runtimeSec': time.time() - started,
        'protocol': 'anonymous public Hugging Face dataset API metadata search; inspect gated/private/license/file metadata; no dataset payload downloaded in discovery phase; any candidate requires license and five-view/registered-geometry audit before staging',
        'scopeCaveat': 'repository names and file suffixes do not prove synchronized RGB views, registered 3D ground truth, or a usable license; each candidate needs README and sample-level audit',
        'texas3dfrdExcluded': True, 'researchOnly': True}
    path = OUT / 'agent2_wave30_hf_dataset_refresh_result.json'
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({'summary': {k: result[k] for k in ('uniqueRepositoriesFound', 'repositoriesDetailed',
          'candidateCount', 'gatedRepositoriesSkipped', 'inaccessibleOrFailedRepositories',
          'queryErrors', 'runtimeSec', 'gpuName')}, 'candidates': candidates}, indent=2), flush=True)


if __name__ == '__main__':
    main()
