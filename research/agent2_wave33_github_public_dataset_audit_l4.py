"""Search public GitHub metadata and file trees for face RGB/3D datasets."""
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
    '3D face dataset mesh', '3D facial scan dataset', 'multiview face dataset 3D',
    '4D face mesh dataset', '3D head scan face dataset', 'face scan dataset RGB mesh',
    'registered facial mesh dataset', 'face reconstruction benchmark scans')
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
VIDEO_EXT = {'.mp4', '.mov', '.avi', '.mkv'}
GEOMETRY_EXT = {'.obj', '.ply', '.stl', '.off', '.glb', '.gltf', '.fbx', '.npy', '.npz', '.pcd'}
CONTAINER_EXT = {'.zip', '.tar', '.gz', '.7z', '.rar'}


def request_json(session, url, params=None):
    errors = []
    for attempt in range(2):
        try:
            response = session.get(url, params=params, timeout=(15, 45))
            if response.status_code in (401, 403, 404, 429):
                return {'status': response.status_code, 'restricted': response.status_code in (401, 403),
                        'message': response.text[:500],
                        'retryAfter': response.headers.get('Retry-After')}
            response.raise_for_status()
            return {'data': response.json(), 'status': response.status_code}
        except Exception as exc:
            errors.append(str(exc))
            if attempt == 0:
                time.sleep(2)
    return {'error': errors[-1] if errors else 'unknown request failure'}


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave33 public repository audit must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'Accept': 'application/vnd.github+json',
                            'X-GitHub-Api-Version': '2022-11-28',
                            'User-Agent': 'FaceStudio-Agent2-public-dataset-audit/1.3'})
    found, search_failures = {}, []
    for query in QUERIES:
        response = request_json(session, 'https://api.github.com/search/repositories',
                                {'q': query, 'per_page': 30, 'sort': 'updated', 'order': 'desc'})
        if 'data' not in response:
            search_failures.append({'query': query, **response})
            print(f'GitHub repo search unavailable: {query}; {response}', flush=True)
        else:
            for repo in response['data'].get('items', []):
                full_name = repo.get('full_name')
                if not full_name:
                    continue
                record = found.setdefault(full_name, {'queryHits': [], 'searchMetadata': repo})
                record['queryHits'].append(query)
            print(f'GitHub search complete: {query}; repositories={len(found)}', flush=True)
        time.sleep(7.2)

    ranked = sorted(found, key=lambda name: (
        len(found[name]['queryHits']), found[name]['searchMetadata'].get('stargazers_count', 0)),
        reverse=True)[:25]
    audited, inaccessible = [], []
    for index, full_name in enumerate(ranked, 1):
        repo = found[full_name]['searchMetadata']
        branch = repo.get('default_branch') or 'main'
        tree_response = request_json(session,
            f'https://api.github.com/repos/{full_name}/git/trees/{branch}', {'recursive': '1'})
        if 'data' not in tree_response:
            inaccessible.append({'repository': full_name, 'queryHits': found[full_name]['queryHits'],
                                 'defaultBranch': branch, 'treeError': tree_response})
            continue
        tree = tree_response['data'].get('tree') or []
        image_files, video_files, geometry_files, containers, readmes, licenses = [], [], [], [], [], []
        for node in tree:
            path = node.get('path', '')
            ext = Path(path).suffix.lower()
            entry = {'path': path, 'sizeBytes': node.get('size'), 'type': node.get('type')}
            if ext in IMAGE_EXT:
                image_files.append(entry)
            elif ext in VIDEO_EXT:
                video_files.append(entry)
            elif ext in GEOMETRY_EXT:
                geometry_files.append(entry)
            elif ext in CONTAINER_EXT:
                containers.append(entry)
            elif path.lower().split('/')[-1].startswith('readme'):
                readmes.append(path)
            elif path.lower().split('/')[-1] in ('license', 'license.txt', 'license.md', 'copying'):
                licenses.append(path)
        text = ' '.join([repo.get('name') or '', repo.get('description') or '',
                         repo.get('homepage') or '']).lower()
        face_signal = any(term in text for term in ('face', 'facial', 'head', 'portrait'))
        paired_signal = bool(geometry_files and (image_files or video_files))
        archive_signal = bool(containers and face_signal)
        audited.append({
            'repository': full_name, 'url': repo.get('html_url'),
            'description': repo.get('description'), 'homepage': repo.get('homepage'),
            'queryHits': found[full_name]['queryHits'],
            'stars': repo.get('stargazers_count'), 'updatedAt': repo.get('updated_at'),
            'archived': repo.get('archived'), 'defaultBranch': branch,
            'license': (repo.get('license') or {}).get('spdx_id') if repo.get('license') else None,
            'fileCount': len(tree), 'imageFiles': image_files[:60],
            'videoFiles': video_files[:40], 'geometryFiles': geometry_files[:60],
            'containerFiles': containers[:60], 'readmePaths': readmes[:20],
            'licensePaths': licenses[:20],
            'possiblePairedImageGeometry': paired_signal,
            'archiveNeedsInspection': archive_signal,
            'candidateForSourceReview': bool(face_signal and (paired_signal or archive_signal)),
            'payloadDownloaded': False,
            'scopeCaveat': 'Repository name, README path, file extensions and GitHub SPDX metadata do not establish source rights, synchronized RGB, registered scan truth, identity count or five-view eligibility.'})
        if index % 10 == 0:
            print(f'GitHub repository trees inspected: {index}/{len(ranked)}', flush=True)
        time.sleep(1.2)

    candidates = [row for row in audited if row['candidateForSourceReview']]
    result = {
        'experiment': 'agent2_wave33_github_public_dataset_metadata_audit',
        'queries': list(QUERIES), 'uniqueRepositoriesFound': len(found),
        'repositoriesTreeInspected': len(audited), 'repositoryAuditCap': 25,
        'candidateCount': len(candidates), 'candidateRepositories': candidates,
        'auditedRepositories': audited, 'searchFailures': search_failures,
        'inaccessibleRepositories': inaccessible, 'payloadDownloads': 0,
        'gpuName': torch.cuda.get_device_name(0), 'runtimeSec': time.time() - started,
        'protocol': 'public GitHub repository search plus repository metadata and recursive file-tree metadata; no source clone or payload download; broad candidates require manual official-source, data-rights and synchronized five-view review',
        'texas3dfrdExcluded': True, 'researchOnly': True}
    path = OUT / 'agent2_wave33_github_public_dataset_audit_result.json'
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({'summary': {key: result[key] for key in
          ('uniqueRepositoriesFound', 'repositoriesTreeInspected', 'candidateCount',
           'searchFailures', 'inaccessibleRepositories', 'payloadDownloads',
           'gpuName', 'runtimeSec')}, 'candidates': candidates},
          indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
