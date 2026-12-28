"""Inspect public repository metadata for the CMU face sweep cohort distribution."""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import requests
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_wave37_cmu_dataset_distribution_audit_result.json'
SEARCHES = ('"High Accuracy Face Geometry Capture"', '"MSR Thesis Shubham Agrawal"',
            '"CMU" "face geometry" dataset video')


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave37 must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-CMU-distribution-audit/1.0',
                            'Accept': 'application/vnd.github+json',
                            'X-GitHub-Api-Version': '2022-11-28'})
    errors, search_hits = [], {}
    for query in SEARCHES:
        try:
            response = session.get('https://api.github.com/search/repositories',
                                   params={'q': query, 'per_page': 30, 'sort': 'updated'}, timeout=(15, 45))
            response.raise_for_status()
            for repo in response.json().get('items', []):
                item = search_hits.setdefault(repo['full_name'], {'repo': repo, 'queries': []})
                item['queries'].append(query)
            print(f'GitHub search {query}: {len(search_hits)} unique repositories', flush=True)
        except Exception as exc:
            errors.append({'query': query, 'error': str(exc)})
            print(f'GitHub search failed: {query}: {exc}', flush=True)
        time.sleep(2.0)
    try:
        response = session.get('https://api.github.com/users/shubhamag/repos',
                               params={'per_page': 100, 'sort': 'updated'}, timeout=(15, 45))
        response.raise_for_status()
        author_repos = response.json()
    except Exception as exc:
        author_repos = []
        errors.append({'source': 'author_repository_list', 'error': str(exc)})

    candidates = {item['repo']['full_name']: item for item in search_hits.values()}
    for repo in author_repos:
        name = repo.get('name', '').lower()
        desc = (repo.get('description') or '').lower()
        if any(term in name or term in desc for term in ('face', 'thesis', 'geometry', 'reconstruction')):
            candidates.setdefault(repo['full_name'], {'repo': repo, 'queries': ['author repository list']})
    ranked = sorted(candidates.values(), key=lambda x: (
        x['repo']['full_name'].lower() in {'shubhamag/msr_thesis_shubham_agrawal',
                                           'shubhamag/unconstrained_face'},
        any(term in (x['repo'].get('description') or '').lower() for term in ('face', 'dataset'))),
        reverse=True)[:20]

    inspected, tree_errors = [], []
    for index, item in enumerate(ranked, 1):
        repo = item['repo']
        name = repo['full_name']
        entry = {'repository': name, 'url': repo.get('html_url'),
                 'description': repo.get('description'), 'license': repo.get('license'),
                 'defaultBranch': repo.get('default_branch'), 'queryHits': item['queries'],
                 'treePaths': [], 'readmeExcerpt': None}
        branch = repo.get('default_branch') or 'main'
        try:
            tree = session.get(f"https://api.github.com/repos/{name}/git/trees/{branch}",
                               params={'recursive': '1'}, timeout=(15, 45))
            tree.raise_for_status()
            paths = [x.get('path', '') for x in tree.json().get('tree', [])]
            entry['treeCount'] = len(paths)
            entry['treePaths'] = [p for p in paths if any(k in p.lower() for k in
                                  ('dataset', 'data/', 'video', 'scan', 'mesh', 'readme', 'license'))][:80]
            readme = next((p for p in paths if p.lower() in ('readme.md', 'readme.rst', 'readme.txt')), None)
            if readme:
                raw = session.get(f'https://raw.githubusercontent.com/{name}/{branch}/{readme}',
                                  timeout=(15, 45))
                raw.raise_for_status()
                entry['readmeExcerpt'] = raw.text[:10000]
            inspected.append(entry)
            print(f'Repo tree {index}/{len(ranked)}: {name}; paths={len(paths)}', flush=True)
        except Exception as exc:
            tree_errors.append({'repository': name, 'error': str(exc)})
            inspected.append(entry)
            print(f'Repo tree failed: {name}: {exc}', flush=True)
        time.sleep(2.0)
    result = {'experiment': 'agent2_wave37_cmu_face_dataset_distribution_audit',
              'gpuName': torch.cuda.get_device_name(0),
              'vramGb': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
              'searchQueries': list(SEARCHES), 'authorRepoCount': len(author_repos),
              'searchRepositoryCount': len(search_hits), 'candidateRepositoryCount': len(ranked),
              'repositories': inspected, 'requestErrors': errors, 'treeErrors': tree_errors,
              'facePayloadDownloads': 0, 'researchOnly': True,
              'scopeCaveat': 'Repository paths and README text can reveal public distribution links but cannot establish dataset rights unless an explicit license or terms are provided.'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'repositories'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
