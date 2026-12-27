"""Wave 4: audit public Hugging Face face/head dataset metadata without downloading data."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_wave4_hf_dataset_audit.json'
QUERIES = (
    '3d face', '3d head', 'face scan', 'head scan', 'FLAME face', 'FaceWarehouse',
    'BU-3DFE', 'BIWI face', 'Florence 3D face', 'VOCASET', 'CoMA face', 'FFHQ UV',
    'RenderMe', 'VHAP', 'multiview face', '3DMM face',
)


def get_json(url: str):
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-Dataset-Audit/1.0'})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


def main() -> int:
    found = {}
    errors = []
    for query in QUERIES:
        url = 'https://huggingface.co/api/datasets?' + urllib.parse.urlencode(
            {'search': query, 'limit': 50, 'full': 'true'})
        try:
            for item in get_json(url):
                if isinstance(item, dict) and item.get('id'):
                    found[item['id']] = item
        except Exception as exc:
            errors.append({'query': query, 'error': f'{type(exc).__name__}: {exc}'})
        time.sleep(0.15)

    rows = []
    for repo_id in sorted(found):
        try:
            info = get_json('https://huggingface.co/api/datasets/' + urllib.parse.quote(repo_id, safe='/'))
            card = info.get('cardData') or {}
            siblings = info.get('siblings') or []
            names = [s.get('rfilename', '') for s in siblings if isinstance(s, dict)]
            interesting = [n for n in names if n.lower().endswith((
                '.obj', '.ply', '.glb', '.gltf', '.npz', '.npy', '.zip', '.tar', '.tar.gz',
                '.mp4', '.jpg', '.jpeg', '.png', '.parquet'))]
            rows.append({
                'id': repo_id,
                'gated': info.get('gated', False),
                'private': info.get('private', False),
                'disabled': info.get('disabled', False),
                'license': card.get('license'),
                'tags': info.get('tags', []),
                'lastModified': info.get('lastModified'),
                'siblingsCount': len(siblings),
                'candidateFilesSample': interesting[:80],
                'candidateFileCount': len(interesting),
                'metadataUrl': f'https://huggingface.co/datasets/{repo_id}',
            })
        except Exception as exc:
            rows.append({'id': repo_id, 'detailError': f'{type(exc).__name__}: {exc}'})
        if len(rows) % 20 == 0:
            print(f'audited repository metadata {len(rows)}/{len(found)}', flush=True)

    result = {
        'status': 'COMPLETE' if not errors else 'COMPLETE_WITH_QUERY_ERRORS',
        'experiment': 'agent2_wave4_hf_dataset_hunter',
        'source': 'Hugging Face public dataset metadata API',
        'downloadedDatasetPayloads': False,
        'queries': list(QUERIES),
        'uniqueRepositories': len(found),
        'metadataErrors': errors,
        'repositories': rows,
        'exclusion': 'Texas 3DFRD is permanently excluded; metadata presence does not establish five-view RGB, registered dense ground truth, clinical anchors, identity split, or usage rights.',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': result['status'], 'uniqueRepositories': len(found),
                      'metadataErrors': len(errors), 'output': str(OUT)}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
