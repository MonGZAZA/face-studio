"""Search Figshare public metadata for potentially usable paired face datasets."""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_wave35_figshare_face_dataset_audit_result.json'
QUERIES = (
    '3D face scan', '3D facial mesh', 'multiview face 3D', 'registered face scans',
    '3D face RGB dataset', '4D face dataset', 'facial reconstruction ground truth',
    'face mesh Kinect dataset')


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave35 must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-Figshare-audit/1.0',
                            'Content-Type': 'application/json'})
    matches, failures = {}, []
    for query in QUERIES:
        try:
            response = session.post('https://api.figshare.com/v2/articles/search',
                                    json={'search_for': query, 'page': 1, 'page_size': 100},
                                    timeout=(15, 45))
            response.raise_for_status()
            items = response.json()
            for item in items:
                item_id = str(item.get('id'))
                if item_id != 'None':
                    record = matches.setdefault(item_id, {'queryHits': [], 'search': item})
                    record['queryHits'].append(query)
            print(f'Figshare query {query!r}: {len(items)} results; unique={len(matches)}', flush=True)
        except Exception as exc:
            failures.append({'query': query, 'error': str(exc)})
            print(f'Figshare query {query!r} failed: {exc}', flush=True)
        time.sleep(1.0)

    ranked = sorted(matches.values(), key=lambda item: (
        len(item['queryHits']),
        sum(term in (item['search'].get('title', '') + ' ' + item['search'].get('description', '')).lower()
            for term in ('face', 'facial', 'scan', 'mesh', '3d', 'multiview'))), reverse=True)[:30]
    audited, detail_failures = [], []
    for index, item in enumerate(ranked, 1):
        brief = item['search']
        record = {'id': brief.get('id'), 'title': brief.get('title'), 'doi': brief.get('doi'),
                  'url': brief.get('url'), 'description': brief.get('description', '')[:5000],
                  'publishedDate': brief.get('published_date'), 'queryHits': item['queryHits']}
        try:
            response = session.get(f"https://api.figshare.com/v2/articles/{brief['id']}", timeout=(15, 45))
            response.raise_for_status()
            detail = response.json()
            record.update({'license': detail.get('license'), 'licenseUrl': detail.get('license_url'),
                           'isEmbargoed': detail.get('is_embargoed'),
                           'files': [{'name': f.get('name'), 'sizeBytes': f.get('size'),
                                      'downloadUrlPresent': bool(f.get('download_url'))}
                                     for f in detail.get('files', [])],
                           'references': detail.get('references', []), 'metadataOnly': True})
        except Exception as exc:
            detail_failures.append({'id': brief.get('id'), 'error': str(exc)})
            record['detailError'] = str(exc)
        audited.append(record)
        print(f"Detail {index}/{len(ranked)}: {brief.get('id')} {brief.get('title', '')[:100]}", flush=True)
        time.sleep(1.0)

    result = {'experiment': 'agent2_wave35_figshare_public_face_dataset_metadata_audit',
              'gpuName': torch.cuda.get_device_name(0),
              'vramGb': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
              'queries': list(QUERIES), 'uniqueArticlesFound': len(matches),
              'articleDetailsInspected': len(audited), 'queryFailures': failures,
              'detailFailures': detail_failures, 'articles': audited,
              'payloadDownloads': 0, 'researchOnly': True,
              'scopeCaveat': 'API descriptions, file names and license metadata are leads; no payload was fetched or opened.'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'articles'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
