"""Search archival metadata APIs for a direct deposit of the CMU face cohort."""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_wave38_cmu_archive_metadata_search_result.json'
DATACITE_QUERIES = (
    'titles.title:"3D Face Geometry Capture Using Monocular Video"',
    'creators.name:"Shubham Agrawal" AND titles.title:face',
    'titles.title:"High Accuracy Face Geometry Capture using a Smartphone Video"')
ZENODO_QUERIES = ('"3D Face Geometry Capture"', '"High Accuracy Face Geometry Capture"',
                  '"CMU" "face" "iPhone X" Artec')
FIGSHARE_QUERIES = ('CMU face geometry capture video scans', 'Agrawal iPhone face scan dataset')


def request(session, method, url, **kwargs):
    response = session.request(method, url, timeout=(15, 45), **kwargs)
    response.raise_for_status()
    return response.json()


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave38 must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-archive-metadata-audit/1.0'})
    results, errors = [], []
    for query in DATACITE_QUERIES:
        try:
            data = request(session, 'GET', 'https://api.datacite.org/dois',
                           params={'query': query, 'page[size]': 25})
            records = []
            for item in data.get('data', []):
                attr = item.get('attributes', {})
                records.append({'doi': attr.get('doi'), 'titles': attr.get('titles'),
                                'creators': attr.get('creators'), 'publisher': attr.get('publisher'),
                                'url': attr.get('url'), 'types': attr.get('types'),
                                'rightsList': attr.get('rightsList'), 'relatedIdentifiers': attr.get('relatedIdentifiers')})
            results.append({'source': 'DataCite', 'query': query, 'total': data.get('meta', {}).get('total'),
                            'records': records})
            print(f'DataCite {query}: total={data.get("meta", {}).get("total")}', flush=True)
        except Exception as exc:
            errors.append({'source': 'DataCite', 'query': query, 'error': str(exc)})
        time.sleep(1.2)
    for query in ZENODO_QUERIES:
        try:
            data = request(session, 'GET', 'https://zenodo.org/api/records',
                           params={'q': query, 'size': 25})
            hits = data.get('hits', {}).get('hits', [])
            records = []
            for item in hits:
                meta = item.get('metadata', {})
                records.append({'id': item.get('id'), 'doi': meta.get('doi'),
                                'title': meta.get('title'), 'description': meta.get('description', '')[:2000],
                                'creators': meta.get('creators'), 'access': meta.get('access'),
                                'license': meta.get('license'), 'files': [
                                    {'key': f.get('key'), 'size': f.get('size'), 'checksum': f.get('checksum')}
                                    for f in item.get('files', [])],
                                'links': {k: v for k, v in item.get('links', {}).items()
                                          if k in ('self_html', 'doi', 'record_html')}})
            results.append({'source': 'Zenodo', 'query': query,
                            'total': data.get('hits', {}).get('total'), 'records': records})
            print(f'Zenodo {query}: total={data.get("hits", {}).get("total")}', flush=True)
        except Exception as exc:
            errors.append({'source': 'Zenodo', 'query': query, 'error': str(exc)})
        time.sleep(1.2)
    for query in FIGSHARE_QUERIES:
        try:
            data = request(session, 'POST', 'https://api.figshare.com/v2/articles/search',
                           json={'search_for': query, 'page': 1, 'page_size': 30})
            records = [{'id': x.get('id'), 'title': x.get('title'), 'doi': x.get('doi'),
                        'url': x.get('url'), 'publishedDate': x.get('published_date'),
                        'description': x.get('description', '')[:1500]} for x in data]
            results.append({'source': 'Figshare', 'query': query, 'total': len(records), 'records': records})
            print(f'Figshare {query}: results={len(records)}', flush=True)
        except Exception as exc:
            errors.append({'source': 'Figshare', 'query': query, 'error': str(exc)})
        time.sleep(1.2)
    result = {'experiment': 'agent2_wave38_cmu_archive_metadata_search',
              'gpuName': torch.cuda.get_device_name(0),
              'vramGb': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
              'searches': results, 'requestErrors': errors,
              'payloadDownloads': 0, 'researchOnly': True,
              'scopeCaveat': 'Archive metadata search can miss private, unindexed, or repository-specific deposits; it does not authorize file access.'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'searches': [{'source': x['source'], 'query': x['query'],
                                   'total': x.get('total')} for x in results],
                      'requestErrors': errors, 'payloadDownloads': 0}, indent=2), flush=True)


if __name__ == '__main__':
    main()
