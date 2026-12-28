"""Audit public CRBP distribution metadata and rights/access signals on Colab L4."""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_wave34_crbp_access_audit_result.json'
URLS = {
    'project': 'https://sahil301290.github.io/CRBP-3D-to-2.5D/',
    'ieee_doi': 'https://doi.org/10.21227/4qns-ys45',
    'ieee_dataport': 'https://ieee-dataport.org/documents/colour-rendered-bosphorus-projections-database',
    'bosphorus_project': 'https://bosphorus.ee.boun.edu.tr/'}


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave34 must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-CRBP-access-audit/1.0'})
    records, errors = {}, []
    started = time.time()
    for name, url in URLS.items():
        try:
            response = session.get(url, timeout=(15, 45), allow_redirects=True, stream=True)
            records[name] = {
                'requestedUrl': url,
                'status': response.status_code,
                'finalUrl': response.url,
                'redirectCount': len(response.history),
                'contentType': response.headers.get('Content-Type'),
                'contentLength': response.headers.get('Content-Length'),
                'bodyRead': False,
                'payloadDownloaded': False,
            }
            response.close()
            print(f'{name}: HTTP {response.status_code}; redirects={len(response.history)}; body not read', flush=True)
        except Exception as exc:
            errors.append({'source': name, 'error': str(exc)})
            print(f'{name}: request failed: {exc}', flush=True)
        time.sleep(1.0)
    result = {
        'experiment': 'agent2_wave34_crbp_public_access_metadata_audit',
        'gpuName': torch.cuda.get_device_name(0),
        'vramGb': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        'sources': records,
        'requestErrors': errors,
        'payloadDownloads': 0,
        'researchOnly': True,
        'runtimeSec': round(time.time() - started, 3),
        'scopeCaveat': 'HTTP metadata does not prove dataset download eligibility or license compatibility; no image or geometry payload was read.'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
