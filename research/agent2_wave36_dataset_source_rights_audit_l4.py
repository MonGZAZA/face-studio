"""Verify public metadata for DAD-3DHeads and a structured-light Figshare lead."""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_wave36_dataset_source_rights_audit_result.json'
URLS = {
    'huggingface_dataset_api': 'https://huggingface.co/api/datasets/t-martyniuk/DAD-3DHeadsDataset',
    'huggingface_dataset_page': 'https://huggingface.co/datasets/t-martyniuk/DAD-3DHeadsDataset',
    'pinata_dataset_page': 'https://www.pinatafarm.com/research/dad-3dheads/dataset',
    'pinata_code_repository': 'https://api.github.com/repos/PinataFarms/DAD-3DHeads',
    'figshare_structured_light_record': 'https://api.figshare.com/v2/articles/27565959'}


def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Wave36 must run on the Colab NVIDIA L4')
    session = requests.Session()
    session.headers.update({'User-Agent': 'FaceStudio-Agent2-source-rights-audit/1.0',
                            'Accept': 'application/json, text/html;q=0.9'})
    records, failures = {}, []
    started = time.time()
    for name, url in URLS.items():
        try:
            response = session.get(url, timeout=(15, 45), allow_redirects=True,
                                   stream=True, headers={'Accept': 'application/json'}
                                   if name.endswith('_api') or name.endswith('_record') or name == 'pinata_code_repository'
                                   else None)
            record = {'requestedUrl': url, 'status': response.status_code,
                      'finalUrl': response.url, 'redirectCount': len(response.history),
                      'contentType': response.headers.get('Content-Type'),
                      'contentLength': response.headers.get('Content-Length'),
                      'responseBodyRead': False}
            if response.status_code == 200 and name in ('huggingface_dataset_api',
                                                         'pinata_code_repository',
                                                         'figshare_structured_light_record'):
                # Read only bounded JSON metadata responses, never file URLs or binary payloads.
                raw = response.raw.read(2_000_000, decode_content=True)
                data = json.loads(raw.decode('utf-8'))
                record['responseBodyRead'] = True
                if name == 'huggingface_dataset_api':
                    card = data.get('cardData') or {}
                    record.update({'gated': data.get('gated'), 'private': data.get('private'),
                                   'sha': data.get('sha'), 'lastModified': data.get('lastModified'),
                                   'license': card.get('license'),
                                   'extraGatedPrompt': card.get('extra_gated_prompt'),
                                   'siblings': [{'rfilename': x.get('rfilename'),
                                                 'size': x.get('size'), 'lfs': x.get('lfs')}
                                                for x in data.get('siblings', [])]})
                elif name == 'pinata_code_repository':
                    record.update({'fullName': data.get('full_name'), 'license': data.get('license'),
                                   'defaultBranch': data.get('default_branch'),
                                   'updatedAt': data.get('updated_at')})
                else:
                    record.update({'title': data.get('title'), 'doi': data.get('doi'),
                                   'license': data.get('license'),
                                   'files': [{'name': f.get('name'), 'size': f.get('size')}
                                             for f in data.get('files', [])]})
            records[name] = record
            print(f'{name}: HTTP {response.status_code}; metadata fields={sorted(record)}', flush=True)
            response.close()
        except Exception as exc:
            failures.append({'source': name, 'error': str(exc)})
            print(f'{name} failed: {exc}', flush=True)
        time.sleep(1.0)
    result = {'experiment': 'agent2_wave36_dataset_source_rights_audit',
              'gpuName': torch.cuda.get_device_name(0),
              'vramGb': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
              'sources': records, 'requestFailures': failures,
              'datasetPayloadDownloads': 0, 'accessRequestSubmitted': False,
              'researchOnly': True, 'runtimeSec': round(time.time() - started, 3),
              'scopeCaveat': 'Metadata can establish published access controls and attached-file lists, but not dataset scientific suitability beyond its documented annotations.'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
