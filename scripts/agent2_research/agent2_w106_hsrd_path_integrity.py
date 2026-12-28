"""W106: read-only Hub subtree and HTTP HEAD checks for one HSRD photo/scan pair."""
from __future__ import annotations
import csv, io, json, time, urllib.error, urllib.request
from pathlib import Path
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w106_hsrd_path_integrity_result.json'
REPO = 'digitalrealitylab/HSRD-100'
PREFIX = 'data/HSR0040/HSR0040-Body-004'

def fetch(url, method='GET'):
    req = urllib.request.Request(url, method=method,
        headers={'User-Agent': 'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.status, r.headers, r.read() if method == 'GET' else b''

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W106 requires Colab Pro NVIDIA L4')
    t0=time.monotonic()
    manifest_url=f'https://huggingface.co/datasets/{REPO}/raw/main/manifest/files.csv'
    _,_,body=fetch(manifest_url)
    rows=[r for r in csv.DictReader(io.StringIO(body.decode())) if r.get('path','').startswith(PREFIX)]
    api=f'https://huggingface.co/api/datasets/{REPO}/tree/main/{PREFIX}?recursive=true&expand=true'
    tree_result={'url':api}
    try:
        status,headers,body=fetch(api)
        tree=json.loads(body)
        tree_result.update({'httpStatus':status,'entryCount':len(tree),
            'entries':[{'type':x.get('type'),'path':x.get('path'),'size':x.get('size'),
                        'lfsSize':(x.get('lfs') or {}).get('size')} for x in tree]})
    except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError,ValueError) as exc:
        tree_result['error']=f'{type(exc).__name__}: {exc}'
    probes=[]
    for row in rows:
        path=row['path']
        if not any(x in row.get('type','') for x in ('scan','photos','reality_capture')): continue
        url=f'https://huggingface.co/datasets/{REPO}/resolve/main/{path}?download=true'
        item={'path':path,'manifestType':row.get('type'),'manifestSize':row.get('size')}
        try:
            status,headers,_=fetch(url,'HEAD')
            item.update({'httpStatus':status,'contentLength':headers.get('Content-Length'),
                         'linkedSize':headers.get('X-Linked-Size'),'contentType':headers.get('Content-Type')})
        except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as exc:
            item['headError']=f'{type(exc).__name__}: {exc}'
        probes.append(item)
    result={'status':'COMPLETE','experiment':'agent2_w106_hsrd_path_integrity','gpu':torch.cuda.get_device_name(0),
        'posePrefix':PREFIX,'manifestRows':len(rows),'subtree':tree_result,'headProbes':probes,
        'downloadedBytes':0,'runtimeSec':round(time.monotonic()-t0,2),
        'claimBoundary':'Hub metadata and HTTP HEAD only; no HSRD archive or model checkpoint downloaded'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
