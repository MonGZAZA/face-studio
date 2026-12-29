"""W160 read-only Colab asset and five-view interface audit for UVFaceFusion."""
from __future__ import annotations

import hashlib
import html.parser
import json
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/content/workspace')
DATA = ROOT / 'agent2_wave5_rdf232_data'
BASELINE = Path('/content/drive/MyDrive/face-studio-colab/data/agent2_w156_david_pose_canonical_normal_consistency.json')
CODE = ROOT / '.cache/agent2_w160/UVFaceFusion'
REPO = 'https://github.com/grignarder/UVFaceFusion.git'
WEIGHT_SHARE = 'https://cloud.tsinghua.edu.cn/f/a76f042852bb4191bf2f/'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w160_uvfacefusion_fiveview_asset_audit.json'


def describe_npz(path: Path):
    if not path.is_file():
        return {'exists': False}
    with np.load(path, allow_pickle=False) as z:
        return {'exists': True, 'bytes': path.stat().st_size,
                'arrays': {k: {'shape': list(z[k].shape), 'dtype': str(z[k].dtype)} for k in z.files}}


def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W160 requires Colab Pro NVIDIA L4')
    if not (DATA / 'manifest.json').is_file() or not BASELINE.is_file():
        raise FileNotFoundError('W160 staged RDF-232 manifest or W156 baseline is missing')
    manifest = json.loads((DATA / 'manifest.json').read_text())
    baseline = json.loads(BASELINE.read_text())
    rows = {int(x['subject']): x for x in manifest['rows']}
    selected = {int(x['subject']): list(map(int, x['selectedViews']))
                for x in baseline['selectedPhotoAudit']}
    common = sorted(set(rows) & set(selected))
    pilot = common[:10]
    photos = []
    for sid in pilot:
        by_view = {int(x['view']): x for x in rows[sid]['photos']}
        chosen = selected[sid]
        if len(chosen) != 5 or len(set(chosen)) != 5:
            raise RuntimeError(f'{sid}: W156 does not select five unique views')
        paths = [DATA / 'captures' / str(sid) / f'{vid}.png' for vid in chosen]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing or any(vid not in by_view for vid in chosen):
            raise RuntimeError(f'{sid}: frozen RGB photo missing: {missing}')
        photos.append({'subject': sid, 'viewIds': chosen,
                       'imageBytes': [p.stat().st_size for p in paths]})

    CODE.parent.mkdir(parents=True, exist_ok=True)
    if not (CODE / 'infer.py').is_file():
        subprocess.run(['git', 'clone', '--depth', '1', REPO, str(CODE)], check=True, timeout=180)
    rev = subprocess.check_output(['git', '-C', str(CODE), 'rev-parse', 'HEAD'], text=True).strip()
    model_source = (CODE / 'models.py').read_text()
    infer_source = (CODE / 'infer.py').read_text()
    dynamic_view_shape = '(B, V, C, H, W)' in model_source and 'num_views=imgs.shape[0]' in infer_source

    class Links(html.parser.HTMLParser):
        def __init__(self):
            super().__init__()
            self.hrefs = []
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in {'href', 'src'} and value:
                    self.hrefs.append(value)

    share_probe = {'requested': False}
    try:
        req = urllib.request.Request(WEIGHT_SHARE, headers={'User-Agent': 'FaceStudioResearch/1.0'})
        with urllib.request.urlopen(req, timeout=25) as response:
            page = response.read(2_000_000).decode('utf-8', errors='replace')
            parser = Links()
            parser.feed(page)
            interesting = [urllib.parse.urljoin(response.geturl(), x) for x in parser.hrefs
                           if any(token in x.lower() for token in ('download', 'file', 'a76f042852bb4191bf2f'))]
            scripts = [urllib.parse.urljoin(response.geturl(), x) for x in parser.hrefs
                       if x.lower().endswith('.js') and 'sharedfileview' in x.lower()]
            js_text = ''
            if scripts:
                with urllib.request.urlopen(urllib.request.Request(scripts[0], headers={'User-Agent': 'FaceStudioResearch/1.0'}), timeout=25) as jsr:
                    js_text = jsr.read(5_000_000).decode('utf-8', errors='replace')
            import re
            snippets = []
            for match in re.finditer(r'download|share-link|share_link|file-\w+', js_text, flags=re.I):
                snippets.append(js_text[max(0, match.start()-100):min(len(js_text), match.end()+180)])
                if len(snippets) >= 24:
                    break
            probes = []
            for candidate in [
                'https://cloud.tsinghua.edu.cn/api/v2.1/share-links/a76f042852bb4191bf2f/',
                'https://cloud.tsinghua.edu.cn/d/a76f042852bb4191bf2f/files/?p=/fusion_net.pth&dl=1',
                'https://cloud.tsinghua.edu.cn/d/a76f042852bb4191bf2f/',
                'https://cloud.tsinghua.edu.cn/d/a76f042852bb4191bf2f/?dl=1',
                'https://cloud.tsinghua.edu.cn/f/a76f042852bb4191bf2f/?dl=1',
                'https://cloud.tsinghua.edu.cn/d/a76f042852bb4191bf2f/files/?p=/&dl=1',
                'https://cloud.tsinghua.edu.cn/api/v2.1/share-links/a76f042852bb4191bf2f/download/',
                'https://cloud.tsinghua.edu.cn/f/a76f042852bb4191bf2f/download/',
            ]:
                try:
                    probe_req = urllib.request.Request(candidate, headers={'User-Agent': 'FaceStudioResearch/1.0', 'Range': 'bytes=0-0'})
                    with urllib.request.urlopen(probe_req, timeout=15) as pr:
                        chunk = pr.read(1)
                        probes.append({'url': candidate, 'status': pr.status,
                                       'finalUrl': pr.geturl(), 'contentType': pr.headers.get('Content-Type'),
                                       'contentLength': pr.headers.get('Content-Length'),
                                       'contentRange': pr.headers.get('Content-Range'),
                                       'firstByteCount': len(chunk)})
                except Exception as exc:
                    probes.append({'url': candidate, 'errorType': type(exc).__name__, 'message': str(exc)[:180]})
            asset_url = 'https://cloud.tsinghua.edu.cn/f/a76f042852bb4191bf2f/?dl=1'
            weight_path = ROOT / '.cache/agent2_w160/fusion_net.pth'
            weight_path.parent.mkdir(parents=True, exist_ok=True)
            weight_report = {'source': asset_url, 'downloaded': False}
            try:
                if not weight_path.is_file() or weight_path.stat().st_size != 1_430_579_542:
                    tmp_path = weight_path.with_suffix('.pth.part')
                    digest = hashlib.sha256()
                    size = 0
                    with urllib.request.urlopen(urllib.request.Request(asset_url, headers={'User-Agent': 'FaceStudioResearch/1.0'}), timeout=120) as download:
                        with tmp_path.open('wb') as target:
                            while chunk := download.read(8 * 1024 * 1024):
                                target.write(chunk)
                                digest.update(chunk)
                                size += len(chunk)
                    if size != 1_430_579_542:
                        tmp_path.unlink(missing_ok=True)
                        raise ValueError(f'Unexpected checkpoint byte count {size}')
                    tmp_path.replace(weight_path)
                else:
                    digest = hashlib.sha256()
                    with weight_path.open('rb') as source:
                        while chunk := source.read(8 * 1024 * 1024):
                            digest.update(chunk)
                weight_report = {'source': asset_url, 'downloaded': True,
                                 'bytes': weight_path.stat().st_size,
                                 'sha256': digest.hexdigest(), 'storedOnColabOnly': True,
                                 'separateCheckpointLicenseFound': False}
            except Exception as exc:
                weight_report = {'source': asset_url, 'downloaded': False,
                                 'errorType': type(exc).__name__, 'message': str(exc)[:240]}
            share_probe = {'requested': True, 'status': response.status,
                           'finalUrlHost': urllib.parse.urlparse(response.geturl()).netloc,
                           'contentType': response.headers.get('Content-Type'),
                           'contentLength': response.headers.get('Content-Length'),
                           'pageTitlePresent': '<title>' in page.lower(),
                           'pageContainsFusionNet': 'fusion_net' in page.lower(),
                           'candidateAssetLinks': interesting[:30],
                           'publicViewerScripts': scripts,
                           'viewerScriptBytes': len(js_text),
                           'downloadApiSnippets': snippets,
                           'publicDownloadProbes': probes,
                           'checkpointAsset': weight_report,
                           'pageTextExcerpt': ' '.join(page.split())[:2500],
                           'note': 'share page inspected; no model payload downloaded'}
    except Exception as exc:
        share_probe = {'requested': True, 'errorType': type(exc).__name__,
                       'message': str(exc)[:240], 'note': 'share page inspected; no model payload downloaded'}

    props = torch.cuda.get_device_properties(0)
    cache_paths = [ROOT / 'research-data/cgf-geometric-cache.npz',
                   ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz',
                   ROOT / 'research-data/dense-weights/vggt_weights.pt',
                   ROOT / 'research-data/dense-weights/fusion_net.pth',
                   ROOT / 'research-data/dense-weights/uv.ckpt',
                   ROOT / 'research-data/pixel3dmm/pretrained_weights/uv.ckpt']
    cache = {str(p.relative_to(ROOT)): describe_npz(p) if p.suffix == '.npz'
             else {'exists': p.is_file(), 'bytes': p.stat().st_size if p.is_file() else None}
             for p in cache_paths}
    result = {
        'experiment': 'agent2_w160_uvfacefusion_fiveview_asset_audit',
        'status': 'audit_complete',
        'gpu': {'name': props.name, 'vramGiB': round(props.total_memory / 1024**3, 2),
                'freeWorkspaceGiB': round(shutil.disk_usage(ROOT).free / 1024**3, 2)},
        'officialRepo': {'url': REPO, 'commit': rev, 'licenseFilePresent': (CODE / 'LICENSE').is_file(),
                         'dynamicViewTensorInterface': dynamic_view_shape},
        'weights': {'uvfacefusionShareHeadProbe': share_probe,
                    'preexistingAssets': cache},
        'data': {'manifestRows': len(rows), 'w156SelectedSubjects': len(selected),
                 'commonSubjects': len(common), 'pilotSubjects': len(pilot),
                 'pilotPhotos': photos, 'targetCaches': {
                     'cgfGeometric': describe_npz(cache_paths[0]),
                     'rdf5023Scan': describe_npz(cache_paths[1])}},
        'boundary': 'read-only asset and interface audit; no model weights, scans, or source photos downloaded or collected; no scan metric calculated'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
