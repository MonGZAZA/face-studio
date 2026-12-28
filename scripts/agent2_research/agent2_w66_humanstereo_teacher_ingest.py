"""Recheck and stage the bounded HumanStereoPreview on Colab ephemeral disk."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = 'asergiu/HumanStereoPreview'
MAX_BYTES = int(4.5 * 1024**3)
DEST = Path('/content/nvme_cache/agent2_humanstereo_preview')
OUT = Path('/content/workspace/artifacts/agent2_colab_explorer/agent2_w66_humanstereo_teacher_ingest_result.json')
PREFIXES = ('image_left', 'depth_map_phys_left', 'normal_map_left', 'mask_left')


def hub_info():
    url = f"https://huggingface.co/api/datasets/{urllib.parse.quote(REPO, safe='/')}?blobs=true"
    req = urllib.request.Request(url, headers={'User-Agent': 'FaceStudio-Agent2-Research/1.0'})
    with urllib.request.urlopen(req, timeout=60) as response:
        detail = json.load(response)
    sizes = []
    for row in detail.get('siblings', []):
        lfs = row.get('lfs') or {}
        size = lfs.get('size') or row.get('size')
        if isinstance(size, int):
            sizes.append(size)
    return detail, sum(sizes)


def session_key(path: str):
    parts = path.split('/')
    if len(parts) < 2:
        return None
    subject, base = parts[0], parts[-1]
    for prefix in ('depth_map_phys_left_', 'depth_map_phys_right_', 'depth_map_norm_left_',
                   'depth_map_norm_right_', 'normal_map_left_', 'normal_map_right_',
                   'image_left_', 'image_right_', 'mask_left_', 'mask_right_', 'calibration_', 'metadata_'):
        if base.startswith(prefix):
            stem = base[len(prefix):].rsplit('.', 1)[0]
            marker = f'_{subject}_'
            if marker in stem:
                location, tail = stem.split(marker, 1)
                return f'{subject}|{location}|{tail}'
    return None


def summarize_array(arr: np.ndarray):
    report = {'shape': list(arr.shape), 'dtype': str(arr.dtype)}
    if np.issubdtype(arr.dtype, np.number):
        report['finite'] = bool(np.isfinite(arr).all())
        if arr.size:
            report['min'] = float(np.nanmin(arr))
            report['max'] = float(np.nanmax(arr))
    else:
        report['finite'] = None
    return report


def inspect_payload(path: Path):
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: summarize_array(np.asarray(archive[key])) for key in archive.files}
        return {'format': 'npz', 'arrays': arrays,
                'finite': all(value['finite'] is not False for value in arrays.values())}
    with Image.open(path) as image:
        arr = np.asarray(image)
    return {'format': 'image', **summarize_array(arr)}


def main():
    started = time.time()
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W66 staging is authorized only inside the Colab L4 worker.')
    detail, total_bytes = hub_info()
    card = detail.get('cardData') or {}
    license_id = card.get('license') or card.get('license_name')
    free_bytes = shutil.disk_usage('/content').free
    report = {
        'campaign': 'agent2_face_studio_3d_accuracy', 'experiment': 'agent2_w66_humanstereo_teacher_ingest',
        'repo': REPO, 'private': detail.get('private'), 'gated': detail.get('gated'), 'license': license_id,
        'fileCount': len(detail.get('siblings', [])), 'reportedBytes': total_bytes,
        'ephemeralFreeBytesBefore': free_bytes, 'destination': str(DEST),
        'gpuName': torch.cuda.get_device_name(0), 'downloaded': False,
    }
    if detail.get('private') is True or detail.get('gated') not in (False, None):
        report['status'] = 'stopped_access_gate'
    elif license_id != 'cc-by-nc-4.0':
        report['status'] = 'stopped_license_changed'
    elif total_bytes <= 0 or total_bytes > MAX_BYTES:
        report['status'] = 'stopped_size_gate'
    elif free_bytes < 2 * total_bytes:
        report['status'] = 'stopped_ephemeral_disk_headroom'
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'], check=True)
            from huggingface_hub import snapshot_download
        DEST.parent.mkdir(parents=True, exist_ok=True)
        print('Starting/resuming HumanStereoPreview snapshot into Colab ephemeral storage.', flush=True)
        snapshot_download(repo_id=REPO, repo_type='dataset', local_dir=str(DEST), max_workers=8)
        print('Snapshot inventory complete; validating file groups and decodable samples.', flush=True)
        paths = [p for p in DEST.rglob('*') if p.is_file() and '.cache' not in p.parts]
        local_bytes = sum(p.stat().st_size for p in paths)
        subject_folders = {
            folder.name for folder in DEST.iterdir()
            if folder.is_dir() and folder.name != '.cache'
            and any(p.is_file() and p.name.startswith('image_left_') for p in folder.iterdir())
        }
        non_subject_folders = [folder.name for folder in DEST.iterdir()
                               if folder.is_dir() and folder.name not in subject_folders
                               and folder.name != '.cache']
        subjects = {p.relative_to(DEST).parts[0] for p in paths
                    if len(p.relative_to(DEST).parts) > 1
                    and p.relative_to(DEST).parts[0] in subject_folders}
        sessions = {k for p in paths if (k := session_key(p.relative_to(DEST).as_posix()))}
        by_prefix = {prefix: sum(p.name.startswith(prefix + '_') for p in paths) for prefix in PREFIXES}
        samples = {}
        stemmap = {}
        for p in paths:
            name = p.name
            for prefix in PREFIXES:
                marker = prefix + '_'
                if name.startswith(marker):
                    stemmap.setdefault(name[len(marker):].rsplit('.', 1)[0], {})[prefix] = p
                    break
        matched = next((m for m in stemmap.values()
                        if all(prefix in m for prefix in ('image_left', 'depth_map_phys_left', 'normal_map_left'))), None)
        if matched:
            for prefix, path in matched.items():
                samples[prefix] = inspect_payload(path)
        report.update({
            'downloaded': True, 'localFileCount': len(paths), 'localBytes': local_bytes,
            'subjectFolderCount': len(subjects), 'nonSubjectTopLevelFolders': non_subject_folders,
            'sessionCount': len(sessions),
            'selectedPrefixCounts': by_prefix, 'matchedSampleArrays': samples,
            'matchedRgbDepthNormalTuple': bool(matched),
            'ephemeralFreeBytesAfter': shutil.disk_usage('/content').free,
            'status': 'feasible_for_supervision_design'
                if len(subjects) == 103 and len(sessions) == 1438 and matched and samples
                   and all(v.get('finite', False) for v in samples.values())
                else 'downloaded_but_inventory_or_decode_mismatch',
        })
    report['runtimeSec'] = round(time.time() - started, 3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
