"""Extract public SPIGA WFLW landmarks on RDF-232 and locked RDF-11 views."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
COHORTS = ('rdf232', 'rdf11')
WEIGHTS_URL = 'https://huggingface.co/aprados/spiga/resolve/main/spiga_wflw.pt'


def ensure_runtime() -> None:
    if importlib.util.find_spec('spiga') is None:
        print('Installing open SPIGA inference package', flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', '-q', 'spiga==0.0.6'])
    if importlib.util.find_spec('huggingface_hub') is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'])


def face_bbox(points: np.ndarray, width: int, height: int) -> list[float]:
    xy = np.asarray(points, dtype=np.float64).reshape(-1, 3)[:, :2] * (width, height)
    if not np.isfinite(xy).all():
        raise ValueError('MediaPipe bbox points are nonfinite')
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    margin = np.maximum(8.0, (hi - lo) * 0.08)
    lo = np.maximum(0.0, lo - margin)
    hi = np.minimum((width - 1, height - 1), hi + margin)
    return [float(lo[0]), float(lo[1]), float(max(2.0, hi[0] - lo[0])),
            float(max(2.0, hi[1] - lo[1]))]


def main() -> int:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('SPIGA extraction requires the Colab NVIDIA L4 worker')
    gpu = {'name': torch.cuda.get_device_name(0),
           'vramGiB': torch.cuda.get_device_properties(0).total_memory / 1024**3}
    ensure_runtime()
    from huggingface_hub import hf_hub_download
    from spiga.inference.config import ModelConfig
    from spiga.inference.framework import SPIGAFramework

    started = time.monotonic()
    try:
        weights = hf_hub_download(repo_id='aprados/spiga', filename='spiga_wflw.pt',
                                  endpoint='https://huggingface.co')
    except Exception as exc:
        message = str(exc)
        gated = any(token in message.lower() for token in ('401', '403', '404', 'gated', 'restricted'))
        result = {'status': 'SKIPPED_GATED' if gated else 'FAILED_WEIGHT_DOWNLOAD',
                  'model': 'SPIGA WFLW public checkpoint', 'reason': message[-2500:], 'gpu': gpu}
        ART.mkdir(parents=True, exist_ok=True)
        (ART / 'agent2_wave1_spiga_extract_result.json').write_text(
            json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
        return 0 if gated else 1

    cfg = ModelConfig('wflw', load_model_url=False)
    cfg.model_weights_path = str(Path(weights).parent)
    model = SPIGAFramework(cfg, gpus=[0])
    all_points, all_meta = [], []
    per_cohort = {}
    for cohort in COHORTS:
        data_root = ROOT / 'data/external_bench' / f'agent2_{cohort}'
        manifest = json.loads((data_root / 'input_manifest.json').read_text(encoding='utf-8'))
        landmark_file = ART / f'agent2_wave1_flip_tta_{cohort}_landmarks.npz'
        with np.load(landmark_file, allow_pickle=False) as source:
            landmark_ids = source['identity'].astype(str).tolist()
            raw_landmarks = source['raw_l4'].astype(np.float32)
        landmark_lookup = {identity: index for index, identity in enumerate(landmark_ids)}
        if set(landmark_lookup) != {str(row['identity']) for row in manifest['rows']}:
            raise ValueError(f'MediaPipe and RGB manifest identities do not match for {cohort}')
        valid = 0
        for subject_row in manifest['rows']:
            subject_index = landmark_lookup[str(subject_row['identity'])]
            for view in subject_row['views']:
                path = data_root / view['rgb']
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert('RGB'))
                height, width = rgb.shape[:2]
                box = face_bbox(raw_landmarks[subject_index, int(view['viewIndex'])], width, height)
                output = model.inference(rgb, [box])
                points = np.asarray(output['landmarks'][0], dtype=np.float32)
                if points.shape != (98, 2) or not np.isfinite(points).all():
                    raise ValueError(f'Invalid SPIGA output for {subject_row["identity"]}/{view["viewIndex"]}')
                all_points.append(points)
                all_meta.append({'cohort': cohort, 'identity': str(subject_row['identity']),
                                 'subject': int(subject_row['subject']),
                                 'viewIndex': int(view['viewIndex']), 'width': width, 'height': height})
                valid += 1
                if valid % 25 == 0:
                    print(f'SPIGA {cohort}: {valid} views', flush=True)
        per_cohort[cohort] = {'subjects': len(manifest['rows']), 'views': valid}

    ART.mkdir(parents=True, exist_ok=True)
    payload = ART / 'agent2_wave1_spiga_detector_landmarks.npz'
    with payload.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, landmarks_xy=np.asarray(all_points, dtype=np.float32),
                            cohort=np.asarray([row['cohort'] for row in all_meta], dtype=str),
                            identity=np.asarray([row['identity'] for row in all_meta], dtype=str),
                            subject=np.asarray([row['subject'] for row in all_meta], dtype=np.int32),
                            viewIndex=np.asarray([row['viewIndex'] for row in all_meta], dtype=np.int32),
                            width=np.asarray([row['width'] for row in all_meta], dtype=np.int32),
                            height=np.asarray([row['height'] for row in all_meta], dtype=np.int32))
    payload.with_suffix('.partial').replace(payload)
    result = {'status': 'COMPLETE', 'model': 'SPIGA WFLW pretrained 98-point face alignment',
              'weights': 'aprados/spiga:spiga_wflw.pt', 'gpu': gpu, 'cohorts': per_cohort,
              'elapsedSeconds': time.monotonic() - started,
              'claimBoundary': 'Detector extraction only. RDF-232 mapping must be fit inside subject-disjoint training folds; RDF-11 is locked evaluation only.'}
    (ART / 'agent2_wave1_spiga_extract_result.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
