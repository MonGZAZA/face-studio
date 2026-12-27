"""Extract Depth Anything V2 Small relative depth on RDF-232 and locked RDF-11 RGB."""
from __future__ import annotations

import json
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path('/content/workspace')
ART = ROOT / 'artifacts/agent2_colab_explorer'
MODEL_ID = 'depth-anything/Depth-Anything-V2-Small-hf'
OUT = ART / 'agent2_wave2_depth_anything_rdf232_rdf11_result.json'
PRED = ART / 'agent2_wave2_depth_anything_rdf232_rdf11_maps.npz'


def main() -> int:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Depth extraction must run on Colab NVIDIA L4')
    prop = torch.cuda.get_device_properties(0)
    gpu = {'name': torch.cuda.get_device_name(0), 'vramGiB': prop.total_memory / 1024**3}
    started = time.monotonic()
    if importlib.util.find_spec('transformers') is None:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers', 'accelerate'])
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to('cuda').eval()
    rows = []
    image_paths = []
    for cohort in ('rdf232', 'rdf11'):
        data_root = ROOT / 'data/external_bench' / f'agent2_{cohort}'
        manifest = json.loads((data_root / 'input_manifest.json').read_text(encoding='utf-8'))
        for subject in manifest['rows']:
            for view in subject['views']:
                image_path = data_root / view['rgb']
                with Image.open(image_path) as image:
                    width, height = image.size
                image_paths.append(image_path)
                rows.append({'cohort': cohort, 'identity': subject['identity'],
                             'subject': int(subject['subject']), 'viewIndex': int(view['viewIndex']),
                             'width': int(width), 'height': int(height)})
    depth_maps = np.empty((len(image_paths), 128, 128), dtype=np.float32)
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            stop = min(start + batch_size, len(image_paths))
            images = []
            for path in image_paths[start:stop]:
                with Image.open(path) as image:
                    images.append(image.convert('RGB'))
            batch = processor(images=images, return_tensors='pt')
            batch = {key: value.to('cuda') for key, value in batch.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(**batch).predicted_depth.float().unsqueeze(1)
            pred = F.interpolate(pred, size=(128, 128), mode='bicubic', align_corners=False)[:, 0]
            values = pred.cpu().numpy().astype(np.float32)
            if not np.isfinite(values).all() or np.any(values.reshape(len(values), -1).std(axis=1) < 1e-6):
                raise ValueError(f'Invalid or constant Depth Anything output in batch beginning {start}')
            depth_maps[start:stop] = values
            if stop % 80 == 0 or stop == len(image_paths):
                print(f'Depth Anything V2 views {stop}/{len(image_paths)}', flush=True)
    result = {'status': 'COMPLETE', 'experiment': 'agent2_wave2_depth_anything_extract',
              'model': MODEL_ID, 'license': 'Apache-2.0 (model card)',
              'cohorts': {'rdf232': {'subjects': 232, 'views': 1160, 'role': 'training cohort; depth is RGB-only inference'},
                          'rdf11': {'subjects': 11, 'views': 55, 'role': 'locked evaluation only; no fitting/tuning'}},
              'grid': [128, 128], 'batchSize': batch_size, 'precision': 'bfloat16 inference',
              'cameraCalibrationOrIdsUsed': False, 'scanTargetsUsed': False,
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started,
              'claimBoundary': 'Relative monocular depth only. Outputs are not metric depth and have not been aligned/scored.'}
    ART.mkdir(parents=True, exist_ok=True)
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, depth=depth_maps,
                            cohort=np.asarray([row['cohort'] for row in rows], dtype=str),
                            identity=np.asarray([row['identity'] for row in rows], dtype=str),
                            subject=np.asarray([row['subject'] for row in rows], dtype=np.int32),
                            viewIndex=np.asarray([row['viewIndex'] for row in rows], dtype=np.int32),
                            width=np.asarray([row['width'] for row in rows], dtype=np.int32),
                            height=np.asarray([row['height'] for row in rows], dtype=np.int32))
    PRED.with_suffix('.partial').replace(PRED)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'cohorts', 'elapsedSeconds', 'gpu')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
