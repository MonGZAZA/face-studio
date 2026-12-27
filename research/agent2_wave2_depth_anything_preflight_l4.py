"""Colab L4 preflight for open Depth Anything V2 Small on staged RDF RGB views."""
from __future__ import annotations

import importlib.util
import json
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
OUT = ART / 'agent2_wave2_depth_anything_preflight_result.json'
PRED = ART / 'agent2_wave2_depth_anything_preflight_maps.npz'


def ensure_transformers():
    if importlib.util.find_spec('transformers') is None:
        print('Bootstrapping transformers and accelerate inside Colab', flush=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers', 'accelerate'])


def main() -> int:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Depth Anything preflight must run on Colab NVIDIA L4')
    prop = torch.cuda.get_device_properties(0)
    gpu = {'name': torch.cuda.get_device_name(0), 'vramGiB': prop.total_memory / 1024**3}
    ensure_transformers()
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    started = time.monotonic()
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to('cuda').eval()
    except Exception as exc:
        reason = str(exc)
        gated = any(code in reason for code in ('401', '403', '404', 'gated'))
        result = {'status': 'SKIPPED_GATED' if gated else 'FAILED_MODEL_LOAD',
                  'model': MODEL_ID, 'reason': reason[-3000:], 'gpu': gpu}
        ART.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result, indent=2), flush=True)
        return 0 if gated else 1

    manifest = json.loads((ROOT / 'data/external_bench/agent2_rdf232/input_manifest.json').read_text(encoding='utf-8'))
    selected = []
    for subject_index in (0, 116, 231):
        row = manifest['rows'][subject_index]
        for view in row['views']:
            selected.append((row['identity'], int(view['viewIndex']), ROOT / 'data/external_bench/agent2_rdf232' / view['rgb']))
    maps = []
    records = []
    for identity, view_index, path in selected:
        with Image.open(path) as image:
            rgb = image.convert('RGB')
            width, height = rgb.size
            inputs = processor(images=rgb, return_tensors='pt')
        inputs = {key: value.to('cuda') for key, value in inputs.items()}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = model(**inputs).predicted_depth
            depth = F.interpolate(prediction.unsqueeze(1).float(), size=(128, 128),
                                  mode='bicubic', align_corners=False)[0, 0]
        array = depth.cpu().numpy().astype(np.float32)
        if not np.isfinite(array).all() or float(array.std()) <= 1e-6:
            raise ValueError(f'Invalid/constant depth output for {identity} view {view_index}')
        maps.append(array)
        records.append({'identity': identity, 'viewIndex': view_index,
                        'width': width, 'height': height,
                        'depthMin': float(array.min()), 'depthMax': float(array.max()),
                        'depthStd': float(array.std())})
        if len(records) % 5 == 0:
            print(f'Depth Anything V2 preflight {len(records)}/{len(selected)} views', flush=True)
    result = {'status': 'COMPLETE', 'model': MODEL_ID, 'license': 'Apache-2.0 (model card)',
              'subjects': 3, 'views': len(records), 'grid': [128, 128], 'precision': 'bfloat16 inference',
              'gpu': gpu, 'elapsedSeconds': time.monotonic() - started,
              'records': records, 'claimBoundary': 'Relative monocular depth preflight only; no metric depth or accuracy claim.'}
    ART.mkdir(parents=True, exist_ok=True)
    with PRED.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, depth=np.asarray(maps, dtype=np.float32),
                            identity=np.asarray([row[0] for row in selected], dtype=str),
                            viewIndex=np.asarray([row[1] for row in selected], dtype=np.int32))
    PRED.with_suffix('.partial').replace(PRED)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'model', 'subjects', 'views', 'grid', 'elapsedSeconds')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
