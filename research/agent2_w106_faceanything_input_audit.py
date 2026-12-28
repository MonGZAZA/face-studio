"""W106: verify Colab-only inputs and cache fields before any 15 GB model fetch."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w106_faceanything_input_audit_result.json'
CACHES = {
    'geometric': ROOT / 'research-data/cgf-geometric-cache.npz',
    'rgb_patches': ROOT / 'artifacts/v7_campaign/rgb_patches_cache.npz',
    'scan': ROOT / 'artifacts/v9_campaign/rdf_5023_scan_cache.npz',
}

def main() -> None:
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W106 requires the Colab Pro NVIDIA L4')
    t0 = time.monotonic()
    rows = {}
    for name, path in CACHES.items():
        item = {'path': str(path), 'exists': path.is_file()}
        if path.is_file():
            item['bytes'] = path.stat().st_size
            try:
                with np.load(path, allow_pickle=False) as z:
                    item['arrays'] = {k: {'shape': list(z[k].shape), 'dtype': str(z[k].dtype)} for k in z.files}
            except Exception as exc:
                item['read_error'] = f'{type(exc).__name__}: {exc}'
        rows[name] = item
    result = {'status': 'COMPLETE', 'experiment': 'agent2_w106_faceanything_input_audit',
              'gpu': torch.cuda.get_device_name(0), 'vramGiB': torch.cuda.get_device_properties(0).total_memory / 1024**3,
              'caches': rows, 'downloadedBytes': 0, 'runtimeSec': round(time.monotonic() - t0, 2),
              'claimBoundary': 'local cache metadata only; no model loaded and no model/data downloaded'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)

if __name__ == '__main__':
    main()
