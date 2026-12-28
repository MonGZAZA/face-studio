"""W97: bounded inventory of staged photometric and external evaluation inputs."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w97_photometric_external_asset_audit_result.json'
KEYWORDS = ('3dmd', 'ast-face', 'ast_face', 'multiface', 'pan-shot', 'panshot', 'photometric', 'shading', 'wave3', 'cafca', 'realdenseface')
SEARCH_ROOTS = (ROOT / 'data/external_bench', ROOT / 'artifacts/external_benchmarks',
                ROOT / 'artifacts/agent2_colab_explorer', ROOT / 'research-data',
                Path('/content/drive/MyDrive/face-studio-colab/data'))
MAX_FILES_PER_ROOT = 12000


def main():
    started = time.time()
    roots, matches = [], []
    for base in SEARCH_ROOTS:
        if not base.exists():
            roots.append({'path': str(base), 'exists': False})
            continue
        n = total_bytes = 0
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ('.git', '__pycache__', 'node_modules')]
            for name in files:
                p = Path(dirpath) / name
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                n += 1
                total_bytes += size
                low = str(p).lower()
                if any(k in low for k in KEYWORDS):
                    matches.append({'path': str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                                    'bytes': size, 'suffix': p.suffix.lower()})
                if n >= MAX_FILES_PER_ROOT:
                    break
            if n >= MAX_FILES_PER_ROOT:
                break
        roots.append({'path': str(base), 'exists': True, 'filesEnumerated': n,
                      'bytesEnumerated': total_bytes, 'truncatedAtLimit': n >= MAX_FILES_PER_ROOT})

    feature_candidates = (ROOT / 'artifacts/agent2_colab_explorer/agent2_wave3_shading_vertex_features.npz',
                         Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave3_shading_vertex_features.npz'))
    feature_path = next((p for p in feature_candidates if p.is_file()), None)
    feature_inventory = None
    if feature_path is not None:
        with np.load(feature_path, allow_pickle=False) as z:
            feature_inventory = {'path': str(feature_path.relative_to(ROOT)) if feature_path.is_relative_to(ROOT) else str(feature_path),
                                 'bytes': feature_path.stat().st_size,
                                 'arrays': {k: {'shape': list(z[k].shape), 'dtype': str(z[k].dtype)} for k in z.files}}

    candidate_archives = [x for x in matches if x['suffix'] in ('.npz', '.zip', '.tar', '.json', '.npy')]
    result = {'status': 'COMPLETE', 'experiment': 'agent2_w97_photometric_external_asset_audit',
              'roots': roots, 'matchingAssetInventory': sorted(candidate_archives, key=lambda x: x['path'])[:500],
              'matchingAssetCount': len(candidate_archives), 'wave3FeatureCache': feature_inventory,
              'decisionQuestion': 'Does an already staged external cohort provide exactly five RGB-derived SH9/photo features, aligned baseline predictions, and a compatible independent surface target for a zero-shot transfer of the frozen RDF-232 photometric residual?',
              'noAssetBytesReadExceptFeatureCache': True, 'runtimeSec': round(time.time() - started, 3),
              'claimBoundary': 'Metadata/path inventory only. No image, model-weight, scan, or prediction asset was changed or copied; no photometric metric was computed.'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'matchingAssetInventory'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
