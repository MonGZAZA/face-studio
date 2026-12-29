"""Inspect exact W160 import requirements and isolated Python options on Colab."""
from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path('/content/workspace')
CODE = ROOT / '.cache/agent2_w160/UVFaceFusion'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w160_dependency_probe.json'


def main():
    source_files = [CODE / 'preprocess.py', CODE / 'infer.py', CODE / 'models.py']
    imports = {}
    for path in source_files:
        imports[path.name] = [line.strip() for line in path.read_text(errors='replace').splitlines()
                              if line.lstrip().startswith(('import ', 'from '))]
    modules = ['torch', 'torchvision', 'numpy', 'cv2', 'facer', 'kornia', 'nvdiffrast',
               'pytorch_lightning', 'timm', 'omegaconf', 'environs', 'einops',
               'mediapipe', 'PIL', 'trimesh', 'open3d']
    present = {name: bool(importlib.util.find_spec(name)) for name in modules}
    versions = {}
    for name in modules:
        if present[name]:
            try:
                mod = importlib.import_module(name)
                versions[name] = getattr(mod, '__version__', 'available')
            except Exception as exc:
                versions[name] = f'import-error:{type(exc).__name__}:{str(exc)[:150]}'
    tools = {name: shutil.which(name) for name in ['python3.10', 'python3.11', 'uv', 'conda', 'micromamba',
                                                     'nvcc', 'gcc', 'g++']}
    report = {'python': sys.version, 'executable': sys.executable, 'importsPresent': present,
              'importVersions': versions, 'systemTools': tools, 'cudaHome': __import__('os').environ.get('CUDA_HOME'),
              'sourceImports': imports, 'boundary': 'dependency/source inspection only; no install or inference'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
