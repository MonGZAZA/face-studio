"""Create an isolated W160 inference environment on the Colab L4."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/content/workspace')
VENV = ROOT / '.cache/agent2_w160/venv_base_torch'
PIXEL = ROOT / '.cache/agent2_w158/pixel3dmm'
FACER = ROOT / '.cache/agent2_w160/facer'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w160_env_setup.json'


def run(args, env=None, timeout=900):
    print('W160 setup command:', ' '.join(map(str, args)), flush=True)
    proc = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    tail = proc.stdout[-6000:]
    print(tail, flush=True)
    if proc.returncode:
        raise RuntimeError(f'command exit={proc.returncode}: {tail[-1800:]}')
    return tail


def main():
    VENV.parent.mkdir(parents=True, exist_ok=True)
    if not (VENV / 'bin/python').is_file():
        run(['/usr/local/bin/uv', 'venv', '--system-site-packages', '--python', sys.executable, str(VENV)], timeout=180)
    python = str(VENV / 'bin/python')
    env = os.environ.copy()
    env['CUDA_HOME'] = '/usr/local/cuda'
    if not (FACER / 'facer/__init__.py').is_file():
        run(['/usr/bin/git', 'clone', '--depth=1', 'https://github.com/FacePerceiver/facer.git', str(FACER)], timeout=240)
    env['PYTHONPATH'] = str(FACER) + os.pathsep + str(PIXEL / 'src') + os.pathsep + env.get('PYTHONPATH', '')
    logs = []
    error = None
    try:
        logs.append(run(['/usr/local/bin/uv', 'pip', 'install', '--python', python, '--no-cache', '--no-deps',
                         'kornia==0.10.0', 'kornia-rs==0.2.1'], env, timeout=600))
        logs.append(run(['/usr/local/bin/uv', 'pip', 'install', '--python', python, '--no-cache', '--no-deps',
                         'validators', 'distinctipy'], env, timeout=300))
        logs.append(run(['/usr/local/bin/uv', 'pip', 'install', '--python', python, '--no-cache', '--no-deps',
                         'libigl'], env, timeout=600))
        logs.append(run(['/usr/local/bin/uv', 'pip', 'install', '--python', python, '--no-cache', '--no-deps', '--no-build-isolation',
                         'git+https://github.com/NVlabs/nvdiffrast.git'], env, timeout=900))
        check = "import importlib, json, torch; names=['facer','kornia','nvdiffrast.torch','igl','pixel3dmm.lightning.p3dmm_system']; out={}; [out.update({n:getattr(importlib.import_module(n.split('.')[0]),'__version__','available')}) for n in names]; print(json.dumps({'imports':out,'torch':torch.__version__,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0)}))"
        logs.append(run([python, '-c', check], env, timeout=240))
    except Exception as exc:
        error = f'{type(exc).__name__}: {str(exc)[:2400]}'
    report = {'experiment': 'agent2_w160_env_setup', 'python': python,
              'venvCreated': (VENV / 'bin/python').is_file(), 'cudaHome': env['CUDA_HOME'],
              'success': error is None, 'error': error, 'commandLogsTail': logs[-2:],
              'boundary': 'isolated Colab venv only; base runtime unchanged; no inference or scan metric'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if error:
        raise RuntimeError(error)


if __name__ == '__main__':
    main()
