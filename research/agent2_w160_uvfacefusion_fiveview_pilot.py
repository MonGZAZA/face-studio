"""Frozen ten-subject UVFaceFusion five-view compatibility pilot on Colab L4."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import trimesh

ROOT = Path('/content/workspace')
DATA = ROOT / 'research-data'
CAPTURE = ROOT / '.cache/agent2_w160/w160-pilot-capture'
CODE = ROOT / '.cache/agent2_w160/UVFaceFusion'
PIXEL = ROOT / '.cache/agent2_w158/pixel3dmm'
FACER = ROOT / '.cache/agent2_w160/facer'
VENV_PY = ROOT / '.cache/agent2_w160/venv_base_torch/bin/python'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w160_uvfacefusion_fiveview_pilot.json'
LOG = ROOT / '.cache/agent2_w160/pilot.log'
EXPECTED = {
    'fusion_net.pth': (1_430_579_542, '8ee865aa105045a30164edca9cf4edd1f1c973659b45de68ccbe9f037ca4288d',
                       ROOT / '.cache/agent2_w160/fusion_net.pth'),
    'vggt_weights.pt': (5_026_874_952, 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0',
                        ROOT / '.cache/agent2_w160/weights/vggt_weights.pt'),
    'uv.ckpt': (2_246_794_577, 'dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8',
                ROOT / '.cache/agent2_w160/weights/uv.ckpt'),
}
SIDS = list(range(1, 11))


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() and dst.resolve() == src.resolve():
        return
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def start_gpu_monitor(stop: threading.Event, values: list[int]):
    while not stop.wait(1):
        try:
            out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                           '--format=csv,noheader,nounits'], text=True, timeout=5)
            values.append(int(out.splitlines()[0].strip()))
        except Exception:
            pass


def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W160 pilot requires Colab Pro NVIDIA L4')
    assets = {}
    weight_dir = DATA / 'dense-weights'
    for name, (nbytes, digest, source) in EXPECTED.items():
        if not source.is_file() or source.stat().st_size != nbytes or sha256(source) != digest:
            raise RuntimeError(f'W160 checkpoint identity failed: {name}')
        target = weight_dir / name
        link(source, target)
        (weight_dir / f'{name}.verified.json').write_text(json.dumps({'bytes': nbytes, 'sha256': digest}, indent=2) + '\n')
        assets[name] = {'bytes': nbytes, 'sha256': digest, 'source': str(source), 'verified': True}
    link(CODE, DATA / 'UVFaceFusion')
    link(PIXEL, DATA / 'pixel3dmm')
    if not (CAPTURE / 'input-manifest.json').is_file():
        raise FileNotFoundError('Frozen W160 input manifest missing')
    for sid in SIDS:
        for view in range(5):
            if not (CAPTURE / 'captures' / str(sid) / f'{view}.png').is_file():
                raise FileNotFoundError(f'Frozen input missing: {sid}/{view}')
    capture_hash = sha256(CAPTURE / 'input-manifest.json')
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(FACER), str(PIXEL / 'src'), str(CODE),
                                         env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    command = [str(VENV_PY), '-u', 'research/run_dense_benchmark.py', 'uvfacefusion',
               '--data', str(DATA), '--capture-set', str(CAPTURE), '--subjects', *map(str, SIDS),
               '--batch-size', '1']
    gpu_samples: list[int] = []
    stop = threading.Event()
    monitor = threading.Thread(target=start_gpu_monitor, args=(stop, gpu_samples), daemon=True)
    monitor.start()
    start = time.perf_counter()
    proc = None
    launch_error = None
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        with LOG.open('w', encoding='utf-8') as log:
            proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    except Exception as exc:
        launch_error = f'{type(exc).__name__}: {str(exc)[:400]}'
    elapsed = time.perf_counter() - start
    stop.set()
    monitor.join(timeout=5)
    candidate_dirs = sorted((DATA / 'dense-benchmark' / 'uvfacefusion').glob('w160-pilot-capture-pilot-*'))
    work = candidate_dirs[-1] if candidate_dirs else None
    coverage = None
    if work and (work / 'coverage.json').is_file():
        coverage = json.loads((work / 'coverage.json').read_text())
    meshes = []
    if work:
        for sid in SIDS:
            path = work / 'subjects' / str(sid) / 'result.ply'
            if not path.is_file():
                meshes.append({'subject': sid, 'exists': False})
                continue
            try:
                mesh = trimesh.load(path, force='mesh', process=False)
                vertices = np.asarray(mesh.vertices)
                faces = np.asarray(mesh.faces)
                meshes.append({'subject': sid, 'exists': True, 'bytes': path.stat().st_size,
                               'vertices': int(len(vertices)), 'faces': int(len(faces)),
                               'finiteVertices': bool(np.isfinite(vertices).all()),
                               'validFaceIndices': bool(faces.size == 0 or (faces.min() >= 0 and faces.max() < len(vertices))),
                               'sha256': sha256(path)})
            except Exception as exc:
                meshes.append({'subject': sid, 'exists': True, 'parseError': f'{type(exc).__name__}: {str(exc)[:180]}'})
    topologies = {(m.get('vertices'), m.get('faces')) for m in meshes if m.get('exists') and not m.get('parseError')}
    success_count = sum(bool(m.get('exists') and m.get('finiteVertices') and m.get('validFaceIndices')) for m in meshes)
    result = {'experiment': 'agent2_w160_uvfacefusion_fiveview_pilot',
              'status': 'pilot_complete' if proc and proc.returncode == 0 else 'pilot_failed',
              'gpu': {'name': torch.cuda.get_device_name(0), 'vramGiB': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
                      'torch': torch.__version__, 'cuda': torch.version.cuda,
                      'peakNvidiaSmiMemoryMiB': max(gpu_samples) if gpu_samples else None},
              'code': {'uvfacefusionCommit': subprocess.check_output(['git', '-C', str(CODE), 'rev-parse', 'HEAD'], text=True).strip(),
                       'pixel3dmmCommit': subprocess.check_output(['git', '-C', str(PIXEL), 'rev-parse', 'HEAD'], text=True).strip(),
                       'facerCommit': subprocess.check_output(['git', '-C', str(FACER), 'rev-parse', 'HEAD'], text=True).strip()},
              'weights': assets, 'captureManifestSha256': capture_hash,
              'subjects': SIDS, 'viewsPerSubject': 5, 'elapsedSeconds': round(elapsed, 3),
              'returnCode': proc.returncode if proc else None, 'launchError': launch_error,
              'coverage': coverage, 'meshCountFiniteValid': success_count,
              'commonTopologies': [list(x) for x in sorted(topologies)], 'meshes': meshes,
              'logTail': LOG.read_text(errors='replace')[-7000:] if LOG.exists() else '',
              'scope': 'compatibility only; exact five RGB views; no scans, scan metrics, RDF-11, or external cohorts'}
    result['allTenFiniteCommonTopology'] = (proc is not None and proc.returncode == 0 and success_count == 10 and len(topologies) == 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
