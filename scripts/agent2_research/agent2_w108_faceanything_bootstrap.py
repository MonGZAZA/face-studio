"""W108: isolated Python 3.12 + official Face Anything runtime on Colab L4."""
from __future__ import annotations
import importlib.metadata as md, json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch

ROOT=Path('/content/workspace')
REPO=ROOT/'agent2_faceanything_source'
VENV=ROOT/'agent2_faceanything_venv'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w108_faceanything_bootstrap_result.json'
PILOT=ROOT/'agent2_w107_hsrd_pilot/image_selected_face_crops'

def run(cmd, cwd=None, env=None):
    print('RUN:', ' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),cwd=str(cwd) if cwd else None,env=env,check=True)

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W108 requires Colab Pro NVIDIA L4')
    t0=time.monotonic()
    inputs=sorted(PILOT.glob('view_*.jpg'))
    masks=sorted(PILOT.glob('view_*.mask.png'))
    if len(inputs)!=5 or len(masks)!=5:raise RuntimeError(f'Expected 5 RGB crops and masks; got {len(inputs)} and {len(masks)}')
    if not shutil.which('uv'):
        run([sys.executable,'-m','pip','install','--quiet','uv'])
    uv=shutil.which('uv')
    if not uv:raise RuntimeError('uv bootstrap completed but executable was not found')
    run([uv,'python','install','3.12'])
    if VENV.exists():raise RuntimeError(f'Refusing to reuse an existing environment at {VENV}')
    run([uv,'venv','--python','3.12',str(VENV)])
    py=VENV/'bin/python'
    run([uv,'pip','install','--python',str(py),'--index-url','https://download.pytorch.org/whl/cu128',
         'torch==2.9.0','torchvision==0.24.0'])
    if not REPO.exists():run(['git','clone','--depth','1','https://github.com/kocasariumut/FaceAnything.git',str(REPO)])
    run([uv,'pip','install','--python',str(py),'-r',str(REPO/'requirements.txt')])
    run([uv,'pip','install','--python',str(py),'--no-deps','-e',str(REPO)])
    check="import torch,faceanything; import xformers,e3nn; print({'torch':torch.__version__,'cuda':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})"
    run([str(py),'-c',check])
    free=shutil.disk_usage(ROOT).free
    result={'status':'COMPLETE','experiment':'agent2_w108_faceanything_bootstrap','gpu':torch.cuda.get_device_name(0),
        'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'python':'3.12','venv':str(VENV),
        'officialSource':'https://github.com/kocasariumut/FaceAnything','checkpointDownloaded':False,
        'inputImages':len(inputs),'rgbDerivedMasks':len(masks),'workspaceFreeBytesAfterInstall':free,
        'runtimeSec':round(time.monotonic()-t0,2),
        'claimBoundary':'isolated inference environment and dependency preflight only; no model checkpoint or reconstruction run'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
