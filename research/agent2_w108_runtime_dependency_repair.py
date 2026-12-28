"""Repair undeclared imports required by Face Anything's API module."""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path
import torch

ROOT=Path('/content/workspace');PY=ROOT/'agent2_faceanything_venv/bin/python'
UV=shutil.which('uv');OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w108_runtime_dependency_repair_result.json'

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W108 requires L4')
    if not UV or not PY.exists():raise RuntimeError('Isolated venv/uv not present')
    t=time.monotonic()
    subprocess.run([UV,'pip','install','--python',str(PY),'moviepy==1.0.3','addict','pycolmap','evo'],check=True)
    env=os.environ.copy();env['MPLBACKEND']='Agg'
    subprocess.run([str(PY),'-c','import moviepy.editor; import faceanything; print("runtime imports ok")'],check=True,env=env)
    result={'status':'COMPLETE','experiment':'agent2_w108_runtime_dependency_repair','gpu':torch.cuda.get_device_name(0),
        'dependencies':['moviepy==1.0.3','addict','pycolmap','evo'],'reason':'official requirements omit moviepy.editor, addict, pycolmap, and evo imports used by eagerly imported API/export/pose modules',
        'runtimeSec':round(time.monotonic()-t,2),'claimBoundary':'isolated dependency repair only; no model inference'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
