"""W107: face-crop feasibility on the five retained HSRD RGB images, L4 only."""
from __future__ import annotations
import importlib.util, json, platform, time
from pathlib import Path
import torch
from PIL import Image

ROOT=Path('/content/workspace')
IMAGES=ROOT/'agent2_w107_hsrd_pilot/five_rgb'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w107_face_input_preflight_result.json'

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W107 requires Colab Pro NVIDIA L4')
    t0=time.monotonic(); paths=sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in {'.jpg','.jpeg'})
    image_info=[]
    for p in paths:
        with Image.open(p) as im:image_info.append({'name':p.name,'width':im.width,'height':im.height,'bytes':p.stat().st_size})
    result={'status':'COMPLETE','experiment':'agent2_w107_face_input_preflight','gpu':torch.cuda.get_device_name(0),
        'python':platform.python_version(),'torch':torch.__version__,'images':image_info,
        'moduleAvailability':{name:importlib.util.find_spec(name) is not None for name in ('cv2','mediapipe','xformers','e3nn','omegaconf','einops','huggingface_hub')},
        'runtimeSec':round(time.monotonic()-t0,2),'claimBoundary':'input/dependency preflight only; no face model checkpoint downloaded'}
    if len(paths)!=5:raise RuntimeError(f'Expected exactly five JPEG views; found {len(paths)}')
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
