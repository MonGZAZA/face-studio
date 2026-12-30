"""W107: one-pose HSRD payload probe, kept entirely on Colab's ephemeral disk."""
from __future__ import annotations
import hashlib, json, shutil, time, urllib.request, zipfile
from pathlib import Path
import torch
from PIL import Image

ROOT=Path('/content/workspace')
WORK=ROOT/'agent2_w107_hsrd_pilot'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w107_hsrd_one_pose_rgb_scan_probe_result.json'
REPO='digitalrealitylab/HSRD-100'
PREFIX='data/HSR0040/HSR0040-Body-004'

def download(url: str, path: Path, expected: int):
    h=hashlib.sha256();n=0
    req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=300) as src, path.open('wb') as dst:
        while True:
            b=src.read(8*1024*1024)
            if not b: break
            dst.write(b);h.update(b);n+=len(b)
            if n%(128*1024*1024)<len(b): print(f'downloaded {path.name}: {n}/{expected}',flush=True)
    if n!=expected: raise RuntimeError(f'{path.name}: expected {expected} bytes, got {n}')
    return {'bytes':n,'sha256':h.hexdigest()}

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W107 requires Colab Pro NVIDIA L4')
    t0=time.monotonic()
    api=f'https://huggingface.co/api/datasets/{REPO}/tree/main/{PREFIX}?recursive=true&expand=true'
    req=urllib.request.Request(api,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=90) as r: tree=json.loads(r.read())
    photo=next(x for x in tree if x.get('path','').endswith('-Photos.zip') and (x.get('size') or 0)>1000)
    scan=next(x for x in tree if x.get('path','').endswith('-Scan-LOD2.zip') and (x.get('size') or 0)>1000)
    WORK.mkdir(parents=True,exist_ok=True)
    shutil.rmtree(WORK/'five_rgb',ignore_errors=True)
    photo_zip=WORK/'photos.zip';scan_zip=WORK/'scan_lod2.zip'
    photo_url=f"https://huggingface.co/datasets/{REPO}/resolve/main/{photo['path']}"
    scan_url=f"https://huggingface.co/datasets/{REPO}/resolve/main/{scan['path']}"
    p_hash=download(photo_url,photo_zip,int(photo['size']))
    s_hash=download(scan_url,scan_zip,int(scan['size']))
    with zipfile.ZipFile(photo_zip) as z:
        members=[x for x in z.infolist() if not x.is_dir()]
        # HSRD stores an additional .mask.png per camera; only camera JPEGs are RGB inputs.
        images=[x for x in members if Path(x.filename).suffix.lower() in {'.jpg','.jpeg'}]
        if len(images)<5: raise RuntimeError(f'Only {len(images)} RGB images found in HSRD photo archive')
        images.sort(key=lambda x:x.filename.casefold())
        picks=[images[min(len(images)-1,((2*k+1)*len(images))//10)] for k in range(5)]
        selected=[]
        for i,info in enumerate(picks):
            dest=WORK/'five_rgb'/f'view_{i:02d}{Path(info.filename).suffix.lower()}'
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(z.read(info))
            with Image.open(dest) as im:
                selected.append({'archiveName':info.filename,'compressedBytes':info.compress_size,
                    'uncompressedBytes':info.file_size,'width':im.width,'height':im.height,
                    'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    with zipfile.ZipFile(scan_zip) as z:
        scan_members=[{'name':x.filename,'bytes':x.file_size} for x in z.infolist() if not x.is_dir()]
    member_ext_counts={}
    for x in members:
        ext=Path(x.filename).suffix.lower() or '<none>'
        member_ext_counts[ext]=member_ext_counts.get(ext,0)+1
    # Remove only the two archives created by this script; keep the selected five views on Colab for the next inference wave.
    photo_zip.unlink();scan_zip.unlink()
    result={'status':'COMPLETE','experiment':'agent2_w107_hsrd_one_pose_rgb_scan_probe',
        'gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,
        'posePrefix':PREFIX,'photosArchive':{**p_hash,'memberCount':len(members),'rgbJpegCount':len(images),
            'memberExtensionCounts':member_ext_counts,'rgbJpegNames':[x.filename for x in images]},
        'selectedFiveViews':selected,'scanArchive':{**s_hash,'members':scan_members},
        'retainedOnColab':[str(WORK/'five_rgb')],'archivesRemovedAfterInspection':True,
        'downloadedAndRemovedArchiveBytes':p_hash['bytes']+s_hash['bytes'],
        'runtimeSec':round(time.monotonic()-t0,2),
        'claimBoundary':'one-pose content/format probe only; no model checkpoint loaded and no reconstruction score'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
