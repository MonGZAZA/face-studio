"""W115 preparation: freeze RGB-only five-view inputs for nine HSRD identities."""
from __future__ import annotations
import hashlib, json, shutil, time, urllib.request, zipfile
from pathlib import Path
import cv2, mediapipe as mp, numpy as np, torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT=Path('/content/workspace'); REPO='digitalrealitylab/HSRD-100'
PAIR=ROOT/'artifacts/agent2_colab_explorer/agent2_w109_hsrd_all_pose_pairing_audit_result.json'
META=ROOT/'artifacts/agent2_colab_explorer/agent2_w110_hsrd_pose_metadata_semantic_audit_result.json'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w115_prepare_hsrd9_result.json'
STAGE=ROOT/'agent2_w115_staged'; TASK=ROOT/'agent2_w107_hsrd_pilot/pose_landmarker_full.task'

def get(url, timeout=90):
    req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=timeout) as r:return r.read()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def download(url,path,expected):
    h=hashlib.sha256();n=0;req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=300) as src,path.open('wb') as dst:
        while True:
            b=src.read(8*1024*1024)
            if not b:break
            dst.write(b);h.update(b);n+=len(b)
    if n!=expected:raise RuntimeError(f'archive byte mismatch {n}!={expected}')
    return {'bytes':n,'sha256':h.hexdigest()}

def candidates_from_zip(z, photos, detector):
    out=[]
    for idx,info in enumerate(photos):
        raw=z.read(info);im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if im is None:continue
        h,w=im.shape[:2];scale=min(1.,1600/max(h,w))
        small=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else im
        det=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
        if not det.pose_landmarks:continue
        lm=det.pose_landmarks[0];ids=[0,1,2,3,4,5,6,7,8,9,10]
        xs=np.array([lm[j].x for j in ids]);ys=np.array([lm[j].y for j in ids])
        x0,x1=float(xs.min()),float(xs.max());y0,y1=float(ys.min()),float(ys.max())
        eye=max(abs(lm[2].x-lm[5].x),1e-5);yaw=float((lm[0].x-(lm[2].x+lm[5].x)/2)/(eye/2))
        bw=max(1.,(x1-x0)*w);bh=max(1.,(y1-y0)*h)
        if abs(yaw)>2 or float(getattr(lm[0],'visibility',1.))<.2 or max(float(getattr(lm[2],'visibility',1.)),float(getattr(lm[5],'visibility',1.)))<.12 or max(bw,bh)<120:continue
        out.append({'idx':idx,'info':info,'raw':raw,'yaw':yaw,'quality':bw*bh,'bw':bw,'bh':bh,'w':w,'h':h,'cx':(x0+x1)/2,'cy':(y0+y1)/2})
    return out

def choose_five(cands):
    cands.sort(key=lambda q:q['yaw']);targets=np.linspace(cands[0]['yaw'],cands[-1]['yaw'],5);selected=[];used=set()
    for target in targets:
        pool=[q for q in cands if q['idx'] not in used]
        pick=min(pool,key=lambda q:(abs(q['yaw']-target),-q['quality']))
        selected.append(pick);used.add(pick['idx'])
    return selected

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W115 prep requires Colab NVIDIA L4')
    t0=time.monotonic();STAGE.mkdir(parents=True,exist_ok=True)
    pairs=json.loads(PAIR.read_text());meta=json.loads(META.read_text())
    bymeta={r['posePrefix']:r for r in meta['records'] if 'poseMetadata' in r}
    records=[r for r in pairs['records'] if r.get('photo') and r.get('scanLod2') and r['posePrefix'] in bymeta]
    people={}
    for r in records:
        pref=r['posePrefix'];person=pref.rsplit('/',1)[-1].rsplit('-Body-',1)[0]
        people.setdefault(person,[]).append((r,bymeta[pref]))
    chosen=[]
    for person,rows in sorted(people.items()):
        if person=='HSR0040':continue
        standing=[x for x in rows if x[1]['poseMetadata'].get('pose_type')=='Standing']
        if not standing:raise RuntimeError(f'no Standing pose for {person}')
        chosen.append((person,min(standing,key=lambda x:x[0]['posePrefix'].rsplit('-Body-',1)[-1])))
    if len(chosen)!=9:raise RuntimeError(f'expected nine held-out identities, got {len(chosen)}')
    if not TASK.exists():raise RuntimeError(f'MediaPipe task asset missing: {TASK}')
    detopts=vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=False)
    segopts=vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=True)
    result=[]
    with vision.PoseLandmarker.create_from_options(detopts) as detector, vision.PoseLandmarker.create_from_options(segopts) as segmenter:
      for person,(rec,mr) in chosen:
        folder=STAGE/person;manifest_path=folder/'agent2_manifest.json'
        if manifest_path.exists():
            old=json.loads(manifest_path.read_text())
            if old.get('identity')==person and all((folder/f'view_{i:02d}.jpg').exists() and (folder/f'view_{i:02d}.mask.png').exists() and (folder/f'view_{i:02d}.xmp').exists() for i in range(5)) and (folder/'scan.obj').exists():
                result.append(old);print(f'{person}: reused verified staged inputs',flush=True);continue
        folder.mkdir(parents=True,exist_ok=True);photo=rec['photo'];scan=rec['scanLod2']
        pz=folder/'source_photos.zip';sz=folder/'source_scan.zip'
        pinfo=download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{photo["path"]}',pz,int(photo['bytes']))
        sinfo=download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{scan["path"]}',sz,int(scan['bytes']))
        with zipfile.ZipFile(pz) as z:
            photos=sorted((x for x in z.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in {'.jpg','.jpeg'}),key=lambda x:x.filename.casefold())
            cands=candidates_from_zip(z,photos,detector)
            if len(cands)<5:raise RuntimeError(f'{person}: only {len(cands)} usable RGB images')
            selected=choose_five(cands)
            # Freeze selected RGB input identities before opening any XMP member.
            frozen=[]
            for i,q in enumerate(selected):
                rgb=z.read(q['info']);frozen.append({'slot':i,'archiveName':q['info'].filename,'rgbSha256':hashlib.sha256(rgb).hexdigest(),'yawProxy':q['yaw'],'headBoxArea':q['quality']})
            (folder/'selected_rgb_frozen.json').write_text(json.dumps(frozen,indent=2)+'\n')
            outputs=[]
            for i,(q,fz) in enumerate(zip(selected,frozen)):
                stem=Path(q['info'].filename).stem
                xi=next((x for x in z.infolist() if not x.is_dir() and Path(x.filename).stem.casefold()==stem.casefold() and Path(x.filename).suffix.lower()=='.xmp'),None)
                if xi is None:raise RuntimeError(f'{person}: missing same-basename XMP for {stem}')
                rgb=z.read(q['info']);im=cv2.imdecode(np.frombuffer(rgb,np.uint8),cv2.IMREAD_COLOR);h,w=im.shape[:2]
                cx=q['cx']*w;cy=q['cy']*h;side=max(q['bw'],q['bh'])*2.;xa,ya,xb,yb=round(cx-side/2),round(cy-side/2),round(cx+side/2),round(cy+side/2)
                canvas=np.full((max(1,yb-ya),max(1,xb-xa),3),255,np.uint8);sx0=max(0,xa);sy0=max(0,ya);sx1=min(w,xb);sy1=min(h,yb)
                canvas[sy0-ya:sy1-ya,sx0-xa:sx1-xa]=im[sy0:sy1,sx0:sx1]
                jpg=folder/f'view_{i:02d}.jpg';cv2.imwrite(str(jpg),canvas,[cv2.IMWRITE_JPEG_QUALITY,96])
                scale=min(1.,1600/max(h,w));small=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else im
                sr=segmenter.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
                mask=np.zeros((max(1,yb-ya),max(1,xb-xa)),np.uint8)
                if sr.segmentation_masks:
                    mf=cv2.resize(np.asarray(sr.segmentation_masks[0].numpy_view(),np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
                    mask[sy0-ya:sy1-ya,sx0-xa:sx1-xa]=(mf[sy0:sy1,sx0:sx1]>=.5).astype(np.uint8)*255
                mpth=folder/f'view_{i:02d}.mask.png';cv2.imwrite(str(mpth),mask)
                xp=folder/f'view_{i:02d}.xmp';xp.write_bytes(z.read(xi))
                outputs.append({**fz,'sourceResolution':[w,h],'rgbCropSha256':sha(jpg),'maskSha256':sha(mpth),'xmpSha256':sha(xp),'cropRectXYXY':[xa,ya,xb,yb],'cropShape':[canvas.shape[0],canvas.shape[1]],'xmpArchiveName':xi.filename})
        # Store only the single small LOD2 OBJ, discard the source archive immediately.
        with zipfile.ZipFile(sz) as z:
            oi=next(x for x in z.infolist() if not x.is_dir() and x.filename.lower().endswith('.obj'))
            with z.open(oi) as src,(folder/'scan.obj').open('wb') as dst:shutil.copyfileobj(src,dst)
        pz.unlink(missing_ok=True);sz.unlink(missing_ok=True)
        out={'identity':person,'posePrefix':rec['posePrefix'],'poseType':mr['poseMetadata'].get('pose_type'),'poseId':rec['posePrefix'].rsplit('-Body-',1)[-1],
             'poseMetadataLicense':mr['poseMetadata'].get('license'),'datasetCardLicense':'CC-BY-4.0','selectionRule':'W107 gates and five min/max-yaw quantile slots, closest yaw then largest head-box area; RGB only',
             'sourcePhotoArchive':{**photo,'sha256':pinfo['sha256']},'sourceScanArchive':{**scan,'sha256':sinfo['sha256']},'views':outputs,
             'scanObjSha256':sha(folder/'scan.obj'),'scanObjBytes':(folder/'scan.obj').stat().st_size,'rgbFrozenBeforeXmpRead':True}
        manifest_path.write_text(json.dumps(out,indent=2)+'\n');result.append(out);print(f'{person}: staged five frozen RGB views and paired LOD2 mesh',flush=True)
    summary={'experiment':'agent2_w115_prepare_hsrd9','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'identityCount':len(result),'identities':[{'identity':x['identity'],'poseId':x['poseId'],'views':len(x['views']),'rgbHashes':[v['rgbCropSha256'] for v in x['views']]} for x in result],
             'allRgbSelectionFrozenBeforeXmpRead':all(x['rgbFrozenBeforeXmpRead'] for x in result),'payloadsRemainOnColab':True,'poseLicenseMetadataDiscrepancyCount':sum(x.get('poseMetadataLicense')!='CC-BY-4.0' for x in result),'runtimeSec':round(time.monotonic()-t0,1)}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
