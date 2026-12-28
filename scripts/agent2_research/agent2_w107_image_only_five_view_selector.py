"""W107: MediaPipe image-only five-view selection from one HSRD pose."""
from __future__ import annotations
import hashlib, json, time, urllib.request, zipfile
from pathlib import Path
import cv2, mediapipe as mp, numpy as np, torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT=Path('/content/workspace')
WORK=ROOT/'agent2_w107_hsrd_pilot'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w107_image_only_five_view_selector_result.json'
REPO='digitalrealitylab/HSRD-100'
PREFIX='data/HSR0040/HSR0040-Body-004'
PHOTO_SUFFIX='-Photos.zip'
TASK=WORK/'pose_landmarker_full.task'
TASK_URL='https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task'

def download(url,path,expected):
    h=hashlib.sha256();n=0
    req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=300) as src,path.open('wb') as dst:
        while True:
            b=src.read(8*1024*1024)
            if not b:break
            dst.write(b);h.update(b);n+=len(b)
            if n%(128*1024*1024)<len(b):print(f'photo archive: {n}/{expected}',flush=True)
    if n!=expected:raise RuntimeError(f'photo archive size mismatch: {n} != {expected}')
    return {'bytes':n,'sha256':h.hexdigest()}

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W107 selector must run on Colab Pro NVIDIA L4')
    t0=time.monotonic();WORK.mkdir(parents=True,exist_ok=True)
    api=f'https://huggingface.co/api/datasets/{REPO}/tree/main/{PREFIX}?recursive=true&expand=true'
    req=urllib.request.Request(api,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=90) as r:tree=json.loads(r.read())
    photo=next(x for x in tree if x.get('path','').endswith(PHOTO_SUFFIX) and (x.get('size') or 0)>1000)
    archive=WORK/'selector_photos.zip'
    photo_hash=download(f"https://huggingface.co/datasets/{REPO}/resolve/main/{photo['path']}",archive,int(photo['size']))
    if not TASK.exists():
        req=urllib.request.Request(TASK_URL,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
        with urllib.request.urlopen(req,timeout=90) as r:TASK.write_bytes(r.read())
    candidates=[]
    with zipfile.ZipFile(archive) as z:
        photos=sorted((x for x in z.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in {'.jpg','.jpeg'}),key=lambda x:x.filename.casefold())
        opts=vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),
            running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=False)
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            for i,info in enumerate(photos):
                raw=z.read(info);image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                if image is None:continue
                h,w=image.shape[:2];scale=min(1.0,1600/max(h,w))
                small=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else image
                rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
                result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                if not result.pose_landmarks:continue
                lm=result.pose_landmarks[0]
                ids=[0,1,2,3,4,5,6,7,8,9,10]
                xs=np.array([lm[j].x for j in ids]);ys=np.array([lm[j].y for j in ids])
                x0,x1=float(xs.min()),float(xs.max());y0,y1=float(ys.min()),float(ys.max())
                eye_span=max(abs(lm[2].x-lm[5].x),1e-5)
                yaw=float((lm[0].x-(lm[2].x+lm[5].x)/2)/(eye_span/2))
                box_w=max(1.0,(x1-x0)*w);box_h=max(1.0,(y1-y0)*h)
                nose_vis=float(getattr(lm[0],'visibility',1.0))
                eye_vis=max(float(getattr(lm[2],'visibility',1.0)),float(getattr(lm[5],'visibility',1.0)))
                # Extreme ratios indicate collapsed eye span/profile-landmark failure.
                if abs(yaw)>2.0 or nose_vis<.2 or eye_vis<.12 or max(box_w,box_h)<120:continue
                candidates.append({'idx':i,'name':info.filename,'yaw':yaw,'quality':box_w*box_h,
                    'boxW':box_w,'boxH':box_h,'w':w,'h':h,'cx':(x0+x1)/2,'cy':(y0+y1)/2,'raw':raw})
                if (i+1)%16==0:print(f'processed {i+1}/{len(photos)} camera photos; detections={len(candidates)}',flush=True)
    if len(candidates)<5:
        archive.unlink(missing_ok=True)
        result={'status':'FAILED','experiment':'agent2_w107_image_only_five_view_selector',
            'error':f'Only {len(candidates)} images with usable pose/head landmarks; need 5',
            'photoCount':len(photos),'downloadedAndRemovedBytes':int(photo['size']),
            'claimBoundary':'no model inference or geometry score'}
        OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,indent=2),flush=True);return
    candidates.sort(key=lambda q:q['yaw'])
    targets=np.linspace(candidates[0]['yaw'],candidates[-1]['yaw'],5)
    selected=[];used=set()
    for target in targets:
        choices=[q for q in candidates if q['idx'] not in used]
        pick=min(choices,key=lambda q:(abs(q['yaw']-target),-q['quality']))
        selected.append(pick);used.add(pick['idx'])
    cropdir=WORK/'image_selected_face_crops'
    import shutil;shutil.rmtree(cropdir,ignore_errors=True);cropdir.mkdir(parents=True)
    outputs=[]
    for i,q in enumerate(selected):
        image=cv2.imdecode(np.frombuffer(q['raw'],np.uint8),cv2.IMREAD_COLOR)
        # Pose landmark box center is the head; expand to include forehead, jaw and neck.
        h,w=image.shape[:2]
        scale=min(1.0,1600/max(h,w))
        small=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else image
        cx=q['cx']*w;cy=q['cy']*h
        side=max(q['boxW'],q['boxH'])*2.0
        xa,ya,xb,yb=round(cx-side/2),round(cy-side/2),round(cx+side/2),round(cy+side/2)
        canvas=np.full((max(1,yb-ya),max(1,xb-xa),3),255,np.uint8)
        sx0=max(0,xa);sy0=max(0,ya);sx1=min(w,xb);sy1=min(h,yb)
        canvas[sy0-ya:sy1-ya,sx0-xa:sx1-xa]=image[sy0:sy1,sx0:sx1]
        outpath=cropdir/f'view_{i:02d}.jpg';cv2.imwrite(str(outpath),canvas,[cv2.IMWRITE_JPEG_QUALITY,96])
        maskopts=vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),
            running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=True)
        with vision.PoseLandmarker.create_from_options(maskopts) as segdet:
            segres=segdet.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
        mask_path=cropdir/f'view_{i:02d}.mask.png'
        if segres.segmentation_masks:
            mask_small=np.asarray(segres.segmentation_masks[0].numpy_view(),dtype=np.float32)
            mask_full=cv2.resize(mask_small,(w,h),interpolation=cv2.INTER_LINEAR)
            mask_canvas=np.zeros((max(1,yb-ya),max(1,xb-xa)),dtype=np.uint8)
            mask_canvas[sy0-ya:sy1-ya,sx0-xa:sx1-xa]=(mask_full[sy0:sy1,sx0:sx1]>=.5).astype(np.uint8)*255
            cv2.imwrite(str(mask_path),mask_canvas)
            mask_support=float((mask_canvas>0).mean())
        else: mask_support=None
        outputs.append({'archiveName':q['name'],'yawProxy':q['yaw'],'headBoxWidthPx':round(q['boxW']),
            'headBoxHeightPx':round(q['boxH']),'sourceResolution':[q['w'],q['h']],
            'cropResolution':[canvas.shape[1],canvas.shape[0]],'cropBytes':outpath.stat().st_size,
            'sha256':hashlib.sha256(outpath.read_bytes()).hexdigest(),'maskExists':mask_path.exists(),
            'maskSupportFraction':mask_support,'maskBytes':mask_path.stat().st_size if mask_path.exists() else None})
    archive.unlink(missing_ok=True)
    result={'status':'COMPLETE','experiment':'agent2_w107_image_only_five_view_selector',
        'gpu':torch.cuda.get_device_name(0),'photoCount':len(photos),'usablePoseCount':len(candidates),
        'selectedFiveViews':outputs,'yawProxySpan':float(candidates[-1]['yaw']-candidates[0]['yaw']),
        'selection':'five quantiles of MediaPipe Pose image-only head-yaw proxy; camera calibration and XMP were not read or supplied',
        'retainedCropsAndRGBDerivedMasksOnColab':str(cropdir),'archiveBytesDownloadedThenRemoved':int(photo['size']),
        'archiveSha256':photo_hash['sha256'],'runtimeSec':round(time.monotonic()-t0,2),
        'claimBoundary':'single-pose view selection and face crop only; no reconstruction or accuracy claim'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
