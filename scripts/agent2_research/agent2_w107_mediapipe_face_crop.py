"""W107: image-only MediaPipe crop for five HSRD RGB views on Colab L4."""
from __future__ import annotations
import json, time
from pathlib import Path
import cv2, mediapipe as mp, urllib.request
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT=Path('/content/workspace')
SRC=ROOT/'agent2_w107_hsrd_pilot/five_rgb'
OUTDIR=ROOT/'agent2_w107_hsrd_pilot/face_crops'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w107_mediapipe_face_crop_result.json'
TASK=ROOT/'agent2_w107_hsrd_pilot/pose_landmarker_full.task'
TASK_URL='https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task'

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W107 MediaPipe processing must run on Colab Pro NVIDIA L4')
    files=sorted(SRC.glob('*.jpg'))
    if len(files)!=5: raise RuntimeError(f'Expected exactly 5 JPEGs, got {len(files)}')
    OUTDIR.mkdir(parents=True,exist_ok=True)
    if not TASK.exists():
        req=urllib.request.Request(TASK_URL,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
        with urllib.request.urlopen(req,timeout=90) as response:TASK.write_bytes(response.read())
    details=[]
    options=vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),
        running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=False)
    with vision.PoseLandmarker.create_from_options(options) as mesh:
        for p in files:
            image=cv2.imread(str(p),cv2.IMREAD_COLOR)
            if image is None: raise RuntimeError(f'Could not decode {p.name}')
            h,w=image.shape[:2]
            scale=min(1.0,1600/max(h,w))
            small=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else image
            rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
            res=mesh.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
            if not res.pose_landmarks:
                details.append({'name':p.name,'detected':False,'width':w,'height':h})
                continue
            lm=res.pose_landmarks[0]
            ids=[0,1,2,3,4,5,6,7,8,9,10]
            xs=np.array([lm[i].x for i in ids]);ys=np.array([lm[i].y for i in ids])
            x0,x1=float(xs.min()),float(xs.max());y0,y1=float(ys.min()),float(ys.max())
            # Image-only yaw proxy: nose shift relative to the outer eye span.
            eye_mid=(lm[2].x+lm[5].x)/2; eye_span=max(abs(lm[2].x-lm[5].x),1e-5)
            yaw_proxy=float((lm[0].x-eye_mid)/(eye_span/2))
            # Pose Landmarker returns nose, eyes, ears, and mouth corners. Expand this
            # image-only head box to retain hairline, jaw, and some neck context.
            side=max((x1-x0)*w,(y1-y0)*h)*2.0
            cx=(x0+x1)*w/2;cy=(y0+y1)*h/2
            xa=round(cx-side/2);ya=round(cy-side/2);xb=round(cx+side/2);yb=round(cy+side/2)
            canvas=np.full((yb-ya,xb-xa,3),255,dtype=np.uint8)
            sx0=max(0,xa);sy0=max(0,ya);sx1=min(w,xb);sy1=min(h,yb)
            canvas[sy0-ya:sy1-ya,sx0-xa:sx1-xa]=image[sy0:sy1,sx0:sx1]
            dest=OUTDIR/p.name
            cv2.imwrite(str(dest),canvas,[cv2.IMWRITE_JPEG_QUALITY,96])
            details.append({'name':p.name,'detected':True,'crop':dest.name,'yawProxy':yaw_proxy,
                'faceWidthFraction':x1-x0,'faceHeightFraction':y1-y0,'cropSidePx':int(side),
                'cropBytes':dest.stat().st_size,'sourceWidth':w,'sourceHeight':h})
    found=[x for x in details if x.get('detected')]
    result={'status':'COMPLETE','experiment':'agent2_w107_mediapipe_face_crop','gpu':torch.cuda.get_device_name(0),
        'inputCount':len(files),'detectedCount':len(found),'yawProxyRange':([min(x['yawProxy'] for x in found),max(x['yawProxy'] for x in found)] if found else None),
        'views':details,'retainedCropsOnColab':str(OUTDIR),
        'claimBoundary':'image-only face detection/cropping feasibility; no camera metadata, model checkpoint, or geometry scoring'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
