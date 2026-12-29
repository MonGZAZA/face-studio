"""W113: validate one fixed XMP camera-to-scan transform over five selected views."""
from __future__ import annotations
import hashlib, json, re, time, urllib.request, zipfile
from pathlib import Path
import cv2, mediapipe as mp, numpy as np, torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT=Path('/content/workspace'); WORK=ROOT/'agent2_w113_registration_audit'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w113_five_view_xmp_registration_audit_result.json'
REPO='digitalrealitylab/HSRD-100'; PREFIX='data/HSR0040/HSR0040-Body-004'
TASK=ROOT/'agent2_w107_hsrd_pilot/pose_landmarker_full.task'

def download(url,path,expected):
    h=hashlib.sha256();n=0;req=urllib.request.Request(url,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
    with urllib.request.urlopen(req,timeout=300) as src,path.open('wb') as dst:
        while True:
            b=src.read(8*1024*1024)
            if not b:break
            dst.write(b);h.update(b);n+=len(b)
    if n!=expected:raise RuntimeError(f'archive size mismatch {n}!={expected}')
    return {'bytes':n,'sha256':h.hexdigest()}

def attr(s,k):
    m=re.search(rf'xcr:{k}="([^"]+)"',s)
    if not m:raise RuntimeError(f'missing {k}')
    return m.group(1)

def elem(s,k,n):
    m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
    if not m:raise RuntimeError(f'missing {k}')
    a=np.fromstring(m.group(1),sep=' ')
    if len(a)!=n:raise RuntimeError(f'{k} expected {n}, got {len(a)}')
    return a

def main():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W113 requires Colab L4')
    start=time.monotonic();WORK.mkdir(parents=True,exist_ok=True)
    treeurl=f'https://huggingface.co/api/datasets/{REPO}/tree/main/{PREFIX}?recursive=true&expand=true'
    with urllib.request.urlopen(treeurl,timeout=90) as r:tree=json.loads(r.read())
    photo=next(x for x in tree if x.get('path','').endswith('-Photos.zip') and (x.get('size') or 0)>1000)
    scan=next(x for x in tree if x.get('path','').endswith('-Scan-LOD2.zip') and (x.get('size') or 0)>1000)
    pz=WORK/'agent2_photos.zip';sz=WORK/'agent2_scan.zip'
    ph=download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{photo["path"]}',pz,int(photo['size']))
    sh=download(f'https://huggingface.co/datasets/{REPO}/resolve/main/{scan["path"]}',sz,int(scan['size']))
    selected=['HSR0040-Body-004_BC01','HSR0040-Body-004_C01','HSR0040-Body-004_A17','HSR0040-Body-004_F06','HSR0040-Body-004_F04']
    with zipfile.ZipFile(sz) as z:
        oi=next(x for x in z.infolist() if x.filename.lower().endswith('.obj'));pts=[]
        with z.open(oi) as f:
            for line in f:
                if line.startswith(b'v '):
                    v=line.decode('ascii','ignore').split()
                    if len(v)>=4:pts.append([float(v[1]),float(v[2]),float(v[3])])
    pts=np.asarray(pts,float)
    with zipfile.ZipFile(pz) as z:
        members={x.filename.casefold():x for x in z.infolist() if not x.is_dir()}
        results=[]
        opts=vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),
            running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=True)
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            for stem in selected:
                image_info=next((x for k,x in members.items() if Path(k).stem.casefold()==stem.casefold() and Path(k).suffix.lower() in {'.jpg','.jpeg'}),None)
                xmp_info=next((x for k,x in members.items() if Path(k).stem.casefold()==stem.casefold() and Path(k).suffix.lower()=='.xmp'),None)
                if image_info is None or xmp_info is None:raise RuntimeError(f'missing paired image/XMP {stem}')
                rgbbytes=z.read(image_info);xmp=z.read(xmp_info).decode('utf-8');im=cv2.imdecode(np.frombuffer(rgbbytes,np.uint8),cv2.IMREAD_COLOR)
                h,w=im.shape[:2];scale=min(1.0,1600/max(h,w));small=cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else im
                det=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
                if not det.pose_landmarks:raise RuntimeError(f'no image-only pose detection for {stem}')
                if not det.segmentation_masks:raise RuntimeError(f'no image-only segmentation for {stem}')
                mask=cv2.resize(np.asarray(det.segmentation_masks[0].numpy_view(),np.float32),(w,h),interpolation=cv2.INTER_LINEAR)>=.5
                R=elem(xmp,'Rotation',9).reshape(3,3);C=elem(xmp,'Position',3)
                f35=float(attr(xmp,'FocalLength35mm'));ppu=float(attr(xmp,'PrincipalPointU'));ppv=float(attr(xmp,'PrincipalPointV'))
                fpx=f35/36*w;cx=w*(.5+ppu);cy=h*(.5+ppv)
                # RealityCapture XMP R is applied as a world-to-camera rotation; C is camera center.
                cam=(pts-C)@R.T;positive=cam[:,2]>1e-6
                u=np.full(len(cam),np.nan);v=np.full(len(cam),np.nan)
                u[positive]=fpx*cam[positive,0]/cam[positive,2]+cx
                v[positive]=fpx*cam[positive,1]/cam[positive,2]+cy
                inside=positive&(u>=0)&(u<w)&(v>=0)&(v<h)
                ix=np.clip(np.nan_to_num(np.rint(u),nan=0).astype(np.int64),0,w-1);iy=np.clip(np.nan_to_num(np.rint(v),nan=0).astype(np.int64),0,h-1)
                fg=inside&mask[iy,ix]
                lm=det.pose_landmarks[0];ids=[0,1,2,3,4,5,6,7,8,9,10]
                hx=np.array([lm[i].x*w for i in ids]);hy=np.array([lm[i].y*h for i in ids])
                bx0,bx1=hx.min(),hx.max();by0,by1=hy.min(),hy.max();mx=max(20,(bx1-bx0)*.8);my=max(20,(by1-by0)*.8)
                headbox=[max(0,float(bx0-mx)),max(0,float(by0-my)),min(w,float(bx1+mx)),min(h,float(by1+my))]
                top=pts[:,2]>=np.quantile(pts[:,2],.94);headinside=inside&top
                headhit=headinside&(u>=headbox[0])&(u<=headbox[2])&(v>=headbox[1])&(v<=headbox[3])
                results.append({'camera':stem,'imageShape':[h,w],'imageSha256':hashlib.sha256(rgbbytes).hexdigest(),
                    'posePrior':attr(xmp,'PosePrior'),'coordinates':attr(xmp,'Coordinates'),'calibrationPrior':attr(xmp,'CalibrationPrior'),
                    'projectedVertexFractionInFrame':float(inside.mean()),
                    'projectedVertexForegroundAgreement':float(fg.sum()/inside.sum()) if inside.any() else None,
                    'projectedTopSixPercentHeadboxAgreement':float(headhit.sum()/headinside.sum()) if headinside.any() else None,
                    'imageOnlyForegroundFraction':float(mask.mean()),'headBoxPx':headbox})
    pz.unlink(missing_ok=True);sz.unlink(missing_ok=True)
    result={'experiment':'agent2_w113_five_view_xmp_registration_audit','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),
        'posePrefix':PREFIX,'viewCount':len(results),'fixedTransform':'x_camera = R_world_to_camera * (x_world - camera_center); no fit or optimization',
        'selectedViewRule':'the exact five RGB views previously selected by image-only MediaPipe pose-yaw quantiles',
        'views':results,'photoArchive':ph,'scanArchive':sh,'archivesRemovedAfterInspection':True,
        'runtimeSec':round(time.monotonic()-start,2),
        'claimBoundary':'five-view camera/scan registration feasibility only; XMP is used only by evaluator diagnostics and never passed to a reconstruction model; no accuracy score'}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
