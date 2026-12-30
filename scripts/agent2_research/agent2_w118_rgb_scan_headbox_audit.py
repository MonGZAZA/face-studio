"""W118: compare RGB-only head detections with XMP-projected LOD2 head bounds."""
from __future__ import annotations
import hashlib,json,time,traceback,re
from pathlib import Path
import cv2,mediapipe as mp,numpy as np,torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged';TASK=ROOT/'agent2_w107_hsrd_pilot/pose_landmarker_full.task';OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w118_rgb_scan_headbox_audit_result.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def xval(s,k,n):
 m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
 if not m:m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP {k}')
 a=np.fromstring(m.group(1),sep=' ')
 if len(a)!=n:raise RuntimeError(f'XMP {k}: expected {n} numbers, got {len(a)}')
 return a
def xattr(s,k):
 m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP attribute {k}')
 return float(m.group(1))
def xdist(s):
 m=re.search(r'xcr:DistortionModel="([^"]+)"',s);c=re.search(r'<xcr:DistortionCoeficients>([^<]+)</xcr:DistortionCoeficients>',s)
 if not m or m.group(1).lower()!='brown3' or not c:raise RuntimeError('expected Brown3 XMP distortion')
 d=np.fromstring(c.group(1),sep=' ')
 if len(d)!=6 or not np.allclose(d[3:],0,atol=1e-12):raise RuntimeError('unsupported Brown3 coefficients')
 return d
def mesh(path):
 v=[]
 with path.open('rb') as f:
  for line in f:
   if line.startswith(b'v '):
    a=line.decode('ascii','ignore').split()
    if len(a)>=4:v.append([float(a[1]),float(a[2]),float(a[3])])
 return np.asarray(v,np.float64)
def box_stats(box):
 x0,y0,x1,y1=box
 return {'boxXYXY':[float(x0),float(y0),float(x1),float(y1)],'widthPx':float(max(0,x1-x0)),'heightPx':float(max(0,y1-y0)),'centerXY':[float((x0+x1)/2),float((y0+y1)/2)]}
def iou(a,b):
 ix0=max(a[0],b[0]);iy0=max(a[1],b[1]);ix1=min(a[2],b[2]);iy1=min(a[3],b[3]);inter=max(0,ix1-ix0)*max(0,iy1-iy0)
 aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);bb=max(0,b[2]-b[0])*max(0,b[3]-b[1]);return float(inter/max(1e-9,aa+bb-inter))
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W118 requires Colab NVIDIA L4')
 if not TASK.exists():raise RuntimeError('W107 MediaPipe task asset missing')
 t0=time.monotonic();folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9:raise RuntimeError(f'expected nine staged subjects, got {len(folders)}')
 opts=vision.PoseLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),running_mode=vision.RunningMode.IMAGE,num_poses=1,output_segmentation_masks=False)
 rows=[]
 with vision.PoseLandmarker.create_from_options(opts) as detector:
  for folder in folders:
   rec=json.loads((folder/'agent2_manifest.json').read_text());points=mesh(folder/'scan.obj')
   if len(points)==0:raise RuntimeError(f'empty scan {rec["identity"]}')
   top=points[:,2]>=np.quantile(points[:,2],.94)
   for i,v in enumerate(rec['views']):
    ip=folder/f'view_{i:02d}.jpg';mpath=folder/f'view_{i:02d}.mask.png';xp=folder/f'view_{i:02d}.xmp'
    if sha(ip)!=v['rgbCropSha256'] or sha(mpath)!=v['maskSha256'] or sha(xp)!=v['xmpSha256']:raise RuntimeError(f'frozen hash mismatch {rec["identity"]}:{i}')
    image=cv2.imread(str(ip),cv2.IMREAD_COLOR)
    if image is None:raise RuntimeError(f'cannot read frozen crop {ip}')
    ih,iw=image.shape[:2];det=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
    x0,y0,x1,y1=v['cropRectXYXY'];imageBox=None
    if det.pose_landmarks:
     lm=det.pose_landmarks[0];ids=[0,1,2,3,4,5,6,7,8,9,10];xx=np.array([x0+lm[j].x*(x1-x0) for j in ids]);yy=np.array([y0+lm[j].y*(y1-y0) for j in ids]);imageBox=[float(xx.min()),float(yy.min()),float(xx.max()),float(yy.max())]
    # Freeze the RGB-only measurement before opening evaluator XMP/mesh information.
    imageResult={'detected':imageBox is not None,'rgbHeadBox':box_stats(imageBox) if imageBox else None,'cropRectXYXY':[x0,y0,x1,y1],'cropPixels':[iw,ih]}
    s=xp.read_text(errors='ignore');R=xval(s,'Rotation',9).reshape(3,3);C=xval(s,'Position',3);w,h=v['sourceResolution'];f35=xattr(s,'FocalLength35mm');ppu=xattr(s,'PrincipalPointU');ppv=xattr(s,'PrincipalPointV');fpx=f35/36*w
    d=xdist(s);cam=(points-C)@R.T;z=cam[:,2];use=top&(z>1e-5);xn=cam[use,0]/z[use];yn=cam[use,1]/z[use];r2=xn*xn+yn*yn;rad=1+d[0]*r2+d[1]*r2*r2+d[2]*r2*r2*r2;u=fpx*xn*rad+w*(.5+ppu);q=fpx*yn*rad+h*(.5+ppv);inside=(u>=0)&(u<w)&(q>=0)&(q<h)
    scanBox=[float(u[inside].min()),float(q[inside].min()),float(u[inside].max()),float(q[inside].max())] if inside.any() else None
    scanResult={'topSixPercentVertexCount':int(top.sum()),'positiveCameraDepthTopVertices':int(use.sum()),'sourceFrameTopVertices':int(inside.sum()),'scanHeadBox':box_stats(scanBox) if scanBox else None}
    if imageBox and scanBox:
     ic=np.array([(imageBox[0]+imageBox[2])/2,(imageBox[1]+imageBox[3])/2]);sc=np.array([(scanBox[0]+scanBox[2])/2,(scanBox[1]+scanBox[3])/2]);diag=max(1.,float(np.hypot(imageBox[2]-imageBox[0],imageBox[3]-imageBox[1])))
     comparison={'boxIoU':iou(imageBox,scanBox),'centerDistancePx':float(np.linalg.norm(ic-sc)),'centerDistanceInRgbBoxDiagonals':float(np.linalg.norm(ic-sc)/diag),'scanBoundsIntersectRgbHeadBox':bool(iou(imageBox,scanBox)>0)}
    else:comparison=None
    rows.append({'identity':rec['identity'],'poseId':rec['poseId'],'slot':i,'camera':v['archiveName'],'cropSha256':v['rgbCropSha256'],'imageOnly':imageResult,'projectedScan':scanResult,'comparison':comparison})
   print(f'{rec["identity"]}: 5 RGB/scan head-box comparisons',flush=True)
 detected=[r for r in rows if r['comparison'] is not None];d=[r['comparison']['centerDistancePx'] for r in detected];ov=[r['comparison']['boxIoU'] for r in detected]
 summary={'viewCount':len(rows),'imageDetectorCount':sum(r['imageOnly']['detected'] for r in rows),'projectedScanHeadBoxCount':sum(r['projectedScan']['scanHeadBox'] is not None for r in rows),'comparableViewCount':len(detected),'centerDistancePxMedian':float(np.median(d)) if d else None,'centerDistancePxMean':float(np.mean(d)) if d else None,'boxIouMedian':float(np.median(ov)) if ov else None,'viewsWithNoScanHeadProjection':[{'identity':r['identity'],'slot':r['slot'],'camera':r['camera']} for r in rows if r['projectedScan']['scanHeadBox'] is None]}
 result={'experiment':'agent2_w118_rgb_scan_headbox_audit','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'protocol':'image-only head boxes frozen before XMP/mesh access; top 6 percent world-Z mesh vertices projected by fixed XMP with Brown3','summary':summary,'views':rows,'runtimeSec':round(time.monotonic()-t0,1),'claimBoundary':'alignment diagnostic only; no crop changes, accuracy correction, or CGF 5,023-point result'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'summary':summary},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w118_rgb_scan_headbox_audit','status':'FAILED','error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
