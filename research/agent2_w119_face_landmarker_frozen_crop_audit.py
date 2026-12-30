"""W119: face-specific image-only detector support on frozen W115 RGB crops."""
from __future__ import annotations
import hashlib,json,time,traceback,re,urllib.request
from pathlib import Path
import cv2,mediapipe as mp,numpy as np,torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged';WORK=ROOT/'agent2_w119';TASK=WORK/'face_landmarker.task';OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w119_face_landmarker_frozen_crop_audit_result.json'
TASK_URL='https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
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
 if len(a)!=n:raise RuntimeError(f'XMP {k}: expected {n}, got {len(a)}')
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
def boxstats(b):
 x0,y0,x1,y1=b;return {'boxXYXY':[float(x0),float(y0),float(x1),float(y1)],'centerXY':[float((x0+x1)/2),float((y0+y1)/2)],'widthPx':float(x1-x0),'heightPx':float(y1-y0)}
def iou(a,b):
 x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3]);inter=max(0,x1-x0)*max(0,y1-y0);aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);bb=max(0,b[2]-b[0])*max(0,b[3]-b[1]);return float(inter/max(1e-9,aa+bb-inter))
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W119 requires Colab NVIDIA L4')
 t0=time.monotonic();WORK.mkdir(parents=True,exist_ok=True)
 if not TASK.exists():
  req=urllib.request.Request(TASK_URL,headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
  with urllib.request.urlopen(req,timeout=120) as src,TASK.open('wb') as dst:
   while True:
    b=src.read(4*1024*1024)
    if not b:break
    dst.write(b)
 task_info={'bytes':TASK.stat().st_size,'sha256':sha(TASK),'source':TASK_URL}
 folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9:raise RuntimeError(f'expected nine staged subjects, got {len(folders)}')
 opts=vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),running_mode=vision.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=False,output_facial_transformation_matrixes=False)
 image_rows=[]
 with vision.FaceLandmarker.create_from_options(opts) as detector:
  for folder in folders:
   rec=json.loads((folder/'agent2_manifest.json').read_text())
   for i,v in enumerate(rec['views']):
    p=folder/f'view_{i:02d}.jpg'
    if sha(p)!=v['rgbCropSha256']:raise RuntimeError(f'frozen RGB hash mismatch {rec["identity"]}:{i}')
    im=cv2.imread(str(p),cv2.IMREAD_COLOR)
    if im is None:raise RuntimeError(f'cannot read RGB crop {p}')
    h,w=im.shape[:2];res=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)));boxes=[];x0,y0,x1,y1=v['cropRectXYXY']
    for face in res.face_landmarks:
     xx=np.array([x0+q.x*(x1-x0) for q in face]);yy=np.array([y0+q.y*(y1-y0) for q in face]);boxes.append([float(xx.min()),float(yy.min()),float(xx.max()),float(yy.max())])
    image_rows.append({'identity':rec['identity'],'poseId':rec['poseId'],'slot':i,'camera':v['archiveName'],'cropSha256':v['rgbCropSha256'],'faceCount':len(boxes),'rgbFaceBoxesSourceXYXY':boxes,'cropRectXYXY':[x0,y0,x1,y1],'cropPixels':[w,h]})
   print(f'{rec["identity"]}: five RGB-only face detections frozen',flush=True)
 # All face detections are now recorded before any XMP/mesh has been opened.
 result_rows=[];mesh_cache={}
 for folder in folders:
  rec=json.loads((folder/'agent2_manifest.json').read_text());pts=mesh(folder/'scan.obj');top=pts[:,2]>=np.quantile(pts[:,2],.94)
  for i,v in enumerate(rec['views']):
   row=image_rows[len(result_rows)];xp=folder/f'view_{i:02d}.xmp'
   if sha(xp)!=v['xmpSha256']:raise RuntimeError(f'frozen XMP hash mismatch {rec["identity"]}:{i}')
   s=xp.read_text(errors='ignore');R=xval(s,'Rotation',9).reshape(3,3);C=xval(s,'Position',3);w,h=v['sourceResolution'];fpx=xattr(s,'FocalLength35mm')/36*w;ppu=xattr(s,'PrincipalPointU');ppv=xattr(s,'PrincipalPointV')
   d=xdist(s);cam=(pts-C)@R.T;z=cam[:,2];use=top&(z>1e-5);xn=cam[use,0]/z[use];yn=cam[use,1]/z[use];r2=xn*xn+yn*yn;rad=1+d[0]*r2+d[1]*r2*r2+d[2]*r2*r2*r2;u=fpx*xn*rad+w*(.5+ppu);q=fpx*yn*rad+h*(.5+ppv);inside=(u>=0)&(u<w)&(q>=0)&(q<h)
   sb=[float(u[inside].min()),float(q[inside].min()),float(u[inside].max()),float(q[inside].max())] if inside.any() else None;scan=boxstats(sb) if sb else None
   comps=[]
   for ib in row['rgbFaceBoxesSourceXYXY']:
    if scan:
     ic=np.array([(ib[0]+ib[2])/2,(ib[1]+ib[3])/2]);sc=np.array(scan['centerXY']);diag=max(1.,float(np.hypot(ib[2]-ib[0],ib[3]-ib[1])));comps.append({'iou':iou(ib,sb),'centerDistancePx':float(np.linalg.norm(ic-sc)),'centerDistanceInRgbBoxDiagonals':float(np.linalg.norm(ic-sc)/diag)})
   result_rows.append({**row,'scanHeadBox':scan,'scanHeadVertexCountInSource':int(inside.sum()),'comparisons':comps})
  print(f'{rec["identity"]}: projected scan head proxies compared',flush=True)
 detections=[r for r in result_rows if r['faceCount']>0];pairs=[c for r in detections for c in r['comparisons']]
 summary={'viewCount':len(result_rows),'faceDetectorViews':len(detections),'faceDetectorRate':len(detections)/max(1,len(result_rows)),'projectedScanHeadBoxViews':sum(r['scanHeadBox'] is not None for r in result_rows),'comparableViewCount':len(detections),'centerDistancePxMedian':float(np.median([c['centerDistancePx'] for c in pairs])) if pairs else None,'centerDistancePxMean':float(np.mean([c['centerDistancePx'] for c in pairs])) if pairs else None,'boxIoUMedian':float(np.median([c['iou'] for c in pairs])) if pairs else None,'noFaceDetection':[{'identity':r['identity'],'slot':r['slot'],'camera':r['camera']} for r in result_rows if r['faceCount']==0]}
 result={'experiment':'agent2_w119_face_landmarker_frozen_crop_audit','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'faceLandmarkerTask':task_info,'imageOnlyPassCompletedBeforeXmpRead':True,'scanProjection':'Brown3 radial distortion','summary':summary,'views':result_rows,'runtimeSec':round(time.monotonic()-t0,1),'claimBoundary':'detector support diagnostic only; no crop changes, model accuracy claims, or CGF metric'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'summary':summary,'task':task_info},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w119_face_landmarker_frozen_crop_audit','status':'FAILED','error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
