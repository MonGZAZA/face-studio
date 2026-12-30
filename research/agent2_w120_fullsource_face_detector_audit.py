"""W120: Face Landmarker on the original 45 selected HSRD source JPEGs."""
from __future__ import annotations
import hashlib,json,time,traceback,urllib.request,zipfile,re
from pathlib import Path
import cv2,mediapipe as mp,numpy as np,torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged';WORK=ROOT/'agent2_w120';TASK=ROOT/'agent2_w119/face_landmarker.task';W119=ROOT/'artifacts/agent2_colab_explorer/agent2_w119_face_landmarker_frozen_crop_audit_result.json';OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w120_fullsource_face_detector_audit_result.json'
REPO='digitalrealitylab/HSRD-100'
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def xv(s,k,n):
 import re
 m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
 if not m:m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP {k}')
 a=np.fromstring(m.group(1),sep=' ')
 if len(a)!=n:raise RuntimeError(f'bad XMP {k} length {len(a)}')
 return a
def xa(s,k):
 import re
 m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP attribute {k}')
 return float(m.group(1))
def xd(s):
 m=re.search(r'xcr:DistortionModel="([^"]+)"',s);c=re.search(r'<xcr:DistortionCoeficients>([^<]+)</xcr:DistortionCoeficients>',s)
 if not m or m.group(1).lower()!='brown3' or not c:raise RuntimeError('expected Brown3 XMP distortion')
 d=np.fromstring(c.group(1),sep=' ')
 if len(d)!=6 or not np.allclose(d[3:],0,atol=1e-12):raise RuntimeError('unsupported Brown3 coefficients')
 return d
def vertices(path):
 out=[]
 with path.open('rb') as f:
  for line in f:
   if line.startswith(b'v '):
    a=line.decode('ascii','ignore').split()
    if len(a)>=4:out.append([float(a[1]),float(a[2]),float(a[3])])
 return np.asarray(out,np.float64)
def stats(b):
 x0,y0,x1,y1=b;return {'boxXYXY':[float(x0),float(y0),float(x1),float(y1)],'centerXY':[float((x0+x1)/2),float((y0+y1)/2)],'widthPx':float(x1-x0),'heightPx':float(y1-y0)}
def iou(a,b):
 x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3]);inter=max(0,x1-x0)*max(0,y1-y0);aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);bb=max(0,b[2]-b[0])*max(0,b[3]-b[1]);return float(inter/max(1e-9,aa+bb-inter))
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W120 requires Colab NVIDIA L4')
 t0=time.monotonic();WORK.mkdir(parents=True,exist_ok=True)
 if not TASK.exists():raise RuntimeError('W119 Face Landmarker task missing on Colab')
 prior=json.loads(W119.read_text());taskhash=sha_file(TASK)
 if taskhash!=prior['faceLandmarkerTask']['sha256']:raise RuntimeError('Face Landmarker asset hash differs from W119')
 folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9:raise RuntimeError(f'expected nine frozen identity folders, got {len(folders)}')
 opt=vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(TASK)),running_mode=vision.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=False,output_facial_transformation_matrixes=False)
 source_rows=[];downloaded=[]
 # Phase A is RGB-only across all identities. No XMP/mesh is opened in this loop.
 with vision.FaceLandmarker.create_from_options(opt) as detector:
  for folder in folders:
   rec=json.loads((folder/'agent2_manifest.json').read_text());src=rec['sourcePhotoArchive'];arc=WORK/f'{rec["identity"]}_photos.zip';h=hashlib.sha256();n=0
   req=urllib.request.Request(f'https://huggingface.co/datasets/{REPO}/resolve/main/{src["path"]}',headers={'User-Agent':'FaceStudio-Agent2-research/1.0'})
   with urllib.request.urlopen(req,timeout=300) as remote,arc.open('wb') as dst:
    while True:
     b=remote.read(8*1024*1024)
     if not b:break
     dst.write(b);h.update(b);n+=len(b)
   if n!=int(src['bytes']):raise RuntimeError(f'{rec["identity"]}: source archive bytes {n}!={src["bytes"]}')
   ah=h.hexdigest();targets={v['archiveName'].casefold(): (i,v) for i,v in enumerate(rec['views'])}
   with zipfile.ZipFile(arc) as z:
    members={x.filename.casefold():x for x in z.infolist() if not x.is_dir()}
    for key,(i,v) in targets.items():
     info=members.get(key)
     if info is None:raise RuntimeError(f'{rec["identity"]}: selected source JPEG missing: {v["archiveName"]}')
     raw=z.read(info)
     if sha_bytes(raw)!=v['rgbSha256']:raise RuntimeError(f'{rec["identity"]}:{i} source JPEG hash mismatch')
     im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
     if im is None:raise RuntimeError(f'cannot decode selected source JPEG {info.filename}')
     h0,w0=im.shape[:2];scale=min(1.,1600/max(h0,w0));small=cv2.resize(im,(round(w0*scale),round(h0*scale)),interpolation=cv2.INTER_AREA) if scale<1 else im
     d=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)));boxes=[]
     for face in d.face_landmarks:
      xx=np.array([q.x*w0 for q in face]);yy=np.array([q.y*h0 for q in face]);boxes.append([float(xx.min()),float(yy.min()),float(xx.max()),float(yy.max())])
     source_rows.append({'identity':rec['identity'],'poseId':rec['poseId'],'slot':i,'camera':v['archiveName'],'sourceRgbSha256':v['rgbSha256'],'sourceResolution':[w0,h0],'detectorResolution':[small.shape[1],small.shape[0]],'faceCount':len(boxes),'fullSourceFaceBoxesXYXY':boxes,'cropRectXYXY':v['cropRectXYXY'],'archiveSha256':ah})
   arc.unlink(missing_ok=True);downloaded.append({'identity':rec['identity'],'bytes':n,'sha256':ah,'deletedAfterProcessing':True});print(f'{rec["identity"]}: five source images checked; archive deleted',flush=True)
 # Source-image detections are frozen for all 45 views before evaluator metadata is opened.
 frozen=WORK/'source_rgb_detections_frozen.json';frozen.write_text(json.dumps(source_rows,indent=2)+'\n')
 crop_rows={(r['identity'],r['slot']):r for r in prior['views']};out=[]
 for folder in folders:
  rec=json.loads((folder/'agent2_manifest.json').read_text());pts=vertices(folder/'scan.obj');top=pts[:,2]>=np.quantile(pts[:,2],.94)
  for row in [r for r in source_rows if r['identity']==rec['identity']]:
   i=row['slot'];v=rec['views'][i];xp=folder/f'view_{i:02d}.xmp';s=xp.read_text(errors='ignore');R=xv(s,'Rotation',9).reshape(3,3);C=xv(s,'Position',3);d=xd(s);w,h=row['sourceResolution'];fpx=xa(s,'FocalLength35mm')/36*w;ppu=xa(s,'PrincipalPointU');ppv=xa(s,'PrincipalPointV');cam=(pts-C)@R.T;z=cam[:,2];use=top&(z>1e-5);xn=cam[use,0]/z[use];yn=cam[use,1]/z[use];r2=xn*xn+yn*yn;rad=1+d[0]*r2+d[1]*r2*r2+d[2]*r2*r2*r2;u=fpx*xn*rad+w*(.5+ppu);q=fpx*yn*rad+h*(.5+ppv);inside=(u>=0)&(u<w)&(q>=0)&(q<h);sb=[float(u[inside].min()),float(q[inside].min()),float(u[inside].max()),float(q[inside].max())] if inside.any() else None
   wb=row['fullSourceFaceBoxesXYXY'];cropbox=row['cropRectXYXY'];cr=crop_rows[(row['identity'],i)];cropboxes=cr['rgbFaceBoxesSourceXYXY'];pairs=[]
   for b in wb:
    cropint=[max(b[0],cropbox[0]),max(b[1],cropbox[1]),min(b[2],cropbox[2]),min(b[3],cropbox[3])];insideCrop=cropint[2]>cropint[0] and cropint[3]>cropint[1];sc=stats(sb) if sb else None
    pairs.append({'sourceFaceBox':stats(b),'faceBoxIntersectsFrozenCrop':bool(insideCrop),'faceBoxCenterInsideFrozenCrop':bool(cropbox[0]<=((b[0]+b[2])/2)<cropbox[2] and cropbox[1]<=((b[1]+b[3])/2)<cropbox[3]),
     'sourceFaceToScanHeadIoU':iou(b,sb) if sb else None,'sourceFaceToScanHeadCenterDistancePx':float(np.hypot((b[0]+b[2]-sb[0]-sb[2])/2,(b[1]+b[3]-sb[1]-sb[3])/2)) if sb else None,
     'cropFaceDetectionCount':len(cropboxes),'cropDetectorBoxes':cropboxes})
   out.append({**row,'scanHeadBox':stats(sb) if sb else None,'scanHeadVertexCountInSource':int(inside.sum()),'sourceDetections':pairs})
  print(f'{rec["identity"]}: source boxes compared after RGB freeze',flush=True)
 det=[r for r in out if r['faceCount']>0];pairs=[c for r in det for c in r['sourceDetections']];inter=sum(c['faceBoxIntersectsFrozenCrop'] for c in pairs);center=sum(c['faceBoxCenterInsideFrozenCrop'] for c in pairs);aligned=[c for c in pairs if c['sourceFaceToScanHeadIoU'] is not None]
 result={'experiment':'agent2_w120_fullsource_face_detector_audit','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'faceLandmarkerTask':prior['faceLandmarkerTask'],'sourceArchives':downloaded,'rgbOnlyDetectionsFrozenBeforeXmpRead':True,
  'summary':{'viewCount':len(out),'fullSourceDetectedViews':len(det),'fullSourceDetectionRate':len(det)/max(1,len(out)),'faceLandmarkerDetectionsOnCrop':sum(r['faceCount']>0 for r in prior['views']),'fullSourceDetectedFaceBoxes':len(pairs),'detectedFaceBoxesIntersectingFrozenCrop':int(inter),'detectedFaceBoxCentersInsideFrozenCrop':int(center),'scanComparableFaceBoxes':len(aligned),'medianSourceFaceToScanHeadIoU':float(np.median([c['sourceFaceToScanHeadIoU'] for c in aligned])) if aligned else None,'medianSourceFaceToScanCenterDistancePx':float(np.median([c['sourceFaceToScanHeadCenterDistancePx'] for c in aligned])) if aligned else None},
  'views':out,'payloadsRemainOnColab':True,'sourceArchivesDeletedAfterProcessing':True,'scanProjection':'Brown3 radial distortion','runtimeSec':round(time.monotonic()-t0,1),'claimBoundary':'detector/context and fixed-box diagnostics only; no crop changes, model-accuracy score changes, or CGF 5,023-point result'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'summary':result['summary'],'runtimeSec':result['runtimeSec']},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w120_fullsource_face_detector_audit','status':'FAILED','error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
