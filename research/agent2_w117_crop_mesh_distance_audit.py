"""W117: geometric distances between frozen source crops and projected HSRD meshes."""
from __future__ import annotations
import hashlib,json,time,traceback,re
from pathlib import Path
import numpy as np,torch
ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged';OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w117_crop_mesh_distance_audit_result.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def value(s,k,n):
 m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
 if not m:m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP {k}')
 a=np.fromstring(m.group(1),sep=' ')
 if len(a)!=n:raise RuntimeError(f'XMP {k} expected {n}, got {len(a)}')
 return a
def attr(s,k):
 m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP attribute {k}')
 return float(m.group(1))
def distortion(s):
 model=re.search(r'xcr:DistortionModel="([^"]+)"',s);m=re.search(r'<xcr:DistortionCoeficients>([^<]+)</xcr:DistortionCoeficients>',s)
 if not model or model.group(1).lower()!='brown3' or not m:raise RuntimeError('expected Brown3 XMP distortion')
 a=np.fromstring(m.group(1),sep=' ')
 if len(a)!=6 or not np.allclose(a[3:],0,atol=1e-12):raise RuntimeError('unsupported Brown3 coefficients')
 return a
def vertices(path):
 out=[]
 with path.open('rb') as f:
  for line in f:
   if line.startswith(b'v '):
    a=line.decode('ascii','ignore').split()
    if len(a)>=4:out.append([float(a[1]),float(a[2]),float(a[3])])
 return np.asarray(out,np.float64)
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W117 requires Colab NVIDIA L4')
 t0=time.monotonic();folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9:raise RuntimeError(f'expected nine W115 staged identities, got {len(folders)}')
 rows=[]
 for folder in folders:
  rec=json.loads((folder/'agent2_manifest.json').read_text());pts=vertices(folder/'scan.obj')
  for i,v in enumerate(rec['views']):
   rgb=folder/f'view_{i:02d}.jpg';mask=folder/f'view_{i:02d}.mask.png';xp=folder/f'view_{i:02d}.xmp'
   if sha(rgb)!=v['rgbCropSha256'] or sha(mask)!=v['maskSha256'] or sha(xp)!=v['xmpSha256']:raise RuntimeError(f'frozen hash mismatch {rec["identity"]}:{i}')
   s=xp.read_text(errors='ignore');R=value(s,'Rotation',9).reshape(3,3);C=value(s,'Position',3);f35=attr(s,'FocalLength35mm');ppu=attr(s,'PrincipalPointU');ppv=attr(s,'PrincipalPointV');d=distortion(s);w,h=v['sourceResolution'];fpx=f35/36*w
   cam=(pts-C)@R.T;z=cam[:,2];good=z>1e-5;u=np.full(len(pts),np.nan);q=np.full(len(pts),np.nan);xn=cam[good,0]/z[good];yn=cam[good,1]/z[good];r2=xn*xn+yn*yn;rad=1+d[0]*r2+d[1]*r2*r2+d[2]*r2*r2*r2;u[good]=fpx*xn*rad+w*(.5+ppu);q[good]=fpx*yn*rad+h*(.5+ppv)
   inframe=good&(u>=0)&(u<w)&(q>=0)&(q<h);x0,y0,x1,y1=v['cropRectXYXY'];dx=np.maximum(np.maximum(x0-u,0),u-x1);dy=np.maximum(np.maximum(y0-q,0),q-y1);dist=np.hypot(dx,dy);eligible=good&np.isfinite(dist)
   if eligible.any():
    ids=np.flatnonzero(eligible);j=int(ids[np.argmin(dist[ids])]);near=float(dist[j]);nearest=[float(u[j]),float(q[j])];nearestInFrame=bool(inframe[j])
    bx0,bx1=float(np.min(u[eligible])),float(np.max(u[eligible]));by0,by1=float(np.min(q[eligible])),float(np.max(q[eligible]))
    bboxOverlap=not (bx1<x0 or bx0>x1 or by1<y0 or by0>y1);gaps=[max(0.,x0-bx1,bx0-x1),max(0.,y0-by1,by0-y1)]
   else:near=None;nearest=None;nearestInFrame=False;bx0=bx1=by0=by1=None;bboxOverlap=False;gaps=[None,None]
   inside=int((eligible&(u>=x0)&(u<x1)&(q>=y0)&(q<y1)).sum())
   rows.append({'identity':rec['identity'],'poseId':rec['poseId'],'slot':i,'camera':v['archiveName'],'w116ZeroRaster':inside==0,'positiveDepthVertexCount':int(good.sum()),'sourceFrameVertexCount':int(inframe.sum()),'frozenCropVertexCount':inside,
    'nearestPositiveDepthVertexToCropDistancePx':near,'nearestVertexSourceXY':nearest,'nearestVertexInsideSourceFrame':nearestInFrame,'sourceFrameProjectedMeshBoundsXYXY':[bx0,by0,bx1,by1],
    'meshBoundsIntersectCrop':bboxOverlap,'meshBoundsAxisGapXYpx':gaps,'cropRectXYXY':[x0,y0,x1,y1]})
  print(f'{rec["identity"]}: five crop distances measured',flush=True)
 gaps=[r['nearestPositiveDepthVertexToCropDistancePx'] for r in rows if r['w116ZeroRaster'] and r['nearestPositiveDepthVertexToCropDistancePx'] is not None]
 zeros=[r for r in rows if r['w116ZeroRaster']]
 summary={'viewCount':len(rows),'w116ZeroRasterViewCount':len(zeros),'zeroRasterDistancePxMedian':float(np.median(gaps)) if gaps else None,'zeroRasterDistancePxMinMax':[float(min(gaps)),float(max(gaps))] if gaps else [None,None],
  'zeroRasterMeshBoundsIntersectCropCount':sum(bool(r['meshBoundsIntersectCrop']) for r in zeros),'zeroRasterNearestVertexOutsideSourceFrameCount':sum(not r['nearestVertexInsideSourceFrame'] for r in zeros)}
 result={'experiment':'agent2_w117_crop_mesh_distance_audit','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'summary':summary,'views':rows,
  'fixedInputs':'45 W115 manifests and RGB/mask/XMP hashes reverified; mesh vertices and XMP evaluator-only; Brown3 distortion applied; no model inference or view edits','runtimeSec':round(time.monotonic()-t0,1),'claimBoundary':'projected point-to-crop geometry only; no registration truth judgment, crop repair, metric-depth accuracy, or CGF score'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'summary':summary},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w117_crop_mesh_distance_audit','status':'FAILED','error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
