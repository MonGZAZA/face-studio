"""W122: audit Brown3 XMP distortion impact on HSRD scan projection support."""
from __future__ import annotations
import hashlib,json,time,traceback,re
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged';OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w122_brown3_distortion_audit_result.json';SIZE=504
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def xa(s,k):
 m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP attribute {k}')
 return m.group(1)
def xv(s,k,n=None):
 m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
 if m:value=m.group(1)
 else:
  m=re.search(rf'xcr:{k}="([^"]+)"',s)
  if not m:raise RuntimeError(f'missing XMP element/attribute {k}')
  value=m.group(1)
 a=np.fromstring(value,sep=' ')
 if n is not None and len(a)!=n:raise RuntimeError(f'XMP {k} expected {n}, got {len(a)}')
 return a
def mesh(path):
 v=[];f=[]
 with path.open('rb') as z:
  for raw in z:
   if raw.startswith(b'v '):
    a=raw.decode('ascii','ignore').split()
    if len(a)>=4:v.append([float(a[1]),float(a[2]),float(a[3])])
   elif raw.startswith(b'f '):
    ids=[int(x.split('/')[0])-1 for x in raw.decode('ascii','ignore').split()[1:]]
    for j in range(1,len(ids)-1):f.append([ids[0],ids[j],ids[j+1]])
 return np.asarray(v,np.float64),np.asarray(f,np.int32)
def projection(points,R,C,K,dist):
 rv,_=cv2.Rodrigues(R);tv=(-R@C.reshape(3,1)).reshape(3,1);return cv2.projectPoints(points,rv,tv,K,dist)[0].reshape(-1,2)
def raster(points,faces,uv,z,rect):
 x0,y0,x1,y1=rect;scale=SIZE/max(x1-x0,y1-y0);pall=(uv-np.array([x0,y0]))*scale;d=np.full((SIZE,SIZE),np.nan,np.float32)
 for tri in faces:
  zz=z[tri];p=pall[tri]
  if np.any(zz<=1e-5) or not np.isfinite(zz).all() or not np.isfinite(p).all():continue
  xa=max(0,int(np.floor(p[:,0].min())));xb=min(SIZE-1,int(np.ceil(p[:,0].max())));ya=max(0,int(np.floor(p[:,1].min())));yb=min(SIZE-1,int(np.ceil(p[:,1].max())))
  if xa>xb or ya>yb:continue
  a,b,c=p;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
  if abs(den)<1e-8:continue
  yy,xx=np.mgrid[ya:yb+1,xa:xb+1];w0=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den;w1=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den;w2=1-w0-w1;inv=w0/zz[0]+w1/zz[1]+w2/zz[2];td=np.where(inv>0,1/inv,np.nan);view=d[ya:yb+1,xa:xb+1]
  upd=(w0>=-1e-5)&(w1>=-1e-5)&(w2>=-1e-5)&np.isfinite(td)&(~np.isfinite(view)|(td<view));view[upd]=td[upd]
 return d
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W122 requires Colab NVIDIA L4')
 t0=time.monotonic();folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9:raise RuntimeError(f'expected nine staged identities, got {len(folders)}')
 rows=[]
 for folder in folders:
  rec=json.loads((folder/'agent2_manifest.json').read_text());points,faces=mesh(folder/'scan.obj')
  for i,v in enumerate(rec['views']):
   im=folder/f'view_{i:02d}.jpg';maskp=folder/f'view_{i:02d}.mask.png';xp=folder/f'view_{i:02d}.xmp'
   if sha(im)!=v['rgbCropSha256'] or sha(maskp)!=v['maskSha256'] or sha(xp)!=v['xmpSha256']:raise RuntimeError(f'frozen hash mismatch {rec["identity"]}:{i}')
   s=xp.read_text(errors='ignore');model=xa(s,'DistortionModel').lower();coeff=xv(s,'DistortionCoeficients');
   if model!='brown3':raise RuntimeError(f'unsupported XMP distortion model {model} at {rec["identity"]}:{i}')
   if len(coeff)!=6:raise RuntimeError(f'Brown3 coefficient vector length {len(coeff)} != 6')
   extra=coeff[3:]
   w,h=v['sourceResolution'];fpx=float(xa(s,'FocalLength35mm'))/36*w;ppu=float(xa(s,'PrincipalPointU'));ppv=float(xa(s,'PrincipalPointV'));K=np.array([[fpx,0,w*(.5+ppu)],[0,fpx,h*(.5+ppv)],[0,0,1]],float);R=xv(s,'Rotation',9).reshape(3,3);C=xv(s,'Position',3);z=((points-C)@R.T)[:,2]
   uv0=projection(points,R,C,K,np.zeros(5));brown=np.array([coeff[0],coeff[1],0,0,coeff[2]],float);uvb=projection(points,R,C,K,brown);pos=z>1e-5;common=pos&np.isfinite(uv0).all(1)&np.isfinite(uvb).all(1);delta=np.linalg.norm(uvb[common]-uv0[common],axis=1)
   x0,y0,x1,y1=v['cropRectXYXY'];in0=pos&(uv0[:,0]>=x0)&(uv0[:,0]<x1)&(uv0[:,1]>=y0)&(uv0[:,1]<y1);inb=pos&(uvb[:,0]>=x0)&(uvb[:,0]<x1)&(uvb[:,1]>=y0)&(uvb[:,1]<y1)
   d0=raster(points,faces,uv0,z,v['cropRectXYXY']);db=raster(points,faces,uvb,z,v['cropRectXYXY']);m=cv2.imread(str(maskp),cv2.IMREAD_GRAYSCALE);m=cv2.resize(m,(SIZE,SIZE),interpolation=cv2.INTER_NEAREST)>127;f0=np.isfinite(d0);fb=np.isfinite(db)
   rows.append({'identity':rec['identity'],'poseId':rec['poseId'],'slot':i,'camera':v['archiveName'],'distortionModel':model,'distortionCoefficients':coeff.tolist(),'nonRadialOrPaddingCoefficientMaxAbs':float(np.max(np.abs(extra))),
    'positiveDepthVertices':int(pos.sum()),'zeroDistortionCropVertexCount':int(in0.sum()),'brown3CropVertexCount':int(inb.sum()),'commonPositiveVertexDisplacementPxMedian':float(np.median(delta)) if len(delta) else None,'commonPositiveVertexDisplacementPxP95':float(np.quantile(delta,.95)) if len(delta) else None,'commonPositiveVertexDisplacementPxMax':float(delta.max()) if len(delta) else None,
    'zeroDistortionRasterPixels':int(f0.sum()),'brown3RasterPixels':int(fb.sum()),'zeroDistortionMaskOverlap':int((f0&m).sum()),'brown3MaskOverlap':int((fb&m).sum())})
  print(f'{rec["identity"]}: Brown3 audited on five views',flush=True)
 models=sorted(set(r['distortionModel'] for r in rows));extra=max(r['nonRadialOrPaddingCoefficientMaxAbs'] for r in rows)
 summary={'viewCount':len(rows),'distortionModels':models,'maxAbsTrailingCoefficients':float(extra),'zeroRasterViewsNoDistortion':sum(r['zeroDistortionRasterPixels']==0 for r in rows),'zeroRasterViewsBrown3':sum(r['brown3RasterPixels']==0 for r in rows),
  'medianRasterPixelDelta':float(np.median([r['brown3RasterPixels']-r['zeroDistortionRasterPixels'] for r in rows])),'medianVertexDisplacementPx':float(np.median([r['commonPositiveVertexDisplacementPxMedian'] for r in rows if r['commonPositiveVertexDisplacementPxMedian'] is not None])),'p95OfPerViewMedianVertexDisplacementPx':float(np.quantile([r['commonPositiveVertexDisplacementPxMedian'] for r in rows if r['commonPositiveVertexDisplacementPxMedian'] is not None],.95)),
  'viewsWithChangedRasterSupport':sum(r['brown3RasterPixels']!=r['zeroDistortionRasterPixels'] for r in rows)}
 result={'experiment':'agent2_w122_brown3_distortion_audit','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'summary':summary,'views':rows,'runtimeSec':round(time.monotonic()-t0,1),'claimBoundary':'projection/scorer audit only; no model inference or W115 result correction yet; Brown3 is evaluator-only'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'summary':summary},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w122_brown3_distortion_audit','status':'FAILED','error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
