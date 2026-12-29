"""W116: evaluator-only forensic audit of frozen W115 HSRD view support."""
from __future__ import annotations
import hashlib,json,re,time,traceback
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged';OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w116_hsrd_registration_support_forensics_result.json';RES=504
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def val(s,k,n):
 m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
 if not m:m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP {k}')
 a=np.fromstring(m.group(1),sep=' ')
 if len(a)!=n:raise RuntimeError(f'bad XMP {k} count {len(a)} != {n}')
 return a
def attr(s,k):
 m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP attribute {k}')
 return float(m.group(1))
def distortion(s):
 model=re.search(r'xcr:DistortionModel="([^"]+)"',s)
 coef=re.search(r'<xcr:DistortionCoeficients>([^<]+)</xcr:DistortionCoeficients>',s)
 if not model or model.group(1).lower()!='brown3' or not coef:raise RuntimeError('expected Brown3 XMP distortion')
 a=np.fromstring(coef.group(1),sep=' ')
 if len(a)!=6 or not np.allclose(a[3:],0,atol=1e-12):raise RuntimeError('unsupported Brown3 coefficients')
 return a
def project(cam,fpx,ppu,ppv,w,h,d):
 z=cam[:,2];good=z>1e-5;xn=np.zeros(len(cam));yn=np.zeros(len(cam));xn[good]=cam[good,0]/z[good];yn[good]=cam[good,1]/z[good];r2=xn*xn+yn*yn;rad=1+d[0]*r2+d[1]*r2*r2+d[2]*r2*r2*r2
 return np.c_[fpx*xn*rad+w*(.5+ppu),fpx*yn*rad+h*(.5+ppv)],good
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
def raster(points,faces,R,C,K,rect,d,size=RES):
 cam=(points-C)@R.T;z=cam[:,2]
 uv=np.zeros((len(points),2));good=z>1e-5;xn=cam[good,0]/z[good];yn=cam[good,1]/z[good];r2=xn*xn+yn*yn;rad=1+d[0]*r2+d[1]*r2*r2+d[2]*r2*r2*r2;uv[good,0]=K[0,0]*xn*rad+K[0,2];uv[good,1]=K[1,1]*yn*rad+K[1,2]
 x0,y0,x1,y1=rect;scale=size/max(x1-x0,y1-y0);uv=(uv-np.array([x0,y0]))*scale;d=np.full((size,size),np.nan,np.float32)
 for tri in faces:
  zz=z[tri];p=uv[tri]
  if np.any(zz<=1e-5) or not np.isfinite(zz).all() or not np.isfinite(p).all():continue
  xa=max(0,int(np.floor(p[:,0].min())));xb=min(size-1,int(np.ceil(p[:,0].max())));ya=max(0,int(np.floor(p[:,1].min())));yb=min(size-1,int(np.ceil(p[:,1].max())))
  if xa>xb or ya>yb:continue
  a,b,c=p;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
  if abs(den)<1e-8:continue
  yy,xx=np.mgrid[ya:yb+1,xa:xb+1];w0=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den;w1=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den;w2=1-w0-w1;inv=w0/zz[0]+w1/zz[1]+w2/zz[2];td=np.where(inv>0,1/inv,np.nan);view=d[ya:yb+1,xa:xb+1]
  upd=(w0>=-1e-5)&(w1>=-1e-5)&(w2>=-1e-5)&np.isfinite(td)&(~np.isfinite(view)|(td<view));view[upd]=td[upd]
 return d
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W116 requires Colab NVIDIA L4')
 t0=time.monotonic();folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9:raise RuntimeError(f'expected 9 frozen W115 identities, got {len(folders)}')
 rows=[]
 for folder in folders:
  rec=json.loads((folder/'agent2_manifest.json').read_text());points,faces=mesh(folder/'scan.obj')
  for i,v in enumerate(rec['views']):
   rgbp=folder/f'view_{i:02d}.jpg';maskp=folder/f'view_{i:02d}.mask.png';xmpp=folder/f'view_{i:02d}.xmp'
   if sha(rgbp)!=v['rgbCropSha256'] or sha(maskp)!=v['maskSha256'] or sha(xmpp)!=v['xmpSha256']:raise RuntimeError(f'frozen input hash mismatch {rec["identity"]} slot {i}')
   x=xmpp.read_text(errors='ignore');R=val(x,'Rotation',9).reshape(3,3);C=val(x,'Position',3);f35=attr(x,'FocalLength35mm');ppu=attr(x,'PrincipalPointU');ppv=attr(x,'PrincipalPointV');w,h=v['sourceResolution'];fpx=f35/36*w;K=np.array([[fpx,0,w*(.5+ppu)],[0,fpx,h*(.5+ppv)],[0,0,1]],np.float64)
   d=distortion(x);cam=(points-C)@R.T;z=cam[:,2];pr,pos=project(cam,fpx,ppu,ppv,w,h,d)
   frame=pos&(pr[:,0]>=0)&(pr[:,0]<w)&(pr[:,1]>=0)&(pr[:,1]<h);x0,y0,x1,y1=v['cropRectXYXY'];inside=frame&(pr[:,0]>=x0)&(pr[:,0]<x1)&(pr[:,1]>=y0)&(pr[:,1]<y1)
   mask=cv2.imread(str(maskp),cv2.IMREAD_GRAYSCALE);mask=cv2.resize(mask,(RES,RES),interpolation=cv2.INTER_NEAREST)>127;uv=(pr-np.array([x0,y0]))*(RES/max(x1-x0,y1-y0));ix=np.clip(np.rint(np.nan_to_num(uv[:,0])).astype(int),0,RES-1);iy=np.clip(np.rint(np.nan_to_num(uv[:,1])).astype(int),0,RES-1);vertex_fg=inside&mask[iy,ix]
   gt=raster(points,faces,R,C,K,v['cropRectXYXY'],d);finite=np.isfinite(gt);overlap=finite&mask;area=RES*RES
   rows.append({'identity':rec['identity'],'poseId':rec['poseId'],'slot':i,'camera':v['archiveName'],'rgbCropSha256':v['rgbCropSha256'],'meshVertices':len(points),'meshFaces':len(faces),
    'positiveDepthVertices':int(pos.sum()),'positiveDepthFraction':float(pos.mean()),'sourceFrameVertexCount':int(frame.sum()),'sourceFrameVertexFractionOfPositive':float(frame.sum()/max(1,pos.sum())),
    'frozenCropVertexCount':int(inside.sum()),'frozenCropVertexFractionOfFrame':float(inside.sum()/max(1,frame.sum())),'rgbMaskHitVertices':int(vertex_fg.sum()),'rgbMaskHitFractionOfCropVertices':float(vertex_fg.sum()/max(1,inside.sum())),
    'scanRasterPixels':int(finite.sum()),'scanRasterFractionOfCropPixels':float(finite.sum()/area),'scanPixelsInsideRgbMask':int(overlap.sum()),'scanMaskOverlapFractionOfRaster':float(overlap.sum()/max(1,finite.sum())),
    'zeroRasterSupport':not bool(finite.any())})
  print(f'{rec["identity"]}: 5 frozen views audited',flush=True)
 zero=[{'identity':r['identity'],'poseId':r['poseId'],'slot':r['slot'],'camera':r['camera'],'positiveDepthVertices':r['positiveDepthVertices'],'sourceFrameVertexCount':r['sourceFrameVertexCount'],'frozenCropVertexCount':r['frozenCropVertexCount'],'rgbMaskHitVertices':r['rgbMaskHitVertices']} for r in rows if r['zeroRasterSupport']]
 summary={'viewCount':len(rows),'zeroRasterViewCount':len(zero),'zeroRasterViews':zero,'positiveDepthVertexFractionRange':[min(r['positiveDepthFraction'] for r in rows),max(r['positiveDepthFraction'] for r in rows)],'sourceFrameVertexCountRange':[min(r['sourceFrameVertexCount'] for r in rows),max(r['sourceFrameVertexCount'] for r in rows)],'frozenCropVertexCountRange':[min(r['frozenCropVertexCount'] for r in rows),max(r['frozenCropVertexCount'] for r in rows)],'scanRasterPixelCountRange':[min(r['scanRasterPixels'] for r in rows),max(r['scanRasterPixels'] for r in rows)],'rasterMaskOverlapFractionRange':[min(r['scanMaskOverlapFractionOfRaster'] for r in rows),max(r['scanMaskOverlapFractionOfRaster'] for r in rows)]}
 result={'experiment':'agent2_w116_hsrd_registration_support_forensics','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'fixedInputContract':'exact 45 W115 RGB crop hashes verified; no view/mask/XMP changes; no model inference; XMP and LOD2 mesh evaluator-only',
  'transform':'locked XMP pose/intrinsics with Brown3 k1,k2,k3 radial distortion; same crop transform and z-buffer rasterizer as corrected W115','summary':summary,'views':rows,'runtimeSec':round(time.monotonic()-t0,1),'claimBoundary':'support and projection forensics only; no depth accuracy, view replacement, model changes, or CGF 5,023-point metric'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'summary':summary,'runtimeSec':result['runtimeSec']},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w116_hsrd_registration_support_forensics','status':'FAILED','error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
