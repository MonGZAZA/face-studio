"""W121: compare all six signed mesh-axis tail boxes with frozen RGB face boxes."""
from __future__ import annotations
import hashlib,json,time,traceback,re
from pathlib import Path
import numpy as np,torch
ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged';W120=ROOT/'artifacts/agent2_colab_explorer/agent2_w120_fullsource_face_detector_audit_result.json';OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w121_signed_axis_head_proxy_audit_result.json'
AXES=[('X',1),('X',-1),('Y',1),('Y',-1),('Z',1),('Z',-1)]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def xv(s,k,n):
 m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
 if not m:m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP {k}')
 a=np.fromstring(m.group(1),sep=' ')
 if len(a)!=n:raise RuntimeError(f'bad XMP {k}')
 return a
def xa(s,k):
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
 v=[]
 with path.open('rb') as f:
  for line in f:
   if line.startswith(b'v '):
    a=line.decode('ascii','ignore').split()
    if len(a)>=4:v.append([float(a[1]),float(a[2]),float(a[3])])
 return np.asarray(v,float)
def stats_box(b):
 if b is None:return None
 x0,y0,x1,y1=b;return {'boxXYXY':[float(x0),float(y0),float(x1),float(y1)],'centerXY':[float((x0+x1)/2),float((y0+y1)/2)]}
def iou(a,b):
 x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3]);it=max(0,x1-x0)*max(0,y1-y0);aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);bb=max(0,b[2]-b[0])*max(0,b[3]-b[1]);return float(it/max(1e-9,aa+bb-it))
def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W121 requires Colab NVIDIA L4')
 t0=time.monotonic();src=json.loads(W120.read_text());det={(r['identity'],r['slot']):r for r in src['views']};folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9 or len(det)!=45:raise RuntimeError('W121 requires nine frozen subjects and 45 source detections')
 rows=[];axis_stats={f'{a}{"+" if s>0 else "-"}':[] for a,s in AXES};mesh_spans=[]
 for folder in folders:
  rec=json.loads((folder/'agent2_manifest.json').read_text());pts=vertices(folder/'scan.obj');span=np.ptp(pts,axis=0);mesh_spans.append({'identity':rec['identity'],'spansXYZ':[float(x) for x in span]})
  for i,v in enumerate(rec['views']):
   row=det[(rec['identity'],i)];rgbbox=row['fullSourceFaceBoxesXYXY'][0] if row['fullSourceFaceBoxesXYXY'] else None;xp=folder/f'view_{i:02d}.xmp'
   if row['sourceRgbSha256']!=v['rgbSha256']:raise RuntimeError(f'W120 source RGB hash mismatch {rec["identity"]}:{i}')
   if sha(xp)!=v['xmpSha256']:raise RuntimeError(f'XMP hash mismatch {rec["identity"]}:{i}')
   s=xp.read_text(errors='ignore');R=xv(s,'Rotation',9).reshape(3,3);C=xv(s,'Position',3);d=xd(s);w,h=row['sourceResolution'];fpx=xa(s,'FocalLength35mm')/36*w;ppu=xa(s,'PrincipalPointU');ppv=xa(s,'PrincipalPointV');cam=(pts-C)@R.T;z=cam[:,2]
   axis_boxes={};axis_comparisons={}
   for name,sign in AXES:
    k={'X':0,'Y':1,'Z':2}[name];score=pts[:,k]*sign;tail=score>=np.quantile(score,.94);good=tail&(z>1e-5)
    xn=cam[good,0]/z[good];yn=cam[good,1]/z[good];r2=xn*xn+yn*yn;rad=1+d[0]*r2+d[1]*r2*r2+d[2]*r2*r2*r2;u=fpx*xn*rad+w*(.5+ppu);q=fpx*yn*rad+h*(.5+ppv);inside=(u>=0)&(u<w)&(q>=0)&(q<h);box=[float(u[inside].min()),float(q[inside].min()),float(u[inside].max()),float(q[inside].max())] if inside.any() else None;key=f'{name}{"+" if sign>0 else "-"}';axis_boxes[key]=stats_box(box)
    comp=None
    if rgbbox is not None and box is not None:
     bc=np.array([(rgbbox[0]+rgbbox[2])/2,(rgbbox[1]+rgbbox[3])/2]);pc=np.array([(box[0]+box[2])/2,(box[1]+box[3])/2]);comp={'centerDistancePx':float(np.linalg.norm(bc-pc)),'iou':iou(rgbbox,box),'rgbBox':rgbbox};axis_stats[key].append(comp)
    axis_comparisons[key]=comp
   rows.append({'identity':rec['identity'],'poseId':rec['poseId'],'slot':i,'camera':v['archiveName'],'fullSourceFaceDetected':rgbbox is not None,'meshSpansXYZ':[float(x) for x in span],'signedAxisTailBoxesSourceXYXY':axis_boxes,'comparisons':axis_comparisons})
  print(f'{rec["identity"]}: six-axis projections completed',flush=True)
 summary={}
 for key,vals in axis_stats.items():summary[key]={'comparableViews':len(vals),'medianCenterDistancePx':float(np.median([x['centerDistancePx'] for x in vals])) if vals else None,'meanCenterDistancePx':float(np.mean([x['centerDistancePx'] for x in vals])) if vals else None,'medianIoU':float(np.median([x['iou'] for x in vals])) if vals else None}
 result={'experiment':'agent2_w121_signed_axis_head_proxy_audit','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'meshAxisSpans':mesh_spans,'scanProjection':'Brown3 radial distortion','axisResults':summary,'views':rows,'runtimeSec':round(time.monotonic()-t0,1),'claimBoundary':'post hoc all-axis proxy diagnostic only; no true-head claim, crop edits, W115 metric changes, or CGF accuracy score'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'axisResults':summary,'runtimeSec':result['runtimeSec']},indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w121_signed_axis_head_proxy_audit','status':'FAILED','error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
