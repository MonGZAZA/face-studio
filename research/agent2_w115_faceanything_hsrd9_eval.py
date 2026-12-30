"""W115: frozen nine-identity FaceAnything depth comparison on Colab L4."""
from __future__ import annotations
import gc, hashlib, json, time, traceback, re
from pathlib import Path
import cv2, numpy as np, torch

ROOT=Path('/content/workspace');STAGE=ROOT/'agent2_w115_staged'
OUT=ROOT/'artifacts/agent2_colab_explorer/agent2_w115_faceanything_hsrd9_eval_result.json'
MODEL_DIR=ROOT/'agent2_w108_models';HF_HOME=ROOT/'agent2_w108_hf_cache';MODEL_REPO='UmutKocasari/FaceAnything';RES=504

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def attr(s,k):
 m=re.search(rf'xcr:{k}="([^"]+)"',s)
 if not m:raise RuntimeError(f'missing XMP attribute {k}')
 return m.group(1)
def elem(s,k,n):
 m=re.search(rf'<xcr:{k}>([^<]+)</xcr:{k}>',s)
 if m:value=m.group(1)
 else:
  m=re.search(rf'xcr:{k}="([^"]+)"',s)
  if not m:raise RuntimeError(f'missing XMP element/attribute {k}')
  value=m.group(1)
 a=np.fromstring(value,sep=' ')
 if len(a)!=n:raise RuntimeError(f'{k}: expected {n} floats, got {len(a)}')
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
def raster(points,faces,xmp,crop,size=RES):
 R=elem(xmp,'Rotation',9).reshape(3,3);C=elem(xmp,'Position',3)
 f35=float(attr(xmp,'FocalLength35mm'));ppu=float(attr(xmp,'PrincipalPointU'));ppv=float(attr(xmp,'PrincipalPointV'))
 model=attr(xmp,'DistortionModel').lower();coef=elem(xmp,'DistortionCoeficients',6)
 if model!='brown3' or not np.allclose(coef[3:],0,atol=1e-12):raise RuntimeError(f'unsupported distortion model/coefficients: {model} {coef.tolist()}')
 # RealityCapture Brown3 stores k1,k2,k3 followed by three zero padding terms.
 distortion=np.array([coef[0],coef[1],0.,0.,coef[2]],np.float64)
 # Source dimensions are included in the frozen crop manifest.
 # Frozen manifests store sourceResolution as [width, height].
 w,h=map(int,crop['sourceResolution']);fpx=f35/36*w;K=np.array([[fpx,0,w*(.5+ppu)],[0,fpx,h*(.5+ppv)],[0,0,1]],np.float64)
 rvec,_=cv2.Rodrigues(R);tvec=(-R@C.reshape(3,1)).reshape(3,1);uv=cv2.projectPoints(points,rvec,tvec,K,distortion)[0].reshape(-1,2)
 x0,y0,x1,y1=crop['cropRectXYXY'];scale=size/max(x1-x0,y1-y0);uv=(uv-np.array([x0,y0]))*scale;z=((points-C)@R.T)[:,2]
 depth=np.full((size,size),np.nan,np.float32)
 for tri in faces:
  zz=z[tri];p=uv[tri]
  if np.any(zz<=1e-5) or not np.isfinite(zz).all() or not np.isfinite(p).all():continue
  xa=max(0,int(np.floor(p[:,0].min())));xb=min(size-1,int(np.ceil(p[:,0].max())));ya=max(0,int(np.floor(p[:,1].min())));yb=min(size-1,int(np.ceil(p[:,1].max())))
  if xb<xa or yb<ya:continue
  a,b,c=p;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
  if abs(den)<1e-8:continue
  yy,xx=np.mgrid[ya:yb+1,xa:xb+1];w0=((b[1]-c[1])*(xx-c[0])+(c[0]-b[0])*(yy-c[1]))/den;w1=((c[1]-a[1])*(xx-c[0])+(a[0]-c[0])*(yy-c[1]))/den;w2=1-w0-w1
  inv=w0/zz[0]+w1/zz[1]+w2/zz[2];td=np.where(inv>0,1/inv,np.nan);view=depth[ya:yb+1,xa:xb+1]
  upd=(w0>=-1e-5)&(w1>=-1e-5)&(w2>=-1e-5)&np.isfinite(td)&(~np.isfinite(view)|(td<view));view[upd]=td[upd]
 return depth
def metrics(d,gt,mask,valid):
 ok=valid&np.isfinite(d)&np.isfinite(gt)&(gt>0)&mask;n=int(ok.sum())
 if not n:return {'pixels':0,'rmse_m':None,'absRel':None,'bias_m':None}
 e=d[ok]-gt[ok]
 return {'pixels':n,'rmse_m':float(np.sqrt(np.mean(e*e))),'absRel':float(np.mean(np.abs(e)/gt[ok])),'bias_m':float(np.mean(e))}
def pooled(ds,gts,masks,valids,indices):
 dd=[];gg=[]
 for i in indices:
  ok=valids[i]&np.isfinite(ds[i])&np.isfinite(gts[i])&(gts[i]>0)&masks[i]
  if ok.any():dd.append(ds[i][ok]);gg.append(gts[i][ok])
 if not dd:return {'pixels':0,'rmse_m':None,'absRel':None,'bias_m':None}
 d=np.concatenate(dd);g=np.concatenate(gg);e=d-g
 return {'pixels':len(d),'rmse_m':float(np.sqrt(np.mean(e*e))),'absRel':float(np.mean(np.abs(e)/g)),'bias_m':float(np.mean(e))}
def bootstrap(a,b,seed=115):
 a=np.asarray(a,float);b=np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b);d=a[ok]-b[ok]
 if len(d)==0:return {'n':0,'meanDifference':None,'ci95Percentile':[None,None]}
 rng=np.random.default_rng(seed);boots=np.mean(d[rng.integers(0,len(d),(10000,len(d)))],axis=1)
 return {'n':len(d),'meanDifference':float(d.mean()),'ci95Percentile':[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],'direction':'candidate minus independent baseline'}

def main():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):raise RuntimeError('W115 eval requires Colab NVIDIA L4')
 t0=time.monotonic();folders=sorted(p for p in STAGE.iterdir() if p.is_dir() and (p/'agent2_manifest.json').exists())
 if len(folders)!=9:raise RuntimeError(f'expected nine staged identities, found {len(folders)}')
 records=[json.loads((p/'agent2_manifest.json').read_text()) for p in folders]
 if any(x['identity']=='HSR0040' for x in records):raise RuntimeError('pilot identity leaked into confirmatory cohort')
 for rec,p in zip(records,folders):
  if len(rec['views'])!=5 or not all(sha(p/f'view_{i:02d}.jpg')==rec['views'][i]['rgbCropSha256'] for i in range(5)):raise RuntimeError(f'RGB hash/count integrity error: {rec["identity"]}')
 from huggingface_hub import HfApi,hf_hub_download
 from faceanything.model import load_model
 from faceanything.predict import run_inference
 MODEL_DIR.mkdir(exist_ok=True);HF_HOME.mkdir(exist_ok=True)
 import os;os.environ['HF_HOME']=str(HF_HOME);os.environ['MPLBACKEND']='Agg'
 info=HfApi().model_info(MODEL_REPO,files_metadata=True);sib=next(x for x in info.siblings or [] if x.rfilename=='checkpoint.pt')
 ckpt=hf_hub_download(repo_id=MODEL_REPO,filename='checkpoint.pt',local_dir=str(MODEL_DIR))
 original=torch.load
 def safe(*a,**kw):kw['weights_only']=True;return original(*a,**kw)
 torch.load=safe
 try:model=load_model(ckpt,device='cuda',verbose=True)
 finally:torch.load=original
 ckhash=sha(Path(ckpt));per_subject=[];all_view_records=[];max_alloc=0.;max_reserved=0.;total_joint=total_ind=total_null=0.
 def infer(imgs,masks,per_frame,monocular):
  nonlocal max_alloc,max_reserved
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
  pred=run_inference(model,[str(x) for x in imgs],mask_paths=[str(x) for x in masks],process_res=RES,monocular=monocular,conf_percentile=0.,per_frame=per_frame)
  torch.cuda.synchronize();sec=time.monotonic()-t;max_alloc=max(max_alloc,torch.cuda.max_memory_allocated()/1024**3);max_reserved=max(max_reserved,torch.cuda.max_memory_reserved()/1024**3)
  return np.asarray(pred.depth),np.asarray(pred.valid,bool),sec
 for si,(rec,folder) in enumerate(zip(records,folders)):
  imgs=[folder/f'view_{i:02d}.jpg' for i in range(5)];mfiles=[folder/f'view_{i:02d}.mask.png' for i in range(5)]
  # Model calls receive only staged RGB crops and RGB-derived masks. No manifest, XMP, or mesh is passed.
  joint,jv,js=infer(imgs,mfiles,False,False);ind,iv,isec=infer(imgs,mfiles,True,True);total_joint+=js;total_ind+=isec
  nextfolder=folders[(si+1)%len(folders)];shuffled=[imgs[0]]+[nextfolder/f'view_{i:02d}.jpg' for i in range(1,5)];smasks=[mfiles[0]]+[nextfolder/f'view_{i:02d}.mask.png' for i in range(1,5)]
  nul,nv,ns=infer(shuffled,smasks,False,False);total_null+=ns
  points,faces=mesh(folder/'scan.obj');gts=[];masks=[];view_rows=[]
  for i,v in enumerate(rec['views']):
   xmp=(folder/f'view_{i:02d}.xmp').read_text(errors='ignore')
   crop={'sourceResolution':v['sourceResolution'] if 'sourceResolution' in v else [v['sourceResolution'][1],v['sourceResolution'][0]],'cropRectXYXY':v['cropRectXYXY']}
   # Prep writes cropShape as [height,width]; source resolution must be stored explicitly below.
   if 'sourceResolution' not in v:raise RuntimeError('missing sourceResolution in prep manifest')
   gt=raster(points,faces,xmp,crop)
   mask=cv2.imread(str(mfiles[i]),cv2.IMREAD_GRAYSCALE);mask=cv2.resize(mask,(RES,RES),interpolation=cv2.INTER_NEAREST)>127
   gts.append(gt);masks.append(mask)
   distortion_model=attr(xmp,'DistortionModel').lower();coef=elem(xmp,'DistortionCoeficients',6)
   view_rows.append({'slot':i,'camera':v['archiveName'],'inputCropSha256':v['rgbCropSha256'],'distortionModel':distortion_model,'distortionCoefficients':coef.tolist(),'groundTruthPixels':int(np.isfinite(gt).sum()),
      'joint':metrics(joint[i],gt,mask,jv[i]),'independent':metrics(ind[i],gt,mask,iv[i]),'shuffledAnchor':metrics(nul[0],gt,mask,nv[0]) if i==0 else None})
  jm=pooled(joint,gts,masks,jv,range(5));im=pooled(ind,gts,masks,iv,range(5));nm=pooled(nul[:1],gts,masks,nv[:1],[0]);
  per_subject.append({'identity':rec['identity'],'poseId':rec['poseId'],'joint':jm,'independent':im,'shuffledAnchor':nm,'views':view_rows,'inferenceSec':{'joint':js,'independent':isec,'shuffled':ns},'scanVertices':len(points),'scanFaces':len(faces)})
  all_view_records.extend(view_rows);print(f'{rec["identity"]}: joint={jm["rmse_m"]} independent={im["rmse_m"]} shuffled-anchor={nm["rmse_m"]}',flush=True)
  del points,faces,joint,jv,ind,iv,nul,nv;gc.collect();torch.cuda.empty_cache()
 dj=[x['joint']['rmse_m'] for x in per_subject];di=[x['independent']['rmse_m'] for x in per_subject]
 aj=[x['joint']['absRel'] for x in per_subject];ai=[x['independent']['absRel'] for x in per_subject]
 sn=[x['shuffledAnchor']['rmse_m'] for x in per_subject];sa=[x['shuffledAnchor']['absRel'] for x in per_subject]
 result={'experiment':'agent2_w115_faceanything_hsrd9_eval','status':'COMPLETE','gpu':torch.cuda.get_device_name(0),'vramGiB':torch.cuda.get_device_properties(0).total_memory/1024**3,'torch':torch.__version__,
  'checkpointLicense':'cc-by-nc-4.0; research-only','checkpointBytes':int(sib.size),'checkpointSha256':ckhash,'identityCount':len(per_subject),'excludedPilotIdentity':'HSR0040','inputContract':'exactly five RGB crops and masks per identity; XMP and mesh are evaluator-only and opened after model inference',
  'primaryEndpoint':'per-identity pooled-pixel direct metric-depth RMSE in metres; fixed locked XMP pose, intrinsics, and Brown3 radial distortion in evaluator only; no fitted scale/translation/threshold/calibration','distortionModelAudit':{'allViewsBrown3':True,'brown3Coefficients':'xcr:DistortionCoeficients[0:3] as k1,k2,k3; remaining three values verified zero','application':'forward radial distortion applied only when projecting scan into source pixels; RGB inference unchanged'},'subjectResults':per_subject,
  'pairedSubjectBootstrap10k':{'jointMinusIndependentRmse':bootstrap(dj,di),'jointMinusIndependentAbsRel':bootstrap(aj,ai),'shuffledAnchorMinusIndependentAnchorRmse':bootstrap(sn,[x['views'][0]['independent']['rmse_m'] for x in per_subject]),'shuffledAnchorMinusIndependentAnchorAbsRel':bootstrap(sa,[x['views'][0]['independent']['absRel'] for x in per_subject])},
  'runtimeSec':round(time.monotonic()-t0,2),'modelInferenceSec':{'joint':total_joint,'independent':total_ind,'shuffled':total_null},'maxPeakAllocatedGiB':max_alloc,'maxPeakReservedGiB':max_reserved,'payloadsRemainOnColab':True,
  'claimBoundary':'nine identity-level HSRD LOD2 metric-depth transfer results; not the CGF 5,023-point scan metric, no tuning or production promotion; point estimates against paired RealityCapture XMP LOD2 raster'}
 OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps({'experiment':'agent2_w115_faceanything_hsrd9_eval','status':'FAILED','errorType':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()[-12000:]},indent=2)+'\n');raise
