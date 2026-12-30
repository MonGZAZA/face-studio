"""W153 greedy submodular facility-location view selection; image-only inputs."""
from __future__ import annotations
import hashlib, importlib, json, math, subprocess, sys, tarfile, time
from pathlib import Path
import cv2
import numpy as np
import torch

ROOT=Path('/content/workspace')
DATA=ROOT/'data/external_bench/realdenseface_ava256_validation'
PARTS=Path('/content/drive/MyDrive/face-studio-colab/data')
MODEL=PARTS/'agent2_face_landmarker.task'
OUT=ROOT/'artifacts/agent2_colab_explorer'
RESULT=OUT/'agent2_w153_submodular_yaw_coverage_result.json'
PROGRESS=OUT/'agent2_w153_submodular_yaw_coverage_progress.json'
SEEDS=tuple(20261530+i for i in range(10))
TAU_DEG=20.0
QUANTILES=np.linspace(.05,.95,5)

def require_l4():
 if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0): raise RuntimeError('W153 requires Colab Pro NVIDIA L4')
 p=torch.cuda.get_device_properties(0); return {'gpuName':torch.cuda.get_device_name(0),'vramGiB':round(p.total_memory/1024**3,2)}
def load_mp():
 try: mp=importlib.import_module('mediapipe')
 except ModuleNotFoundError:
  subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-input','--retries','1','--timeout','30','mediapipe==1.5.0'],check=True,timeout=180)
  importlib.invalidate_caches(); mp=importlib.import_module('mediapipe')
 if not hasattr(mp,'tasks') or not hasattr(mp.tasks.vision,'FaceLandmarker'): raise RuntimeError('MediaPipe Tasks FaceLandmarker unavailable')
 return mp
def yaw_from_lm(lm,w,h):
 p=lm.copy(); p[:,0]*=w; p[:,1]*=h; p[:,2]*=w
 span=max(abs(float(p[263,0]-p[33,0])),1e-5)
 return float(np.clip((float(p[1,0])-(p[33,0]+p[263,0])*.5)/span*105.,-75.,75.))
def quantile_pick(c):
 vals=np.asarray([x['yaw'] for x in c]); chosen=[]; used=set()
 for target in np.quantile(vals,QUANTILES):
  i=min((i for i in range(len(c)) if i not in used),key=lambda i:(abs(c[i]['yaw']-float(target)),c[i]['hash']))
  used.add(i); chosen.append(i)
 return chosen
def guided_pick(c):
 chosen=[min(range(len(c)),key=lambda i:(abs(c[i]['yaw']),c[i]['hash']))]
 while len(chosen)<5:
  selected=sorted(c[i]['yaw'] for i in chosen); lo=min(x['yaw'] for x in c); hi=max(x['yaw'] for x in c)
  edges=[(lo,selected[0])]+list(zip(selected,selected[1:]))+[(selected[-1],hi)]
  a,b=max(edges,key=lambda z:(z[1]-z[0],-z[0]))
  target=(a+b)/2
  unused=[i for i in range(len(c)) if i not in chosen]
  chosen.append(min(unused,key=lambda i:(abs(c[i]['yaw']-target),c[i]['hash'])))
 return chosen
def facility_pick(c):
 # Monotone submodular, quality-weighted facility location.
 # Similarity is a fixed Laplace kernel; no camera/calibration or target enters.
 yaw=np.asarray([x['yaw'] for x in c],dtype=np.float64)
 quality=np.asarray([x['qualityWeight'] for x in c],dtype=np.float64)
 sim=np.exp(-np.abs(yaw[:,None]-yaw[None,:])/TAU_DEG)
 best=np.zeros(len(c),dtype=np.float64); chosen=[]
 while len(chosen)<5:
  unused=[i for i in range(len(c)) if i not in chosen]
  gains=[float((quality*np.maximum(best,sim[:,i])).sum()-(quality*best).sum()) for i in unused]
  m=max(gains)
  # Stable deterministic tie resolution independent of camera metadata.
  i=min((j for j,g in zip(unused,gains) if abs(g-m)<=1e-12),key=lambda j:c[j]['hash'])
  chosen.append(i); best=np.maximum(best,sim[:,i])
 return chosen
def max_gap(angles):
 x=np.sort(np.mod(np.asarray(angles,dtype=np.float64),2*np.pi))
 return float(np.max(np.diff(np.r_[x,x[0]+2*np.pi]))*180/np.pi)
def azimuth(camera,head,pose):
 R=np.asarray(camera['R'],dtype=np.float64); t=np.asarray(camera['t'],dtype=np.float64); center=-R.T@t
 root,_=cv2.Rodrigues(np.asarray(pose,dtype=np.float64).reshape(3,1)); local=root.T@(center-head)
 return math.atan2(float(local[0]),float(local[2]))
def main():
 start=time.time(); OUT.mkdir(parents=True,exist_ok=True)
 PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','stage':'preflight','subjectsProcessed':0})+'\n')
 gpu=require_l4()
 if not DATA.exists() or not (DATA/'metadata/cameras.json').is_file() or not (DATA/'registrations').is_dir(): raise FileNotFoundError('W91 staged validation data missing')
 if not MODEL.is_file(): raise FileNotFoundError(f'MediaPipe model missing: {MODEL}')
 mp=load_mp(); cams=json.loads((DATA/'metadata/cameras.json').read_text()); subjects=sorted(p.stem for p in (DATA/'registrations').glob('*.npz'))
 if len(subjects)!=13: raise RuntimeError(f'expected 13 subjects; found {len(subjects)}')
 detector=mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=False,output_facial_transformation_matrixes=False))
 records=[]; subject_counts=[]; decoded=detected=registered=0
 try:
  for si,sid in enumerate(subjects):
   z=np.load(DATA/'registrations'/f'{sid}.npz',allow_pickle=False); frames=[str(x) for x in z['frame_ids']]; row={f:i for i,f in enumerate(frames)}; registered+=len(frames); by={}
   with tarfile.open(DATA/'Images'/f'{sid}.tar','r:') as tf:
    for m in tf:
     if not m.isfile() or not m.name.lower().endswith('.jpg'): continue
     parts=m.name.split('/')
     if len(parts)!=3 or parts[0]!='images' or parts[1] not in row: continue
     cid=Path(parts[2]).stem
     if cid not in cams[sid]: continue
     f=tf.extractfile(m)
     if f is None: continue
     blob=f.read(); im=cv2.imdecode(np.frombuffer(blob,dtype=np.uint8),cv2.IMREAD_COLOR)
     if im is None: continue
     decoded+=1; rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB); h,w=rgb.shape[:2]
     res=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
     if not res.face_landmarks: continue
     lm=np.asarray([[v.x,v.y,v.z] for v in res.face_landmarks[0]],dtype=np.float32)[:468]
     if lm.shape!=(468,3) or not np.isfinite(lm).all(): continue
     xy=lm[:,:2].astype(np.float64)*np.asarray([w,h],dtype=np.float64)
     x0,y0=np.floor(xy.min(axis=0)).astype(int); x1,y1=np.ceil(xy.max(axis=0)).astype(int)
     pad_x=max(2,int((x1-x0)*.15)); pad_y=max(2,int((y1-y0)*.15))
     x0=max(0,x0-pad_x); y0=max(0,y0-pad_y); x1=min(w,x1+pad_x); y1=min(h,y1+pad_y)
     gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); roi=gray[y0:y1,x0:x1]
     sharpness=float(cv2.Laplacian(roi,cv2.CV_32F).var()) if roi.size else 0.0
     if not math.isfinite(sharpness): sharpness=0.0
     detected+=1; by.setdefault(parts[1],[]).append({'cid':cid,'yaw':yaw_from_lm(lm,w,h),'sharpness':sharpness,'hash':hashlib.sha256(blob).hexdigest()})
   valid=0
   for fid in frames:
    c=by.get(fid,[])
    if len(c)<5: continue
    sharp=np.log1p(np.asarray([x['sharpness'] for x in c],dtype=np.float64))
    lo,hi=np.quantile(sharp,(.05,.95))
    scaled=np.clip((sharp-lo)/max(float(hi-lo),1e-12),0,1)
    for item,q in zip(c,scaled): item['qualityWeight']=float(.5+.5*q)
    valid+=1; irow=row[fid]; head=np.asarray(z['vertices_world'][irow],dtype=np.float64).mean(axis=0); pose=z['pose'][irow,:3]
    # Freeze image-only choices before any camera metadata lookup.
    fi=facility_pick(c); gi=guided_pick(c); qi=quantile_pick(c); rng_ids=sorted(range(len(c)),key=lambda i:c[i]['hash']); rnd=[]
    for seed in SEEDS:
     rng=np.random.default_rng(seed); rnd.append([rng_ids[int(k)] for k in rng.choice(len(rng_ids),size=5,replace=False)])
    selections={'facilityLocation':fi,'guided':gi,'yawQuantile':qi}
    angle_cache={i:azimuth(cams[sid][c[i]['cid']],head,pose) for ids in [fi,gi,qi,*rnd] for i in ids}
    gaps={name:[max_gap([angle_cache[i] for i in ids[:k]]) for k in range(2,6)] for name,ids in selections.items()}
    rgaps=np.asarray([[max_gap([angle_cache[i] for i in ids[:k]]) for k in range(2,6)] for ids in rnd],dtype=np.float64)
    records.append({'subject':sid,'frameId':fid,'detectedViews':len(c),'facilityYaw':[c[i]['yaw'] for i in fi],
      'guidedYaw':[c[i]['yaw'] for i in gi],'quantileYaw':[c[i]['yaw'] for i in qi],
      'facilityGapDegByK':gaps['facilityLocation'],'guidedGapDegByK':gaps['guided'],
      'quantileGapDegByK':gaps['yawQuantile'],'randomMeanGapDegByK':rgaps.mean(axis=0).tolist(),
      'facilityQualityMean':float(np.mean([c[i]['qualityWeight'] for i in fi])),
      'guidedQualityMean':float(np.mean([c[i]['qualityWeight'] for i in gi])),
      'quantileQualityMean':float(np.mean([c[i]['qualityWeight'] for i in qi])),
      'randomQualityMean':float(np.mean([[c[i]['qualityWeight'] for i in ids] for ids in rnd]))})
   subject_counts.append({'subject':sid,'registeredFrames':len(frames),'framesWithAtLeastFiveDetections':valid})
   PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','stage':'detect_and_score','subjectsProcessed':si+1,'subjectsExpected':13,'decodedImages':decoded,'detectedImages':detected,'registeredFrames':registered,'scoredFrames':len(records)})+'\n')
   print(f'W153 {sid}: {valid}/{len(frames)} frames, scored total={len(records)}',flush=True)
 finally: detector.close()
 rate=len(records)/max(registered,1); gate=rate>=.90 and len(subject_counts)==13
 per=[]
 for st in subject_counts:
  per.append({**st,'validRate':st['framesWithAtLeastFiveDetections']/max(st['registeredFrames'],1)})
 comparison=[]
 if gate and len(per)==13:
  m=np.asarray([[np.mean([r['facilityGapDegByK'][j] for r in records if r['subject']==x['subject']]) for j in range(4)] for x in per],dtype=np.float64)
  q=np.asarray([[np.mean([r['quantileGapDegByK'][j] for r in records if r['subject']==x['subject']]) for j in range(4)] for x in per],dtype=np.float64)
  g=np.asarray([[np.mean([r['guidedGapDegByK'][j] for r in records if r['subject']==x['subject']]) for j in range(4)] for x in per],dtype=np.float64)
  rmat=np.asarray([[np.mean([r['randomMeanGapDegByK'][j] for r in records if r['subject']==x['subject']]) for j in range(4)] for x in per],dtype=np.float64)
  rng=np.random.default_rng(20261531)
  for label,other in [('facilityMinusQuantile',q),('facilityMinusGuided',g),('facilityMinusRandomMean',rmat)]:
   d=m-other
   for j,k in enumerate(range(2,6)):
    boot=np.asarray([d[rng.integers(0,len(d),size=len(d)),j].mean() for _ in range(10000)])
    comparison.append({'contrast':label,'kViews':k,'estimand':'facility-location minus comparator mean maximum circular azimuth gap in degrees; negative favors facility location','meanDeg':float(d[:,j].mean()),'ci95Deg':[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],'subjects':13,'bootstrapResamples':10000})
 result={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w153_submodular_yaw_coverage','status':'coverage_audit_complete' if gate else 'support_gate_failed','gpu':gpu,'runtimeSec':round(time.time()-start,3),'dataset':'RealDenseFace-Ava256 validation, fixed synchronized multi-camera views','subjects':13,'registeredFrames':registered,'scoredFrames':len(records),'validFrameRate':rate,'gate90PercentPass':gate,'decodedRgbImages':decoded,'detectedRgbImages':detected,'policy':f'greedy 5-view quality-weighted facility-location over detected image-only yaw; similarity exp(-abs(yaw_i-yaw_j)/{TAU_DEG:g} degrees); per-frame log-Laplacian quality rank mapped to [0.5,1.0]; stable RGB SHA-256 tie break','selectorsCompared':['quality-weighted yaw facility-location','W123 closed-loop yaw-gap','W92 yaw quantiles','ten fixed-seed random draws'],'evaluationOnly':'camera extrinsics and fitted FLAME frame pose joined only after all selector choices were frozen; circular camera azimuth max-gap by prefixes K=2..5','pairedSubjectBootstrap':comparison,'perSubject':per,'perFrame':records,'claimBoundary':'fixed-rig selector coverage and image-quality simulation only; not handheld capture, reconstruction quality, physical-surface accuracy, or product promotion'}
 RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':13,'registeredFrames':registered,'scoredFrames':len(records),'validFrameRate':rate,'gate90PercentPass':gate})+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='perFrame'},indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
