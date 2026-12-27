"""Wave 5 full-cohort synthetic sweep selector comparison on Colab L4."""
from __future__ import annotations

import hashlib, json, math, shutil, subprocess, tarfile, time, zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT=Path('/content/workspace'); DATA=ROOT/'agent2_wave5_rdf232_data'
OUT=ROOT/'artifacts/agent2_colab_explorer'; OUT.mkdir(parents=True,exist_ok=True)
PARTS=Path('/content/drive/MyDrive/face-studio-colab/data')
EXPECTED='fc8bf52a2343988445b73886df0c70321cba0095b05007c3334ce3f3dd0a5ac8'

def stage_inputs():
    if (DATA/'manifest.json').exists(): return
    archive=ROOT/'agent2_wave5_rdf232_sweep.tar'
    h=hashlib.sha256()
    with archive.open('wb') as dst:
        for i in range(1,14):
            with (PARTS/f'agent2_wave5_rdf232_v2_part{i:02d}.bin').open('rb') as src:
                while block:=src.read(8<<20): dst.write(block); h.update(block)
    if h.hexdigest()!=EXPECTED: raise RuntimeError(f'payload checksum mismatch {h.hexdigest()}')
    DATA.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'r:') as tar: tar.extractall(DATA,filter='data')

def yaw_from_landmarks(lm):
    span=max(abs(float(lm[263,0]-lm[33,0])),1e-5)
    return float(np.clip((float(lm[1,0])-(lm[33,0]+lm[263,0])*.5)/span*105.,-75.,75.))

def ray_from_yaw(yaw):
    r=math.radians(yaw); return np.asarray([math.sin(r),0.,math.cos(r)])

def d_optimal(rows,k=5):
    chosen=[]
    for _ in range(k):
        best=None; best_score=-1e30
        for i,row in enumerate(rows):
            if i in chosen: continue
            info=np.eye(3)*.12
            for j in [*chosen,i]:
                d=rows[j]['ray']; info+=rows[j]['quality']*(np.eye(3)-np.outer(d,d))
            sign,logdet=np.linalg.slogdet(info)
            score=(logdet if sign>0 else -1e9)+math.log(max(row['quality'],.03))
            if score>best_score: best,best_score=i,score
        chosen.append(best)
    return sorted(chosen)

def condition_optimal(rows,k=5):
    chosen=[]
    for _ in range(k):
        best=None; best_score=-1e30
        for i,row in enumerate(rows):
            if i in chosen: continue
            info=np.eye(3)*.12
            for j in [*chosen,i]:
                d=rows[j]['ray']; info+=rows[j]['quality']*(np.eye(3)-np.outer(d,d))
            eig=np.linalg.eigvalsh(info); cond=float(eig[-1]/max(eig[0],1e-9))
            score=-math.log(cond)+.25*math.log(max(row['quality'],.03))
            if score>best_score: best,best_score=i,score
        chosen.append(best)
    return sorted(chosen)

def main():
    started=time.time(); stage_inputs()
    manifest=json.loads((DATA/'manifest.json').read_text()); paths=json.loads((DATA/'trajectory_paths.json').read_text())
    geometric=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False)
    scan=np.load(ROOT/'artifacts/v9_campaign/rdf_5023_scan_cache.npz',allow_pickle=False)
    subjects=[int(x) for x in geometric['tr_b_subject']]
    if set(subjects)!=set(map(int,scan['tr_sids'])): raise RuntimeError('RDF-232 photo/scan cache identities disagree')
    row_map={int(x['subject']):x for x in manifest['rows']}
    landmarker=mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
      base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'public/models/face_landmarker.task')),
      running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=True,
      output_facial_transformation_matrixes=False))
    payload=[]; frame_diagnostics=[]
    for si,sid in enumerate(subjects):
        source=row_map[sid]; by_view={int(p['view']):p for p in source['photos']}; frames=[]
        for t,view0 in enumerate(paths[str(sid)]):
            p=by_view[int(view0)]; image=cv2.imread(str(DATA/'captures'/str(sid)/f'{int(view0)}.png'))
            if image is None: continue
            phase=t/29.; scale=.90+.20*(.5+.5*math.sin(2*math.pi*phase+.4))
            h,w=image.shape[:2]; nw,nh=max(2,int(w*scale)),max(2,int(h*scale)); resized=cv2.resize(image,(nw,nh))
            canvas=np.full_like(image,127); x=(w-nw)//2; y=(h-nh)//2
            if x>=0 and y>=0: canvas[y:y+nh,x:x+nw]=resized
            else: canvas[:]=resized[max(0,-y):max(0,-y)+h,max(0,-x):max(0,-x)+w]
            blur=t in (5,6,17,18,26)
            blink=t in (10,11,24)
            if blink:
                # Synthetic short eye-line occlusion; detector remains unmodified.
                cy=int(h*.43); canvas[max(0,cy-4):min(h,cy+4),int(w*.22):int(w*.78)]=cv2.GaussianBlur(canvas[max(0,cy-4):min(h,cy+4),int(w*.22):int(w*.78)],(7,7),2)
            if blur: canvas=cv2.GaussianBlur(canvas,(9,9),2.4)
            rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
            detections=landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
            if not detections.face_landmarks: continue
            lm=np.asarray([[v.x*w,v.y*h,v.z*w] for v in detections.face_landmarks[0]],np.float32)[:468]
            yaw=yaw_from_landmarks(lm); rad=math.radians(yaw)
            sharp=float(np.clip(cv2.Laplacian(cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()/140.,0,1))
            eye=float(np.clip((abs(lm[159,1]-lm[145,1])+abs(lm[386,1]-lm[374,1]))/(2*w)*75.,0,1))
            frames.append({'t':t,'yaw':yaw,'ray':[math.sin(rad),0.,math.cos(rad)],'quality':max(.03,sharp*max(.15,eye)),
                           'sharp':sharp,'eyeOpen':eye,'blurInjected':blur,'blinkOcclusionInjected':blink,
                           'landmarks':lm.tolist(),'width':float(w),'height':float(h)})
        if len(frames)<20: raise RuntimeError(f'{sid}: only {len(frames)}/30 detected')
        targets=np.linspace(0,29,5)
        uniform=[]
        for target_t in targets:
            choice=min((i for i in range(len(frames)) if i not in uniform),key=lambda i:abs(frames[i]['t']-target_t))
            uniform.append(choice)
        det=d_optimal(frames); cond=condition_optimal(frames)
        def views(indices): return [{'landmarks':frames[i]['landmarks'][:468],'width':frames[i]['width'],'height':frames[i]['height'],'weight':1.} for i in indices]
        payload.append({'subject':sid,'uniform':views(uniform),'det':views(det),'cond':views(cond)})
        frame_diagnostics.append({'subject':sid,'detected':len(frames),'uniformT':[frames[i]['t'] for i in uniform],
                                  'detT':[frames[i]['t'] for i in det],'uniformYaw':[round(frames[i]['yaw'],2) for i in uniform],
                                  'detYaw':[round(frames[i]['yaw'],2) for i in det],
                                  'conditionT':[frames[i]['t'] for i in cond],
                                  'conditionYaw':[round(frames[i]['yaw'],2) for i in cond],
                                  'injectedBlurFrames':5,'injectedEyeOcclusionFrames':3})
        if (si+1)%20==0: print(f'detected subject {si+1}/232',flush=True)
    landmarker.close()
    inp=OUT/'agent2_wave5_rdf232_condition_fuseshape_input.json'; out=OUT/'agent2_wave5_rdf232_condition_fuseshape_output.json'
    inp.write_text(json.dumps(payload,separators=(',',':')))
    if not (ROOT/'node_modules/vite/package.json').exists():
        shutil.copy2(PARTS/'agent2_wave5_package.json',ROOT/'package.json')
        shutil.copy2(PARTS/'agent2_wave5_package-lock.json',ROOT/'package-lock.json')
        subprocess.run(['npm','ci','--no-audit','--no-fund'],cwd=ROOT,check=True)
    if not (ROOT/'src/reconstruct/fusion.ts').exists() or not (ROOT/'src/reconstruct/populationPrior.ts').exists():
        with zipfile.ZipFile(PARTS/'agent2_wave5_fusion_sources.zip') as z: z.extractall(ROOT)
    runner=OUT/'agent2_wave5_rdf232_condition_fuseshape_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');for(const r of rows)for(const k of ['uniform','det','cond']){const v=r[k].map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r[k+'Mesh']=Array.from(fuseShape(v,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node',str(runner),str(inp),str(out)],cwd=ROOT,check=True)
    fused=json.loads(out.read_text()); target_map={int(s):i for i,s in enumerate(geometric['tr_b_subject'])}
    labels=geometric['region_labels']; names=[x.decode() if isinstance(x,bytes) else str(x) for x in geometric['region_names']]
    nose=labels==next(i for i,x in enumerate(names) if 'nose' in x.lower()); tris=geometric['triangles']
    records=[]
    for row in fused:
        sid=int(row['subject']); target=geometric['tr_b_target'][target_map[sid]]
        a=np.asarray(row['uniformMesh'],np.float32).reshape(468,3); b=np.asarray(row['detMesh'],np.float32).reshape(468,3); c=np.asarray(row['condMesh'],np.float32).reshape(468,3)
        def flips(mesh):
            p=mesh[tris]; q=target[tris]; pn=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); qn=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
            return int(np.sum(np.einsum('ij,ij->i',pn,qn)<=0))
        records.append({'subject':sid,'uniformWholeMm':float(np.sqrt(np.mean((a-target)**2))*10),
          'detWholeMm':float(np.sqrt(np.mean((b-target)**2))*10),'condWholeMm':float(np.sqrt(np.mean((c-target)**2))*10),
          'uniformNoseMm':float(np.sqrt(np.mean((a[nose]-target[nose])**2))*10),
          'detNoseMm':float(np.sqrt(np.mean((b[nose]-target[nose])**2))*10),'condNoseMm':float(np.sqrt(np.mean((c[nose]-target[nose])**2))*10),
          'uniformTargetRelativeReversals':flips(a),'detTargetRelativeReversals':flips(b)})
    rng=np.random.default_rng(20261227); d=np.asarray([x['detWholeMm']-x['uniformWholeMm'] for x in records]); dn=np.asarray([x['detNoseMm']-x['uniformNoseMm'] for x in records])
    dc=np.asarray([x['condWholeMm']-x['uniformWholeMm'] for x in records]); dnc=np.asarray([x['condNoseMm']-x['uniformNoseMm'] for x in records])
    ix=rng.integers(0,len(records),(10000,len(records)))
    result={'protocol':'RDF-232 train-only full photo cohort; synthetic temporal resampling of source captures from 30-step yaw path; scale variation, 5 blur spikes and 3 synthetic eye-line occlusions; actual MediaPipe detections; exact production fuseShape; calibration used only for path construction and absent from selector input',
      'nSubjects':len(records),'nDetectedFrames':sum(x['detected'] for x in frame_diagnostics),'attemptedFrames':len(records)*30,
      'wholeDetMinusUniformMm':{'mean':float(d.mean()),'ci95':[float(x) for x in np.quantile(d[ix].mean(axis=1),[.025,.975])]},
      'noseDetMinusUniformMm':{'mean':float(dn.mean()),'ci95':[float(x) for x in np.quantile(dn[ix].mean(axis=1),[.025,.975])]},
      'wholeConditionMinusUniformMm':{'mean':float(dc.mean()),'ci95':[float(x) for x in np.quantile(dc[ix].mean(axis=1),[.025,.975])]},
      'noseConditionMinusUniformMm':{'mean':float(dnc.mean()),'ci95':[float(x) for x in np.quantile(dnc[ix].mean(axis=1),[.025,.975])]},
      'targetRelativeTriangleReversals':{'uniformTotal':sum(x['uniformTargetRelativeReversals'] for x in records),'detTotal':sum(x['detTargetRelativeReversals'] for x in records)},
      'subjects':records,'frameDiagnostics':frame_diagnostics,'runtimeSec':time.time()-started,
      'scopeLimit':'This remains synthetic resampling from fixed multi-camera photographs, not captured smartphone video; frozen CGF-v5 local burst fusion is not included.'}
    (OUT/'agent2_wave5_rdf232_condition_sweep_result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
