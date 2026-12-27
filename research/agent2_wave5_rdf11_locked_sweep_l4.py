"""Locked RDF-11 Wave 5 synthetic sweep evaluation with the zero-flip guard."""
from __future__ import annotations

import json, math, subprocess, sys, time
from pathlib import Path

import cv2, mediapipe as mp, numpy as np, torch

ROOT=Path('/content/workspace'); DATA=ROOT/'agent2_wave5_data'; OUT=ROOT/'artifacts/agent2_colab_explorer'
sys.path.insert(0,str(ROOT/'research'))
from cgf_net import local_jacobian_topology_guard

def yaw(lm):
    span=max(abs(float(lm[263,0]-lm[33,0])),1e-5)
    return float(np.clip((float(lm[1,0])-(lm[33,0]+lm[263,0])*.5)/span*105.,-75.,75.))

def select_d(rows):
    chosen=[]
    for _ in range(5):
        best=None; value=-1e30
        for i,row in enumerate(rows):
            if i in chosen: continue
            p=np.eye(3)*.12
            for j in [*chosen,i]:
                d=np.asarray(rows[j]['ray']); p+=rows[j]['q']*(np.eye(3)-np.outer(d,d))
            sign,ld=np.linalg.slogdet(p); score=(ld if sign>0 else -1e9)+math.log(max(row['q'],.03))
            if score>value: best,value=i,score
        chosen.append(best)
    return sorted(chosen)

def select_condition(rows):
    chosen=[]
    for _ in range(5):
        best=None; value=-1e30
        for i,row in enumerate(rows):
            if i in chosen: continue
            p=np.eye(3)*.12
            for j in [*chosen,i]:
                d=np.asarray(rows[j]['ray']); p+=rows[j]['q']*(np.eye(3)-np.outer(d,d))
            e=np.linalg.eigvalsh(p); cond=float(e[-1]/max(e[0],1e-9))
            score=-math.log(cond)+.25*math.log(max(row['q'],.03))
            if score>value: best,value=i,score
        chosen.append(best)
    return sorted(chosen)

def main():
    start=time.time(); manifest=json.loads((DATA/'manifest.json').read_text()); paths=json.loads((DATA/'trajectory_paths.json').read_text())
    geom=np.load(ROOT/'research-data/cgf-geometric-cache.npz',allow_pickle=False); rows_by_id={int(x['subject']):x for x in manifest['rows']}
    subjects=[int(x) for x in geom['va_b_subject']]
    detector=mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
      base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'public/models/face_landmarker.task')),
      running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=True,
      output_facial_transformation_matrixes=False))
    inp_rows=[]; diagnostics=[]
    for sid in subjects:
        src=rows_by_id[sid]; by_view={int(x['view']):x for x in src['photos']}; fs=[]
        for t,v0 in enumerate(paths[str(sid)]):
            photo=by_view[int(v0)]; im=cv2.imread(str(DATA/'captures'/str(sid)/f'{int(v0)}.png'))
            if im is None: continue
            phase=t/29; scale=.90+.20*(.5+.5*math.sin(2*math.pi*phase+.4)); h,w=im.shape[:2]
            nw,nh=max(2,int(w*scale)),max(2,int(h*scale)); rs=cv2.resize(im,(nw,nh)); canvas=np.full_like(im,127);x=(w-nw)//2;y=(h-nh)//2
            if x>=0 and y>=0: canvas[y:y+nh,x:x+nw]=rs
            else: canvas[:]=rs[max(0,-y):max(0,-y)+h,max(0,-x):max(0,-x)+w]
            blur=t in (5,6,17,18,26); blink=t in (10,11,24)
            if blink:
                cy=int(h*.43); x0=int(w*.22); x1=int(w*.78); y0=max(0,cy-4);y1=min(h,cy+4)
                patch=canvas[y0:y1,x0:x1]; canvas[y0:y1,x0:x1]=cv2.GaussianBlur(patch,(7,7),2)
            if blur: canvas=cv2.GaussianBlur(canvas,(9,9),2.4)
            det=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)))
            if not det.face_landmarks: continue
            lm=np.asarray([[p.x*w,p.y*h,p.z*w] for p in det.face_landmarks[0]],np.float32)[:468]; yy=yaw(lm);r=math.radians(yy)
            sharp=float(np.clip(cv2.Laplacian(cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()/140.,0,1))
            eye=float(np.clip((abs(lm[159,1]-lm[145,1])+abs(lm[386,1]-lm[374,1]))/(2*w)*75.,0,1))
            fs.append({'t':t,'lm':lm,'yaw':yy,'ray':[math.sin(r),0.,math.cos(r)],'q':max(.03,sharp*max(.15,eye)),'w':w,'h':h})
        if len(fs)<20: raise RuntimeError(f'locked subject {sid}: {len(fs)}/30 detections')
        uniform=[]
        for t in np.linspace(0,29,5): uniform.append(min((i for i in range(len(fs)) if i not in uniform),key=lambda i:abs(fs[i]['t']-t)))
        detidx=select_d(fs); condidx=select_condition(fs)
        def pack(ix): return [{'landmarks':fs[i]['lm'].tolist(),'width':fs[i]['w'],'height':fs[i]['h'],'weight':1.} for i in ix]
        inp_rows.append({'subject':sid,'uniform':pack(uniform),'det':pack(detidx),'cond':pack(condidx)})
        diagnostics.append({'subject':sid,'detected':len(fs),'uniformT':[fs[i]['t'] for i in uniform],'detT':[fs[i]['t'] for i in detidx],'conditionT':[fs[i]['t'] for i in condidx]})
    detector.close(); inp=OUT/'agent2_wave5_rdf11_condition_fuseshape_input.json'; raw=OUT/'agent2_wave5_rdf11_condition_fuseshape_output.json'
    inp.write_text(json.dumps(inp_rows,separators=(',',':')))
    runner=OUT/'agent2_wave5_rdf11_fuseshape_runner.mjs'
    runner.write_text(r'''import{createServer}from'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');for(const r of rows)for(const k of ['uniform','det','cond']){const v=r[k].map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r[k+'Mesh']=Array.from(fuseShape(v,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions)}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node',str(runner),str(inp),str(raw)],cwd=ROOT,check=True)
    predictions=json.loads(raw.read_text()); index={int(s):i for i,s in enumerate(geom['va_b_subject'])}; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base=torch.as_tensor(np.stack([geom['va_b_m_full'][index[int(r['subject'])]] for r in predictions for _ in (0,1,2)]),device=device,dtype=torch.float32)
    cand=torch.as_tensor(np.stack([np.asarray(r[k+'Mesh'],np.float32).reshape(468,3) for r in predictions for k in ('uniform','det','cond')]),device=device,dtype=torch.float32)
    faces=torch.as_tensor(geom['triangles'],device=device,dtype=torch.long);adj=torch.as_tensor(geom['adj_1ring'],device=device,dtype=torch.float32)
    safe,ret,flips=local_jacobian_topology_guard(base,cand-base,faces,adj,min_ratio=.10,steps=12)
    if int(flips.sum())!=0: raise AssertionError(f'locked zero-flip gate failed: {int(flips.sum())}')
    safe=safe.cpu().numpy().reshape(len(predictions),3,468,3);ret=ret.cpu().numpy().reshape(len(predictions),3)
    labels=geom['region_labels'];names=[x.decode() if isinstance(x,bytes) else str(x) for x in geom['region_names']];nose=labels==next(i for i,x in enumerate(names) if 'nose' in x.lower())
    subject_results=[]
    for i,row in enumerate(predictions):
        target=geom['va_b_target'][index[int(row['subject'])]];u,d,c=safe[i]
        subject_results.append({'subject':row['subject'],'uniformWholeMm':float(np.sqrt(np.mean((u-target)**2))*10),
          'detWholeMm':float(np.sqrt(np.mean((d-target)**2))*10),'condWholeMm':float(np.sqrt(np.mean((c-target)**2))*10),
          'uniformNoseMm':float(np.sqrt(np.mean((u[nose]-target[nose])**2))*10),'detNoseMm':float(np.sqrt(np.mean((d[nose]-target[nose])**2))*10),
          'condNoseMm':float(np.sqrt(np.mean((c[nose]-target[nose])**2))*10),'uniformRetention':float(ret[i,0]),'detRetention':float(ret[i,1]),'conditionRetention':float(ret[i,2])})
    rng=np.random.default_rng(20261228);dw=np.asarray([r['detWholeMm']-r['uniformWholeMm'] for r in subject_results]);dn=np.asarray([r['detNoseMm']-r['uniformNoseMm'] for r in subject_results]);boot=rng.integers(0,len(subject_results),(10000,len(subject_results)))
    dc=np.asarray([r['condWholeMm']-r['uniformWholeMm'] for r in subject_results]);dnc=np.asarray([r['condNoseMm']-r['uniformNoseMm'] for r in subject_results])
    result={'protocol':'locked RDF-11; synthetic 30-frame resampling of 24 real fixed views, actual MediaPipe detection, scale jitter, five blur spikes, three synthetic eye-line occlusions; exact production fuseShape; frozen selectors; existing B0-relative Jacobian guard; all 33 outputs zero-flip',
      'nSubjects':len(subject_results),'detectedFrames':sum(x['detected'] for x in diagnostics),'attemptedFrames':len(subject_results)*30,'guardedFlipTotal':int(flips.sum()),
      'detMinusUniformWholeMm':{'mean':float(dw.mean()),'ci95':[float(x) for x in np.quantile(dw[boot].mean(axis=1),[.025,.975])]},
      'detMinusUniformNoseMm':{'mean':float(dn.mean()),'ci95':[float(x) for x in np.quantile(dn[boot].mean(axis=1),[.025,.975])]},
      'conditionMinusUniformWholeMm':{'mean':float(dc.mean()),'ci95':[float(x) for x in np.quantile(dc[boot].mean(axis=1),[.025,.975])]},
      'conditionMinusUniformNoseMm':{'mean':float(dnc.mean()),'ci95':[float(x) for x in np.quantile(dnc[boot].mean(axis=1),[.025,.975])]},
      'meanRetention':{'uniform':float(ret[:,0].mean()),'determinant':float(ret[:,1].mean()),'condition':float(ret[:,2].mean())},'subjects':subject_results,'frameDiagnostics':diagnostics,'runtimeSec':time.time()-start}
    (OUT/'agent2_wave5_rdf11_condition_guarded_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
