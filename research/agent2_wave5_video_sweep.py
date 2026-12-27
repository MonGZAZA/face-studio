"""Agent 2 Wave 5: synthetic 30-frame sweep replay on the Colab L4.

Uses real MediaPipe detections on 24-view validation photos sampled along a
synthetic 3-second trajectory, with blur/distance perturbations. Camera pose is
used only to construct the trajectory. The selector sees landmark-derived yaw,
sharpness, and time; it never receives camera IDs or calibration.
"""
from __future__ import annotations

import json, math, os, subprocess, time
from pathlib import Path
import zipfile

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path('/content/workspace')
DATA = ROOT / 'agent2_wave5_data'
OUT = ROOT / 'artifacts/agent2_colab_explorer'
OUT.mkdir(parents=True, exist_ok=True)
if not (DATA / 'manifest.json').exists():
    drive_data=Path('/content/drive/MyDrive/face-studio-colab/data')
    archive=ROOT/'agent2_wave5_sweep_reassembled.zip'
    with archive.open('wb') as dst:
        for i in (1,2,3):
            with (drive_data/f'agent2_wave5_sweep_part{i}.bin').open('rb') as src:
                while block:=src.read(8*1024*1024): dst.write(block)
    import hashlib
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!='cf7f0b37172e1b30c5cd3972d8c75c2b3670831a320d9537b19f407bf462f41e':
        raise RuntimeError(f'staged dataset checksum mismatch: {digest}')
    with zipfile.ZipFile(archive) as z: z.extractall(DATA)
MANIFEST = json.loads((DATA / 'manifest.json').read_text())
PATHS = json.loads((DATA / 'trajectory_paths.json').read_text())
CACHE = np.load(ROOT / 'research-data/cgf-geometric-cache.npz', allow_pickle=False)
SUBJECTS = [int(x) for x in CACHE['va_b_subject']]

def pose_yaw(lm: np.ndarray) -> float:
    # Landmark-only weak-perspective yaw proxy; camera metadata is not an input.
    eye_mid = (lm[33, 0] + lm[263, 0]) * .5
    eye_span = max(abs(lm[263, 0] - lm[33, 0]), 1e-5)
    return float(np.clip((lm[1, 0] - eye_mid) / eye_span * 105., -75., 75.))

def greedy_det(rows: list[dict], k: int = 5) -> list[int]:
    # Greedy D-optimal selection on landmark-derived yaw rays, with quality weights.
    chosen: list[int] = []
    for _ in range(k):
        best, best_score = None, -1e30
        for i, row in enumerate(rows):
            if i in chosen: continue
            rays = [rows[j]['ray'] for j in chosen] + [row['ray']]
            precision = np.eye(3) * .12
            for ray in rays:
                precision += row.get('quality_weight', 1.) * (np.eye(3) - np.outer(ray, ray))
            sign, ld = np.linalg.slogdet(precision)
            score = (ld if sign > 0 else -1e9) + math.log(max(row['quality_weight'], .03))
            if score > best_score: best, best_score = i, score
        chosen.append(int(best))
    return sorted(chosen)

def to_fuse(row: dict) -> dict:
    return {'landmarks': row['landmarks'][:468], 'width': row['width'], 'height': row['height'], 'weight': 1.}

def main() -> None:
    started = time.time()
    detector = mp.tasks.vision.FaceLandmarker.create_from_options(
        mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'public/models/face_landmarker.task')),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=False))
    summaries=[]; frame_payload=[]
    rows_by_id={int(r['subject']):r for r in MANIFEST['rows']}
    for sid in SUBJECTS:
        subj=rows_by_id[sid]; photos=sorted(subj['photos'], key=lambda p:int(p['view']))
        # Precomputed trajectory path maps time to source photos. Its calibration
        # metadata is absent from this job's candidate/selector input.
        candidates=[]
        for t in range(30):
            phase=t/29
            p=next(x for x in photos if int(x['view'])==int(PATHS[str(sid)][t]))
            image=cv2.imread(str(DATA/'captures'/str(sid)/f"{int(p['view'])}.png"))
            if image is None: continue
            # Mild selfie-distance variation plus sparse handheld motion-blur spikes.
            scale=0.91+0.18*(0.5+0.5*math.sin(2*math.pi*phase+0.4))
            h,w=image.shape[:2]; nw,nh=max(2,int(w*scale)),max(2,int(h*scale))
            scaled=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
            canvas=np.full_like(image, 127); x=(w-nw)//2; y=(h-nh)//2
            if x>=0 and y>=0: canvas[y:y+nh,x:x+nw]=scaled
            else:
                x0=max(0,-x); y0=max(0,-y); canvas[:,:]=scaled[y0:y0+h,x0:x0+w]
            blur= t in (5,6,17,18,26)
            if blur: canvas=cv2.GaussianBlur(canvas,(9,9),2.4)
            rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
            result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
            if not result.face_landmarks: continue
            lm=np.asarray([[v.x*w,v.y*h,v.z*w] for v in result.face_landmarks[0]],np.float32)
            yaw=pose_yaw(lm); rad=math.radians(yaw)
            # Crude eye closure proxy from real detector landmarks; low-quality
            # frames are downweighted, with no semantic expression labels.
            eye_open=float(np.clip((abs(lm[159,1]-lm[145,1])+abs(lm[386,1]-lm[374,1]))/(2*w)*75,0,1))
            sharp=float(np.clip(cv2.Laplacian(cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY),cv2.CV_32F).var()/140.,0,1))
            row={'subject':sid,'t':t,'yaw':yaw,'ray':[math.sin(rad),0.,math.cos(rad)],
                 'quality_weight':max(.03,sharp*max(.15,eye_open)), 'sharpness':sharp,
                 'eye_open_proxy':eye_open,'blur_injected':blur,'landmarks':lm.tolist(),
                 'width':float(w),'height':float(h)}
            candidates.append(row)
        if len(candidates)<20: raise RuntimeError(f'subject {sid}: only {len(candidates)} detected frames')
        uniform=np.linspace(0,len(candidates)-1,5).round().astype(int).tolist()
        det=greedy_det(candidates)
        frame_payload.append({'subject':sid,'uniform':[to_fuse(candidates[i]) for i in uniform],
                              'det':[to_fuse(candidates[i]) for i in det]})
        summaries.append({'subject':sid,'detectedFrames':len(candidates),'uniformIndices':uniform,
                          'determinantIndices':det,'uniformYaw': [round(candidates[i]['yaw'],2) for i in uniform],
                          'determinantYaw':[round(candidates[i]['yaw'],2) for i in det],
                          'determinantQuality':[round(candidates[i]['quality_weight'],3) for i in det]})
        print(f'subject {sid}: detected {len(candidates)}/30 frames',flush=True)
    detector.close()
    # Exact production fuseShape replay on the selected five views; no Agent 1 source edits.
    input_path=OUT/'agent2_wave5_fuseshape_input.json'; output_path=OUT/'agent2_wave5_fuseshape_output.json'
    input_path.write_text(json.dumps(frame_payload,separators=(',',':')))
    if not (ROOT/'node_modules/vite/package.json').exists():
        drive_data=Path('/content/drive/MyDrive/face-studio-colab/data')
        import shutil
        shutil.copy2(drive_data/'agent2_wave5_package.json',ROOT/'package.json')
        shutil.copy2(drive_data/'agent2_wave5_package-lock.json',ROOT/'package-lock.json')
        print('Installing pinned Face Studio JS dependencies for production fuseShape replay',flush=True)
        subprocess.run(['npm','ci','--no-audit','--no-fund'],cwd=ROOT,check=True)
    if not (ROOT/'src/reconstruct/fusion.ts').exists() or not (ROOT/'src/reconstruct/populationPrior.ts').exists():
        source_zip=Path('/content/drive/MyDrive/face-studio-colab/data/agent2_wave5_fusion_sources.zip')
        with zipfile.ZipFile(source_zip) as z: z.extractall(ROOT)
    runner=OUT/'agent2_wave5_fuseshape_runner.mjs'
    runner.write_text(r'''import {createServer} from 'vite';import{readFile,writeFile}from'node:fs/promises';const rows=JSON.parse(await readFile(process.argv[2],'utf8'));const s=await createServer({configFile:false,root:process.cwd(),server:{middlewareMode:true},appType:'custom',logLevel:'error'});try{const{fuseShape}=await s.ssrLoadModule('/src/reconstruct/fusion.ts');const{thaiProfilePrior,THIN_PRIOR_DEPTH}=await s.ssrLoadModule('/src/reconstruct/populationPrior.ts');for(const r of rows){for(const key of ['uniform','det']){const v=r[key].map(x=>({...x,landmarks:Float32Array.from(x.landmarks.flat())}));r[key+'Mesh']=Array.from(fuseShape(v,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH}).positions)}}await writeFile(process.argv[3],JSON.stringify(rows))}finally{await s.close()}''')
    subprocess.run(['node',str(runner),str(input_path),str(output_path)],cwd=ROOT,check=True)
    predicted=json.loads(output_path.read_text()); targets=CACHE['va_b_target']; subjects=CACHE['va_b_subject']
    target_index={int(s):i for i,s in enumerate(subjects)}
    per=[]; labels=CACHE['region_labels']; names=[x.decode() if isinstance(x,bytes) else str(x) for x in CACHE['region_names']]
    nose_id=next(i for i,nm in enumerate(names) if 'nose' in nm.lower()); nose_mask=labels==nose_id
    triangles=CACHE['triangles']
    for row in predicted:
        target=targets[target_index[int(row['subject'])]]
        a=np.asarray(row['uniformMesh'],dtype=np.float32).reshape(468,3)
        b=np.asarray(row['detMesh'],dtype=np.float32).reshape(468,3)
        def flips(mesh):
            p=mesh[triangles]; q=target[triangles]
            pn=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]); qn=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
            return int(np.sum(np.einsum('ij,ij->i',pn,qn)<=0))
        per.append({'subject':row['subject'],'uniformWholeRmseMm':float(np.sqrt(np.mean((a-target)**2))*10),
                    'detWholeRmseMm':float(np.sqrt(np.mean((b-target)**2))*10),
                    'uniformNoseRmseMm':float(np.sqrt(np.mean((a[nose_mask]-target[nose_mask])**2))*10),
                    'detNoseRmseMm':float(np.sqrt(np.mean((b[nose_mask]-target[nose_mask])**2))*10),
                    'uniformTriangleOrientationReversals':flips(a),'detTriangleOrientationReversals':flips(b)})
    rng=np.random.default_rng(20261227); d=np.asarray([x['detWholeRmseMm']-x['uniformWholeRmseMm'] for x in per]); n=np.asarray([x['detNoseRmseMm']-x['uniformNoseRmseMm'] for x in per])
    ix=rng.integers(0,len(per),(10000,len(per)))
    result={'protocol':'synthetic temporal resampling of 24 fixed real photos per subject; 30-frame trajectory; actual MediaPipe detections; scale variation and five blur spikes; no real phone video','subjects':per,'frameDiagnostics':summaries,
      'detMinusUniformWholeMm':{'mean':float(d.mean()),'ci95':[float(x) for x in np.quantile(d[ix].mean(axis=1),[.025,.975])]},
      'detMinusUniformNoseMm':{'mean':float(n.mean()),'ci95':[float(x) for x in np.quantile(n[ix].mean(axis=1),[.025,.975])]},
      'triangleOrientationReversals':{'uniformTotal':int(sum(x['uniformTriangleOrientationReversals'] for x in per)),
                                      'detTotal':int(sum(x['detTriangleOrientationReversals'] for x in per))},
      'runtimeSec':time.time()-started}
    (OUT/'agent2_wave5_video_sweep_result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
