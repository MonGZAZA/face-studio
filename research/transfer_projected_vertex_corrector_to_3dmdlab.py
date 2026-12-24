from __future__ import annotations
import argparse, json, pickle, types
import sys
import cv2
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from scipy.stats import t as student_t
from dense_ply_io import write_ply
from train_realdenseface_topology_regularized_corrector import (
    CHECKPOINT as TOPOLOGY_CHECKPOINT, VertexViewCorrector, SCALE_MM)
from train_realdenseface_generic_dinov2_camera_normal_predictor import load_encoder
# The existing pilot module imports nvdiffrast for mesh optimization at import
# time. This transfer only reuses its crop/mask helper, so provide a no-op
# refinement module to avoid adding an unused rasterizer dependency.
_stub=types.ModuleType('experiment_realdenseface_normal_guided_mesh_refinement')
_stub.refine=lambda *args,**kwargs: None
sys.modules.setdefault('experiment_realdenseface_normal_guided_mesh_refinement',_stub)
from experiment_3dmdlab_generic_dinov2_normal_transfer import make_inputs
from score_3dmdlab_face_studio_surface import (
    uniform_surface, surface_error, face_region_surface_error, nose_metric_errors)
from score_3dmdlab_surface import read_obj, transform_mesh

ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'research-data'; OUTDIR=DATA/'skullptor-normal-estimator'
OUT=DATA/'3dmdlab-projected-vertex-corrector-transfer.json'; MESH_DIR=DATA/'3dmdlab-projected-vertex-corrector-meshes'
STABLE_FS=np.asarray((33,133,362,263,61,291,152),dtype=np.int64); STABLE_SCAN=np.asarray((36,39,42,45,48,54,8),dtype=np.int64)

def train_face_box():
    report=json.loads((DATA/'realdenseface-train-face-studio-landmarks.json').read_text()); boxes=[]
    for r in report['rows']:
        if not r.get('detected') or len(r.get('landmarks',[]))<468: continue
        w,h=int(r['width']),int(r['height']); side=min(w,h); x0=(w-side)//2; y0=(h-side)//2
        q=np.asarray(r['landmarks'],dtype=np.float64)[:468,:2]*[w,h]; q=(q-[x0,y0])/side
        lo,hi=np.quantile(q,[.01,.99],axis=0); boxes.append(hi-lo)
    if not boxes: raise RuntimeError('No training face-box stats')
    return np.median(np.asarray(boxes),axis=0)

def infer_mesh(model, encoder, base_cm, faces, cams, images, parser, device, face_box):
    x,masks,view_records=make_inputs(images,cams,parser,device,[{'geometry':{'positionsCm':base_cm.reshape(-1).tolist()}}]*len(images),face_box)
    mean=torch.tensor((.485,.456,.406),device=device)[None,:,None,None]; std=torch.tensor((.229,.224,.225),device=device)[None,:,None,None]
    with torch.inference_mode():
        rgb=F.interpolate(x[:,:3],size=(252,252),mode='bicubic',align_corners=False)
        tok=encoder.forward_features((rgb-mean)/std); f=tok[:,1:,:].reshape(len(tok),18,18,768).permute(0,3,1,2).contiguous()
    base=base_cm*10.; center=(base[129]+base[358]+base[133]+base[362])/4
    grid=[]; vis=[]; vis_hull=[]; vis_hull_front=[]; directions=[]
    vertex_normals=np.asarray(trimesh.Trimesh(vertices=base_cm,faces=faces,process=False).vertex_normals)
    face_dir=base_cm[4]-base_cm[[129,358,133,362]].mean(axis=0)
    if np.dot(vertex_normals[4],face_dir)<0: vertex_normals=-vertex_normals
    for vi,(cam,vr) in enumerate(zip(cams,view_records,strict=True)):
        R=np.asarray(cam['R'],dtype=np.float64); t=np.asarray(cam['tCm'],dtype=np.float64)
        c=base_cm@R.T+t[None,:]; k=np.asarray(vr['adjustedK'],dtype=np.float64); pix=c@k.T; xy=pix[:,:2]/pix[:,2:3]
        g=xy/256*2-1; g=np.nan_to_num(g,nan=2,posinf=2,neginf=2)
        h,w=masks[vi].shape; ix=np.rint(xy[:,0]).astype(int); iy=np.rint(xy[:,1]).astype(int)
        inside=(c[:,2]>0)&np.isfinite(xy).all(axis=1)&(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
        visible=np.zeros(len(base),dtype=bool); visible[inside]=masks[vi,iy[inside],ix[inside]]>.5
        # Alternative scan-independent visibility: 2D face-landmark convex hull,
        # optionally intersected with front-facing mesh vertices. This tests
        # whether the external parser mask was hiding useful image evidence.
        with Image.open(images[vi]) as im: iw,ih=im.size
        crop=min(iw,ih); lm=np.asarray(cam['landmarks'],dtype=np.float64)[:468,:2]*[iw,ih]
        lo,hi=np.quantile(lm,[.01,.99],axis=0); box=(hi-lo)/crop
        scale=float(np.sqrt((box[0]/face_box[0])*(box[1]/face_box[1]))); scale=float(np.clip(scale,.8,1.8))
        side=max(crop,int(round(crop*scale))); cc=(lo+hi)*.5; left=int(round(cc[0]-side/2)); top=int(round(cc[1]-side/2))
        lm_crop=(lm-[left,top])*256/side
        hull=cv2.convexHull(lm_crop.astype(np.float32)); hull_mask=np.zeros((h,w),dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask,np.rint(hull).astype(np.int32),1)
        inside_hull=np.zeros(len(base),dtype=bool); inside_hull[inside]=hull_mask[iy[inside],ix[inside]]>0
        v_hull=inside & inside_hull
        vis_hull.append(v_hull)
        grid.append(g.astype(np.float32)); vis.append(visible)
        cc=(-R.T@t)*10; d=cc-center; d/=max(np.linalg.norm(d),1e-8); directions.append(d)
        # Vertex-normal sign is oriented toward the camera using the nose-tip
        # direction. The closed/open boundary can still limit this heuristic.
        to_camera=cc[None,:]-base; to_camera/=np.maximum(np.linalg.norm(to_camera,axis=1,keepdims=True),1e-8)
        front=(vertex_normals*to_camera).sum(axis=1)>0
        vis_hull_front.append(v_hull & front)
    pos=(base-center)/SCALE_MM
    dirs_t=torch.tensor(np.asarray(directions)[None],device=device,dtype=torch.float32); grid_t=torch.tensor(np.asarray(grid)[None],device=device)
    pos_t=torch.tensor(pos[None],device=device,dtype=torch.float32)
    candidates={}; support={}
    nose_ids=np.asarray([168,6,197,195,5,4,1,19,94,2,98,97,326,327,294,278,344,440,275,45,220,115,48,64],dtype=np.int64)
    nose_neutral=np.ones(len(base),dtype=np.float64); nose_neutral[nose_ids]=0.
    for mode,visibility in (('parserMask',vis),('landmarkHull',vis_hull),('landmarkHullFront',vis_hull_front)):
        with torch.inference_mode():
            delta=model(f[None],grid_t,torch.tensor(np.asarray(visibility)[None],device=device,dtype=torch.float32),dirs_t,pos_t).cpu().numpy()[0]*SCALE_MM
        raw=base+delta; dist=np.linalg.norm(base-np.mean(base[[2,4,5,6,168,195,197,98,327,129,358]],axis=0),axis=1); local=np.exp(-.5*(dist/20.)**2); w=.75+.25*local
        candidates[mode]={'raw':raw,'spatialGate':base+delta*w[:,None],
                          'noseNeutral':base+delta*nose_neutral[:,None]}; support[mode]=[int(a.sum()) for a in visibility]
    return candidates,{'views':view_records,'visibleVerticesPerView':support,
                       'fractionProjectedVerticesSupportedByParserMask':float(np.mean([v.mean() for v in vis])*100)}

def paired_summary(a,b,seed):
    delta=np.asarray(a)-np.asarray(b); rng=np.random.default_rng(seed); draws=rng.choice(delta,(50000,len(delta)),replace=True).mean(axis=1)
    ci=np.quantile(draws,[.025,.975]); return {'candidateMinusBaselineMean':float(delta.mean()),'ci95':[float(x) for x in ci],
      'candidateBetterSubjects':int((delta<0).sum()),'candidateWorseSubjects':int((delta>0).sum())}

def main():
    global OUT,MESH_DIR,TOPOLOGY_CHECKPOINT
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',type=Path,default=TOPOLOGY_CHECKPOINT)
    ap.add_argument('--output',type=Path,default=OUT); ap.add_argument('--mesh-dir',type=Path,default=MESH_DIR)
    args=ap.parse_args(); TOPOLOGY_CHECKPOINT=args.checkpoint; OUT=args.output; MESH_DIR=args.mesh_dir
    torch.set_num_threads(4); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('CUDA required')
    import facer
    parser=facer.face_parser('farl/celebm/448',device=device,model_path=str(DATA/'dense-torch-cache'/'hub'/'checkpoints'/'face_parsing.farl.celebm.main_ema_181500_jit.pt'))
    orig=parser.unify_image_dtype
    def tolerant(self,images):
        if isinstance(images,torch.Tensor) and images.is_floating_point() and images.numel():
            mx=float(images.detach().max())
            if 1.<mx<=1.01: images=images.clamp(0,1)
            elif 1.01<mx<=255: images=images/255.
        return orig(images)
    parser.unify_image_dtype=types.MethodType(tolerant,parser)
    encoder=load_encoder(device)
    model=VertexViewCorrector().to(device).eval(); model.load_state_dict(torch.load(TOPOLOGY_CHECKPOINT,map_location=device,weights_only=True))
    manifest=json.loads((DATA/'3dmdlab-real'/'input-manifest.json').read_text()); poses=json.loads((DATA/'3dmdlab-camera-pose-from-facestudio.json').read_text())
    det=json.loads((DATA/'3dmdlab-face-studio-landmarks.json').read_text()); fsdata=json.loads((DATA/'3dmdlab-face-studio-meshes.json').read_text())
    detmap={(int(r['subject']),int(r['view'])):r for r in det['rows']}; posemap={(int(r['subject']),int(r['view'])):r for r in poses['views']}; fsmap={int(r['subject']):r for r in fsdata['rows']}
    with (ROOT/'research'/'external'/'itwmm'/'evaluation'/'lsfm_lms_indexes.pkl').open('rb') as f: lsfm=np.asarray(pickle.load(f),dtype=int)
    results=[]; meshes={}; facebox=train_face_box(); MESH_DIR.mkdir(parents=True,exist_ok=True)
    for subj in manifest['rows']:
        sid=int(subj['subject']); fs=fsmap[sid]['geometry']; base_cm=np.asarray(fs['positionsCm'],dtype=np.float64).reshape(-1,3); faces=np.asarray(fs['triangles'],dtype=int).reshape(-1,3)
        images=[DATA/'3dmdlab-real'/r['image'] for r in subj['photos']]
        cams=[]
        for p in subj['photos']:
            vv=int(p['view']); cams.append({**posemap[(sid,vv)],'K':poses['cameraModel']['K'],'landmarks':detmap[(sid,vv)]['landmarks']})
        corrected,diag=infer_mesh(model,encoder,base_cm,faces,cams,images,parser,device,facebox)
        variants={'FaceStudio':base_cm*10,'ProjectedVertexCorrector':corrected['parserMask']['raw'],
                  'SpatialGateCorrector':corrected['parserMask']['spatialGate'],
                  'LandmarkHullCorrector':corrected['landmarkHull']['raw'],
                  'LandmarkHullSpatialGate':corrected['landmarkHull']['spatialGate'],
                  'LandmarkHullFrontCorrector':corrected['landmarkHullFront']['raw'],
                  'LandmarkHullFrontSpatialGate':corrected['landmarkHullFront']['spatialGate'],
                  'NoseNeutral':corrected['parserMask']['noseNeutral']}
        meshes[str(sid)]={}
        for name,points in variants.items():
            write_ply(MESH_DIR/f'subject-{sid:02d}-{name}.ply',SimpleNamespace(vertices=points/10,triangles=faces))
            meshes[str(sid)][name]=points.tolist()
        for scan_row in subj['reference_scans']:
            path=DATA/'3dmdlab-real'/scan_row['scan']; scan_mesh=trimesh.load(path,force='mesh',process=False); scan_vertices=np.asarray(scan_mesh.vertices); scan_marks=scan_vertices[lsfm]
            scan_ratio=float(scan_row['ratio']); iwd=float(np.linalg.norm(scan_marks[39]-scan_marks[42])); nose_center=scan_marks[[31,35]].mean(axis=0)
            scan_sample=uniform_surface(scan_vertices,np.asarray(scan_mesh.faces),seed=7182+sid)
            scores={}
            for name,points in variants.items():
                aligned=transform_mesh(points,points[STABLE_FS],scan_marks[STABLE_SCAN]); sample=uniform_surface(aligned,faces,seed=20261222+sid)
                ratio=float(np.linalg.norm(aligned[129]-aligned[358])/np.linalg.norm(aligned[133]-aligned[362]))
                nasal=aligned[[168,4,2]]
                scores[name]={'ratio':ratio,'ratioApePercent':abs(ratio/scan_ratio-1)*100,
                  'noseSurface':surface_error(sample,scan_sample,nose_center,iwd),
                  'faceSurface':face_region_surface_error(sample,scan_sample,scan_marks,iwd),
                  'noseMeasurementsErrorPercentIwd':nose_metric_errors(nasal,scan_marks,iwd)}
            results.append({'subject':sid,'captureKey':scan_row['capture_key'],'scanRatio':scan_ratio,'methods':scores})
        print(json.dumps({'subject':sid,**diag}),flush=True)
    # Macro-average the two scans within each person: the four people are the independent units.
    summary={}
    candidate_names=('ProjectedVertexCorrector','SpatialGateCorrector','LandmarkHullCorrector',
                     'LandmarkHullSpatialGate','LandmarkHullFrontCorrector','LandmarkHullFrontSpatialGate','NoseNeutral')
    for name in ('FaceStudio',*candidate_names):
        for metric in ('ratioApePercent','noseSurface','faceSurface','noseMeasurementsErrorPercentIwd'):
            if metric=='ratioApePercent': values={s:float(np.mean([r['methods'][name][metric] for r in results if r['subject']==s])) for s in sorted({r['subject'] for r in results})}
            elif metric in ('noseSurface','faceSurface'):
                key='symmetricChamferMeanPercentIwd'; values={s:float(np.mean([r['methods'][name][metric][key] for r in results if r['subject']==s])) for s in sorted({r['subject'] for r in results})}
            else: values={s:{k:float(np.mean([r['methods'][name][metric][k] for r in results if r['subject']==s])) for k in ('noseLength','nasalHeight','tipProtrusion')} for s in sorted({r['subject'] for r in results})}
            summary[f'{name}.{metric}']=values
    comparisons={}
    for cand in candidate_names:
      for base in ('FaceStudio',):
        for metric in ('ratioApePercent','noseSurface','faceSurface'):
            a=summary[f'{cand}.{metric}']; b=summary[f'{base}.{metric}']; comparisons[f'{cand} vs {base} / {metric}']=paired_summary([a[s] for s in sorted(a)],[b[s] for s in sorted(b)],202612300+len(comparisons))
    trained_views=2 if 'two-view' in str(TOPOLOGY_CHECKPOINT).lower() else 5
    output={'dataset':'iBUG 3dMDLab real','subjects':4,'scans':len(results),'input':'same two photos per identity as existing UVFaceFusion/VGGTFace comparisons; camera poses self-calibrated from Face Studio mesh and 2D MediaPipe landmarks, no scan used in inference','pretrainedModel':'RealDenseFace-trained camera-projected per-vertex feature corrector; no 3dMDLab adaptation or fine-tuning','checkpoint':str(TOPOLOGY_CHECKPOINT),'trainingViewCount':trained_views,'externalInputViewCount':2,'externalCameraIntrinsics':poses['cameraModel'],'trainingMedianFaceBox':facebox.tolist(),'methodNotes':f'{trained_views}-view RealDenseFace model transferred to two-view 3dMDLab inputs. Spatial-gated settings were frozen from the 46-subject RealDenseFace early-stop fold. Geometry is aligned by the same seven non-nasal stable landmarks as existing 3dMDLab study. Surface metrics are custom %IWD diagnostics, not official ITWMM scores.','results':results,'subjectMacroSummary':summary,'pairedComparisons':comparisons,'limitations':['Only four independent identities; pilot, not generalizable population evidence.','External camera poses use scan-independent Face Studio/2D-landmark self-calibration; calibration error may affect projected features.','RealDenseFace validation has been repeatedly used and is not an external final test.','The external 3dMDLab scan is used only for scoring/alignment, not inference or adaptation.']}
    OUT.write_text(json.dumps(output,indent=2)+'\n'); print(json.dumps({'summary':summary,'comparisons':comparisons,'output':str(OUT)},indent=2))
if __name__=='__main__': main()
