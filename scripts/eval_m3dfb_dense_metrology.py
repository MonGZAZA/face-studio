"""M3DFB-style dense scan metrology for Face Studio RDF predictions.

Reports metric upper-face anchor distance, symmetric bidirectional surface
distance with central-face normal consistency, and barycentric curvature error.
Each prediction is registered only with the four named upper-face anchors.
No ICP or locked-set fitting is used.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'research-data'; OUT=ROOT/'artifacts'/'rnd_signals'
REG=DATA/'RealDenseFace-Ava256'/'registrations'; FLAME=DATA/'dense-weights'/'realdenseface-flame-assets.npz'
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ANCHORS=np.asarray([129,358,133,362])
MODEL_FILES={
    'B0':('b0_oof_predictions.json','b0_locked_predictions.json'),
    'CGF-v3-Full':('cgf-v3-full_oof_predictions.json',None),
    'CGF-v5-Stage1':('cgf-v5-stage1_oof_predictions.json','cgf-v5-stage1_locked_predictions.json'),
    'CGF-v5-E3-Control':('cgf-v5-e3-control_oof_predictions.json','cgf-v5-e3-control_locked_predictions.json'),
    'CGF-v5-Full':('cgf-v5-full_oof_predictions.json','cgf-v5-full_locked_predictions.json'),
    'CGF-v5.1-Stage1':('cgf-v5.1-stage1_oof_predictions.json','cgf-v5.1-stage1_locked_predictions.json'),
    'CGF-v5.1-E3-Control':('cgf-v5.1-e3-control_oof_predictions.json','cgf-v5.1-e3-control_locked_predictions.json'),
    'CGF-v5.1-Full':('cgf-v5.1-full_oof_predictions.json','cgf-v5.1-full_locked_predictions.json'),
}


def canonical() -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    source=(ROOT/'src'/'data'/'canonicalFace.ts').read_text(encoding='utf-8')
    def read(name,kind):
        match=re.search(rf'export const {name} = new {kind}\(\[([^\]]+)\]\)',source)
        if not match: raise ValueError(f'missing canonical {name}')
        return np.fromstring(match.group(1),sep=',')
    pos=read('CANONICAL_POSITIONS','Float32Array').reshape(-1,3)
    tri=read('CANONICAL_TRIANGLES','Uint16Array').astype(np.int64).reshape(-1,3)
    uv=read('CANONICAL_UVS','Float32Array').reshape(-1,2)
    return pos,tri,uv


def similarity(source: np.ndarray,target: np.ndarray) -> tuple[np.ndarray,float,np.ndarray]:
    sm,tm=source.mean(0),target.mean(0)
    u,s,vt=np.linalg.svd((source-sm).T@(target-tm)); fix=np.eye(3); fix[2,2]=np.sign(np.linalg.det(u@vt))
    r=u@fix@vt; scale=float(np.sum(s*np.diag(fix))/np.sum((source-sm)**2)); t=tm-scale*sm@r
    return r,scale,t


def point_triangle(points: np.ndarray, triangles: np.ndarray, chunk: int=128) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    p=torch.as_tensor(points,dtype=torch.float32,device=DEVICE); tt=torch.as_tensor(triangles,dtype=torch.float32,device=DEVICE)
    bd=torch.full((len(points),),torch.inf,dtype=torch.float32,device=DEVICE); bq=torch.zeros_like(p); bf=torch.zeros(len(points),dtype=torch.long,device=DEVICE)
    for start in range(0,len(triangles),chunk):
        t=tt[start:start+chunk]; a,b,c=t[:,0],t[:,1],t[:,2]; ab=b-a; ac=c-a; ap=p[:,None]-a[None]
        aa=(ab*ab).sum(-1)[None]; cc=(ac*ac).sum(-1)[None]; acdot=(ab*ac).sum(-1)[None]
        d1=(ap*ab[None]).sum(-1); d2=(ap*ac[None]).sum(-1); den=(aa*cc-acdot*acdot).clamp_min(1e-20)
        v=(cc*d1-acdot*d2)/den; w=(aa*d2-acdot*d1)/den; inside=(v>=0)&(w>=0)&(v+w<=1)
        q0=a[None]+v[:,:,None]*ab[None]+w[:,:,None]*ac[None]
        qs=[q0]
        for origin,direction in ((a,ab),(a,ac),(b,c-b)):
            off=p[:,None]-origin[None]; f=((off*direction[None]).sum(-1)/torch.clamp((direction*direction).sum(-1)[None],min=1e-20)).clamp(0,1)
            qs.append(origin[None]+f[:,:,None]*direction[None])
        qstack=torch.stack(qs,dim=2); dist=((p[:,None,None]-qstack)**2).sum(-1); dist[:,:,0]=torch.where(inside,dist[:,:,0],torch.inf)
        loc=dist.argmin(-1); q=torch.gather(qstack,2,loc[:,:,None,None].expand(-1,-1,1,3)).squeeze(2)
        d2local=torch.gather(dist,2,loc[:,:,None]).squeeze(-1); dmin,ix=d2local.min(1); take=dmin<bd
        bd=torch.where(take,dmin,bd); bq=torch.where(take[:,None],q[torch.arange(len(p),device=DEVICE),ix],bq); bf=torch.where(take,start+ix,bf)
    q=bq.cpu().numpy(); face=bf.cpu().numpy(); dist=torch.sqrt(bd).cpu().numpy()
    return dist,q,face,barycentric(q,triangles[face])


def barycentric(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    a,b,c=tri[:,0],tri[:,1],tri[:,2]; v0=b-a; v1=c-a; v2=points-a
    d00=np.sum(v0*v0,axis=1); d01=np.sum(v0*v1,axis=1); d11=np.sum(v1*v1,axis=1); d20=np.sum(v2*v0,axis=1); d21=np.sum(v2*v1,axis=1)
    den=np.maximum(d00*d11-d01*d01,1e-20); v=(d11*d20-d01*d21)/den; w=(d00*d21-d01*d20)/den
    return np.column_stack((1-v-w,v,w))


def face_normals(triangles: np.ndarray) -> np.ndarray:
    n=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]); return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)


def vertex_normals(vertices: np.ndarray,faces: np.ndarray) -> np.ndarray:
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    face_cross = np.cross(b-a, c-a)
    normals = np.zeros_like(vertices)
    np.add.at(normals, faces.ravel(), np.repeat(face_cross, 3, axis=0))
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def mean_curvature(vertices: np.ndarray,faces: np.ndarray) -> np.ndarray:
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    double_area = np.maximum(np.linalg.norm(np.cross(b-a, c-a), axis=1), 1e-12)
    cot_i = (np.sum((b-a)*(c-a), axis=1)/double_area)[:, None]
    cot_j = (np.sum((a-b)*(c-b), axis=1)/double_area)[:, None]
    cot_k = (np.sum((a-c)*(b-c), axis=1)/double_area)[:, None]
    contributions = np.stack((
        cot_j*(b-a)+cot_k*(c-a),
        cot_k*(c-b)+cot_i*(a-b),
        cot_i*(a-c)+cot_j*(b-c),
    ), axis=1)
    lap = np.zeros_like(vertices)
    area = np.zeros(len(vertices), dtype=float)
    np.add.at(lap, faces.ravel(), contributions.reshape(-1, 3))
    np.add.at(area, faces.ravel(), np.repeat(double_area/6, 3))
    return .25*np.linalg.norm(lap, axis=1)/np.maximum(area, 1e-10)


def bootstrap(values: np.ndarray,rng: np.random.Generator,count: int) -> list[float]:
    n=len(values); picks=rng.integers(0,n,(count,n)); means=values[picks].mean(1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def score_row(row: dict,scan: np.ndarray,scan_faces: np.ndarray,pred_faces: np.ndarray,baseline_mesh: np.ndarray,labels: np.ndarray) -> dict:
    raw=np.asarray(row['depth4Positions'],float).reshape(-1,3)*10
    ref=np.asarray(row['referencePointsWorld'],float)
    rot,scale,trans=similarity(raw[ANCHORS],ref); pred=scale*raw@rot+trans
    scan_tri=scan[scan_faces]; pred_tri=pred[pred_faces]
    p2s,pq,pface,pbary=point_triangle(pred,scan_tri)
    s2p,sq,sface,sbary=point_triangle(scan,pred_tri)
    pvn=vertex_normals(pred,pred_faces); svn=vertex_normals(scan,scan_faces)
    sn=face_normals(scan_tri)[pface]; pn=face_normals(pred_tri)[sface]
    pcos=np.sum(pvn*sn,axis=1); scos=np.sum(svn*pn,axis=1)
    central=np.isin(labels,[3,4,5]); central_tri=central[pred_faces].all(axis=1)
    # Independent source-side central scan mask, expressed in the four-anchor
    # local frame. Bounds are tied to interocular distance (IOD), not model
    # error: +/-1.5 IOD horizontally, -1.5..+1.1 IOD vertically and +/-0.5 IOD
    # in depth around the four anchors.
    eye_axis=ref[3]-ref[2]; iod=float(np.linalg.norm(eye_axis)); eye_axis/=max(iod,1e-12)
    up_axis=ref[2:4].mean(axis=0)-ref[0:2].mean(axis=0); up_axis-=eye_axis*np.dot(up_axis,eye_axis); up_axis/=max(np.linalg.norm(up_axis),1e-12)
    depth_axis=np.cross(eye_axis,up_axis); depth_axis/=max(np.linalg.norm(depth_axis),1e-12)
    local=scan-ref.mean(axis=0)
    xx=local@eye_axis; yy=local@up_axis; zz=local@depth_axis
    scan_central=(np.abs(xx)<=1.5*iod)&(yy>=-1.5*iod)&(yy<=1.1*iod)&(np.abs(zz)<=.5*iod)
    c_p2s=p2s[central]; c_s2p=s2p[scan_central]
    c_pc=pcos[central]; c_sc=scos[scan_central]
    curv_pred=mean_curvature(pred,pred_faces); curv_scan=mean_curvature(scan,scan_faces)
    interp_scan=(curv_scan[scan_faces[pface]]*pbary).sum(axis=1)
    curv_error=np.abs(curv_pred-interp_scan)
    curv_central=curv_error[central]
    base_face_normals=np.cross(baseline_mesh[pred_faces[:,1]]-baseline_mesh[pred_faces[:,0]],baseline_mesh[pred_faces[:,2]]-baseline_mesh[pred_faces[:,0]])
    pred_face_normals=np.cross(raw[pred_faces[:,1]]-raw[pred_faces[:,0]],raw[pred_faces[:,2]]-raw[pred_faces[:,0]])
    flips=int(np.sum(np.sum(pred_face_normals*base_face_normals,axis=1)<=0))
    if flips: raise AssertionError(f"subject {row['subject']} has {flips} triangle flips")
    return {'subject':row['subject'],'sourceSubject':row['sourceSubject'],'sourceFrame':row['sourceFrame'],
      'upperAnchorPredToScanMm':float(p2s.mean()),'predToScanMeanMm':float(p2s.mean()),'scanToPredMeanMm':float(s2p.mean()),
      'symmetricMeanMm':float((p2s.mean()+s2p.mean())/2),'centralPredToScanMeanMm':float(c_p2s.mean()),
      'centralScanToPredMeanMm':float(c_s2p.mean()),'centralSymmetricMeanMm':float((c_p2s.mean()+c_s2p.mean())/2),
      'centralScanAnchorBoxSamples':int(scan_central.sum()),'centralScanAnchorBoxFraction':float(scan_central.mean()),
      'centralPredNormalCosineMean':float(c_pc.mean()),'centralScanNormalCosineMean':float(c_sc.mean()),
      'centralPredNormalConsistentFraction':float(np.mean(c_pc>=.5)),'centralScanNormalConsistentFraction':float(np.mean(c_sc>=.5)),
      'centralPredNormalConsistentDistanceMm':float(p2s[central & (pcos>=.5)].mean()),
      'centralScanNormalConsistentDistanceMm':float(s2p[scan_central & (scos>=.5)].mean()),
      'centralMeanCurvatureAbsErrorPerMm':float(curv_central.mean()),'centralCurvatureP95AbsErrorPerMm':float(np.quantile(curv_central,.95)),
      'triangleFlips':flips}


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--bootstrap',type=int,default=10_000); parser.add_argument('--limit',type=int,default=0); args=parser.parse_args()
    if DEVICE.type=='cuda': torch.cuda.reset_peak_memory_stats(DEVICE)
    dense=np.load(FLAME,allow_pickle=False); scan_faces=dense['faces'].astype(np.int64)
    cache=np.load(DATA/'cgf-geometric-cache.npz',allow_pickle=False); labels=cache['region_labels']; _,pred_faces,_=canonical()
    b0_by_split={}
    for split,filename in (('rdf232_oof',MODEL_FILES['B0'][0]),('rdf11_locked',MODEL_FILES['B0'][1])):
        data=json.loads((OUT.parent/'paper_studies'/filename).read_text(encoding='utf-8'))
        b0_by_split[split]={(str(r['sourceSubject']),str(r['sourceFrame'])):np.asarray(r['depth4Positions'],float).reshape(-1,3)*10 for r in data['rows']}
    registrations={}; all_splits={}
    for model,(oof_name,locked_name) in MODEL_FILES.items():
        all_splits[model]={}
        for split,filename in (('rdf232_oof',oof_name),('rdf11_locked',locked_name)):
            if filename is None: continue
            path=OUT.parent/'paper_studies'/filename
            if not path.exists(): continue
            pred=json.loads(path.read_text(encoding='utf-8'))
            rows=pred['rows'][:args.limit] if args.limit else pred['rows']
            result=[]
            for row in rows:
                source=str(row['sourceSubject']); frame=str(row['sourceFrame'])
                if source not in registrations:
                    registrations[source]=np.load(REG/f'{source}.npz',allow_pickle=False)
                reg=registrations[source]; matches=np.flatnonzero(reg['frame_ids'].astype(str)==frame)
                if len(matches)!=1: raise ValueError(f"No unique scan frame for {source}/{frame}")
                scan=reg['vertices_world'][int(matches[0])].astype(float)
                baseline=b0_by_split[split][(source,frame)]
                metrics=score_row(row,scan,scan_faces,pred_faces,baseline,labels)
                result.append(metrics)
            rng=np.random.default_rng(20261230+len(result))
            keys=[k for k,v in result[0].items() if isinstance(v,(float,int)) and k not in ('subject','triangleFlips')]
            summary={key:{'mean':float(np.mean([r[key] for r in result])),
                          'bootstrap95Ci':bootstrap(np.asarray([r[key] for r in result]),rng,args.bootstrap)} for key in keys}
            all_splits[model][split]={'subjects':len(result),'rows':result,'summary':summary,'allTriangleFlips':sum(r['triangleFlips'] for r in result)}
            print(f'{model} {split}: n={len(result)} flips={all_splits[model][split]["allTriangleFlips"]} sym={summary["symmetricMeanMm"]["mean"]:.3f} mm',flush=True)
    output={'study':'Face Studio dense symmetric and curvature metrology','device':str(DEVICE),'peakCudaAllocatedMiB':float(torch.cuda.max_memory_allocated(DEVICE)/(1024**2)) if DEVICE.type=='cuda' else None,
      'protocol':'Four upper-face scan anchors initialize a similarity transform. No ICP, fitting, threshold selection or model calibration uses targets. Exact chunked point-to-triangle distances are computed in both directions. Central face is nose and bilateral cheeks by canonical region labels. Normal-consistent distances require nearest-face cosine >=0.5. Curvature is cotangent-Laplacian mean-curvature magnitude on each mesh; scan curvature is barycentrically interpolated at predicted vertices.',
      'bootstrapResamples':args.bootstrap,'splits':all_splits,'limitations':['All distances are vertex-sampled symmetric surface distances, not area-weighted integrals.','Curvature estimates depend on discretization and mesh smoothing; values are descriptive and are not clinical accuracy.','CGF-v6 was not detected because no aligned v6 OOF/locked prediction exports are available.']}
    (OUT/'m3dfb_dense_metrology.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8'); print(f'wrote {OUT/"m3dfb_dense_metrology.json"}')


if __name__=='__main__': main()
