"""External Pareto diagnostic for the frozen smooth alar-ratio correction."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from benchmark_uv_surface_projection import project_template,canonical_fs
from dense_ply_io import read_ply
from ratio_multiview_refinement import photo_correspondences,register_to_cameras
from score_multiface_fixed_frame import load_template
from score_realdenseface_shape_correction_surface import similarity_transform
from score_spiga_ratio import reference

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"research-data";OUT=DATA/"multiface-local-alar-beta-sensitivity.json"
STABLE=np.asarray([33,133,362,263,61,291,152]);BETAS=(0,.1,.2,.25,.35,.5,.75,1.)

def sample(v,f,n,seed):
    t=v[f];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;rng=np.random.default_rng(seed);ids=rng.choice(len(f),n,p=a/a.sum());uv=rng.random((n,2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip];t=t[ids];return t[:,0]+uv[:,:1]*(t[:,1]-t[:,0])+uv[:,1:]*(t[:,2]-t[:,0])
def crop(p,a):
    lo,hi=a.min(0),a.max(0);return p[(p[:,0]>=lo[0]-10)&(p[:,0]<=hi[0]+10)&(p[:,1]>=lo[1]-8)&(p[:,1]<=hi[1]+8)&(p[:,2]>=lo[2]-30)&(p[:,2]<=hi[2]+20)]
def surface(a,b):
    ab=cKDTree(b).query(a,workers=-1)[0];ba=cKDTree(a).query(b,workers=-1)[0];return float((ab.mean()+ba.mean())/2)
def paired_summary(delta,seed):
    delta=np.asarray(delta);rng=np.random.default_rng(seed);b=rng.choice(delta,(50_000,len(delta)),replace=True).mean(1)
    return {"mean":float(delta.mean()),"ci95":[float(x) for x in np.quantile(b,[.025,.975])],"improved":int(np.sum(delta<0)),"worse":int(np.sum(delta>0))}
def main():
    uvtemplate,uvfaces,uvs=load_template(DATA,"uvfacefusion");fs,fsfaces=canonical_fs();faceids,bary,_=project_template(fs,uvtemplate,uvfaces)
    raw_data=json.load(open(DATA/"realdenseface-shape-correction-multiface-predictions.json"));rawby={(r['dataset'],str(r['subject'])):r for r in raw_data['rows']}
    out={b:{"ratioErrors":[],"surfaceErrors":[]} for b in BETAS};rows=[];missing=[]
    for ds in ("multiface-holdout","multiface-expansion","multiface-fresh-v2"):
        root=DATA/ds;man=json.load(open(root/"input-manifest.json"));marks=json.load(open(root/"reference-marks.json"))
        for entry in man["rows"]:
            sid=str(entry['subject']);key=(ds,sid)
            if key not in rawby:continue
            uvpath=DATA/"dense-benchmark/uvfacefusion"/f"{ds}-all/subjects/{sid}/result.ply";uvv,faces=read_ply(uvpath)
            mapped=np.einsum("ij,ijk->ik",bary,uvv[uvfaces[faceids]])
            raw=np.asarray(rawby[key]['rawPositionsCm'],float).reshape(468,3)
            Rfs,sfs,tfs=similarity_transform(mapped[STABLE],raw[STABLE])
            mapped_fs=(sfs*mapped@Rfs+tfs)
            fixed=DATA/"uvfacefusion-local-alar-refinement-meshes"/f"{ds}-{sid}.ply"
            tuned=np.asarray(trimesh.load(fixed,force="mesh",process=False).vertices)
            delta=tuned-mapped_fs
            cap=next(r for r in man['rows'] if str(r['subject'])==sid)
            pts=reference(cap['annotation_photos'],[marks[entry['identity']][p['camera']] for p in cap['annotation_photos']])
            truth=float(np.linalg.norm(pts[0]-pts[1])/np.linalg.norm(pts[2]-pts[3]))
            has_scan=(root/"reference-surfaces"/f"{sid}.obj").exists()
            if has_scan:
                frames=[cv2.imread(str(root/"captures"/sid/f"{i}.png")) for i in range(5)]
                ids,pix=photo_correspondences(uvpath.parent,uvtemplate,uvs,frames)
                P=np.asarray([np.asarray(p['intrinsics'])@np.asarray(p['extrinsics']) for p in entry['photos']])
                aligned,reg=register_to_cameras(uvv,P,ids,pix)
                Ruv,suv,tuv=similarity_transform(uvv,aligned)
                scan=trimesh.load(root/"reference-surfaces"/f"{sid}.obj",force='mesh',process=False)
                scanpts=crop(sample(np.asarray(scan.vertices),np.asarray(scan.faces),60000,3210+int(sid)),pts)
                uv_face=(sfs*mapped@Rfs+tfs)
            for beta in BETAS:
                cand=mapped_fs+(beta/.75)*delta if beta else mapped_fs
                rr=float(np.linalg.norm(cand[129]-cand[358])/np.linalg.norm(cand[133]-cand[362]))
                ape=abs(rr/truth-1)*100;out[beta]['ratioErrors'].append(ape)
                geometry=None
                if has_scan:
                    local=((cand-tfs)@Rfs.T)/sfs
                    world=suv*local@Ruv+tuv
                    predpts=crop(sample(world,fsfaces,60000,4210+int(sid)*10),pts)
                    geometry=surface(predpts,scanpts);out[beta]['surfaceErrors'].append(geometry)
                rows.append({"dataset":ds,"subject":int(sid),"beta":beta,"ratioApePercent":ape,"surfaceSymmetricMeanMm":geometry})
    summary={}
    for beta in BETAS:
        summary[str(beta)]={"subjectsRatio":len(out[beta]['ratioErrors']),"ratioMapePercent":float(np.mean(out[beta]['ratioErrors'])),
            "subjectsSurface":len(out[beta]['surfaceErrors']),"nasalSurfaceMeanMm":float(np.mean(out[beta]['surfaceErrors'])) if out[beta]['surfaceErrors'] else None}
    baseline=summary['0.75'];comparisons={}
    for beta in BETAS:
        ratio_delta=np.asarray([r['ratioApePercent'] for r in rows if r['beta']==beta])-np.asarray([r['ratioApePercent'] for r in rows if r['beta']==0])
        surf_beta=np.asarray([r['surfaceSymmetricMeanMm'] for r in rows if r['beta']==beta and r['surfaceSymmetricMeanMm'] is not None])
        surf_base=np.asarray([r['surfaceSymmetricMeanMm'] for r in rows if r['beta']==0 and r['surfaceSymmetricMeanMm'] is not None])
        if beta==0:continue
        comparisons[str(beta)]={"ratioDeltaVsUvfacefusionMapePp":float(ratio_delta.mean()),
            "ratioPaired":paired_summary(ratio_delta,20261630+int(beta*100)),
            "nasalSurfaceDeltaVsUvfacefusionMm":float((surf_beta-surf_base).mean()),
            "nasalSurfacePaired":paired_summary(surf_beta-surf_base,20261730+int(beta*100))}
    result={"dataset":"Multiface frozen external sensitivity; no beta selected from these values","subjectsRatio":len(out[0]['ratioErrors']),"subjectsSurface":len(out[0]['surfaceErrors']),
      "method":"Scale the fixed sigma=0.30 IOD local deformation by beta; beta=0 is mapped UVFaceFusion, beta=0.75 is the training-selected candidate. Camera-frame geometry uses UV-map correspondences outside measured nasal/eye ROI.",
      "summary":summary,"pairedDeltasVsBase":comparisons,"rows":rows}
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding='utf-8');print(json.dumps({"summary":summary,"pairedDeltasVsBase":comparisons},indent=2))
if __name__=='__main__':main()
