"""Score candidate nasal surfaces in Multiface camera frame without nasal fit."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from dense_ply_io import read_ply
from benchmark_uv_surface_projection import project_template, canonical_fs
from ratio_multiview_refinement import photo_correspondences, register_to_cameras
from score_multiface_fixed_frame import load_template
from score_realdenseface_shape_correction_surface import similarity_transform
from score_spiga_ratio import reference

ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/"research-data"
OUT=DATA/"multiface-camera-registered-nasal-surface-score.json"
ANCHORS=np.asarray([129,358,133,362]);STABLE=np.asarray([33,133,362,263,61,291,152])


def surface_sample(v:np.ndarray,f:np.ndarray,n:int,seed:int)->np.ndarray:
    tri=v[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    rng=np.random.default_rng(seed);ids=rng.choice(len(f),n,p=area/area.sum());uv=rng.random((n,2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip];t=tri[ids]
    return t[:,0]+uv[:,:1]*(t[:,1]-t[:,0])+uv[:,1:]*(t[:,2]-t[:,0])


def crop(p:np.ndarray,a:np.ndarray)->np.ndarray:
    lo,hi=a.min(0),a.max(0)
    return p[(p[:,0]>=lo[0]-10)&(p[:,0]<=hi[0]+10)&(p[:,1]>=lo[1]-8)&(p[:,1]<=hi[1]+8)&(p[:,2]>=lo[2]-30)&(p[:,2]<=hi[2]+20)]


def compare(a:np.ndarray,b:np.ndarray)->dict:
    ab=cKDTree(b).query(a,workers=-1)[0];ba=cKDTree(a).query(b,workers=-1)[0]
    return {"meshToScanMeanMm":float(ab.mean()),"scanToMeshMeanMm":float(ba.mean()),"symmetricMeanMm":float((ab.mean()+ba.mean())/2),"symmetricP95Mm":float(np.quantile(np.r_[ab,ba],.95))}


def ci(d:np.ndarray,seed:int)->list[float]:
    rng=np.random.default_rng(seed);b=rng.choice(d,(50_000,len(d)),replace=True).mean(1)
    return [float(x) for x in np.quantile(b,[.025,.975])]


def main()->None:
    uv_template,uv_faces,uvs=load_template(DATA,"uvfacefusion")
    raw_data=json.loads((DATA/"realdenseface-shape-correction-multiface-predictions.json").read_text())
    raw_by={(r["dataset"],str(r["subject"])):r for r in raw_data["rows"]}
    fs_template,fs_faces=canonical_fs()
    subjects=[];missing=[]
    for dataset in ("multiface-holdout","multiface-expansion","multiface-fresh-v2"):
        root=DATA/dataset;manifest=json.loads((root/"input-manifest.json").read_text())
        marks=json.loads((root/"reference-marks.json").read_text())
        for entry in manifest["rows"]:
            sid=str(entry["subject"]);scan_path=root/"reference-surfaces"/f"{sid}.obj"
            if not scan_path.exists():missing.append({"dataset":dataset,"subject":int(sid),"reason":"neutral scan archive not staged"});continue
            if (dataset,sid) not in raw_by:missing.append({"dataset":dataset,"subject":int(sid),"reason":"no complete hash-matched five-view replay/model output"});continue
            uv_path=DATA/"dense-benchmark/uvfacefusion"/f"{dataset}-all/subjects/{sid}/result.ply"
            vertices,faces=read_ply(uv_path)
            if not np.array_equal(faces,uv_faces):raise ValueError(f"UVFaceFusion topology mismatch: {dataset}/{sid}")
            frames=[cv2.imread(str(root/"captures"/sid/f"{view}.png")) for view in range(5)]
            if any(frame is None for frame in frames):raise ValueError(f"Missing capture for {dataset}/{sid}")
            ids,pixels=photo_correspondences(uv_path.parent,uv_template,uvs,frames)
            projection=np.asarray([np.asarray(p["intrinsics"],float)@np.asarray(p["extrinsics"],float) for p in entry["photos"]])
            uv_world,registration=register_to_cameras(vertices,projection,ids,pixels)
            Ruv,suv,tuv=similarity_transform(vertices,uv_world)
            transform_residual=float(np.linalg.norm((suv*vertices@Ruv+tuv)-uv_world,axis=1).mean())
            model_row=raw_by[(dataset,sid)];raw_cm=np.asarray(model_row["rawPositionsCm"],float).reshape(468,3)
            # Rebuild the same canonical surface projection and stable-landmark similarity used by training.
            face_ids,bary,_=project_template(fs_template,uv_template,uv_faces)
            uv_on_fs=np.einsum("ij,ijk->ik",bary,vertices[uv_faces[face_ids]])
            Rfs,sfs,tfs=similarity_transform(uv_on_fs[STABLE],raw_cm[STABLE])
            def fs_to_world(points_cm:np.ndarray)->np.ndarray:
                local=((np.asarray(points_cm)-tfs)@Rfs.T)/sfs
                return suv*local@Ruv+tuv
            model_paths={
                "uvfacefusionNativeCorrector":DATA/"uvfacefusion-native-mesh-correction-meshes"/f"{dataset}-{sid}.ply",
                "localAlarEndpointRefinement":DATA/"uvfacefusion-local-alar-refinement-meshes"/f"{dataset}-{sid}.ply",
            }
            mixed_path=DATA/"mixed-multiface-corrected-meshes"/f"{dataset}-{sid}.ply"
            rank_path=DATA/"realdenseface-rank100-multiface-meshes"/f"{dataset}-{sid}.ply"
            candidates={"uvfacefusion":(uv_world,uv_faces),
                "rawFaceStudio":(fs_to_world(raw_cm),fs_faces),
                "mixedCorrection":(fs_to_world(np.asarray(model_row["mixedCorrectedPositionsCm"],float).reshape(468,3)),fs_faces)}
            for label,path in model_paths.items():
                tm=trimesh.load(path,force="mesh",process=False)
                candidates[label]=(fs_to_world(np.asarray(tm.vertices)),np.asarray(tm.faces))
            rank_tm=trimesh.load(rank_path,force="mesh",process=False)
            candidates["rank100Correction"]=(fs_to_world(np.asarray(rank_tm.vertices)),np.asarray(rank_tm.faces))
            scan_mesh=trimesh.load(scan_path,force="mesh",process=False)
            scan_points=surface_sample(np.asarray(scan_mesh.vertices),np.asarray(scan_mesh.faces),60_000,11600+int(sid))
            landmark_views=[marks[entry["identity"]][p["camera"]] for p in entry["annotation_photos"]]
            anchors=reference(entry["annotation_photos"],landmark_views)
            scan_roi=crop(scan_points,anchors)
            scores={}
            for j,(name,(mesh,meshfaces)) in enumerate(candidates.items()):
                p=crop(surface_sample(mesh,meshfaces,60_000,11700+int(sid)*10+j),anchors)
                if len(p)<100 or len(scan_roi)<100:raise ValueError(f"Empty ROI for {dataset}/{sid}/{name}: predicted={len(p)} scan={len(scan_roi)} meshBounds={np.round(mesh.min(0),1)}..{np.round(mesh.max(0),1)} anchors={np.round(anchors,1).tolist()}")
                scores[name]={**compare(p,scan_roi),"meshRoiPoints":len(p)}
            subjects.append({"dataset":dataset,"subject":int(sid),"registration":registration,
                "uvToWorldTransformMeanResidual":transform_residual,"scanRoiPoints":len(scan_roi),"scores":scores})
    methods=list(subjects[0]["scores"]);means={m:float(np.mean([r["scores"][m]["symmetricMeanMm"] for r in subjects])) for m in methods}
    comparisons={}
    for name in methods:
        if name=="uvfacefusion":continue
        d=np.asarray([r["scores"][name]["symmetricMeanMm"]-r["scores"]["uvfacefusion"]["symmetricMeanMm"] for r in subjects])
        comparisons[name]={"candidateMinusUvfacefusionMm":float(d.mean()),"ci95Mm":ci(d,20261600+len(comparisons)),"better":int(np.sum(d<0)),"worse":int(np.sum(d>0))}
    out={"subjects":len(subjects),"protocol":"Register UVFaceFusion dense mesh to official Multiface calibrated cameras from saved per-pixel UV correspondences outside the nose/eye measurement region. Apply the exact same recovered similarity transform to UVFaceFusion-mapped Face Studio meshes after reversing their canonical alignment. No candidate-specific scan alignment or ICP. Score area-sampled surfaces in the fixed central nasal/perinasal ROI defined by scan landmark bounds.",
        "missingScanGroundTruth":missing,"meanSymmetricSurfaceErrorMm":means,"pairedAgainstUvfacefusion":comparisons,"rows":subjects}
    OUT.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"subjects":len(subjects),"meanSymmetricSurfaceErrorMm":means,"pairedAgainstUvfacefusion":comparisons,"missingScanGroundTruth":missing},indent=2))


if __name__=="__main__":main()
