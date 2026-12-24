"""Train a visibility/pose-conditioned local blend of normal-guided residuals.

The gate model predicts how much of the frozen camera-normal refinement to
apply at each 468-point vertex. It is trained on five-fold subject-held-out
residual labels and mesh scans from the RealDenseFace training split only.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment_normal_guided_local_alar_correction as alar
from dense_ply_io import write_ply
from score_realdenseface_shape_correction_surface import similarity_transform
from score_3dmdlab_face_studio_surface import face_region_surface_error, surface_error, uniform_surface
from score_3dmdlab_surface import read_obj, transform_mesh
import trimesh
import pickle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
BASE = DATA / "skullptor-normal-estimator"
TRAIN_REPORT = BASE / "generic-dinov2-normal-guided-mesh-train-44.json"
VAL_REPORT = BASE / "generic-dinov2-normal-guided-mesh-validation.json"
TARGETS_PATH = DATA / "realdenseface-shape-correction-targets.json"
MANIFEST_TRAIN = DATA / "realdenseface-av256-train" / "input-manifest.json"
MANIFEST_VAL = DATA / "realdenseface-av256-validation" / "input-manifest.json"
REFS_VAL = DATA / "realdenseface-av256-validation" / "reference-ratios.json"
CAMERAS = DATA / "RealDenseFace-Ava256" / "metadata" / "cameras.json"
FS = DATA / "realdenseface-face-studio-meshes.json"
OUT = BASE / "generic-dinov2-pose-support-normal-residual.json"
MESH_DIR = BASE / "generic-dinov2-pose-support-normal-residual-meshes"
ANCHORS = np.asarray((129, 358, 133, 362), dtype=np.int64)
RES = 256
RIDGE_GRID = (0.01, 0.1, 1., 10., 100.)
SMOOTH_PASSES = (0, 1, 3)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    face_n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    out = np.zeros_like(vertices)
    for k in range(3): np.add.at(out, faces[:,k], face_n)
    return out / np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)


def view_support_features(base_world: np.ndarray, faces: np.ndarray, cameras: list[dict],
                          canonical: np.ndarray) -> tuple[np.ndarray, dict]:
    normals = vertex_normals(base_world, faces)
    count = np.zeros(len(base_world)); facing_sum = count.copy(); facing_max = count.copy()
    view_dirs: list[list[np.ndarray]] = [[] for _ in range(len(base_world))]
    visible_count = count.copy()
    for camera in cameras:
        r = np.asarray(camera["R"], dtype=np.float64)
        t = np.asarray(camera["t"], dtype=np.float64).reshape(3)
        k = np.asarray(camera["K"], dtype=np.float64)
        width, height = int(camera["width"]), int(camera["height"])
        cam = base_world @ r.T + t
        projected = cam @ k.T
        z = cam[:,2]
        px = projected[:,0] / np.maximum(z, 1e-9)
        py = projected[:,1] / np.maximum(z, 1e-9)
        crop = min(width,height); left=(width-crop)//2; top=(height-crop)//2
        sx=(px-left)*RES/crop; sy=(py-top)*RES/crop
        camera_center = -r.T @ t
        ray = camera_center[None,:] - base_world
        ray /= np.maximum(np.linalg.norm(ray,axis=1,keepdims=True),1e-9)
        facing = np.clip(np.sum(normals*ray,axis=1),0,1)
        visible = ((z>1e-6)&(sx>=0)&(sx<RES)&(sy>=0)&(sy<RES)&(facing>.03))
        visible_count += visible
        facing_sum += np.where(visible,facing,0.)
        facing_max = np.maximum(facing_max,np.where(visible,facing,0.))
        for i in np.flatnonzero(visible): view_dirs[i].append(ray[i].copy())
    span = np.zeros(len(base_world))
    for i, dirs in enumerate(view_dirs):
        if len(dirs)>1:
            span[i]=max(np.rad2deg(np.arccos(np.clip(np.dot(dirs[a],dirs[b]),-1,1)))
                        for a in range(len(dirs)) for b in range(a+1,len(dirs)))
    iod=max(float(np.linalg.norm(canonical[133]-canonical[362])),1e-6)
    feat=np.column_stack((canonical/iod, visible_count/len(cameras),
        facing_sum/len(cameras), facing_max, span/180.))
    diag={"views":len(cameras),"meanVisibleViews":float(visible_count.mean()),
          "verticesNoSupport":int((visible_count==0).sum()),"medianVisibleSpanDegrees":float(np.median(span)),
          "maxVisibleSpanDegrees":float(span.max())}
    return feat,diag


def smooth_field(alpha: np.ndarray, adjacency: np.ndarray, degree: np.ndarray, passes: int) -> np.ndarray:
    value=alpha.copy()
    for _ in range(passes):
        mean=adjacency @ value / np.maximum(degree,1)
        value=.5*value+.5*mean
    return np.clip(value,0,1)


def fit_ridge(x: np.ndarray, y: np.ndarray, weights: np.ndarray, penalty: float) -> dict:
    mean=x.mean(0); scale=x.std(0); scale[scale<1e-8]=1.
    z=(x-mean)/scale
    design=np.column_stack((np.ones(len(z)),z))
    w=np.sqrt(np.maximum(weights,1e-6))
    a=design*w[:,None]; b=y*w
    reg=np.eye(a.shape[1])*penalty; reg[0,0]=0.
    coef=np.linalg.solve(a.T@a+reg,a.T@b)
    return {"mean":mean,"scale":scale,"coef":coef}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    return np.clip(np.column_stack((np.ones(len(x)),(x-model["mean"])/model["scale"]))@model["coef"],0,1)


def cameras_from_train(manifest_row: dict) -> list[dict]:
    out=[]
    for p in manifest_row["photos"]:
        ext=np.asarray(p["extrinsics"],dtype=np.float64)
        out.append({"R":ext[:,:3],"t":ext[:,3],"K":p["intrinsics"],
                    "width":p["image_size"][0],"height":p["image_size"][1]})
    return out


def cameras_from_validation(subject: int, ref: dict, camera_db: dict) -> list[dict]:
    return [camera_db[ref["source_subject"]][v["camera_id"]] for v in ref["camera_views"]]


def target_in_world(target_row: dict) -> tuple[np.ndarray,np.ndarray]:
    target=np.asarray(target_row["targetPositionsCm"],dtype=np.float64).reshape(468,3)*10.
    ref=np.asarray(target_row["referencePointsWorld"],dtype=np.float64)
    rotation,scale,translation=similarity_transform(target[ANCHORS],ref)
    return scale*target@rotation+translation,ref


def prepare_record(row: dict, target_row: dict, cameras: list[dict], faces: np.ndarray) -> dict:
    base=np.asarray(row["faceStudioPositionsMm"],dtype=np.float64).reshape(468,3)
    corrected=np.asarray(row["normalGuidedPositionsMm"],dtype=np.float64).reshape(468,3)
    delta=corrected-base
    canonical=np.asarray(target_row["positionsCm"],dtype=np.float64).reshape(468,3)*10.
    iod=max(float(np.linalg.norm(canonical[133]-canonical[362])),1e-6)
    features,diag=view_support_features(base,faces,cameras,canonical)
    target, _=target_in_world(target_row)
    residual=target-base
    mag2=np.sum(delta*delta,axis=1)
    label=np.clip(np.sum(residual*delta,axis=1)/np.maximum(mag2,1e-8),0,1)
    weights=np.clip(np.sqrt(mag2)/iod,.02,.5)
    return {"subject":int(row["subject"]),"base":base,"corrected":corrected,"delta":delta,
            "features":features,"label":label,"weights":weights,"supportDiagnostics":diag,
            "iodMm":iod,"target":target}


def main():
    train_report=json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))["rows"]
    val_report=json.loads(VAL_REPORT.read_text(encoding="utf-8"))["rows"]
    target_data=json.loads(TARGETS_PATH.read_text(encoding="utf-8"))["datasets"]
    train_targets={int(r["subject"]):r for r in target_data["train"]["rows"]}
    val_targets={int(r["subject"]):r for r in target_data["validation"]["rows"]}
    train_manifest=json.loads(MANIFEST_TRAIN.read_text(encoding="utf-8"))["rows"]
    train_manifest={int(r["subject"]):r for r in train_manifest}
    val_refs=json.loads(REFS_VAL.read_text(encoding="utf-8"))["subjects"]
    camera_db=json.loads(CAMERAS.read_text(encoding="utf-8"))
    fs=json.loads(FS.read_text(encoding="utf-8")); faces=np.asarray(fs["triangles"],dtype=np.int64).reshape(-1,3)
    train=[]
    for row in train_report:
        sid=int(row["subject"])
        train.append(prepare_record(row,train_targets[sid],cameras_from_train(train_manifest[sid]),faces))
    val=[]
    for row in val_report:
        sid=int(row["subject"])
        val.append(prepare_record(row,val_targets[sid],cameras_from_validation(sid,val_refs[str(sid)],camera_db),faces))
    train_ids=np.asarray([r["subject"] for r in train]); fold_by_subject={int(sid):i%5 for i,sid in enumerate(train_ids)}
    region_faces=np.load(alar.ASSETS,allow_pickle=False)["key_region_faces"].astype(np.int64)
    train_targets_map={int(r["subject"]):train_targets[int(r["subject"])] for r in train_report}
    val_targets_map={int(r["subject"]):val_targets[int(r["subject"])] for r in val_report}
    train_surfaces=alar.load_surfaces(train_report,train_targets_map,faces,region_faces)
    val_surfaces=alar.load_surfaces(val_report,val_targets_map,faces,region_faces)
    edge=np.unique(np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=0),axis=0)
    i,j=edge[:,0],edge[:,1]
    from scipy import sparse
    adjacency=sparse.coo_matrix((np.ones(2*len(edge)),(np.r_[i,j],np.r_[j,i])),shape=(468,468)).tocsr()
    degree=np.asarray(adjacency.sum(1)).ravel()
    x_by={r["subject"]:r["features"] for r in train}
    y_by={r["subject"]:r["label"] for r in train}
    w_by={r["subject"]:r["weights"] for r in train}
    sweep=[]
    oof_cache={}
    for penalty in RIDGE_GRID:
        for passes in SMOOTH_PASSES:
            candidates={}; alpha_mse=[]
            for fold in range(5):
                fit=[r for r in train if fold_by_subject[r["subject"]]!=fold]
                hold=[r for r in train if fold_by_subject[r["subject"]]==fold]
                model=fit_ridge(np.concatenate([r["features"] for r in fit]),
                    np.concatenate([r["label"] for r in fit]),np.concatenate([r["weights"] for r in fit]),penalty)
                for rec in hold:
                    alpha=smooth_field(predict(model,rec["features"]),adjacency,degree,passes)
                    alpha_mse.extend(((alpha-rec["label"])**2).tolist())
                    candidates[rec["subject"]]=rec["base"]+alpha[:,None]*rec["delta"]
            quality={k:0 for k in ("degenerate","orientationFlips","areaRatioBelow0_1","areaRatioAbove10")}
            for rec in train:
                for k,v in alar.mesh_quality(rec["base"],candidates[rec["subject"]],faces).items():quality[k]+=v
            rows=alar.score_surfaces(train_report,candidates,faces,train_surfaces)
            whole=np.asarray([r["wholeSurface"]["mean_mm"] for r in rows]); region=np.asarray([r["faceRegionSurface"]["mean_mm"] for r in rows])
            ratio=np.asarray([abs(alar.ratio(candidates[int(r["subject"])])/train_targets[int(r["subject"])]["referenceRatio"]-1)*100 for r in train_report])
            sweep.append({"ridge":penalty,"smoothingPasses":passes,"weightedAlphaMse":float(np.mean(alpha_mse)),
                "wholeSurfaceMeanMm":float(whole.mean()),"faceRegionMeanMm":float(region.mean()),
                "ratioMapePercent":float(ratio.mean()),"quality":quality,"qualitySafe":not any(quality.values()),
                "surfaceRows":rows})
            oof_cache[(penalty,passes)]=candidates
    safe=[r for r in sweep if r["qualitySafe"]]
    baseline_candidates={r["subject"]:r["base"] for r in train}
    baseline_rows=alar.score_surfaces(train_report,baseline_candidates,faces,train_surfaces)
    base_whole=float(np.mean([r["wholeSurface"]["mean_mm"] for r in baseline_rows]))
    base_region=float(np.mean([r["faceRegionSurface"]["mean_mm"] for r in baseline_rows]))
    base_ratio=float(np.mean([abs(alar.ratio(r["base"])/train_targets[r["subject"]]["referenceRatio"]-1)*100 for r in train]))
    for r in safe:
        r["balancedRelativeScore"]=float(np.mean([r["wholeSurfaceMeanMm"]/base_whole,
            r["faceRegionMeanMm"]/base_region,r["ratioMapePercent"]/max(base_ratio,1e-9)]))
    selected=min(safe,key=lambda r:(r["balancedRelativeScore"],r["ridge"],r["smoothingPasses"]))
    penalty,passes=selected["ridge"],selected["smoothingPasses"]
    model=fit_ridge(np.concatenate([r["features"] for r in train]),np.concatenate([r["label"] for r in train]),
                    np.concatenate([r["weights"] for r in train]),penalty)
    val_candidates={}
    for rec in val:
        alpha=smooth_field(predict(model,rec["features"]),adjacency,degree,passes)
        val_candidates[rec["subject"]]=rec["base"]+alpha[:,None]*rec["delta"]
    val_surface=alar.score_surfaces(val_report,val_candidates,faces,val_surfaces)
    val_base={r["subject"]:r["base"] for r in val}
    val_base_surface=alar.score_surfaces(val_report,val_base,faces,val_surfaces)
    val_truth=np.asarray([val_targets[int(r["subject"])]["referenceRatio"] for r in val_report])
    val_ratio=np.asarray([alar.ratio(val_candidates[int(r["subject"])]) for r in val_report])
    base_ratio_val=np.asarray([alar.ratio(r["base"]) for r in val])
    quality={k:0 for k in ("degenerate","orientationFlips","areaRatioBelow0_1","areaRatioAbove10")}
    MESH_DIR.mkdir(parents=True,exist_ok=True)
    val_rows=[]
    for i,rec in enumerate(val):
        q=alar.mesh_quality(rec["base"],val_candidates[rec["subject"]],faces)
        for k,v in q.items():quality[k]+=v
        write_ply(MESH_DIR/f"validation-{rec['subject']:03d}.ply",SimpleNamespace(vertices=val_candidates[rec["subject"]],triangles=faces))
        alpha=smooth_field(predict(model,rec["features"]),adjacency,degree,passes)
        val_rows.append({"subject":rec["subject"],"support":rec["supportDiagnostics"],
            "alphaMean":float(alpha.mean()),"alphaQuantiles":np.quantile(alpha,[0,.1,.5,.9,1]).tolist(),"quality":q,
            "baseRatio":float(base_ratio_val[i]),"candidateRatio":float(val_ratio[i]),"targetRatio":float(val_truth[i])})
    out={"method":"per-vertex ridge prediction of normal-refinement blend weight from canonical vertex position, correction vector and camera visibility/view-span support",
        "trainingSubjects":len(train),"validationSubjects":len(val),
        "target":"per-vertex projection of registered scan-atlas residual onto the frozen normal-guided displacement, clipped to [0,1]",
        "features":["canonical vertex xyz/IOD","normal-refinement displacement xyz/IOD","visible-view count/5","front-facing weight sum/5","maximum facing","visible-view angular span/180"],
        "selection":{"protocol":"Five-fold subject-held-out ridge; penalty and graph-smoothing passes selected on training scans by equal relative whole-surface, face-region and mesh-ratio MAPE, subject to zero triangle-quality failures. No validation or 3dMDLab values used.",
            "selected":{k:v for k,v in selected.items() if k!="surfaceRows"},"baselineTrain":{"wholeSurfaceMeanMm":base_whole,"faceRegionMeanMm":base_region,"ratioMapePercent":base_ratio},
            "candidateSweep":[{k:v for k,v in r.items() if k!="surfaceRows"} for r in sweep]},
        "validation":{"baselineWholeSurfaceMeanMm":float(np.mean([r["wholeSurface"]["mean_mm"] for r in val_base_surface])),
            "candidateWholeSurfaceMeanMm":float(np.mean([r["wholeSurface"]["mean_mm"] for r in val_surface])),
            "baselineFaceRegionMeanMm":float(np.mean([r["faceRegionSurface"]["mean_mm"] for r in val_base_surface])),
            "candidateFaceRegionMeanMm":float(np.mean([r["faceRegionSurface"]["mean_mm"] for r in val_surface])),
            "baselineRatioMapePercent":float(np.mean(np.abs(base_ratio_val/val_truth-1)*100)),
            "candidateRatioMapePercent":float(np.mean(np.abs(val_ratio/val_truth-1)*100)),
            "quality":quality,"rows":val_rows,"surfaceRows":val_surface},
        "rows":val_rows,"model":{"mean":model["mean"].tolist(),"scale":model["scale"].tolist(),"coefficients":model["coef"].tolist()}}
    OUT.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT),"selected":out["selection"]["selected"],"validation":{k:v for k,v in out["validation"].items() if not isinstance(v,(dict,list))},"quality":quality},indent=2))


if __name__=="__main__":main()
