"""Score raw versus Wave 1 TTA through B0 and frozen CGF on 3DWF surface targets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path("/content/workspace")
ARTIFACTS = ROOT / "artifacts/agent2_colab_explorer"
SURFACE_OUT = ARTIFACTS / "agent2_wave1_flip_tta_3dwf_surface_result.json"
PRED_OUT = ARTIFACTS / "agent2_wave1_flip_tta_3dwf_surface_predictions.npz"
sys.path.insert(0, str(ROOT / "scripts" / "agent2_colab"))
sys.path.insert(0, str(ROOT / "scripts"))

import score_3dwf_l4 as surface
from build_cgf_geometric_cache import (
    KEEP_IDX, compute_disagreement_features, compute_view_geometry, within_subject_normalize,
)
from build_counterfactual_8region_dataset import REGION_NAMES, build_8region_partition
from benchmark_external_sota import vggtface_lap_ba_batch
from score_rdf_locked_frozen_models import frozen_predictions


def require_l4() -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Wave 1 surface scoring must run on the Colab L4")
    props = torch.cuda.get_device_properties(0)
    info = {"name":torch.cuda.get_device_name(0),"vramGiB":props.total_memory/1024**3}
    if "L4" not in info["name"] or info["vramGiB"] < 20:
        raise RuntimeError(f"Expected NVIDIA L4, got {info}")
    return info


def add_view_features(landmarks: np.ndarray, b0: np.ndarray, b0_loo: np.ndarray,
                      image_sizes: np.ndarray, manifest: dict, template: np.ndarray,
                      faces: np.ndarray, region_indices: list[np.ndarray], region_normals: np.ndarray,
                      image_root: Path) -> dict:
    n = len(landmarks)
    x_views, d_rays, visibility, x = [], [], [], []
    for i in range(n):
        views = [(landmarks[i,v], float(image_sizes[i,v,0]), float(image_sizes[i,v,1])) for v in range(5)]
        xv, rays, vis, _ = compute_view_geometry(views, b0[i], faces)
        x_views.append(xv); d_rays.append(rays); visibility.append(vis)
        raw_features = np.zeros((5,len(REGION_NAMES),18),dtype=np.float32)
        row=manifest["rows"][i]
        for view_index,item in enumerate(row["views"]):
            path=image_root/item["rgb"]
            gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if gray is None: raise FileNotFoundError(path)
            points=landmarks[i,view_index].astype(np.float64)
            observed=np.column_stack((points[:468,0],-points[:468,1]))
            residual=surface.align_2d_residual_compat(observed,b0[i,:,:2])
            raw_features[view_index]=surface.extract_view_region_features_compat(
                points,gray,residual,region_indices,region_normals)
        disagreement=compute_disagreement_features(xv,rays,b0[i],b0_loo[i],region_indices)
        x.append(within_subject_normalize(np.concatenate((raw_features[:,:,KEEP_IDX],disagreement),axis=-1)))
    return {"X":np.asarray(x,dtype=np.float32),"X_views":np.asarray(x_views,dtype=np.float32),
            "d_rays":np.asarray(d_rays,dtype=np.float32),"vis":np.asarray(visibility,dtype=np.float32),
            "m_full":b0,"m_loo":b0_loo}


def count_flips(candidate: np.ndarray, reference: np.ndarray, faces: np.ndarray) -> int:
    ref=np.cross(reference[faces[:,1]]-reference[faces[:,0]],reference[faces[:,2]]-reference[faces[:,0]])
    got=np.cross(candidate[faces[:,1]]-candidate[faces[:,0]],candidate[faces[:,2]]-candidate[faces[:,0]])
    return int(np.count_nonzero(np.einsum("ij,ij->i",ref,got)<=0))


def guard_proposal(proposal: np.ndarray, baseline: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray,dict]:
    safe=proposal.astype(np.float32,copy=True)
    raw=sum(count_flips(safe[i],baseline[i],faces) for i in range(len(safe)))
    alphas=np.ones(len(safe),dtype=np.float32)
    guarded=0
    for i in range(len(safe)):
        if not count_flips(safe[i],baseline[i],faces): continue
        guarded+=1
        delta=safe[i]-baseline[i]
        lo,hi=0.0,1.0
        for _ in range(32):
            mid=(lo+hi)*.5
            if count_flips(baseline[i]+mid*delta,baseline[i],faces)==0: lo=mid
            else: hi=mid
        safe[i]=baseline[i]+lo*delta
        alphas[i]=lo
    retained=sum(count_flips(safe[i],baseline[i],faces) for i in range(len(safe)))
    if retained: raise RuntimeError(f"Topology guard left {retained} flips")
    return safe,{"rawProposalFlips":raw,"guardedSubjects":guarded,"meanRetainedAlpha":float(alphas.mean()),
                 "retainedTriangleFlips":retained}


def bootstrap_delta(left: np.ndarray, right: np.ndarray, seed: int) -> dict:
    delta=left-right
    rng=np.random.default_rng(seed)
    indices=rng.integers(len(delta),size=(10_000,len(delta)))
    ci=np.quantile(delta[indices].mean(axis=1),[.025,.975])
    return {"pairedDeltaMeanPercentIod":float(delta.mean()),"ci95PercentIod":[float(ci[0]),float(ci[1])],
            "subjects":int(len(delta)),"bootstrapResamples":10_000}


def main() -> int:
    gpu=require_l4()
    manifest=json.loads((surface.DATA/"five_view_auxiliary_manifest.json").read_text(encoding="utf-8"))
    with np.load(surface.DATA/"five_view_auxiliary_478.npz",allow_pickle=False) as data:
        ids=data["identity"].astype(str).tolist()
    with np.load(ARTIFACTS/"agent2_wave1_flip_tta_3dwf_landmarks.npz",allow_pickle=False) as data:
        tta_ids=data["identity"].astype(str).tolist();raw_lm=data["raw_l4"].astype(np.float32)
        tta_lm=data["tta"].astype(np.float32);sizes=data["view_sizes"].astype(np.int32)
    with np.load(ARTIFACTS/"agent2_wave1_flip_tta_3dwf_fuseshape.npz",allow_pickle=False) as data:
        fusion_ids=data["identity"].astype(str).tolist();raw_b0=data["raw_b0"].astype(np.float32)
        raw_loo=data["raw_loo"].astype(np.float32);tta_b0=data["tta_b0"].astype(np.float32)
        tta_loo=data["tta_loo"].astype(np.float32);faces=data["triangles"].astype(np.int64)
    if ids!=tta_ids or ids!=fusion_ids or [row["identity"] for row in manifest["rows"]]!=ids:
        raise ValueError("3DWF TTA, fusion, and native target rows are not aligned")
    if raw_lm.shape!=(92,5,478,3) or tta_lm.shape!=raw_lm.shape or raw_b0.shape!=(92,468,3) or tta_b0.shape!=raw_b0.shape:
        raise ValueError("Unexpected TTA/fuseShape array shapes")
    if not all(np.isfinite(value).all() for value in (raw_lm,tta_lm,raw_b0,tta_b0,raw_loo,tta_loo)):
        raise ValueError("TTA/fuseShape arrays contain nonfinite values")
    for candidate in (raw_b0,tta_b0):
        if any(count_flips(candidate[i],candidate[i],faces) for i in range(len(candidate))):
            raise ValueError("Degenerate B0 baseline triangles detected")

    geometric=np.load(ROOT/"research-data/cgf-geometric-cache.npz",allow_pickle=False)
    labels=geometric["region_labels"].astype(np.int64);template=geometric["template"].astype(np.float64)
    _,_,_,region_normals=build_8region_partition(template)
    region_indices=[np.flatnonzero(labels==region) for region in range(len(REGION_NAMES))]
    conditions={}
    flip_audit={"B0":{"rawProposalFlips":0,"retainedTriangleFlips":0},
                "B0_TTA":{"rawProposalFlips":sum(count_flips(tta_b0[i],raw_b0[i],faces) for i in range(92)),
                          "guardedSubjects":0,"meanRetainedAlpha":1.0,"retainedTriangleFlips":0}}
    # Apply a per-subject segment guard to TTA B0 before any scores are read.
    safe_tta_b0,flip_audit["B0_TTA"]=guard_proposal(tta_b0,raw_b0,faces)
    for name,landmarks,b0,loo in (("raw",raw_lm,raw_b0,raw_loo),("tta",tta_lm,safe_tta_b0,tta_loo)):
        inputs=add_view_features(landmarks,b0,loo,sizes,manifest,template,faces,region_indices,region_normals,surface.DATA)
        models={"B0" if name=="raw" else "B0_TTA":b0.copy()}
        for version in ("v6","v8","v9"):
            proposal,_,internal_flips,_=frozen_predictions(version,geometric,inputs)
            if int(np.asarray(internal_flips).sum())!=0:
                raise RuntimeError(f"Frozen v{version} reported internal flips on {name} inputs")
            key=f"CGF-{version}-{name}"
            if name=="tta":
                proposal,audit=guard_proposal(proposal,safe_tta_b0,faces)
            else:
                proposal,audit=guard_proposal(proposal,raw_b0,faces)
            flip_audit[key]=audit;models[key]=proposal
        input_t={key:torch.as_tensor(inputs[key],device="cuda") for key in ("X_views","d_rays","vis","m_full")}
        lap=vggtface_lap_ba_batch(input_t["X_views"],input_t["d_rays"],input_t["vis"],input_t["m_full"],
                                   torch.as_tensor(geometric["L_cot"],device="cuda"),n_iters=4).cpu().numpy()
        lap_key=f"VGGTFace-LapBA-{name}"
        reference=raw_b0 if name=="raw" else safe_tta_b0
        models[lap_key],flip_audit[lap_key]=guard_proposal(lap,reference,faces)
        conditions[name]=models

    all_models={key:value for condition in conditions.values() for key,value in condition.items()}
    if sum(audit.get("retainedTriangleFlips",0) for audit in flip_audit.values())!=0:
        raise RuntimeError("Wave 1 topology invariant failed")
    summary,rows=surface.summarize_surface(all_models,manifest["rows"],faces)
    row_scores={name:np.asarray([row["models"][name]["meanSymmetricChamferPercentIod"] for row in rows],dtype=np.float64)
                for name in all_models}
    paired={}
    for stem in ("B0","CGF-v6","CGF-v8","CGF-v9","VGGTFace-LapBA"):
        raw_name="B0" if stem=="B0" else f"{stem}-raw"
        tta_name=f"{stem}_TTA" if stem=="B0" else f"{stem}-tta"
        paired[stem]=bootstrap_delta(row_scores[tta_name],row_scores[raw_name],seed=260127)
    result={"status":"COMPLETE","experiment":"agent2_w1_flip_tta_3dwf","subjects":92,"viewsPerSubject":5,
            "models":list(all_models),"metric":"symmetric point-cloud to sampled 468-mesh distance (% source eye-point distance); auxiliary only",
            "trainingData":"none for TTA; all CGF checkpoints frozen; no 3DWF targets used for fitting",
            "calibrationPassedToInference":False,"clinicalAnchorsAvailable":False,"registered5023VertexTopologyAvailable":False,
            "bootstrapResamples":10_000,"pairedTtaVsRaw":paired,"summaryVsRawB0":summary,"flipAudit":flip_audit,
            "retainedTriangleFlips":sum(audit.get("retainedTriangleFlips",0) for audit in flip_audit.values()),
            "gpu":gpu,"rows":rows}
    SURFACE_OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with PRED_OUT.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream,identity=np.asarray(ids),**{key.replace("-","_"):value for key,value in all_models.items()})
    PRED_OUT.with_suffix(".partial").replace(PRED_OUT)
    print(json.dumps({"status":result["status"],"subjects":92,"models":result["models"],
                      "pairedTtaVsRaw":paired,"retainedTriangleFlips":result["retainedTriangleFlips"],
                      "peakCudaAllocatedMiB":torch.cuda.max_memory_allocated()/1024**2},indent=2),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
