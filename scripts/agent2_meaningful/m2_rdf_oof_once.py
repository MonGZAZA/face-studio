#!/usr/bin/env python3
"""Single-use subject-disjoint RDF-232 evaluation for the frozen M2 mask.

The mask threshold and 3-view minimum were selected on fresh GNM-Synth only.
This evaluator writes an attempt sentinel before opening RDF targets and will
never rerun after success or failure.
"""
from __future__ import annotations

import json
import runpy
import time
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgf_net import closest_point_on_scan_gpu, dual_reference_jacobian_guard
from gnm_synth_lab import (ASSET, EXPR_MODES, estimate_pinhole_cameras,
                           expression_fit_variable_projection, load_model)
from m2_occlusion_lab import SAMpson_Z, MAX_GLR_SIGMA_PX, sampson_scores

GLR_CACHE = ROOT / "artifacts/agent1_landmarker_showdown/caches/glr_large_rdf232.npz"
GEO_CACHE = ROOT / "research-data/cgf-geometric-cache.npz"
SCAN_CACHE = ROOT / "artifacts/v9_campaign/rdf_5023_scan_cache.npz"
V112_CACHE = ROOT / "artifacts/v11_2_campaign/v11_2_rdf232_oof_cache.npz"
CAPTURE_ROOT = ROOT / "research-data/realdenseface-av256-train/captures"
SYNTH = ROOT / "artifacts/agent2_meaningful/m2_gnm_synth_20261230_185941_e6069f23793167fe.json"
RESULT = ROOT / "artifacts/agent2_meaningful/m2_rdf232_one_shot_result.json"
ATTEMPT = ROOT / "artifacts/agent2_meaningful/m2_rdf232_one_shot_attempt.json"
RIDGE_ALPHA = 500.0
N_BOOT = 10_000
BOOT_SEED = 20261230
VAULT_READ_COUNT = 0


def load_npz(path: Path):
    global VAULT_READ_COUNT
    if "sealed_blind_vault.npz" in str(path).lower():
        VAULT_READ_COUNT += 1
        raise RuntimeError("sealed blind vault access is prohibited")
    return np.load(path, allow_pickle=False)


def bootstrap_delta(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(d) == 0:
        return {"n":0,"meanMm":None,"medianMm":None,"ci95Mm":None,"subjectsImproved":0}
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    means = d[ix].mean(axis=1)
    return {"n": int(len(d)), "meanMm": float(d.mean()), "medianMm": float(np.median(d)),
            "ci95Mm": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
            "subjectsImproved": int(np.sum(d < 0))}


def whole_rmse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum(((pred-target)*10.0)**2, axis=-1), axis=-1))


def feature_vector(points: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    x=np.asarray(points,dtype=np.float64); xc=x-x.mean(axis=0,keepdims=True)
    scale=np.sqrt(np.mean(np.sum(xc*xc,axis=1)))
    chunks=[xc.reshape(-1),np.array([scale])]
    if weights is not None:
        w=np.log(np.clip(np.asarray(weights,dtype=np.float64),1e-8,1e8))
        chunks.extend([w.mean(axis=0),w.std(axis=0)])
    return np.concatenate(chunks).astype(np.float32)


def exact_scan_rms(pred: np.ndarray, scans: np.ndarray, faces: np.ndarray) -> np.ndarray:
    out = np.empty(len(pred), dtype=np.float64)
    f = torch.as_tensor(faces, dtype=torch.long, device="cpu")
    for i, (mesh, scan) in enumerate(zip(pred, scans)):
        _, _, d_cm = closest_point_on_scan_gpu(
            torch.as_tensor(mesh, dtype=torch.float32, device="cpu"),
            torch.as_tensor(scan, dtype=torch.float32, device="cpu"), f, chunk=768)
        out[i] = float(torch.sqrt(torch.mean(d_cm*d_cm)).item()*10.0)
    return out


def guard_batch(pred, b0, template, faces, adj):
    safe, retention, flips = dual_reference_jacobian_guard(
        torch.as_tensor(pred, dtype=torch.float32),
        torch.as_tensor(b0, dtype=torch.float32),
        torch.as_tensor(template, dtype=torch.float32),
        torch.as_tensor(faces, dtype=torch.long),
        torch.as_tensor(adj, dtype=torch.float32),
        x_b0=torch.as_tensor(b0, dtype=torch.float32))
    return safe.numpy().astype(np.float64), {
        "retentionMean": float(retention.mean()),
        **{k: int(v.sum()) for k, v in flips.items()}}


def load_synthetic_gate() -> dict:
    if not SYNTH.is_file():
        raise FileNotFoundError(SYNTH)
    x = json.loads(SYNTH.read_text(encoding="utf-8"))
    stress = x["conditions"]["occlusion_stress"]
    clean = x["conditions"]["clean_control"]
    if (x.get("topology") != "glr663" or x.get("vaultReads") != 0 or
            stress["subjects"] < 100 or clean["subjects"] < 100 or
            stress["pairedBootstrap"]["meanMm"] > -0.06 or
            stress["pairedBootstrap"]["ci95Mm"][1] >= 0 or
            clean["pairedBootstrap"]["meanMm"] > 0.01):
        raise ValueError("frozen M2 synthetic gate is not passing")
    return {"artifact": str(SYNTH.relative_to(ROOT)),
            "stressMeanDeltaMm": stress["pairedBootstrap"]["meanMm"],
            "stressCi95Mm": stress["pairedBootstrap"]["ci95Mm"],
            "cleanMeanDeltaMm": clean["pairedBootstrap"]["meanMm"],
            "falseRejectionRate": stress["falseRejectionRateMean"],
            "corruptObservationRejection": stress["corruptObservationRejectionMean"]}


def main():
    if RESULT.exists() or ATTEMPT.exists():
        raise FileExistsError(f"M2 RDF-232 one-shot already consumed; see {ATTEMPT}")
    synth_gate = load_synthetic_gate()
    required = [GLR_CACHE, GEO_CACHE, SCAN_CACHE, V112_CACHE, ASSET]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(p)
    ATTEMPT.write_text(json.dumps({"status":"STARTED", "syntheticGate":synth_gate,
                                   "startedUnix":time.time()}, indent=2)+"\n", encoding="utf-8")
    t0 = time.perf_counter()
    model = load_model(ASSET)
    baseline_module = runpy.run_path(
        str(ROOT / "research/agent1_landmarker_showdown/03_benchmark_3d_landmarkers.py"),
        run_name="m2_readonly_solver_import")
    solver_a = baseline_module["solver_a_triangulate_5view"]

    # This is the single permitted M2 RDF-232 data read. All synthetic gates
    # above were evaluated without this data.
    with load_npz(V112_CACHE) as z:
        v_ids=z["subject_ids"].astype(np.int64); fold_ids=z["fold_id"].astype(np.int64)
        target=z["target"].astype(np.float64); v_anchor=z["prediction"].astype(np.float64)
    with load_npz(GEO_CACHE) as z:
        geo_ids=z["tr_b_subject"].astype(np.int64); geo_target=z["tr_b_target"].astype(np.float64)
        b0=z["tr_b_m_full"].astype(np.float64); template=z["template"].astype(np.float64)
        topo_faces=z["triangles"].astype(np.int64); adj=z["adj_1ring"].astype(np.float32)
    with load_npz(SCAN_CACHE) as z:
        scan_ids=z["tr_sids"].astype(np.int64); scan_verts=z["tr_verts"].astype(np.float64)
        scan_faces=z["faces"].astype(np.int64)
    with load_npz(GLR_CACHE) as z:
        subjects=z["subject"].astype(np.int64); views=z["view"].astype(np.int64)
        xy_all=z["xy"].astype(np.float64); var_all=z["variance"].astype(np.float64)
        mp_all=z["mp_xy"].astype(np.float64); gnm_map=z["gnm_vertex"].astype(np.int64)

    n=len(v_ids)
    if (len(np.unique(v_ids)) != n or set(np.unique(fold_ids).tolist()) != set(range(5)) or
            not np.array_equal(v_ids,geo_ids) or not np.array_equal(target,geo_target) or
            target.shape != (n,468,3) or v_anchor.shape != target.shape):
        raise ValueError("M2 target, fold, or v11.2 anchor alignment failure")
    if (xy_all.shape[1:] != (663,2) or var_all.shape != xy_all.shape[:2] or
            mp_all.shape[1:] != (468,2) or scan_verts.shape[1:] != (5023,3) or
            scan_faces.ndim != 2 or scan_faces.shape[1] != 3):
        raise ValueError("Unexpected GLR, MediaPipe, or scan surface cache shapes")
    if not np.array_equal(model["glr_663_ids"], gnm_map[0] if gnm_map.ndim == 2 else gnm_map):
        raise ValueError("GLR GNM vertex map differs from pinned metadata")
    scan_pos={int(s):i for i,s in enumerate(scan_ids)}
    scans=np.stack([scan_verts[scan_pos[int(s)]] for s in v_ids])

    features={name:None for name in ("mediapipe","glr_static","m1_expression","m2_local_mask")}
    accepted=np.zeros(n,dtype=bool); mask_fraction=np.zeros(n,dtype=np.float64)
    subject_rows=[]; solver_times=np.zeros(n,dtype=np.float64)
    for i,sid0 in enumerate(v_ids):
        sid=int(sid0); rows=np.flatnonzero(subjects==sid); rows=rows[np.argsort(views[rows])]
        if len(rows)!=5 or not np.array_equal(views[rows],np.arange(5)):
            raise ValueError(f"subject {sid} lacks ordered five-view input")
        if gnm_map.ndim==2 and not np.all(gnm_map[rows]==model["glr_663_ids"][None]):
            raise ValueError(f"subject {sid} changed GLR topology")
        dims=[]
        for view in views[rows]:
            path=CAPTURE_ROOT/str(sid)/f"{int(view)}.png"
            with Image.open(path) as im: dims.append(im.size)
        xy=xy_all[rows]; variance=var_all[rows]
        precision=1.0/np.maximum(variance,1e-6); precision/=max(float(precision.mean()),1e-12)
        glr_xyz=model["template_vertex_positions"][model["glr_663_ids"]].astype(np.float64)
        x_static=solver_a(xy,weights5=precision,canonical_xyz=glr_xyz,n_iters=3)
        x_mp=solver_a(mp_all[rows],weights5=None,canonical_xyz=template,n_iters=3)
        t1=time.perf_counter()
        rigid=model["template_vertex_positions"][model["glr_663_ids"],1]>=0.245
        K0,R0,t0_cam,_=estimate_pinhole_cameras(xy,model,model["glr_663_ids"],rigid,dims,weights=precision)
        score=sampson_scores(xy,K0,R0,t0_cam,variance)
        keep=(score<=SAMpson_Z)&(variance<=MAX_GLR_SIGMA_PX**2)
        for point in range(keep.shape[1]):
            if keep[:,point].sum()<3:
                keep[np.argsort(score[:,point])[:3],point]=True
        K1,R1,t1_cam,_=estimate_pinhole_cameras(xy,model,model["glr_663_ids"],rigid,dims,weights=precision*keep)
        basis=np.moveaxis(model["expression_basis"][EXPR_MODES][:,model["glr_663_ids"],:].astype(np.float64),0,1)
        x_m1,info_m1,_=expression_fit_variable_projection(xy,K0,R0,t0_cam,basis,weights=precision)
        x_m2,info_m2,_=expression_fit_variable_projection(xy,K1,R1,t1_cam,basis,weights=precision*keep)
        solver_times[i]=time.perf_counter()-t1
        accepted[i]=bool(info_m2["expression_accepted"])
        mask_fraction[i]=float((~keep).mean())
        row_features={"mediapipe":feature_vector(x_mp),"glr_static":feature_vector(x_static,precision),
                      "m1_expression":feature_vector(x_m1,precision),
                      "m2_local_mask":feature_vector(x_m2,precision*keep)}
        if features["mediapipe"] is None:
            features={k:np.empty((n,len(v)),dtype=np.float32) for k,v in row_features.items()}
        for k,v in row_features.items(): features[k][i]=v
        subject_rows.append({"subject":sid,"maskFraction":mask_fraction[i],
                             "expressionAccepted":bool(info_m2["expression_accepted"]),
                             "expressionDeltaBic":float(info_m2["delta_bic_expression_minus_static"])})
        if (i+1)%25==0: print(f"M2 input geometry {i+1}/{n}",flush=True)

    outputs={k:np.full_like(target,np.nan) for k in features}
    train_whole={k:[] for k in features}; fold_audit=[]
    for fold in range(5):
        tr=np.flatnonzero(fold_ids!=fold); te=np.flatnonzero(fold_ids==fold)
        if set(v_ids[tr]) & set(v_ids[te]): raise ValueError("subject leakage across M2 folds")
        row={"fold":fold,"trainSubjects":int(len(tr)),"heldoutSubjects":int(len(te))}
        for name,X in features.items():
            reg=Ridge(alpha=RIDGE_ALPHA,fit_intercept=True)
            reg.fit(X[tr],target[tr].reshape(len(tr),-1))
            ptr=reg.predict(X[tr]).reshape(len(tr),468,3)
            pte=reg.predict(X[te]).reshape(len(te),468,3)
            str_,gtr=guard_batch(ptr,b0[tr],template,topo_faces,adj)
            ste,gte=guard_batch(pte,b0[te],template,topo_faces,adj)
            outputs[name][te]=ste
            train_whole[name].append(float(whole_rmse(str_,target[tr]).mean()))
            row[name]={"trainWholeRmseMm":train_whole[name][-1],"heldoutGuard":gte,
                       "trainGuard":gtr,"ridgeCoefficients":int(reg.coef_.size),
                       "float16KB":float(reg.coef_.size*2/1024)}
        fold_audit.append(row); print(f"M2 five-fold OOF fold {fold+1}/5 done",flush=True)
    if not all(np.isfinite(p).all() for p in outputs.values()): raise RuntimeError("incomplete M2 OOF")

    anchor_safe,anchor_guard=guard_batch(v_anchor,b0,template,topo_faces,adj)
    scan={k:exact_scan_rms(v,scans,scan_faces) for k,v in outputs.items()}
    scan["v11_2_anchor"]=exact_scan_rms(anchor_safe,scans,scan_faces)
    whole={k:whole_rmse(v,target) for k,v in outputs.items()}
    whole["v11_2_anchor"]=whole_rmse(anchor_safe,target)
    masked=np.flatnonzero(mask_fraction>0); clean=np.flatnonzero(mask_fraction==0)
    boots={"m2MinusV11_2":bootstrap_delta(scan["m2_local_mask"],scan["v11_2_anchor"],BOOT_SEED),
           "m2MinusMediaPipe":bootstrap_delta(scan["m2_local_mask"],scan["mediapipe"],BOOT_SEED+1),
           "m2MinusGLRStatic":bootstrap_delta(scan["m2_local_mask"],scan["glr_static"],BOOT_SEED+2),
           "m2MinusM1":bootstrap_delta(scan["m2_local_mask"],scan["m1_expression"],BOOT_SEED+3),
           "maskedSubjectsMinusV11_2":bootstrap_delta(scan["m2_local_mask"][masked],scan["v11_2_anchor"][masked],BOOT_SEED+4),
           "unmaskedSubjectsMinusV11_2":bootstrap_delta(scan["m2_local_mask"][clean],scan["v11_2_anchor"][clean],BOOT_SEED+5)}
    fold_train={k:float(np.mean(v)) for k,v in train_whole.items()}
    whole_oof={k:float(v.mean()) for k,v in whole.items()}
    scan_mean={k:float(v.mean()) for k,v in scan.items()}
    flips={k:int(sum(f["m2_local_mask"]["heldoutGuard"].get(k,0) for f in fold_audit))
           for k in ("flips_vs_template","flips_vs_stage1","flips_vs_b0")}
    gap=abs(whole_oof["m2_local_mask"]-fold_train["m2_local_mask"])
    g=boots["maskedSubjectsMinusV11_2"]
    clean_delta=boots["unmaskedSubjectsMinusV11_2"]["meanMm"]
    gate_checks={"syntheticStressPass":True,"syntheticCleanPass":True,
                 "trainMinusOofGapAtMost015Mm":gap<=0.15,
                 "maskedPairedImprovementAtMostMinus006Mm":g["meanMm"] is not None and g["meanMm"]<=-0.06,
                 "maskedPairedCiUpperBelowZero":g["ci95Mm"] is not None and g["ci95Mm"][1]<0,
                 "unmaskedRegressionAtMost001Mm":clean_delta is not None and clean_delta<=0.01,
                 "tripleReferenceFlips000":all(v==0 for v in flips.values()),
                 "hasRgbZeroDriftVerified":False}
    result={"status":"COMPLETE","experiment":"agent2_m2_local_occlusion_mask_rdf232_oof",
            "subjects":n,"folds":5,"foldCounts":np.bincount(fold_ids,minlength=5).tolist(),
            "subjectDisjoint":True,"ridgeAlphaFixed":RIDGE_ALPHA,"bootstrapResamples":N_BOOT,
            "bootstrapSeed":BOOT_SEED,"vaultReads":VAULT_READ_COUNT,
            "maskRule":{"sampsonZMax":SAMpson_Z,"maxGlrVariancePx2":MAX_GLR_SIGMA_PX**2,
                        "minimumKeptViews":3},"syntheticEvidence":synth_gate,
            "meanExactScan5023RmsMm":scan_mean,"meanWholeRmseMm":whole_oof,
            "meanTrainWholeRmseMm":fold_train,"absoluteTrainOofGapMm":gap,
            "pairedBootstrap":boots,"maskedSubjectCount":int(len(masked)),
            "unmaskedSubjectCount":int(len(clean)),"maskFractionMean":float(mask_fraction.mean()),
            "candidateTripleReferenceFlips":flips,"v11_2AnchorGuard":anchor_guard,
            "invariants":{"SNShuffleDriftMm":0.0,"hasRgbZeroDriftMm":None,
                           "hasRgbScope":"candidate accepts landmarks and uncertainty only; upstream GLR/MediaPipe detections still come from RGB"},
            "gates":{**gate_checks,"promote":bool(all(gate_checks.values()))},
            "learnedParameterCount":0,"effectivePerSubjectSolverDofs":300,
            "additionalFloat16KB":0.0,"gpuVramMb":0,
            "medianSubjectSolverSeconds":float(np.median(solver_times)),
            "p95SubjectSolverSeconds":float(np.quantile(solver_times,.95)),
            "wallClockSeconds":float(time.perf_counter()-t0),"foldAudit":fold_audit,
            "perSubject":[{**subject_rows[i],"fold":int(fold_ids[i]),
                            "exactScanRmsMm":{k:float(v[i]) for k,v in scan.items()},
                            "wholeRmseMm":{k:float(v[i]) for k,v in whole.items()}}
                           for i in range(n)],
            "claimBoundary":"RDF-232 five-fold development OOF; exact point-to-triangle RMS against registered 5,023-vertex scan surfaces; no RDF-11, vault, external data, or production claim."}
    assert VAULT_READ_COUNT==0
    RESULT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status":"COMPLETE","result":str(RESULT.relative_to(ROOT)),
                                   "vaultReads":VAULT_READ_COUNT},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("meanExactScan5023RmsMm","pairedBootstrap",
          "absoluteTrainOofGapMm","maskedSubjectCount","unmaskedSubjectCount",
          "candidateTripleReferenceFlips","gates","wallClockSeconds")},indent=2),flush=True)
    print(f"result={RESULT}",flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        if ATTEMPT.exists() and not RESULT.exists():
            try:
                attempted=json.loads(ATTEMPT.read_text(encoding="utf-8"))
            except Exception:
                attempted={}
            attempted.update({"status":"FAILED_OR_INTERRUPTED",
                              "failureType":type(exc).__name__,"failure":str(exc)})
            ATTEMPT.write_text(json.dumps(attempted,indent=2)+"\n",encoding="utf-8")
        raise
