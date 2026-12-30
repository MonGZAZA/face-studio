#!/usr/bin/env python3
"""Single-use subject-disjoint RDF-232 evaluation of frozen M7 weighting."""
from __future__ import annotations
import json, runpy, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnm_synth_lab import (ASSET, EXPR_MODES, estimate_pinhole_cameras,
    expression_fit_variable_projection, load_model, project)
import m3_rdf_oof_once as common

GLR_CACHE = ROOT / "artifacts/agent1_landmarker_showdown/caches/glr_large_rdf232.npz"
GEO_CACHE = ROOT / "research-data/cgf-geometric-cache.npz"
SCAN_CACHE = ROOT / "artifacts/v9_campaign/rdf_5023_scan_cache.npz"
V112_CACHE = ROOT / "artifacts/v11_2_campaign/v11_2_rdf232_oof_cache.npz"
CAPTURES = ROOT / "research-data/realdenseface-av256-train/captures"
SYNTH = ROOT / "artifacts/agent2_meaningful/m7_residual_weighting_result.json"
ATTEMPT = ROOT / "artifacts/agent2_meaningful/m7_rdf232_one_shot_attempt.json"
RESULT = ROOT / "artifacts/agent2_meaningful/m7_rdf232_one_shot_result.json"
ALPHA, BOOT_N, BOOT_SEED = 500.0, 10_000, 20261231
VAULT_READ_COUNT = 0
STRESS_SIGMA_MAX, CLEAN_SIGMA_MAX = 1.50, 1.25


def synthetic_gate() -> dict:
    j = json.loads(SYNTH.read_text(encoding="utf-8"))
    s, c, g = j["stress"]["stressImprovement"], j["cleanControl"]["cleanRegression"], j["gate"]
    if (j.get("topology") != "GLR-663" or j.get("vaultReads") != 0 or
        j["stress"].get("subjects") != 100 or j["cleanControl"].get("subjects") != 100 or
        not g.get("passed") or s["candidateMinusBaselineMeanMm"] > -0.06 or
        s["ci95Mm"][1] >= 0 or c["candidateMinusBaselineMeanMm"] > 0.01):
        raise ValueError("M7 frozen GNM-Synth gate failed")
    return {"artifact": str(SYNTH.relative_to(ROOT)),
        "stressDeltaMm": s["candidateMinusBaselineMeanMm"], "stressCi95Mm": s["ci95Mm"],
        "cleanDeltaMm": c["candidateMinusBaselineMeanMm"]}


def load_npz(path: Path):
    global VAULT_READ_COUNT
    if "sealed_blind_vault.npz" in str(path).lower():
        VAULT_READ_COUNT += 1
        raise RuntimeError("sealed blind vault is prohibited")
    return np.load(path, allow_pickle=False)


def noise_weights(xy, points, coeff, basis, K, R, t) -> tuple[np.ndarray, np.ndarray]:
    sigma_hat = np.empty(xy.shape[0], dtype=np.float64)
    for v in range(xy.shape[0]):
        articulated = points + np.einsum("nkj,k->nj", basis, coeff[v])
        uv, _ = project(articulated, K[v], R[v], t[v])
        radius = np.linalg.norm(xy[v] - uv, axis=1)
        sigma_hat[v] = max(float(np.median(radius) / 1.1774100225), 1e-6)
    view_w = 1.0 / np.square(sigma_hat)
    view_w /= view_w.mean()
    return sigma_hat, view_w


def main() -> None:
    if ATTEMPT.exists() or RESULT.exists():
        raise FileExistsError(f"M7 RDF-232 one-shot consumed; see {ATTEMPT}")
    gate = synthetic_gate()
    for path in (GLR_CACHE, GEO_CACHE, SCAN_CACHE, V112_CACHE, ASSET):
        if not path.is_file():
            raise FileNotFoundError(path)
    ATTEMPT.write_text(json.dumps({"status":"STARTED", "syntheticGate":gate,
        "startedUnix":time.time(), "sigmaThresholdsPx":{"stressAtLeast":STRESS_SIGMA_MAX,
            "cleanAtMost":CLEAN_SIGMA_MAX}},indent=2)+"\n",encoding="utf-8")
    t0 = time.perf_counter(); model = load_model(ASSET)
    base_mod = runpy.run_path(str(ROOT/"research/agent1_landmarker_showdown/03_benchmark_3d_landmarkers.py"),
                              run_name="m7_readonly_solver_import")
    solver_a = base_mod["solver_a_triangulate_5view"]
    with load_npz(V112_CACHE) as z:
        ids=z["subject_ids"].astype(np.int64); folds=z["fold_id"].astype(np.int64)
        target=z["target"].astype(np.float64); anchor=z["prediction"].astype(np.float64)
    with load_npz(GEO_CACHE) as z:
        geo_ids=z["tr_b_subject"].astype(np.int64); geo_target=z["tr_b_target"].astype(np.float64)
        b0=z["tr_b_m_full"].astype(np.float64); template=z["template"].astype(np.float64)
        tri=z["triangles"].astype(np.int64); adj=z["adj_1ring"].astype(np.float32)
    with load_npz(SCAN_CACHE) as z:
        scan_ids=z["tr_sids"].astype(np.int64); scans0=z["tr_verts"].astype(np.float64)
        scan_faces=z["faces"].astype(np.int64)
    with load_npz(GLR_CACHE) as z:
        subjects=z["subject"].astype(np.int64); views=z["view"].astype(np.int64)
        xy_all=z["xy"].astype(np.float64); var_all=z["variance"].astype(np.float64)
        mp_all=z["mp_xy"].astype(np.float64); gmap=z["gnm_vertex"].astype(np.int64)
    n=len(ids)
    if (n != 232 or len(np.unique(ids)) != n or
        set(np.unique(folds).tolist()) != set(range(5)) or
        not np.array_equal(ids, geo_ids) or not np.array_equal(target, geo_target) or
        target.shape != (n,468,3) or anchor.shape != target.shape or
        xy_all.shape[1:] != (663,2) or var_all.shape != xy_all.shape[:2] or
        mp_all.shape[1:] != (468,2) or scans0.shape[1:] != (5023,3) or
        scan_faces.ndim != 2 or scan_faces.shape[1] != 3):
        raise ValueError("M7 cache alignment or shape validation failed")
    if not np.array_equal(model["glr_663_ids"], gmap[0] if gmap.ndim == 2 else gmap):
        raise ValueError("M7 GLR topology differs from pinned metadata")
    scanpos={int(s):i for i,s in enumerate(scan_ids)}
    scans=np.stack([scans0[scanpos[int(s)]] for s in ids])
    arms=("mediapipe","glr_static","m1_expression","m7_residual_weighted")
    features={k:None for k in arms}; sigma_max=np.zeros(n); solver_secs=np.zeros(n); metadata=[]
    glr_ids=model["glr_663_ids"].astype(np.int64)
    canonical=model["template_vertex_positions"].astype(np.float64)
    rigid=canonical[glr_ids,1] >= 0.245
    basis=np.moveaxis(model["expression_basis"][EXPR_MODES][:,glr_ids,:].astype(np.float64),0,1)
    for i,s0 in enumerate(ids):
        sid=int(s0); ri=np.flatnonzero(subjects==sid); ri=ri[np.argsort(views[ri])]
        if len(ri)!=5 or not np.array_equal(views[ri],np.arange(5)):
            raise ValueError(f"subject {sid} missing ordered five-view points")
        if gmap.ndim == 2 and not np.all(gmap[ri]==glr_ids[None]):
            raise ValueError(f"subject {sid} changes GLR map")
        dims=[]
        for v in views[ri]:
            with Image.open(CAPTURES/str(sid)/f"{int(v)}.png") as im: dims.append(im.size)
        xy=xy_all[ri]; var=var_all[ri]
        precision=1.0/np.maximum(var,1e-6); precision/=max(float(precision.mean()),1e-12)
        x_static=solver_a(xy,weights5=precision,canonical_xyz=canonical[glr_ids],n_iters=3)
        x_mp=solver_a(mp_all[ri],weights5=None,canonical_xyz=template,n_iters=3)
        ti=time.perf_counter()
        K,R,T,_=estimate_pinhole_cameras(xy,model,glr_ids,rigid,dims,weights=precision)
        m1,info1,_=expression_fit_variable_projection(xy,K,R,T,basis,weights=precision)
        sig,view_w=noise_weights(xy,m1,np.asarray(info1["coefficients"]),basis,K,R,T)
        combined=precision*view_w[:,None]
        m7,info7,_=expression_fit_variable_projection(xy,K,R,T,basis,weights=combined)
        solver_secs[i]=time.perf_counter()-ti; sigma_max[i]=float(sig.max())
        f={"mediapipe":common.feat(x_mp),"glr_static":common.feat(x_static,precision),
           "m1_expression":common.feat(m1,precision),
           "m7_residual_weighted":common.feat(m7,combined)}
        if features["mediapipe"] is None:
            features={k:np.empty((n,len(v)),np.float32) for k,v in f.items()}
        for k,v in f.items(): features[k][i]=v
        metadata.append({"subject":sid,"sigmaHatMaxPx":sigma_max[i],
            "sigmaHatMedianPx":float(np.median(sig)),"viewWeights":view_w.tolist(),
            "m1ExpressionAccepted":bool(info1["expression_accepted"]),
            "m7ExpressionAccepted":bool(info7["expression_accepted"])})
        if (i+1)%25==0: print(f"M7 RDF input geometry {i+1}/{n}",flush=True)
    out={k:np.full_like(target,np.nan) for k in arms}; train={k:[] for k in arms}; audits=[]
    for fold in range(5):
        tr=np.flatnonzero(folds!=fold); te=np.flatnonzero(folds==fold)
        if set(ids[tr]) & set(ids[te]): raise ValueError("subject leakage across folds")
        record={"fold":fold,"trainSubjects":len(tr),"heldoutSubjects":len(te)}
        for name,X in features.items():
            reg=Ridge(alpha=ALPHA,fit_intercept=True)
            reg.fit(X[tr],target[tr].reshape(len(tr),-1))
            ptr=reg.predict(X[tr]).reshape(len(tr),468,3)
            pte=reg.predict(X[te]).reshape(len(te),468,3)
            str_,gtr=common.guarded(ptr,b0[tr],template,tri,adj)
            ste,gte=common.guarded(pte,b0[te],template,tri,adj)
            out[name][te]=ste
            train[name].append(float(common.whole(str_,target[tr]).mean()))
            record[name]={"trainWholeRmseMm":train[name][-1],"trainGuard":gtr,
                "heldoutGuard":gte,"ridgeCoefficients":int(reg.coef_.size),
                "float16KB":float(reg.coef_.size*2/1024)}
        audits.append(record); print(f"M7 RDF fold {fold+1}/5 done",flush=True)
    if not all(np.isfinite(v).all() for v in out.values()): raise RuntimeError("incomplete M7 OOF")
    safe_anchor,anchor_guard=common.guarded(anchor,b0,template,tri,adj)
    scan={k:common.scan_rms(v,scans,scan_faces) for k,v in out.items()}
    scan["v11_2_anchor"]=common.scan_rms(safe_anchor,scans,scan_faces)
    whole={k:common.whole(v,target) for k,v in out.items()}
    whole["v11_2_anchor"]=common.whole(safe_anchor,target)
    stress=np.flatnonzero(sigma_max>=STRESS_SIGMA_MAX)
    clean=np.flatnonzero(sigma_max<=CLEAN_SIGMA_MAX)
    boots={"m7MinusV11_2":common.boot(scan["m7_residual_weighted"],scan["v11_2_anchor"],BOOT_SEED),
        "m7MinusMediaPipe":common.boot(scan["m7_residual_weighted"],scan["mediapipe"],BOOT_SEED+1),
        "m7MinusM1":common.boot(scan["m7_residual_weighted"],scan["m1_expression"],BOOT_SEED+2),
        "stressM7MinusV11_2":common.boot(scan["m7_residual_weighted"][stress],scan["v11_2_anchor"][stress],BOOT_SEED+3),
        "cleanM7MinusV11_2":common.boot(scan["m7_residual_weighted"][clean],scan["v11_2_anchor"][clean],BOOT_SEED+4)}
    scanmean={k:float(v.mean()) for k,v in scan.items()}
    wholemean={k:float(v.mean()) for k,v in whole.items()}
    trainmean={k:float(np.mean(v)) for k,v in train.items()}
    gap=abs(wholemean["m7_residual_weighted"]-trainmean["m7_residual_weighted"])
    stress_boot=boots["stressM7MinusV11_2"]; clean_delta=boots["cleanM7MinusV11_2"]["meanMm"]
    flips={k:int(sum(row["m7_residual_weighted"]["heldoutGuard"].get(k,0) for row in audits))
        for k in ("flips_vs_template","flips_vs_stage1","flips_vs_b0")}
    checks={"syntheticStressPass":True,"syntheticCleanPass":True,
        "trainMinusOofGapAtMost015Mm":gap<=.15,
        "stressImprovementAtMostMinus006Mm":len(stress)>=30 and stress_boot["meanMm"] is not None and stress_boot["meanMm"]<=-.06,
        "stressPairedCiUpperBelowZero":len(stress)>=30 and stress_boot["ci95Mm"] is not None and stress_boot["ci95Mm"][1]<0,
        "cleanRegressionAtMost001Mm":len(clean)>=30 and clean_delta is not None and clean_delta<=.01,
        "tripleReferenceFlips000":all(v==0 for v in flips.values()),
        "hasRgbZeroDriftVerified":False}
    result={"status":"COMPLETE","experiment":"agent2_m7_residual_weighted_rdf232_oof",
        "subjects":n,"folds":5,"foldCounts":np.bincount(folds,minlength=5).tolist(),
        "subjectDisjoint":True,"ridgeAlphaFixed":ALPHA,"bootstrapResamples":BOOT_N,
        "bootstrapSeed":BOOT_SEED,"vaultReads":VAULT_READ_COUNT,"syntheticEvidence":gate,
        "candidate":"per-view inverse variance estimated from robust median reprojection residual; multiplied by frozen GLR variance precision",
        "stressThresholdSigmaHatMaxPx":STRESS_SIGMA_MAX,"cleanThresholdSigmaHatMaxPx":CLEAN_SIGMA_MAX,
        "stressSubjectCount":int(len(stress)),"cleanSubjectCount":int(len(clean)),
        "meanExactScan5023RmsMm":scanmean,"meanWholeRmseMm":wholemean,
        "meanTrainWholeRmseMm":trainmean,"absoluteTrainOofGapMm":gap,
        "pairedBootstrap":boots,"candidateTripleReferenceFlips":flips,
        "v11_2AnchorGuard":anchor_guard,
        "invariants":{"SNShuffleDriftMm":None,"SNShuffleVerified":False,
            "hasRgbZeroDriftMm":None,"hasRgbZeroDriftVerified":False,
            "hasRgbScope":"M7 consumes GLR points/variance; upstream detections still originate from RGB."},
        "gates":{**checks,"promote":bool(all(checks.values()))},
        "learnedParameterCount":0,"effectivePerSubjectSolverDofs":300,
        "additionalFloat16KB":0.0,"gpuVramMb":0,
        "medianSubjectSolverSeconds":float(np.median(solver_secs)),
        "p95SubjectSolverSeconds":float(np.quantile(solver_secs,.95)),
        "wallClockSeconds":float(time.perf_counter()-t0),"foldAudit":audits,
        "perSubject":[{"subject":int(ids[i]),"fold":int(folds[i]),
            "sigmaHatMaxPx":float(sigma_max[i]),
            "exactScanRmsMm":{k:float(v[i]) for k,v in scan.items()},
            "wholeRmseMm":{k:float(v[i]) for k,v in whole.items()}} for i in range(n)],
        "claimBoundary":"RDF-232 five-fold development OOF, exact point-to-triangle RMS on registered 5,023-vertex scan surfaces; no RDF-11, sealed vault, external cohort, phone, or production claim."}
    if VAULT_READ_COUNT != 0: raise AssertionError("sealed vault read count is nonzero")
    RESULT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    ATTEMPT.write_text(json.dumps({"status":"COMPLETE","result":str(RESULT.relative_to(ROOT)),
        "vaultReads":VAULT_READ_COUNT},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("meanExactScan5023RmsMm","pairedBootstrap",
        "stressSubjectCount","cleanSubjectCount","absoluteTrainOofGapMm",
        "candidateTripleReferenceFlips","gates","wallClockSeconds")},indent=2),flush=True)


if __name__ == "__main__":
    try: main()
    except Exception as exc:
        if ATTEMPT.exists() and not RESULT.exists():
            try: status=json.loads(ATTEMPT.read_text(encoding="utf-8"))
            except Exception: status={}
            status.update({"status":"FAILED_OR_INTERRUPTED","failureType":type(exc).__name__,"failure":str(exc)})
            ATTEMPT.write_text(json.dumps(status,indent=2)+"\n",encoding="utf-8")
        raise
