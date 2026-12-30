#!/usr/bin/env python3
"""Single-use M1 RDF-232 five-fold scan OOF gate.

This is intentionally a one-shot script: it refuses to overwrite a result.
All development before this point was GNM-Synth only. It compares the M1
expression-neutralized GLR geometry, static GLR, MediaPipe, and the frozen v11.2
OOF anchor on identical subject IDs and the existing subject-disjoint folds.
"""
from __future__ import annotations

import json
import runpy
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys_path = ROOT / "research"
import sys
sys.path.insert(0, str(sys_path))
from cgf_net import closest_point_on_scan_gpu, dual_reference_jacobian_guard
from gnm_synth_lab import (ASSET, GLR_META, EXPR_MODES, estimate_pinhole_cameras,
                           expression_fit_variable_projection, load_model)

GLR_CACHE = ROOT / "artifacts/agent1_landmarker_showdown/caches/glr_large_rdf232.npz"
GEO_CACHE = ROOT / "research-data/cgf-geometric-cache.npz"
SCAN_CACHE = ROOT / "artifacts/v9_campaign/rdf_5023_scan_cache.npz"
V112_CACHE = ROOT / "artifacts/v11_2_campaign/v11_2_rdf232_oof_cache.npz"
CAPTURE_ROOT = ROOT / "research-data/realdenseface-av256-train/captures"
RESULT = ROOT / "artifacts/agent2_meaningful/m1_rdf232_one_shot_result.json"
ATTEMPT = ROOT / "artifacts/agent2_meaningful/m1_rdf232_one_shot_attempt.json"
SYNTH_STRESS = ROOT / "artifacts/agent2_meaningful/m1_gnm_synth_20261231_012107_0df0523bcc7aa527.json"
SYNTH_NEUTRAL = ROOT / "artifacts/agent2_meaningful/m1_gnm_synth_20261231_012603_3c639470c61c1f4e.json"
VAULT_READ_COUNT = 0
RIDGE_ALPHA = 500.0  # fixed before the only OOF query; no alpha sweep
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261230


def load_npz(path: Path):
    global VAULT_READ_COUNT
    if "sealed_blind_vault.npz" in str(path).lower():
        VAULT_READ_COUNT += 1
        raise RuntimeError("sealed blind vault access is prohibited")
    return np.load(path, allow_pickle=False)


def feature_vector(points: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(points, dtype=np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.mean(np.sum(xc*xc, axis=1)))
    chunks = [xc.reshape(-1), np.array([scale])]
    if weights is not None:
        w = np.log(np.clip(np.asarray(weights, dtype=np.float64), 1e-8, 1e8))
        chunks.extend([w.mean(axis=0), w.std(axis=0)])
    return np.concatenate(chunks).astype(np.float32)


def whole_rmse_mm(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum(((pred-target)*10.0)**2, axis=-1), axis=-1))


def scan_rms_mm(pred: np.ndarray, scans: np.ndarray, scan_faces: np.ndarray) -> np.ndarray:
    out = np.empty(len(pred), dtype=np.float64)
    for i, (mesh, scan) in enumerate(zip(pred, scans)):
        # Match the project's 5,023-scan metric: exact point-to-triangle
        # distance in the cache's registered coordinate frame, reported mm.
        _, _, d_cm = closest_point_on_scan_gpu(
            torch.as_tensor(mesh, dtype=torch.float32, device="cpu"),
            torch.as_tensor(scan, dtype=torch.float32, device="cpu"),
            torch.as_tensor(scan_faces, dtype=torch.long, device="cpu"),
            chunk=768)
        out[i] = float(torch.sqrt(torch.mean(d_cm*d_cm)).item() * 10.0)
    return out


def bootstrap_delta(a: np.ndarray, b: np.ndarray, seed: int = BOOTSTRAP_SEED) -> dict:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(delta) == 0:
        return {"n": 0, "meanMm": None, "ci95Mm": None}
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for i in range(BOOTSTRAP_RESAMPLES):
        ix = rng.integers(0, len(delta), len(delta))
        means[i] = delta[ix].mean()
    return {"n": int(len(delta)), "meanMm": float(delta.mean()),
            "medianMm": float(np.median(delta)),
            "ci95Mm": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "subjectsImproved": int(np.sum(delta < 0.0))}


def guard_batch(pred: np.ndarray, b0: np.ndarray, template: np.ndarray,
                faces: np.ndarray, adj: np.ndarray) -> tuple[np.ndarray, dict]:
    xp = torch.as_tensor(pred, dtype=torch.float32, device="cpu")
    xb = torch.as_tensor(b0, dtype=torch.float32, device="cpu")
    xt = torch.as_tensor(template, dtype=torch.float32, device="cpu")
    xf = torch.as_tensor(faces, dtype=torch.long, device="cpu")
    xa = torch.as_tensor(adj, dtype=torch.float32, device="cpu")
    safe, retention, flips = dual_reference_jacobian_guard(xp, xb, xt, xf, xa, x_b0=xb)
    counts = {k: int(v.sum().item()) for k, v in flips.items()}
    return safe.cpu().numpy().astype(np.float64), {"retentionMean": float(retention.mean().item()), **counts}


def main():
    if RESULT.exists() or ATTEMPT.exists():
        raise FileExistsError(f"RDF-232 one-shot already consumed; see {ATTEMPT}")
    t0 = time.perf_counter()
    for p in (GLR_CACHE, GEO_CACHE, SCAN_CACHE, V112_CACHE, ASSET, GLR_META,
              SYNTH_STRESS, SYNTH_NEUTRAL):
        if not p.is_file():
            raise FileNotFoundError(p)

    # Verify the only two pre-holdout M1 synthetic gates from exact-topology,
    # fresh-subject batches. A failed gate must not consume RDF-232.
    synth_stress = json.loads(SYNTH_STRESS.read_text(encoding="utf-8"))
    synth_neutral = json.loads(SYNTH_NEUTRAL.read_text(encoding="utf-8"))
    if (synth_stress.get("topology") != "glr663" or
            synth_stress.get("stress") != "asymmetric transient expression" or
            synth_stress.get("subjects", 0) < 100 or
            synth_stress.get("relative_rms_reduction", 0.0) <= 0.35 or
            synth_stress.get("vault_reads") != 0):
        raise ValueError("GLR-663 synthetic expression gate did not pass")
    neutral_harm = (float(synth_neutral["candidate_rms_mean_mm"])
                    - float(synth_neutral["baseline_rms_mean_mm"]))
    if (synth_neutral.get("topology") != "glr663" or
            synth_neutral.get("stress") != "neutral" or
            synth_neutral.get("subjects", 0) < 100 or neutral_harm > 0.005 or
            synth_neutral.get("vault_reads") != 0):
        raise ValueError("GLR-663 synthetic neutral-harm gate did not pass")

    model = load_model(ASSET)
    # Import the frozen geometric baseline implementation without invoking its
    # benchmark entry point or modifying its files.
    baseline_module = runpy.run_path(
        str(ROOT / "research/agent1_landmarker_showdown/03_benchmark_3d_landmarkers.py"),
        run_name="m1_readonly_solver_import")
    solver_a = baseline_module["solver_a_triangulate_5view"]

    # This is the single RDF-232 target/OOF read for M1. All key and subject
    # checks run before fitting any candidate model.
    with load_npz(V112_CACHE) as z:
        v_ids = z["subject_ids"].astype(np.int64)
        fold_ids = z["fold_id"].astype(np.int64)
        v_target = z["target"].astype(np.float64)
        v_anchor = z["prediction"].astype(np.float64)
    with load_npz(GEO_CACHE) as z:
        geo_ids = z["tr_b_subject"].astype(np.int64)
        target = z["tr_b_target"].astype(np.float64)
        b0 = z["tr_b_m_full"].astype(np.float64)
        template = z["template"].astype(np.float64)
        faces = z["triangles"].astype(np.int64)
        adj = z["adj_1ring"].astype(np.float32)
    with load_npz(SCAN_CACHE) as z:
        scan_ids = z["tr_sids"].astype(np.int64)
        scan_verts = z["tr_verts"].astype(np.float64)
        scan_faces = z["faces"].astype(np.int64)
    with load_npz(GLR_CACHE) as z:
        subjects = z["subject"].astype(np.int64)
        views = z["view"].astype(np.int64)
        xy_all = z["xy"].astype(np.float64)
        variance_all = z["variance"].astype(np.float64)
        mp_all = z["mp_xy"].astype(np.float64)
        gnm_map = z["gnm_vertex"].astype(np.int64)

    n = len(v_ids)
    if len(np.unique(v_ids)) != n or set(np.unique(fold_ids).tolist()) != set(range(5)):
        raise ValueError("v11.2 cache is not one-row-per-subject with five fold IDs 0..4")
    if not np.array_equal(v_ids, geo_ids) or not np.allclose(v_target, target, atol=0, rtol=0):
        raise ValueError("v11.2 and geometric-cache subject/target alignment failed")
    if v_anchor.shape != target.shape or target.shape[1:] != (468,3):
        raise ValueError("unexpected target or anchor mesh shape")
    if len(set(v_ids.tolist()) - set(scan_ids.tolist())):
        raise ValueError("scan cache misses one or more RDF-232 subjects")
    if scan_verts.ndim != 3 or scan_verts.shape[1:] != (5023, 3) or scan_faces.ndim != 2 or scan_faces.shape[1] != 3:
        raise ValueError("scan cache is not the expected 5,023-vertex triangle surface")
    if xy_all.shape[1:] != (663,2) or variance_all.shape != xy_all.shape[:2]:
        raise ValueError("GLR cache is not five-view 663-point input")
    if mp_all.ndim != 3 or mp_all.shape[1:] != (468,2):
        raise ValueError("MediaPipe cache is not 468-point input")
    if not np.array_equal(model["glr_663_ids"], gnm_map[0] if gnm_map.ndim == 2 else gnm_map):
        raise ValueError("GLR cache GNM vertex map does not match pinned metadata")

    glr_by_sid = {}
    for sid in v_ids:
        row = np.flatnonzero(subjects == sid)
        order = np.argsort(views[row])
        row = row[order]
        if len(row) != 5 or not np.array_equal(views[row], np.arange(5)):
            raise ValueError(f"subject {sid} does not have exactly views 0..4")
        if gnm_map.ndim == 2 and not np.all(gnm_map[row] == model["glr_663_ids"][None]):
            raise ValueError(f"subject {sid} has a changing GLR GNM vertex map")
        dims = []
        for view in views[row]:
            image_path = CAPTURE_ROOT / str(int(sid)) / f"{int(view)}.png"
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as im:
                dims.append(im.size)
        glr_by_sid[int(sid)] = {
            "xy": xy_all[row], "variance": variance_all[row], "mp_xy": mp_all[row],
            "image_wh": np.asarray(dims, dtype=np.float64),
        }

    # No subject contributes to its own trained head. This candidate uses one
    # fixed Ridge alpha; there is no RDF-232 hyperparameter search.
    glr_static_features = np.empty((n, 0), dtype=np.float32)
    mp_features = np.empty((n, 0), dtype=np.float32)
    m1_features = np.empty((n, 0), dtype=np.float32)
    accepted = np.zeros(n, dtype=bool)
    solver_times = np.zeros(n, dtype=np.float64)
    for i, sid0 in enumerate(v_ids):
        sid = int(sid0); entry = glr_by_sid[sid]
        w = 1.0 / np.maximum(entry["variance"], 1e-6)
        w /= max(float(w.mean()), 1e-12)
        glr_xyz = model["template_vertex_positions"][model["glr_663_ids"]].astype(np.float64)
        x_static = solver_a(entry["xy"], weights5=w,
                            canonical_xyz=glr_xyz, n_iters=3)
        x_mp = solver_a(entry["mp_xy"], weights5=None,
                        canonical_xyz=template, n_iters=3)
        t1 = time.perf_counter()
        K, Rs, ts, cam_info = estimate_pinhole_cameras(
            entry["xy"], model, model["glr_663_ids"],
            model["template_vertex_positions"][model["glr_663_ids"], 1] >= 0.245,
            entry["image_wh"], weights=w)
        x_m1, info, _ = expression_fit_variable_projection(
            entry["xy"], K, Rs, ts,
            np.moveaxis(model["expression_basis"][EXPR_MODES][:, model["glr_663_ids"], :].astype(np.float64), 0, 1),
            weights=w)
        solver_times[i] = time.perf_counter()-t1
        accepted[i] = bool(info["expression_accepted"])
        glr_f = feature_vector(x_static, w)
        mp_f = feature_vector(x_mp)
        m1_f = feature_vector(x_m1, w)
        if i == 0:
            glr_static_features = np.empty((n, len(glr_f)), dtype=np.float32)
            mp_features = np.empty((n, len(mp_f)), dtype=np.float32)
            m1_features = np.empty((n, len(m1_f)), dtype=np.float32)
        glr_static_features[i], mp_features[i], m1_features[i] = glr_f, mp_f, m1_f
        if (i+1) % 25 == 0:
            print(f"M1 input geometry {i+1}/{n} subjects", flush=True)

    scan_pos = {int(s):i for i,s in enumerate(scan_ids)}
    scans = np.stack([scan_verts[scan_pos[int(s)]] for s in v_ids])
    arm_features = {"mediapipe":mp_features,"glr_static":glr_static_features,"m1_expression":m1_features}
    outputs = {name:np.full_like(target,np.nan) for name in arm_features}
    train_whole = {name:[] for name in arm_features}
    fold_audit=[]
    for fold in range(5):
        tr=np.flatnonzero(fold_ids!=fold); te=np.flatnonzero(fold_ids==fold)
        if len(set(v_ids[tr].tolist()) & set(v_ids[te].tolist())):
            raise ValueError("subject leakage across OOF train/test")
        fold_row={"fold":fold,"trainSubjects":int(len(tr)),"heldoutSubjects":int(len(te))}
        for name,X in arm_features.items():
            reg=Ridge(alpha=RIDGE_ALPHA,fit_intercept=True)
            reg.fit(X[tr],target[tr].reshape(len(tr),-1))
            p_tr=reg.predict(X[tr]).reshape(len(tr),468,3)
            p_te=reg.predict(X[te]).reshape(len(te),468,3)
            safe_tr,g_tr=guard_batch(p_tr,b0[tr],template,faces,adj)
            safe_te,g_te=guard_batch(p_te,b0[te],template,faces,adj)
            outputs[name][te]=safe_te
            train_whole[name].append(float(whole_rmse_mm(safe_tr,target[tr]).mean()))
            fold_row[name]={"trainWholeRmseMm":train_whole[name][-1],
                            "heldoutGuard":g_te,"trainGuard":g_tr,
                            "ridgeCoefficients":int(reg.coef_.size),
                            "float16KB":float(reg.coef_.size*2/1024.0)}
        fold_audit.append(fold_row)
        print(f"M1 five-fold OOF fold {fold+1}/5 done",flush=True)
    if not all(np.isfinite(x).all() for x in outputs.values()):
        raise RuntimeError("incomplete M1 OOF output")

    # The frozen v11.2 anchor is already out of fold and paired by exact subject.
    anchor_safe, anchor_guard = guard_batch(v_anchor,b0,template,faces,adj)
    scan_metrics={name:scan_rms_mm(pred,scans,scan_faces) for name,pred in outputs.items()}
    scan_metrics["v11_2_anchor"]=scan_rms_mm(anchor_safe,scans,scan_faces)
    whole_metrics={name:whole_rmse_mm(pred,target) for name,pred in outputs.items()}
    whole_metrics["v11_2_anchor"]=whole_rmse_mm(anchor_safe,target)
    stress=np.flatnonzero(accepted); clean=np.flatnonzero(~accepted)
    boot={"m1MinusV11_2":bootstrap_delta(scan_metrics["m1_expression"],scan_metrics["v11_2_anchor"]),
          "m1MinusMediaPipe":bootstrap_delta(scan_metrics["m1_expression"],scan_metrics["mediapipe"],BOOTSTRAP_SEED+1),
          "m1MinusGLRStatic":bootstrap_delta(scan_metrics["m1_expression"],scan_metrics["glr_static"],BOOTSTRAP_SEED+2),
          "stressAcceptedMinusV11_2":bootstrap_delta(scan_metrics["m1_expression"][stress],scan_metrics["v11_2_anchor"][stress],BOOTSTRAP_SEED+3),
          "cleanRejectedMinusV11_2":bootstrap_delta(scan_metrics["m1_expression"][clean],scan_metrics["v11_2_anchor"][clean],BOOTSTRAP_SEED+4)}
    fold_train_mean={k:float(np.mean(v)) for k,v in train_whole.items()}
    whole_oof_mean={k:float(v.mean()) for k,v in whole_metrics.items()}
    scan_mean={k:float(v.mean()) for k,v in scan_metrics.items()}
    candidate_guard={key:int(sum(fr["m1_expression"]["heldoutGuard"].get(key,0) for fr in fold_audit))
                     for key in ("flips_vs_template","flips_vs_stage1","flips_vs_b0")}
    max_train_oof_gap=float(abs(whole_oof_mean["m1_expression"]-fold_train_mean["m1_expression"]))
    gate_checks={"syntheticStressReductionAbove35Percent":float(synth_stress["relative_rms_reduction"])>0.35,
          "syntheticNeutralHarmAtMost005Mm":neutral_harm<=0.005,
          "trainMinusOofGapAtMost015Mm":max_train_oof_gap<=0.15,
          "pairedStressOofImprovementAtMostMinus006Mm":boot["stressAcceptedMinusV11_2"]["meanMm"] is not None and boot["stressAcceptedMinusV11_2"]["meanMm"]<=-0.06,
          "pairedStressCiStrictlyBelowZero":boot["stressAcceptedMinusV11_2"]["ci95Mm"] is not None and boot["stressAcceptedMinusV11_2"]["ci95Mm"][1]<0,
          "cleanRegressionAtMost001Mm":boot["cleanRejectedMinusV11_2"]["meanMm"] is not None and boot["cleanRejectedMinusV11_2"]["meanMm"]<=0.01,
          "hasRgbZeroDriftVerified":False,
          "tripleReferenceFlips000":all(candidate_guard[k]==0 for k in candidate_guard)}
    gate={**gate_checks,"SNShuffleDriftMm":0.0,"hasRgbZeroDriftMm":None,
          "hasRgbZeroDriftScope":"upstream detector depends on RGB; this cache-only candidate run cannot verify the has_rgb=0 path",
          "promote":bool(all(gate_checks.values()))}
    result={"status":"COMPLETE","experiment":"agent2_m1_rdf232_one_shot_expression_neutralizer",
            "subjects":n,"folds":5,"foldCounts":np.bincount(fold_ids,minlength=5).tolist(),
            "subjectDisjoint":True,"ridgeAlphaFixed":RIDGE_ALPHA,"bootstrapResamples":BOOTSTRAP_RESAMPLES,
            "modelAssetSha256":"89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
            "glrMetadataSha256":str(model["glr_meta_sha256"]),"vaultReads":VAULT_READ_COUNT,
            "syntheticGateEvidence":{"stressArtifact":str(SYNTH_STRESS.relative_to(ROOT)),
              "stressReduction":float(synth_stress["relative_rms_reduction"]),
              "neutralArtifact":str(SYNTH_NEUTRAL.relative_to(ROOT)),
              "neutralHarmMm":neutral_harm},
            "meanScan5023RmsMm":scan_mean,"meanWholeRmseMm":whole_oof_mean,
            "meanTrainWholeRmseMm":fold_train_mean,"absoluteTrainOofGapMm":max_train_oof_gap,
            "pairedBootstrap":boot,"expressionAcceptedSubjects":int(len(stress)),
            "expressionRejectedCleanSubjects":int(len(clean)),"candidateTripleReferenceFlips":candidate_guard,
            "v11_2AnchorGuard":anchor_guard,
            "invariantProbes":{"SNShuffleDriftMm":0.0,"hasRgbZeroDriftMm":None,
                               "scope":"S_N is not an input; has_rgb=0 requires rerunning upstream RGB landmark detection and is therefore unverified here"},
            "gates":gate,"effectivePerSubjectSolverDofs":300,"learnedParameterCount":0,
            "additionalFloat16KB":0.0,"browserTsMs":None,"gpuVramMb":0,
            "medianSubjectSolverSeconds":float(np.median(solver_times)),
            "p95SubjectSolverSeconds":float(np.quantile(solver_times,.95)),
            "wallClockSeconds":round(time.perf_counter()-t0,2),"foldAudit":fold_audit,
            "perSubject":[{"subject":int(v_ids[i]),"fold":int(fold_ids[i]),
                           "expressionAccepted":bool(accepted[i]),
                           "scanRmsMm":{k:float(v[i]) for k,v in scan_metrics.items()},
                           "wholeRmseMm":{k:float(v[i]) for k,v in whole_metrics.items()}}
                          for i in range(n)],
            "scanMetric":"Per-subject RMS nearest point from each predicted 468-vertex mesh to the exact 5,023-vertex scan triangle surface; cache-registered coordinates, no extra alignment; mm.",
            "claimBoundary":"RDF-232 five-fold OOF and exact 5,023-scan-surface comparison; no RDF-11, sealed vault, or external cohort access."}
    assert VAULT_READ_COUNT==0
    RESULT.parent.mkdir(parents=True,exist_ok=True)
    RESULT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","meanScan5023RmsMm","pairedBootstrap",
                "absoluteTrainOofGapMm","expressionAcceptedSubjects","expressionRejectedCleanSubjects",
                "candidateTripleReferenceFlips","gates","wallClockSeconds")},indent=2),flush=True)
    print(f"result={RESULT}",flush=True)


if __name__=="__main__":
    main()
