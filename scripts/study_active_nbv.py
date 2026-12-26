"""Exact fuseShape replay and frozen CGF-v5 active fifth-view evaluation.

Candidate choice uses detector/camera geometry and frozen v5 outputs only.
Registered scan targets are read after selection for scoring and the explicitly
non-deployable true neural oracle. Subjects 3 and 4 have no validation target
cache and are excluded from all scored results.
"""
from __future__ import annotations

import itertools
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "paper_studies"
MANIFEST = ROOT / "research-data" / "realdenseface-av256-validation-24" / "input-manifest.json"
DETECTIONS = OUT / "realdenseface_candidate_landmarks.json"
CACHE = ROOT / "research-data" / "cgf-geometric-cache.npz"
REGISTRATIONS = ROOT / "research-data" / "RealDenseFace-Ava256" / "registrations"
FLAME = ROOT / "research-data" / "dense-weights" / "realdenseface-flame-assets.npz"
LOCKED_PREDICTIONS = OUT / "b0_locked_predictions.json"
RUNNER = OUT / "v5_exact_nbv_fuseshape_runner.mjs"
INPUT = OUT / "v5_exact_nbv_fuseshape_input.json"
REPLAY = OUT / "v5_exact_nbv_fuseshape_replay.f32"
RESULT = OUT / "active_nbv_v5_exact_replay.json"
BOOTSTRAP = 10_000
SEED = 20261226

sys.path.insert(0, str(ROOT / "scripts"))
from study_active_nbv_reconstruction import (  # noqa: E402
    angles,
    estimate_face_center,
    paired_delta_ci,
    policy_score,
    view_visibility,
)


def choose_clustered_initial(candidates: list[dict]) -> list[dict]:
    """Choose four detected views on one side, inside the frontal +/-15 deg band."""
    frontal = [row for row in candidates if abs(row["yaw"]) <= 15.0]
    sides = [[row for row in frontal if row["yaw"] >= 0], [row for row in frontal if row["yaw"] < 0]]
    side = max(sides, key=lambda rows: (len(rows), -np.ptp([x["yaw"] for x in rows]) if rows else -np.inf))
    pool = side if len(side) >= 4 else frontal
    if len(pool) < 4:
        raise ValueError("No four-view frontal-cluster start with yaw within +/-15 degrees")
    target = float(np.median([row["yaw"] for row in pool]))
    best = min(itertools.combinations(pool, 4),
               key=lambda combo: (np.ptp([row["yaw"] for row in combo]),
                                  abs(float(np.mean([row["yaw"] for row in combo])) - target),
                                  tuple(row["view"] for row in combo)))
    return list(best)


def corrupt_candidate_view(view: dict, seed: int) -> dict:
    """Add 0.8 cm-equivalent landmark localization noise and far-side occlusion weights."""
    rng = np.random.default_rng(seed)
    out = {**view, "lm": np.asarray(view["lm"], dtype=np.float32).copy()}
    lm = out["lm"]
    # MediaPipe iris centers provide an image-space proxy for interpupillary
    # distance; use outer eye corners only if iris landmarks are unavailable.
    eye_ids = (468, 473) if len(lm) >= 478 else (33, 263)
    eye_span = float(np.linalg.norm(lm[eye_ids[0], :2] - lm[eye_ids[1], :2]))
    normalized_sigma = eye_span * (0.8 / 6.3)
    lm[:, :2] += rng.normal(0.0, normalized_sigma, size=(len(lm), 2)).astype(np.float32)
    # A deterministic partial-occlusion proxy: reduce trust on the half of the
    # face turned away from the camera. This is applied only to the four marked
    # extreme-yaw candidates; the detector pixels themselves are not modified.
    center = float(np.median(lm[:468, 0]))
    far_side = lm[:468, 0] < center if view["yaw"] > 0 else lm[:468, 0] > center
    weights = np.ones(468, dtype=np.float32)
    weights[far_side] = 0.15
    out["landmarkWeights"] = weights.tolist()
    out["corruption"] = {"normalizedXYJitterSigma": normalized_sigma,
                         "ipdEquivalentCm": 0.8, "farSideWeight": 0.15,
                         "farSideLandmarkCount": int(far_side.sum()),
                         "featureIndices": [15, 17, 18], "featurePerturbation": 2.5}
    return out


def build_replay_payload() -> tuple[dict, dict[int, dict], dict[int, dict]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    detection_doc = json.loads(DETECTIONS.read_text(encoding="utf-8"))
    det_rows = {int(row["subject"]): row for row in detection_doc["rows"]}
    locked = {int(row["subject"]): row for row in json.loads(LOCKED_PREDICTIONS.read_text(encoding="utf-8"))["rows"]}
    eligible = set(int(s) for s in np.load(CACHE, allow_pickle=False)["va_b_subject"])
    candidate_rows: list[dict] = []
    target_side: dict[int, dict] = {}
    meta: dict[int, dict] = {}
    for subject_row in manifest["rows"]:
        sid = int(subject_row["subject"])
        if sid not in eligible:
            continue
        if sid not in det_rows or sid not in locked:
            raise ValueError(f"Locked subject {sid} lacks candidate detections or registered scan anchors")
        face_center = estimate_face_center(subject_row["photos"])
        by_view = {int(item["view"]): item for item in det_rows[sid]["views"] if item["faces"]}
        candidates = []
        for photo in subject_row["photos"]:
            vi = int(photo["view"])
            if vi not in by_view:
                continue
            yaw, pitch, ray = angles(photo, face_center)
            candidates.append({"view": vi, "photo": photo,
                               "lm": np.asarray(by_view[vi]["faces"][0]["landmarks"], dtype=np.float32).reshape(-1, 3),
                               "yaw": yaw, "pitch": pitch, "ray": ray,
                               "visibility": view_visibility(yaw, pitch)})
        initial = choose_clustered_initial(candidates)
        initial_views = {x["view"] for x in initial}
        pool = [x for x in candidates if x["view"] not in initial_views]
        if len(pool) < 5:
            raise ValueError(f"Subject {sid}: too few candidates after clustered start")
        degraded = {x["view"] for x in sorted(pool, key=lambda x: abs(x["yaw"]), reverse=True)[:4]}
        initial_order = sorted(initial, key=lambda x: x["view"])
        for regime in ("clean_frontal_cluster", "quality_heterogeneous"):
            for candidate in pool:
                views = [*initial_order, candidate]
                if regime == "quality_heterogeneous":
                    views = [corrupt_candidate_view(v, SEED + sid * 1009 + int(v["view"]))
                             if int(v["view"]) in degraded else v for v in views]
                candidate_rows.append({
                    "subject": sid, "regime": regime, "candidateView": int(candidate["view"]),
                    "initialViews": [int(x["view"]) for x in initial_order],
                    "degradedCandidateViews": sorted(degraded) if regime == "quality_heterogeneous" else [],
                    "views": [{"view": int(view["view"]), "landmarks": view["lm"].tolist(),
                               "width": float(view["photo"]["width"]), "height": float(view["photo"]["height"]),
                               "weight": 1.5 if int(view["view"]) == 0 else 1.0,
                               "landmarkWeights": view.get("landmarkWeights"),
                               "corruption": view.get("corruption")} for view in views],
                })
        target_side[sid] = locked[sid]
        meta[sid] = {"initialViews": [int(x["view"]) for x in initial_order],
                     "initialGeometry": {str(x["view"]): {"yawDeg": x["yaw"], "pitchDeg": x["pitch"],
                                                           "ray": x["ray"].tolist(), "visibility": x["visibility"].tolist()}
                                         for x in initial_order},
                     "candidateCount": len(pool), "degradedCandidateViews": sorted(degraded),
                     "candidateAngles": {str(x["view"]): {"yawDeg": x["yaw"], "pitchDeg": x["pitch"]} for x in pool},
                     "candidateRays": {str(x["view"]): x["ray"].tolist() for x in pool},
                     "candidateVisibility": {str(x["view"]): x["visibility"].tolist() for x in pool}}
    if len(target_side) != 11:
        raise ValueError(f"Expected 11 locked validation subjects, found {len(target_side)}")
    INPUT.write_text(json.dumps({"rows": candidate_rows}, separators=(",", ":")), encoding="utf-8")
    return {"rows": candidate_rows}, target_side, meta


def run_exact_fuseshape(payload: dict) -> np.ndarray:
    expected = len(payload["rows"]) * 6 * 468 * 3
    expected_bytes = expected * np.dtype(np.float32).itemsize
    digest = hashlib.sha256(INPUT.read_bytes()).hexdigest()
    digest_path = REPLAY.with_suffix(".sha256")
    saved_digest = digest_path.read_text(encoding="utf-8").strip() if digest_path.exists() else ""
    if not REPLAY.exists() or REPLAY.stat().st_size != expected_bytes or saved_digest != digest:
        RUNNER.write_text(r'''import { createServer } from 'vite';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
const data = JSON.parse(await readFile(process.argv[2], 'utf8'));
const server = await createServer({configFile:resolve('vite.config.ts'),server:{middlewareMode:true},appType:'custom',logLevel:'error'});
try {
  const {fuseShape}=await server.ssrLoadModule('/src/reconstruct/fusion.ts');
  const {thaiProfilePrior,THIN_PRIOR_DEPTH}=await server.ssrLoadModule('/src/reconstruct/populationPrior.ts');
  const out=new Float32Array(data.rows.length*6*468*3);
  for(let i=0;i<data.rows.length;i++){
    const views=data.rows[i].views.map(v=>({landmarks:Float32Array.from(v.landmarks.flat()),width:v.width,height:v.height,weight:v.weight,landmarkWeights:v.landmarkWeights??undefined}));
    const full=fuseShape(views,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH});
    out.set(full.positions,i*6*468*3);
    for(let drop=0;drop<5;drop++){
      const subset=views.filter((_,j)=>j!==drop);
      const loo=fuseShape(subset,{perspective:false,priorShape:thaiProfilePrior(),priorDepth:THIN_PRIOR_DEPTH});
      out.set(loo.positions,(i*6+1+drop)*468*3);
    }
    if((i+1)%50===0)process.stdout.write(`exact candidate replay ${i+1}/${data.rows.length}\n`);
  }
  await writeFile(process.argv[3],Buffer.from(out.buffer));
} finally {await server.close();}
''', encoding="utf-8")
        subprocess.run(["node", str(RUNNER), str(INPUT), str(REPLAY)], cwd=ROOT, check=True)
        digest_path.write_text(digest + "\n", encoding="utf-8")
    raw = np.fromfile(REPLAY, dtype=np.float32)
    if raw.size != expected:
        raise ValueError(f"Replay output has {raw.size} values; expected {expected}")
    return raw.reshape(len(payload["rows"]), 6, 468, 3)


def load_v5_models():
    import torch
    sys.path.insert(0, str(ROOT / "research"))
    import run_cgf_v5_grand_synthesis as v5
    from cgf_net import BarycentricAnthropometricReadout, CounterfactualUtilityEncoder, DualSpaceConformalOodGate, DiffAnisoCounterfactualFusionV5
    from run_cgf_v5_track1_stage1 import irls_rigid_realign_batch
    models = {}
    for name in ("CGF-v5-Stage1", "CGF-v5-Full"):
        ckpt = torch.load(ROOT / "artifacts" / "cgf_v5_checkpoints" / f"{name}.pt", map_location=v5.DEVICE, weights_only=False)
        enc = CounterfactualUtilityEncoder(int(ckpt["in_features"]), 8, 32).to(v5.DEVICE)
        enc.load_state_dict(ckpt["enc_state"]); enc.eval()
        fus = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=torch.from_numpy(ckpt["L_cot"]),
            vertex_normals=torch.from_numpy(ckpt["vertex_normals"]), use_coalition=True,
            use_rim=True, use_neff_gate=True, use_persp_rays=True).to(v5.DEVICE)
        fus.load_state_dict(ckpt["fusion_state"]); fus.eval()
        ref = None
        if ckpt["use_stage2"]:
            rs = ckpt["refiner_state"]
            ref = v5.CGFNetV5Refiner(rs["basis"], rs["scales"], torch.from_numpy(ckpt["vertex_normals"]),
                ckpt["ridge_mask"], ckpt["H_sr"], rs["b_reg"], rs["p_mean"], rs["p_std"],
                in_dim=int(rs["heads.0.mlp.0.weight"].shape[1])).to(v5.DEVICE)
            ref.load_state_dict(rs); ref.ood_gate = DualSpaceConformalOodGate.from_dict(ckpt["ood_gate"]); ref.eval()
        models[name] = {"enc": enc, "fus": fus, "ref": ref,
                        "bary": BarycentricAnthropometricReadout.from_dict(ckpt["bary_readout"]),
                        "alpha": torch.from_numpy(ckpt["region_alpha"]).to(v5.DEVICE),
                        "faces": torch.from_numpy(ckpt["triangles"]).to(v5.DEVICE),
                        "adj": torch.from_numpy(ckpt["adj_1ring"]).to(v5.DEVICE),
                        "ckpt": ckpt}
    return v5, irls_rigid_realign_batch, models


def model_replay(v5, irls, model: dict, views: list[dict], exact: np.ndarray,
                 faces_np: np.ndarray, region_indices: list[np.ndarray], rigid_idx: np.ndarray) -> dict:
    import torch
    from run_cgf_phase3_external_transfer import build_view_features_from_lm
    view_lm = [(np.asarray(v["landmarks"], dtype=np.float32).reshape(-1, 3), float(v["width"]), float(v["height"])) for v in views]
    m_full = exact[0].astype(np.float32)
    m_loo = exact[1:].astype(np.float32)
    xv, rays, visibility, _ = v5.compute_view_geometry(view_lm, m_full, faces_np)
    f20 = build_view_features_from_lm(view_lm, xv, rays, m_full, m_loo, region_indices).astype(np.float32)
    # Match the existing corruption stress protocol's quality-feature shift on
    # the corrupted fifth view, after exact fuseShape-derived inputs are built.
    for view_index, view in enumerate(views):
        corruption = view.get("corruption")
        if corruption:
            for feature_index in corruption["featureIndices"]:
                f20[view_index, :, int(feature_index)] += float(corruption["featurePerturbation"])
    device = v5.DEVICE
    tx = torch.from_numpy(f20[None]).float().to(device)
    txv = torch.from_numpy(xv[None]).float().to(device)
    tdr = torch.from_numpy(rays[None]).float().to(device)
    tvs = torch.from_numpy(visibility[None]).float().to(device)
    tmf = torch.from_numpy(m_full[None]).float().to(device)
    tml = torch.from_numpy(m_loo[None]).float().to(device)
    with torch.inference_mode():
        h, utility = model["enc"](tx)
        aligned_views = irls(txv, tmf, utility, model["alpha"], torch.as_tensor(rigid_idx, device=device))
        xa, _, xst, lm, _, _ = model["fus"](aligned_views, tdr, tvs, tmf, tml, utility, model["alpha"])
        epipolar = v5.compute_rigid_epipolar_residual(aligned_views, tdr, xa, torch.as_tensor(rigid_idx, device=device))
        if model["ref"] is None:
            pred, confidence = xa, 1.0
        else:
            pch = torch.cat([v5.compute_parallax_features(xa, xst, lm, tdr, model["alpha"]),
                             v5.compute_profile_and_frontal_chords(aligned_views, tdr, tvs)], dim=-1)
            er = v5.compute_rigid_epipolar_residual(aligned_views, tdr, xa, torch.as_tensor(rigid_idx, device=device))
            dt, conf = model["ref"](xa, h, utility, pch, er, domain="rdf", use_ood=True)
            pred = xa + dt
            confidence = float(conf[0].item())
        guarded, retention, flips = v5.local_jacobian_topology_guard(tmf, pred-tmf, model["faces"], model["adj"], .10, 12)
        if int(flips.sum()) != 0:
            raise AssertionError(f"v5 topology guard flipped {int(flips.sum())} triangles")
    return {"prediction": guarded[0].cpu().numpy().astype(float),
            "candidateUtility": utility[0, -1].cpu().numpy().astype(float),
            "viewUtilities": utility[0].cpu().numpy().astype(float),
            "epipolarResidualCm": float(epipolar[0].item()),
            "oodConfidence": float(confidence), "retention": float(retention[0].item()),
            "topologyFlips": int(flips.sum().item()), "mFull": m_full, "mLoo": m_loo,
            "xViews": xv, "rays": rays, "visibility": visibility}


def scan_metrics(prediction: np.ndarray, target_468: np.ndarray, reference_points: np.ndarray,
                 scan: np.ndarray, flame_faces: np.ndarray, region_labels: np.ndarray,
                 reference_ratio: float, bary_readout) -> dict:
    from eval_dense_scan_surface import point_triangle_distance
    from study_active_nbv_reconstruction import score
    import torch
    base = score(prediction, target_468, reference_ratio, region_labels)
    bary_ratio = float(bary_readout.predict_ratios(prediction[None])[0])
    bary_ape = abs(bary_ratio / reference_ratio - 1.0) * 100.0
    raw_mm = prediction * 10.0
    anchor_ids = np.asarray([129, 358, 133, 362])
    src, dst = raw_mm[anchor_ids], np.asarray(reference_points, dtype=float)
    sm, dm = src.mean(axis=0), dst.mean(axis=0)
    u, singular, vt = np.linalg.svd((src-sm).T @ (dst-dm))
    correction = np.eye(3); correction[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    scale = np.sum(singular * np.diag(correction)) / max(np.sum((src-sm)**2), 1e-10)
    translation = dm - scale * sm @ rotation
    aligned_mm = scale * raw_mm @ rotation + translation
    distances, _, _ = point_triangle_distance(aligned_mm, scan[flame_faces])
    return {**base, "baryRefMapePercent": float(bary_ape),
            "denseScanVertexToSurfaceRmseMm": float(np.sqrt(np.mean(distances**2))),
            "denseScanVertexToSurfaceMeanMm": float(np.mean(distances))}


def main() -> None:
    import torch
    from scipy.stats import pearsonr
    payload, locked_rows, meta = build_replay_payload()
    exact = run_exact_fuseshape(payload)
    cache = np.load(CACHE, allow_pickle=False)
    cache_ix = {int(s): i for i, s in enumerate(cache["va_b_subject"])}
    labels = cache["region_labels"].astype(int)
    faces_np = cache["triangles"].astype(np.int64)
    region_indices = [np.flatnonzero(labels == region) for region in range(8)]
    flame_faces = np.load(FLAME, allow_pickle=False)["faces"].astype(np.int64)
    reg_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for sid in locked_rows:
        entry = locked_rows[sid]
        registration = np.load(REGISTRATIONS / f"{entry['sourceSubject']}.npz", allow_pickle=False)
        matches = np.flatnonzero(registration["frame_ids"].astype(str) == str(entry["sourceFrame"]))
        if len(matches) != 1:
            raise ValueError(f"Subject {sid}: expected one registered frame, found {len(matches)}")
        reg_cache[sid] = (registration["vertices_world"][int(matches[0])].astype(float),
                          np.asarray(entry["referencePointsWorld"], dtype=float))
    v5, irls, models = load_v5_models()
    if v5.DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats(v5.DEVICE)
    rng = np.random.default_rng(SEED)
    template = cache["template"].astype(float)
    face_normals = np.cross(template[faces_np[:, 1]]-template[faces_np[:, 0]],
                            template[faces_np[:, 2]]-template[faces_np[:, 0]])
    vertex_normals = np.zeros_like(template)
    for corner in range(3):
        np.add.at(vertex_normals, faces_np[:, corner], face_normals)
    vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-8)
    tangent_bases = []
    for indices in region_indices:
        normal = vertex_normals[indices].mean(axis=0)
        normal /= max(np.linalg.norm(normal), 1e-8)
        _, _, vt = np.linalg.svd(normal.reshape(1, 3), full_matrices=True)
        tangent_bases.append(vt[1:3].T)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    manifest_rows = {int(row["subject"]): row for row in manifest["rows"]}
    rows_by_regime: dict[str, dict[int, list[dict]]] = {"clean_frontal_cluster": {}, "quality_heterogeneous": {}}
    per_candidate: dict[tuple[str, int, int], dict[str, dict]] = {}
    subject_context: dict[int, dict] = {}
    for index, row in enumerate(payload["rows"]):
        sid, regime, fifth = int(row["subject"]), row["regime"], int(row["candidateView"])
        subject_context[sid] = meta[sid]
        mesh_set = exact[index]
        pred_by_model = {}
        utility_score = {}
        for model_name, model in models.items():
            replay = model_replay(v5, irls, model, row["views"], mesh_set, faces_np, region_indices,
                                  np.asarray(model["ckpt"]["rigid_idx"], dtype=np.int64))
            metric = scan_metrics(replay["prediction"], cache["va_b_target"][cache_ix[sid]].astype(float),
                                  reg_cache[sid][1], reg_cache[sid][0], flame_faces, labels,
                                  float(cache["va_b_ref_ratio"][cache_ix[sid]]), model["bary"])
            pred_by_model[model_name] = {**metric, "candidateUtility": replay["candidateUtility"].tolist(),
                                         "epipolarResidualCm": replay["epipolarResidualCm"],
                                         "oodConfidence": replay["oodConfidence"],
                                         "topologyFlips": replay["topologyFlips"],
                                         "retention": replay["retention"]}
            utility_score[model_name] = replay["candidateUtility"]
        candidate_meta = meta[sid]["candidateAngles"][str(fifth)]
        candidate = {"view": fifth, "yaw": candidate_meta["yawDeg"],
                     "pitch": candidate_meta["pitchDeg"],
                     "ray": np.asarray(meta[sid]["candidateRays"][str(fifth)], dtype=float),
                     "visibility": np.asarray(meta[sid]["candidateVisibility"][str(fifth)], dtype=float)}
        initial = [{"view": iv, "yaw": meta[sid]["initialGeometry"][str(iv)]["yawDeg"],
                    "pitch": meta[sid]["initialGeometry"][str(iv)]["pitchDeg"],
                    "ray": np.asarray(meta[sid]["initialGeometry"][str(iv)]["ray"], dtype=float),
                    "visibility": np.asarray(meta[sid]["initialGeometry"][str(iv)]["visibility"], dtype=float)}
                   for iv in meta[sid]["initialViews"]]
        # Policy scores use each candidate's calibrated ray and frozen regional utility.
        # Per-subject clean initial camera angles and rays are stored in the payload metadata.
        geometry_gain = policy_score(candidate, initial, tangent_bases)
        combined = policy_score(candidate, initial, tangent_bases, utility_score["CGF-v5-Full"])
        combined *= math.exp(-pred_by_model["CGF-v5-Full"]["epipolarResidualCm"] / 0.05)
        scores = {"pure_eigenvalue_gain": geometry_gain, "combined_v5_active_nbv": combined}
        row_out = {"subject": sid, "regime": regime, "candidateView": fifth, "candidateYawDeg": candidate["yaw"],
                   "corrupted": fifth in meta[sid]["degradedCandidateViews"] if regime == "quality_heterogeneous" else False,
                   "policyScores": scores, "models": pred_by_model}
        rows_by_regime[regime].setdefault(sid, []).append(row_out)
        per_candidate[(regime, sid, fifth)] = row_out
        if (index + 1) % 25 == 0:
            print(f"exact v5 candidate replay {index + 1}/{len(payload['rows'])}", flush=True)

    regime_results = {}
    metric_names = ("wholeFaceRmseMm", "noseRmseMm", "denseScanVertexToSurfaceRmseMm",
                    "tipProjectionErrorMm", "baryRefMapePercent")
    for regime, by_subject in rows_by_regime.items():
        subject_results = []
        for sid, candidates in sorted(by_subject.items()):
            context = subject_context[sid]
            initial_yaws = [context["initialGeometry"][str(v)]["yawDeg"] for v in context["initialViews"]]
            random_pick = candidates[int(rng.integers(len(candidates)))]
            yaw_pick = max(candidates, key=lambda row: min(abs(row["candidateYawDeg"]-yaw) for yaw in initial_yaws))
            eigen_pick = max(candidates, key=lambda row: row["policyScores"]["pure_eigenvalue_gain"])
            combined_pick = max(candidates, key=lambda row: row["policyScores"]["combined_v5_active_nbv"])
            # The scan-target oracle is selected per model and is clearly marked as
            # an evaluation-only upper bound; it is never used in the deployable policy.
            oracle_stage1 = min(candidates, key=lambda row: row["models"]["CGF-v5-Stage1"]["wholeFaceRmseMm"])
            oracle_full = min(candidates, key=lambda row: row["models"]["CGF-v5-Full"]["wholeFaceRmseMm"])
            picks = {"random": random_pick, "max_yaw_spread": yaw_pick,
                     "pure_eigenvalue_gain": eigen_pick, "combined_v5_active_nbv": combined_pick,
                     "true_neural_oracle_stage1": oracle_stage1,
                     "true_neural_oracle_full": oracle_full}
            policies = {}
            for policy, picked in picks.items():
                models_to_report = ("CGF-v5-Stage1", "CGF-v5-Full")
                for model_name in models_to_report:
                    policies.setdefault(model_name, {})[policy] = {
                        "candidateView": picked["candidateView"], "corrupted": picked["corrupted"],
                        "metrics": {metric: picked["models"][model_name][metric] for metric in metric_names},
                        "oodConfidence": picked["models"][model_name]["oodConfidence"],
                        "epipolarResidualCm": picked["models"][model_name]["epipolarResidualCm"],
                        "topologyFlips": picked["models"][model_name]["topologyFlips"],
                        "policyScore": picked["policyScores"].get(policy),
                    }
            subject_results.append({"subject": sid, "initialViews": context["initialViews"],
                                    "degradedCandidateViews": context["degradedCandidateViews"],
                                    "eligibleCandidateCount": len(candidates), "policies": policies})
        model_summaries = {}
        for model_name in ("CGF-v5-Stage1", "CGF-v5-Full"):
            policy_summary = {}
            for policy in ("random", "max_yaw_spread", "pure_eigenvalue_gain", "combined_v5_active_nbv",
                           "true_neural_oracle_stage1", "true_neural_oracle_full"):
                policy_summary[policy] = {}
                policy_summary[policy]["selectedCorruptedViews"] = int(sum(
                    row["policies"][model_name][policy]["corrupted"] for row in subject_results))
                for metric in metric_names:
                    values = np.asarray([row["policies"][model_name][policy]["metrics"][metric] for row in subject_results])
                    policy_summary[policy][metric] = {"mean": float(values.mean()),
                        "subjectBootstrap95Ci": [float(x) for x in np.quantile(
                            np.asarray([values[rng.integers(0, len(values), len(values))].mean()
                                        for _ in range(BOOTSTRAP)]), [.025, .975])]}
            contrasts = {}
            for reference in ("random", "max_yaw_spread", "pure_eigenvalue_gain"):
                contrasts[f"combined_minus_{reference}"] = {}
                for metric in metric_names:
                    before = np.asarray([row["policies"][model_name][reference]["metrics"][metric] for row in subject_results])
                    after = np.asarray([row["policies"][model_name]["combined_v5_active_nbv"]["metrics"][metric] for row in subject_results])
                    contrasts[f"combined_minus_{reference}"][metric] = paired_delta_ci(before, after, rng, BOOTSTRAP)
            model_summaries[model_name] = {"summary": policy_summary,
                                          "pairedContrastsSecondMinusFirst": contrasts}
        regime_results[regime] = {"subjects": len(subject_results), "subjectIds": [r["subject"] for r in subject_results],
                                  "models": model_summaries, "rows": subject_results,
                                  "candidateScoringSummary": [
                                      {"subject": item["subject"], "candidateView": item["candidateView"],
                                       "candidateYawDeg": item["candidateYawDeg"], "corrupted": item["corrupted"],
                                       "policyScores": item["policyScores"],
                                       "models": {name: {"candidateUtility": values["candidateUtility"],
                                                         "epipolarResidualCm": values["epipolarResidualCm"],
                                                         "oodConfidence": values["oodConfidence"],
                                                         "wholeFaceRmseMm": values["wholeFaceRmseMm"],
                                                         "denseScanVertexToSurfaceRmseMm": values["denseScanVertexToSurfaceRmseMm"]}
                                                   for name, values in item["models"].items()}}
                                      for candidates in by_subject.values() for item in candidates]}
    result = {
        "study": "Exact production fuseShape fifth-view replay with frozen CGF-v5 Stage1 and Full",
        "protocol": "For each of 11 cached locked validation identities, a target-free four-view context is selected from detected calibrated views within +/-15 degrees yaw and kept on one side of frontal. Every detected remaining fifth-view candidate is replayed through exact production fuseShape on all five-view and five four-view leave-one-out contexts using the Thai population profile prior, thin-prior depth, perspective=false, and the existing view weights. Exact B0 full and five LOO meshes build the frozen v5 20D per-view regional input features. Stage1 and Full checkpoints, topology guard, and saved OOD gate are frozen. Target scans are accessed only to report metrics and select the explicitly evaluation-only true neural oracle.",
        "regimes": regime_results,
        "candidateReplayRows": len(payload["rows"]), "exactFuseShapeCalls": len(payload["rows"]) * 6,
        "bootstrapResamples": BOOTSTRAP,
        "qualityHeterogeneity": {"fourExtremeYawCandidatesPerSubject": 4,
            "noise": "Gaussian normalized landmark XY jitter equivalent to 0.8 cm at 6.3 cm interpupillary distance",
            "partialOcclusion": "Far-side 468 landmarks receive fuseShape landmarkWeights=0.15; near-side remains 1.0",
            "featureShift": "After exact fuseShape input construction, add +2.5 to v5 feature indices 15, 17, and 18 on the degraded candidate, matching study_corruption_curve.py",
            "degradationIsSynthetic": True},
        "splitAudit": {"trainingValidationSourceIdentityOverlap": json.loads((OUT / "split_integrity_audit.json").read_text(encoding="utf-8"))["crossSplitSourceIdentityOverlap"],
                       "scoredLockedSubjects": sorted(locked_rows), "excludedSubjects": [3, 4],
                       "exclusionEvidence": "Subjects 3 and 4 have candidate detections but no cached registered locked replay target or validation geometric-cache row; the upstream omission reason is not recorded."},
        "policyDefinitions": {"random": "Uniform draw from detected remaining candidates with fixed seed.",
            "max_yaw_spread": "Select candidate maximizing minimum absolute yaw separation from the four initial views.",
            "pure_eigenvalue_gain": "Existing target-free regional minimum tangent-plane ray precision eigenvalue gain and visibility coverage policy.",
            "combined_v5_active_nbv": "The same geometric gain weighted by softplus frozen v5 Full candidate regional utility and exp(-rigid epipolar residual / 0.05 cm).",
            "true_neural_oracle_stage1": "Per-subject candidate minimizing Stage1 scan-aligned whole-face RMSE; evaluation-only.",
            "true_neural_oracle_full": "Per-subject candidate minimizing Full scan-aligned whole-face RMSE; evaluation-only."},
        "peakCudaAllocatedMiB": (float(torch.cuda.max_memory_allocated(v5.DEVICE) / 1024**2)
                                  if v5.DEVICE.type == "cuda" else 0.0),
        "limitations": ["Quality degradation is a controlled synthetic proxy, not a phone-capture cohort.",
                        "The 11 locked subjects are evaluation-only; 3 and 4 cannot be scored without cached target rows.",
                        "Dense scan score is the RMSE of the predicted 468 vertices to the registered continuous scan triangle surface after four-anchor similarity alignment.",
                        "The candidate utility and epipolar scale are frozen and not tuned on locked targets."],
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {RESULT.relative_to(ROOT)}: {len(payload['rows'])} candidate/regime rows, "
          f"{len(payload['rows']) * 6} exact fuseShape calls, 11 locked subjects")


if __name__ == "__main__":
    main()
