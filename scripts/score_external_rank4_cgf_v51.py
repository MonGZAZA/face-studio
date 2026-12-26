"""Replay frozen v5.1 Full on raw and denoised five-view external fusion inputs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from resolve_ratio_secant_gap import ANCHORS, OUT, ROOT, ape, ratio
from score_external_rank4_denoising import DATA, STAGE, read, references
from study_rdf_mica_ray_consensus import normals

sys.path.insert(0, str(ROOT / "research"))
import run_cgf_v5_1_paper_lock as v51
from run_cgf_phase3_external_transfer import build_view_features_from_lm


def main():
    scores = read(OUT.parent / "external_existing_rank4_denoising.json")
    staged = read(STAGE / "input.json")["rows"]
    count = sum(len(rows) for rows in scores["cohorts"].values())
    assert len(staged) == 2*count
    exact = np.fromfile(STAGE / "meshes.f32", dtype=np.float32).reshape(len(staged), 6, 468, 3)
    device = v51.DEVICE
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    path = ROOT / "artifacts/cgf_v5_1_checkpoints/CGF-v5.1-Full.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    n = torch.from_numpy(checkpoint["vertex_normals"])
    lap = torch.from_numpy(checkpoint["L_cot"])
    rs = checkpoint["refiner_state"]
    enc = v51.CounterfactualUtilityEncoder(checkpoint["in_features"], 8, 32)
    fus = v51.DiffAnisoCounterfactualFusionV5(468, 8, L_cot=lap, vertex_normals=n,
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True)
    ref = v51.CGFNetV51Refiner(rs["basis"], rs["scales"], n, checkpoint["ridge_mask"], checkpoint["H_sr"],
        rs["b_reg"], rs["p_mean"], rs["p_std"], torch.from_numpy(checkpoint["S_ala"]),
        torch.from_numpy(checkpoint["S_tip"]), k_modes=checkpoint["k_modes"], in_dim=8*33+468*3+23, n_heads=3)
    for model, state in ((enc, checkpoint["enc_state"]), (fus, checkpoint["fusion_state"]), (ref, rs)):
        model.load_state_dict(state)
        model.to(device).eval()
    ref.ood_gate = v51.DualSpaceOodV51.from_dict(checkpoint["ood_gate"])
    faces = checkpoint["triangles"].astype(np.int64)
    args = tuple(torch.as_tensor(checkpoint[k], device=device) for k in ("region_alpha", "triangles", "adj_1ring", "rigid_idx"))
    with np.load(DATA / "cgf-geometric-cache.npz", allow_pickle=False) as cache:
        regions = [np.flatnonzero(cache["region_labels"]==i) for i in range(8)]
    cohorts = {}
    i = 0
    for cohort, rows in scores["cohorts"].items():
        reference = references(cohort, DATA/cohort)
        result = []
        for row in rows:
            sid = row["subject"]
            scan_ratio = reference[sid]
            outputs = []
            for index in (i, i+1):
                full, loo = exact[index, 0], exact[index, 1:]
                views = [(np.asarray(view["landmarks"], dtype=np.float32), view["width"], view["height"])
                         for view in staged[index]["views"]]
                xv, rays, vis, _ = v51.compute_view_geometry(views, full, faces)
                f20 = build_view_features_from_lm(views, xv, rays, full, loo, regions)
                mesh, _, flips, confidence = v51.infer_single_v51(
                    enc, fus, ref, f20, xv, rays, vis, full, loo, *args, domain="canonical",
                    alpha_deatt=checkpoint["alpha_deatt"])
                assert flips == 0
                outputs.append((mesh, confidence))
            raw, den = outputs[0][0], outputs[1][0]
            baseline = exact[i, 0]
            # Retain the chosen raw output when a denoised mesh crosses its raw reference orientation.
            base_normal = normals(baseline, faces)
            raw_safe = bool(np.all(np.sum(normals(raw, faces)*base_normal, axis=1)>0))
            den_safe = bool(np.all(np.sum(normals(den, faces)*base_normal, axis=1)>0))
            if not raw_safe:
                raw = baseline
            if not den_safe:
                den = raw
            assert all(np.all(np.sum(normals(x, faces)*base_normal, axis=1)>0) for x in (raw, den))
            result.append({"subject":sid, "rawApePercent":float(ape(ratio(raw[ANCHORS]),scan_ratio)),
                           "denoisedApePercent":float(ape(ratio(den[ANCHORS]),scan_ratio)),
                           "rawOodConf":outputs[0][1], "denoisedOodConf":outputs[1][1],
                           "rawB0Fallback":not raw_safe,"denoisedRawFallback":not den_safe})
            i += 2
        cohorts[cohort] = result
    assert i == len(staged)
    pools = {}
    for key in ("multiface","pan-shot"):
        rows = [row for cohort, values in cohorts.items() if cohort.startswith(key) for row in values]
        raw = np.array([row["rawApePercent"] for row in rows])
        den = np.array([row["denoisedApePercent"] for row in rows])
        assert len(rows) and len({r["subject"] for r in rows}) == len(rows)
        indices = np.random.default_rng(1991).integers(len(rows),size=(10000,len(rows)))
        delta = den-raw
        pools[key] = {"subjects":len(rows),"rawMape":float(raw.mean()),"denoisedMape":float(den.mean()),
                      "pairedDeltaPp":float(delta.mean()),"ci95Pp":np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist(),
                      "rawB0Fallbacks":sum(r["rawB0Fallback"] for r in rows),
                      "denoisedRawFallbacks":sum(r["denoisedRawFallback"] for r in rows)}
    peak = torch.cuda.max_memory_allocated(device)/1024**2 if device.type == "cuda" else 0.
    assert peak < 2500
    out = OUT.parent/"external_existing_rank4_cgf_v51.json"
    out.write_text(json.dumps({"study":"Frozen v5.1 Full exact denoising replay","bootstrapResamples":10000,
        "triangleFlips":0,"peakCudaMiB":peak,"pools":pools,"cohorts":cohorts},indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(out,flush=True)


if __name__ == "__main__":
    main()
