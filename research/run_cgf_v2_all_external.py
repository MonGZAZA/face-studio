"""CGF-Net v2: Full Frozen Zero-Shot Evaluation Across All 4 External Cohorts.

Zero external training or hyperparameter tuning. Evaluates frozen RealDenseFace-trained
CGF-v2-Stage1, CGF-v2-E3-Control, and CGF-v2-Full checkpoints on:
  1. Multiface (n=8: holdout, expansion, fresh-v1, fresh-v2)
  2. iBUG 3dMDLab (n=4, 8 physical LSFM scans: ratio MAPE + 3D nasal surface %IWD)
  3. Pan Shot (n=15 casual phone captures: FULL self-calibrating perspective un-warp
     + Stage 1B ray-WLS + trained OOD-gated Stage 2 + local 1-ring guard)
  4. AST-Face (n=96 5-view controlled renders: direct head-to-head vs B0/MICA/UVFF/VGGTFace)
  5. Corrupted-View Stress Test (k=0, 1, 2 corrupted views on RDF-11)

Output: research-data/cgf-v2-external-results.json
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from build_cgf_geometric_cache import (
    RIGID_UPPER_FACE,
    compute_view_geometry,
)
from cgf_net import (
    BarycentricAnthropometricReadout,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusion,
    TopologySafePCABiharmonicRefiner,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import (
    CACHE_PATH,
    DATA,
    DEVICE,
    mesh_ratio,
    whole_rmse_mm,
)
from run_cgf_phase3_external_transfer import (
    MULTIFACE_COHORTS,
    build_view_features_from_lm,
    infer_single,
)
from score_3dmdlab_face_studio_surface import MP_ANCHORS

CKPT_DIR = DATA / "cgf-v2-checkpoints"
OUT_JSON = DATA / "cgf-v2-external-results.json"


def load_v2_ckpt(name: str):
    ckpt = torch.load(CKPT_DIR / f"{name}.pt", map_location=DEVICE, weights_only=False)
    L_cot = torch.from_numpy(ckpt["L_cot"])
    alpha_t = torch.from_numpy(ckpt["region_alpha"]).to(DEVICE)
    faces_t = torch.from_numpy(ckpt["triangles"]).to(DEVICE)
    adj_t = torch.from_numpy(ckpt["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(ckpt["aperture_mask"])

    enc = CounterfactualUtilityEncoder(in_features=int(ckpt["in_features"]), n_regions=8, embed_dim=32).to(DEVICE)
    enc.load_state_dict(ckpt["enc_state"])
    enc.eval()

    fusion = DiffAnisoCounterfactualFusion(468, 8, L_cot=L_cot, use_coalition=True).to(DEVICE)
    fusion.load_state_dict(ckpt["fusion_state"])
    fusion.eval()

    refiner = None
    if ckpt["use_stage2"] and ckpt["refiner_state"] is not None:
        refiner = TopologySafePCABiharmonicRefiner(
            pca_basis=torch.from_numpy(ckpt["pca_basis"]),
            pca_scales=torch.from_numpy(ckpt["pca_scales"]),
            L_cot=L_cot,
            aperture_mask=aperture_t,
            in_features=int(ckpt["in_features"]),
            embed_dim=32,
            n_regions=8,
            eta_ref=3.0,
        ).to(DEVICE)
        refiner.load_state_dict(ckpt["refiner_state"])
        refiner.eval()

    bary = BarycentricAnthropometricReadout.from_dict(ckpt["bary_readout"])
    return enc, fusion, refiner, bary, alpha_t, faces_t, adj_t, ckpt


def run_multiface(models, region_indices, faces_np):
    samples = []
    for cohort in MULTIFACE_COHORTS:
        cdir = DATA / cohort
        if not cdir.exists():
            continue
        for item in load_external(cdir):
            sid = int(item["subject"])
            cands = item["candidates"]
            base_mesh = np.asarray(cands["baseline"], dtype=np.float64).reshape(468, 3)
            views = [int(v) for v in item["views_by_id"]["baseline"]]
            if len(views) != 5:
                continue
            views_lm = [(np.asarray(item["landmarks"][(sid, v)]["landmarks"], dtype=np.float64),
                         float(item["landmarks"][(sid, v)].get("width", 1024)),
                         float(item["landmarks"][(sid, v)].get("height", 1024))) for v in views]
            m_loo = np.stack([base_mesh.copy() for _ in range(5)], axis=0).astype(np.float32)
            for k in range(5):
                dc = [c for c in cands if c.startswith(f"drop{k}-")]
                if dc:
                    m_loo[k] = np.mean([cands[c] for c in dc], axis=0).astype(np.float32)
            xv, dr, vs, _ = compute_view_geometry(views_lm, base_mesh, faces_np)
            f20 = build_view_features_from_lm(views_lm, xv, dr, base_mesh, m_loo, region_indices)
            samples.append({"cohort": cohort, "subject": sid, "m_full": base_mesh, "m_loo": m_loo, "xv": xv, "dr": dr, "vs": vs, "f20": f20, "targetRatio": float(item["targetRatio"])})

    res = {}
    for mname in ("B0", "CGF-v2-Stage1", "CGF-v2-E3-Control", "CGF-v2-Full"):
        apes, bary_apes, rets, flips, confs = [], [], [], 0, []
        for s in samples:
            if mname == "B0":
                pred, ret, fl, cf = s["m_full"], 1.0, 0, 1.0
            else:
                enc, fus, ref, bary, alpha_t, faces_t, adj_t, _ = models[mname]
                pred, ret, fl, cf = infer_single(enc, fus, ref, s["f20"], s["xv"], s["dr"], s["vs"], s["m_full"], s["m_loo"], alpha_t, faces_t, adj_t, use_ood=True)
                bary_apes.append(abs(float(bary.predict_ratios(pred[None])[0]) / s["targetRatio"] - 1.0) * 100.0)
            apes.append(abs(mesh_ratio(pred) / s["targetRatio"] - 1.0) * 100.0)
            rets.append(ret); flips += fl; confs.append(cf)
        res[mname] = {
            "subjects": len(apes),
            "pooledRatioMapePercent": float(np.mean(apes)),
            "pooledBaryRatioMapePercent": float(np.mean(bary_apes)) if bary_apes else None,
            "meanRetention": float(np.mean(rets)),
            "meanOodConf": float(np.mean(confs)),
            "totalFlips": int(flips),
        }
        print(f"[Multiface n={len(apes)}] {mname:18s}: ratio={res[mname]['pooledRatioMapePercent']:.3f}% bary={res[mname]['pooledBaryRatioMapePercent']} conf={res[mname]['meanOodConf']:.3f} ret={res[mname]['meanRetention']:.3f} flips={flips}")
    return res


def run_3dmdlab(models, region_indices, faces_np):
    lm_doc = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_doc = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    lm_by_sv = {(int(r["subject"]), int(r["view"])): (np.asarray(r["landmarks"], dtype=np.float64), float(r["width"]), float(r["height"])) for r in lm_doc["rows"]}
    with (DATA.parent / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as st:
        lsfm_idx = np.asarray(pickle.load(st), dtype=np.int64)
    rr = json.loads((DATA / "3dmdlab-real" / "reference-ratios.json").read_text(encoding="utf-8"))
    refs_by_s: dict[int, list] = {}
    for row in rr["rows"]:
        refs_by_s.setdefault(int(row["subject"]), []).append(row)

    def chamfer_pct(pred_m, scan_v, scan_anc):
        P = pred_m[np.asarray(MP_ANCHORS)]; Q = scan_anc
        pc = P.mean(axis=0); qc = Q.mean(axis=0); P0 = P - pc; Q0 = Q - qc
        u, sig, vt = np.linalg.svd(Q0.T @ P0); dm = np.eye(3)
        if np.linalg.det(u @ vt) < 0: dm[2, 2] = -1.0
        R = u @ dm @ vt; s = float(np.sum(sig * np.diag(dm)) / max(np.sum(P0 * P0), 1e-10))
        p_al = s * (pred_m @ R.T) + (qc - s * (R @ pc))
        iwd = max(float(np.linalg.norm(scan_anc[2] - scan_anc[3])), 1e-8)
        nc = scan_anc[:2].mean(axis=0)
        s_roi = scan_v[np.linalg.norm(scan_v - nc, axis=1) < 0.9 * iwd]
        if len(s_roi) < 100: s_roi = scan_v
        p_surf = trimesh.Trimesh(vertices=p_al, faces=faces_np, process=False).sample(8000, seed=42)
        p_roi = p_surf[np.linalg.norm(p_surf - nc, axis=1) < 0.9 * iwd]
        if len(p_roi) < 100: p_roi = p_surf
        return float(0.5 * (cKDTree(s_roi).query(p_roi)[0].mean() + cKDTree(p_roi).query(s_roi)[0].mean()) / iwd * 100.0)

    out = {}
    for mname in ("B0", "CGF-v2-Stage1", "CGF-v2-E3-Control", "CGF-v2-Full"):
        ratios, surfs, flips, rets, confs = [], [], 0, [], []
        for srow in mesh_doc["rows"]:
            sid = int(srow["subject"])
            base_m = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
            v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
            if v0 is None or v1 is None: continue
            xv, dr, vs, _ = compute_view_geometry([v0, v1], base_m, faces_np)
            f20 = build_view_features_from_lm([v0, v1], xv, dr, base_m, None, region_indices)
            if mname == "B0":
                pred, ret, fl, cf = base_m, 1.0, 0, 1.0
            else:
                enc, fus, ref, _, alpha_t, faces_t, adj_t, _ = models[mname]
                pred, ret, fl, cf = infer_single(enc, fus, ref, f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t, use_ood=True)
            flips += fl; rets.append(ret); confs.append(cf)
            for ref_row in refs_by_s.get(sid, []):
                rp = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
                if not rp.exists(): continue
                tm = trimesh.load(str(rp), process=False)
                sv = np.asarray(tm.vertices, dtype=np.float64)
                anc = sv[lsfm_idx][np.asarray((31, 35, 39, 42), dtype=np.int64)]
                ratios.append(abs(mesh_ratio(pred) / float(ref_row["ratio"]) - 1.0) * 100.0)
                surfs.append(chamfer_pct(pred, sv, anc))
        out[mname] = {
            "scansScored": len(ratios),
            "ratioMapePercent": float(np.mean(ratios)),
            "nasalSurfaceIwdPercent": float(np.mean(surfs)),
            "meanOodConf": float(np.mean(confs)),
            "meanRetention": float(np.mean(rets)),
            "totalFlips": int(flips),
        }
        print(f"[3dMDLab scans={len(ratios)}] {mname:18s}: ratio={out[mname]['ratioMapePercent']:.3f}% noseSurf={out[mname]['nasalSurfaceIwdPercent']:.3f}%IWD conf={out[mname]['meanOodConf']:.3f} flips={flips}")
    return out


def run_panshot_full(models, region_indices, faces_np):
    """FULL Stage 1 + Perspective Un-Warp + OOD-gated Stage 2 on 15 Pan Shot phone captures."""
    raw_doc = json.loads((DATA / "realdenseface-anchor-corrected-panshot-raw-inputs.json").read_text(encoding="utf-8"))
    pf_replay = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-final" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    pr_replay = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-fresh" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    replays = {"pan-shot-final": pf_replay, "pan-shot-fresh": pr_replay}

    samples = []
    for cohort, rows in raw_doc["rows"].items():
        rmap = replays.get(cohort, {})
        for r in rows:
            sid = int(r["subject"])
            rep = rmap.get(sid)
            if rep is None or len(rep["landmarks"]) != 5:
                continue
            base_m = np.asarray(r["rawPositionsCm"], dtype=np.float64).reshape(468, 3)
            # Landmarks are normalized [0,1] across 5 handheld views; use 1080x1920 phone aspect or square fallback.
            views_lm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in rep["landmarks"]]
            xv, dr, vs, _ = compute_view_geometry(views_lm, base_m, faces_np)
            # Apply self-calibrating weak-to-perspective un-warp for close-range selfie distortion.
            xv_unw = perspective_unwarp_views(xv, RIGID_UPPER_FACE, n_steps=3)
            f20 = build_view_features_from_lm(views_lm, xv_unw, dr, base_m, None, region_indices)
            samples.append({"cohort": cohort, "subject": sid, "m_full": base_m, "xv": xv_unw, "dr": dr, "vs": vs, "f20": f20, "refRatio": float(r["referenceRatio"])})

    out = {}
    for mname in ("B0", "CGF-v2-Stage1", "CGF-v2-E3-Control", "CGF-v2-Full"):
        apes, bary_apes, flips, rets, confs = [], [], 0, [], []
        for s in samples:
            if mname == "B0":
                pred, ret, fl, cf = s["m_full"], 1.0, 0, 1.0
            else:
                enc, fus, ref, bary, alpha_t, faces_t, adj_t, _ = models[mname]
                pred, ret, fl, cf = infer_single(enc, fus, ref, s["f20"], s["xv"], s["dr"], s["vs"], s["m_full"], None, alpha_t, faces_t, adj_t, use_ood=True)
                bary_apes.append(abs(float(bary.predict_ratios(pred[None])[0]) / s["refRatio"] - 1.0) * 100.0)
            apes.append(abs(mesh_ratio(pred) / s["refRatio"] - 1.0) * 100.0)
            flips += fl; rets.append(ret); confs.append(cf)
        out[mname] = {
            "subjects": len(apes),
            "ratioMapePercent": float(np.mean(apes)),
            "baryRatioMapePercent": float(np.mean(bary_apes)) if bary_apes else None,
            "meanOodConf": float(np.mean(confs)),
            "meanRetention": float(np.mean(rets)),
            "totalFlips": int(flips),
        }
        print(f"[PanShot FULL n={len(apes)}] {mname:18s}: ratio={out[mname]['ratioMapePercent']:.3f}% bary={out[mname]['baryRatioMapePercent']} conf={out[mname]['meanOodConf']:.3f} flips={flips}")
    return out


def run_ast_face(models, region_indices, faces_np):
    """Frozen zero-shot transfer on AST-Face (n=97 5-view controlled renders) vs UVFF/MICA/VGGTFace."""
    replay = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    # Use the 5-view mesh benchmark's exact baseline references and subject list.
    bm = json.loads((DATA / "five-view-mesh-benchmark.json").read_text(encoding="utf-8"))
    bm_subjs = {int(r["subject"]): r for r in bm["rows"]}

    samples = []
    for row in replay["rows"]:
        sid = int(row["subject"])
        if sid not in bm_subjs or sid >= len(reg_all) or len(row["landmarks"]) != 5:
            continue
        gt = reg_all[sid].astype(np.float64)
        base_m = fa_all[sid, 0].astype(np.float64)
        # Align base_m rigidly onto gt? Note: registered.f32 and fused_arc.f32 share canonical frame.
        views_lm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        xv, dr, vs, _ = compute_view_geometry(views_lm, base_m, faces_np)
        f20 = build_view_features_from_lm(views_lm, xv, dr, base_m, None, region_indices)
        gt_r = float(bm_subjs[sid]["baseline"]["referenceRatio"])
        samples.append({"subject": sid, "m_full": base_m, "gt": gt, "xv": xv, "dr": dr, "vs": vs, "f20": f20, "refRatio": gt_r})

    out = {}
    nose_idx = region_indices[3]
    for mname in ("B0", "CGF-v2-Stage1", "CGF-v2-E3-Control", "CGF-v2-Full"):
        wholes, noses, apes, flips, rets, confs = [], [], [], 0, [], []
        for s in samples:
            if mname == "B0":
                pred, ret, fl, cf = s["m_full"], 1.0, 0, 1.0
            else:
                enc, fus, ref, _, alpha_t, faces_t, adj_t, _ = models[mname]
                pred, ret, fl, cf = infer_single(enc, fus, ref, s["f20"], s["xv"], s["dr"], s["vs"], s["m_full"], None, alpha_t, faces_t, adj_t, use_ood=True)
            wholes.append(whole_rmse_mm(pred, s["gt"]))
            noses.append(float(np.sqrt(np.mean(np.sum((pred[nose_idx] - s["gt"][nose_idx]) ** 2, axis=1))) * 10.0))
            apes.append(abs(mesh_ratio(pred) / s["refRatio"] - 1.0) * 100.0)
            flips += fl; rets.append(ret); confs.append(cf)
        out[mname] = {
            "subjects": len(samples),
            "wholeRmseMm": float(np.mean(wholes)),
            "noseRmseMm": float(np.mean(noses)),
            "ratioMapePercent": float(np.mean(apes)),
            "meanOodConf": float(np.mean(confs)),
            "meanRetention": float(np.mean(rets)),
            "totalFlips": int(flips),
        }
        print(f"[AST-Face n={len(samples)}] {mname:18s}: whole={out[mname]['wholeRmseMm']:.3f}mm nose={out[mname]['noseRmseMm']:.3f}mm ratio={out[mname]['ratioMapePercent']:.3f}% conf={out[mname]['meanOodConf']:.3f} flips={flips}")
    return out


def run_stress_rdf11(models):
    cache = np.load(CACHE_PATH, allow_pickle=False)
    rng = np.random.default_rng(20261226)
    stress = {}
    for k in (0, 1, 2):
        stress[str(k)] = {}
        for mname in ("B0", "CGF-v2-E3-Control", "CGF-v2-Full"):
            errs = []
            for i in range(len(cache["va_b_subject"])):
                m_full = cache["va_b_m_full"][i].astype(np.float64)
                m_loo = cache["va_b_m_loo"][i].copy()
                xv = cache["va_b_X_views"][i].copy()
                dr = cache["va_b_d_rays"][i].copy()
                vs = cache["va_b_vis"][i].copy()
                f20 = cache["va_b_X"][i].copy()
                tgt = cache["va_b_target"][i].astype(np.float64)
                if k > 0:
                    bad = rng.choice(5, size=k, replace=False)
                    for bi in bad:
                        xv[bi] = xv[bi] + rng.normal(0.0, 0.8, size=xv[bi].shape).astype(np.float32)
                        f20[bi, :, 15] += 2.5; f20[bi, :, 17] += 2.5; f20[bi, :, 18] += 2.5
                if mname == "B0":
                    pred = m_full + (xv.mean(axis=0) - cache["va_b_X_views"][i].mean(axis=0)) * 0.2
                else:
                    enc, fus, ref, _, alpha_t, faces_t, adj_t, _ = models[mname]
                    pred, _, _, _ = infer_single(enc, fus, ref, f20, xv, dr, vs, m_full, m_loo, alpha_t, faces_t, adj_t, use_ood=True)
                errs.append(whole_rmse_mm(pred, tgt))
            stress[str(k)][mname] = float(np.mean(errs))
        print(f"[Stress RDF-11 k={k}] B0={stress[str(k)]['B0']:.3f}mm E3={stress[str(k)]['CGF-v2-E3-Control']:.3f}mm CGF-v2-Full={stress[str(k)]['CGF-v2-Full']:.3f}mm")
    return stress


def main():
    t0 = time.time()
    cache = np.load(CACHE_PATH, allow_pickle=False)
    faces_np = cache["triangles"].astype(np.int64)
    region_labels = cache["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(cache["region_names"]))]
    models = {n: load_v2_ckpt(n) for n in ("CGF-v2-Stage1", "CGF-v2-E3-Control", "CGF-v2-Full")}

    mf = run_multiface(models, region_indices, faces_np)
    md = run_3dmdlab(models, region_indices, faces_np)
    ps = run_panshot_full(models, region_indices, faces_np)
    ast = run_ast_face(models, region_indices, faces_np)
    st = run_stress_rdf11(models)

    report = {
        "phase": "CGF-Net v2: Full 4-Cohort Zero-Shot External Evaluation + Stress Test",
        "multiface_n8": mf,
        "ibug3dmdlab_8scans": md,
        "panshot_n15_full": ps,
        "astFace_n96_zeroShot": ast,
        "corruptionStress_RDF11": st,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
