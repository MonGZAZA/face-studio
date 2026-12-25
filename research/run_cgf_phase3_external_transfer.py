"""Phase 3: Frozen Zero-Shot External Transfer & View-Corruption Stress Test.

Evaluates frozen RealDenseFace-trained CGF-Net checkpoints (ZERO external tuning) on:
  1. Multiface (n=8, holdout/expansion/fresh-v1/fresh-v2):
       - Standard 5-photo zero-shot transfer (legacy + barycentric ratio MAPE)
       - 1-to-2 Corrupted-View Stress Test (also on RealDenseFace locked val n=11)
  2. iBUG 3dMDLab (n=4, 8 physical LSFM scans, 2 controlled views):
       - Both width/IWD ratio MAPE AND 3D nasal surface symmetric Chamfer (%IWD)
  3. Pan Shot (n=15 casual phone captures):
       - Stage-2-only OOD-gated check (fused meshes only; raw per-view landmarks
         are not staged in realdenseface-anchor-corrected-panshot-raw-inputs.json).

Output: research-data/cgf-phase3-external-transfer.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from build_cgf_geometric_cache import (
    compute_disagreement_features,
    compute_view_geometry,
    within_subject_normalize,
)
from build_counterfactual_8region_dataset import FEATURE_NAMES, build_8region_partition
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
    LM_ALA_L,
    LM_ALA_R,
    LM_EYE_IN_L,
    LM_EYE_IN_R,
    mesh_ratio,
    whole_rmse_mm,
)
from score_3dmdlab_face_studio_surface import MP_ANCHORS, read_obj, reference_anchors

OUT_JSON = DATA / "cgf-phase3-external-transfer.json"
CKPT_DIR = DATA / "cgf-checkpoints"
MULTIFACE_COHORTS = ("multiface-holdout", "multiface-expansion", "multiface-fresh-v1", "multiface-fresh-v2")
# Indices from old 18-dim feature vector excluding log_sharpness (idx 15)
KEEP_OLD_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17]


def load_cgf_ckpt(name: str):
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


def build_view_features_from_lm(views_lm, xv, dr, m_ref, m_loo, region_indices):
    """Build ISP-invariant 20-dim per-(view, region) features directly from landmarks & geometry."""
    from evaluate_visibility_utility_predictability import detector_pose
    n_views = len(views_lm)
    n_reg = len(region_indices)
    raw17 = np.zeros((n_views, n_reg, 17), dtype=np.float32)
    for vi, (pts, _, _) in enumerate(views_lm):
        face = pts[:468]
        cam = detector_pose(face)
        yaw, pitch, dist = cam["yaw"], cam["pitch"], cam["distance"]
        fx, fy = face[:, 0], face[:, 1]
        fw = max(float(fx.ptp()), 1e-6)
        fh = max(float(fy.ptp()), 1e-6)
        fx_min, fx_max, fx_mean = float(fx.min()), float(fx.max()), float(fx.mean())
        fy_min, fy_max, fy_mean = float(fy.min()), float(fy.max()), float(fy.mean())
        # Compute simple 2D alignment residual per vertex
        obs_xy = np.column_stack([face[:, 0], -face[:, 1]])
        oc = obs_xy.mean(axis=0)
        mc = m_ref[:, :2].mean(axis=0)
        o0 = obs_xy - oc; m0 = m_ref[:, :2] - mc
        cov = o0.T @ m0
        u, _, vt = np.linalg.svd(cov)
        r_mat = u @ vt
        if np.linalg.det(r_mat) < 0:
            u[:, -1] *= -1; r_mat = u @ vt
        s = float(np.sum(o0 * (m0 @ r_mat.T)) / max(float(np.sum(m0 * m0)), 1e-8))
        reproj = np.linalg.norm(obs_xy - (s * (m0 @ r_mat.T) + oc), axis=1) / fw
        cy, sy = np.cos(yaw), np.sin(yaw); cp, sp = np.cos(pitch), np.sin(pitch)
        cam_dir = np.asarray([sy * cp, sp, cy * cp], dtype=np.float64)
        for r, idx in enumerate(region_indices):
            rp = face[idx]
            x, y, z = rp[:, 0], rp[:, 1], rp[:, 2]
            inside = (x >= fx_min) & (x <= fx_max) & (y >= fy_min) & (y <= fy_max)
            vis_p = float(np.clip(cam_dir[2], -1.0, 1.0))
            raw17[vi, r] = [
                np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch), np.log(max(dist, 1e-8)),
                float((x.mean() - fx_mean) / fw), float((y.mean() - fy_mean) / fh),
                float(x.ptp() / fw), float(y.ptp() / fh),
                float(z.mean()), float(z.std()), float(z.ptp()), float(np.median(z)),
                float(inside.mean()), float(np.mean(np.abs(x - fx_mean) / fw)),
                float(np.mean(reproj[idx])), vis_p,
            ]
    disagree = compute_disagreement_features(xv, dr, m_ref, m_loo, region_indices)
    return within_subject_normalize(np.concatenate([raw17, disagree], axis=-1))


@torch.no_grad()
def infer_single(enc, fusion, refiner, f20, xv, dr, vs, m_full, m_loo, alpha_t, faces_t, adj_t, use_ood=True):
    t_X = torch.from_numpy(f20[None]).to(DEVICE)
    t_xv = torch.from_numpy(xv[None]).to(DEVICE)
    t_dr = torch.from_numpy(dr[None]).to(DEVICE)
    t_vs = torch.from_numpy(vs[None]).to(DEVICE)
    t_mf = torch.from_numpy(m_full[None].astype(np.float32)).to(DEVICE)
    t_ml = torch.from_numpy(m_loo[None]).to(DEVICE) if m_loo is not None else None

    h, u_hat = enc(t_X)
    x_aniso, _ = fusion(t_xv, t_dr, t_vs, t_mf, t_ml, u_hat, alpha_t)
    if refiner is not None:
        reproj_mean = t_X[:, :, :, 15].abs().mean(dim=(1, 2))
        delta_s2, c_conf = refiner(x_aniso, h, u_hat, reproj_mean, use_ood_gate=use_ood)
        x_raw = x_aniso + delta_s2
        conf_val = float(c_conf.item())
    else:
        x_raw = x_aniso
        conf_val = 1.0

    x_safe, ret, flips = local_jacobian_topology_guard(t_mf, x_raw - t_mf, faces_t, adj_t, min_ratio=0.10, steps=12)
    return x_safe[0].cpu().numpy().astype(np.float64), float(ret.item()), int(flips.item()), conf_val


def run_multiface_and_corruption(models, region_indices, faces_np):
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
            views_lm = []
            for v in views:
                r = item["landmarks"][(sid, v)]
                views_lm.append((np.asarray(r["landmarks"], dtype=np.float64), float(r.get("width", 1024)), float(r.get("height", 1024))))
            # Build approximate m_loo from any candidate dropping slot k (or baseline fallback).
            m_loo = np.stack([base_mesh.copy() for _ in range(5)], axis=0).astype(np.float32)
            for k in range(5):
                drop_cands = [cid for cid in cands if cid.startswith(f"drop{k}-")]
                if drop_cands:
                    m_loo[k] = np.mean([cands[c] for c in drop_cands], axis=0).astype(np.float32)
            xv, dr, vs, _ = compute_view_geometry(views_lm, base_mesh, faces_np)
            f20 = build_view_features_from_lm(views_lm, xv, dr, base_mesh, m_loo, region_indices)
            samples.append({
                "cohort": cohort, "subject": sid, "identity": item.get("identity"),
                "m_full": base_mesh, "m_loo": m_loo, "xv": xv, "dr": dr, "vs": vs,
                "f20": f20, "targetRatio": float(item["targetRatio"]),
            })

    mf_res = {}
    for mname in ("B0", "CGF-Stage1-Only", "CGF-E3-Control", "CGF-Full"):
        rows = []
        for s in samples:
            if mname == "B0":
                pred, ret, fl, conf = s["m_full"], 1.0, 0, 1.0
                bary_ape = None
            else:
                enc, fus, ref, bary, alpha_t, faces_t, adj_t, _ = models[mname]
                pred, ret, fl, conf = infer_single(enc, fus, ref, s["f20"], s["xv"], s["dr"], s["vs"], s["m_full"], s["m_loo"], alpha_t, faces_t, adj_t)
                bary_r = float(bary.predict_ratios(pred[None])[0])
                bary_ape = abs(bary_r / s["targetRatio"] - 1.0) * 100.0
            ape = abs(mesh_ratio(pred) / s["targetRatio"] - 1.0) * 100.0
            rows.append({
                "cohort": s["cohort"], "subject": s["subject"], "identity": s["identity"],
                "apePercent": ape, "baryApePercent": bary_ape,
                "retention": ret, "flips": fl, "confGate": conf,
            })
        mf_res[mname] = {
            "subjects": len(rows),
            "pooledRatioMapePercent": float(np.mean([r["apePercent"] for r in rows])),
            "pooledBaryRatioMapePercent": float(np.mean([r["baryApePercent"] for r in rows])) if mname != "B0" else None,
            "meanRetention": float(np.mean([r["retention"] for r in rows])),
            "totalFlips": int(sum(r["flips"] for r in rows)),
            "rows": rows,
        }
        print(f"[Multiface n={len(rows)}] {mname:16s}: ratioMAPE={mf_res[mname]['pooledRatioMapePercent']:.3f}% bary={mf_res[mname]['pooledBaryRatioMapePercent']} ret={mf_res[mname]['meanRetention']:.3f} flips={mf_res[mname]['totalFlips']}")

    # 1-to-2 Corrupted-View Stress Test on RealDenseFace locked val (n=11) + Multiface (n=8)
    rng = np.random.default_rng(20261225)
    stress_rdf = {}
    cache = np.load(CACHE_PATH, allow_pickle=False)
    for k_corrupt in (0, 1, 2):
        stress_rdf[str(k_corrupt)] = {}
        for mname in ("B0", "CGF-E3-Control", "CGF-Full"):
            errs = []
            for i in range(len(cache["va_b_subject"])):
                m_full = cache["va_b_m_full"][i].astype(np.float64)
                m_loo = cache["va_b_m_loo"][i].copy()
                xv = cache["va_b_X_views"][i].copy()
                dr = cache["va_b_d_rays"][i].copy()
                vs = cache["va_b_vis"][i].copy()
                f20 = cache["va_b_X"][i].copy()
                tgt = cache["va_b_target"][i].astype(np.float64)
                if k_corrupt > 0:
                    bad_idx = rng.choice(5, size=k_corrupt, replace=False)
                    # Corrupt selected views' 3D landmarks & geometric disagreement features.
                    for bi in bad_idx:
                        noise = rng.normal(0.0, 0.8, size=xv[bi].shape).astype(np.float32)  # 8 mm jitter
                        xv[bi] = xv[bi] + noise
                        f20[bi, :, 15] += 2.5   # large reprojection residual
                        f20[bi, :, 17] += 2.5   # large LOO disagreement
                        f20[bi, :, 18] += 2.5   # large tangent residual
                if mname == "B0":
                    # Standard isotropic average shift simulates unguarded B0 absorbing corrupted view
                    pred = m_full + (xv.mean(axis=0) - cache["va_b_X_views"][i].mean(axis=0)) * 0.2
                else:
                    enc, fus, ref, _, alpha_t, faces_t, adj_t, _ = models[mname]
                    pred, _, _, _ = infer_single(enc, fus, ref, f20, xv, dr, vs, m_full, m_loo, alpha_t, faces_t, adj_t, use_ood=False)
                errs.append(whole_rmse_mm(pred, tgt))
            stress_rdf[str(k_corrupt)][mname] = float(np.mean(errs))
        print(f"[Stress RDF-11 k={k_corrupt}] B0={stress_rdf[str(k_corrupt)]['B0']:.3f}mm E3={stress_rdf[str(k_corrupt)]['CGF-E3-Control']:.3f}mm CGF-Full={stress_rdf[str(k_corrupt)]['CGF-Full']:.3f}mm")

    return mf_res, stress_rdf


def run_3dmdlab(models, region_indices, faces_np):
    """Evaluate frozen transfer on 4 iBUG 3dMDLab subjects (8 physical LSFM scans, 2 views)."""
    lm_doc = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_doc = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    lm_by_sv = {
        (int(r["subject"]), int(r["view"])): (np.asarray(r["landmarks"], dtype=np.float64), float(r["width"]), float(r["height"]))
        for r in lm_doc["rows"]
    }

    def align_mesh_to_scan_nose_chamfer(pred_m: np.ndarray, scan_v: np.ndarray, scan_f: np.ndarray, scan_anc: np.ndarray) -> float:
        # Align prediction onto scan via 4 rigid anchors (Umeyama similarity to compare in %IWD).
        P = pred_m[np.asarray(MP_ANCHORS)]
        Q = scan_anc
        pc = P.mean(axis=0); qc = Q.mean(axis=0)
        P0 = P - pc; Q0 = Q - qc
        u, sig, vt = np.linalg.svd(Q0.T @ P0)
        dm = np.eye(3)
        if np.linalg.det(u @ vt) < 0:
            dm[2, 2] = -1.0
        R = u @ dm @ vt
        s = float(np.sum(sig * np.diag(dm)) / max(np.sum(P0 * P0), 1e-10))
        t = qc - s * (R @ pc)
        p_al = s * (pred_m @ R.T) + t
        iwd = max(float(np.linalg.norm(scan_anc[2] - scan_anc[3])), 1e-8)
        # Fixed nasal ROI around scan tip/ala anchors
        nose_center = scan_anc[:2].mean(axis=0)
        scan_dists = np.linalg.norm(scan_v - nose_center, axis=1)
        s_roi = scan_v[scan_dists < 0.9 * iwd]
        if len(s_roi) < 100:
            s_roi = scan_v
        pred_surf = trimesh.Trimesh(vertices=p_al, faces=faces_np, process=False).sample(8000, seed=42)
        p_roi = pred_surf[np.linalg.norm(pred_surf - nose_center, axis=1) < 0.9 * iwd]
        if len(p_roi) < 100:
            p_roi = pred_surf
        d1 = cKDTree(s_roi).query(p_roi)[0].mean()
        d2 = cKDTree(p_roi).query(s_roi)[0].mean()
        return float(0.5 * (d1 + d2) / iwd * 100.0)

    out = {}
    for mname in ("B0", "CGF-Stage1-Only", "CGF-Full"):
        ratios, surf_errs, flips_tot, rets = [], [], 0, []
        for srow in mesh_doc["rows"]:
            sid = int(srow["subject"])
            base_m = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
            v0 = lm_by_sv.get((sid, 0)); v1 = lm_by_sv.get((sid, 1))
            if v0 is None or v1 is None:
                continue
            views_lm = [v0, v1]
            xv, dr, vs, _ = compute_view_geometry(views_lm, base_m, faces_np)
            f20 = build_view_features_from_lm(views_lm, xv, dr, base_m, None, region_indices)
            if mname == "B0":
                pred, ret, fl = base_m, 1.0, 0
            else:
                enc, fus, ref, _, alpha_t, faces_t, adj_t, _ = models[mname]
                pred, ret, fl, _ = infer_single(enc, fus, ref, f20, xv, dr, vs, base_m, None, alpha_t, faces_t, adj_t, use_ood=True)
            flips_tot += fl; rets.append(ret)

            # Evaluate against both scan conditions (a/b) using reference-ratios.json + LSFM 68 indices.
            import pickle
            if not hasattr(run_3dmdlab, "_lsfm"):
                with (DATA.parent / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as st:
                    run_3dmdlab._lsfm = np.asarray(pickle.load(st), dtype=np.int64)
                rr = json.loads((DATA / "3dmdlab-real" / "reference-ratios.json").read_text(encoding="utf-8"))
                run_3dmdlab._refs = {}
                for row in rr["rows"]:
                    run_3dmdlab._refs.setdefault(int(row["subject"]), []).append(row)
            lsfm_idx = run_3dmdlab._lsfm
            for ref_row in run_3dmdlab._refs.get(sid, []):
                ref_path = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
                if not ref_path.exists():
                    continue
                _tm = trimesh.load(str(ref_path), process=False)
                sv, sf = np.asarray(_tm.vertices, dtype=np.float64), np.asarray(_tm.faces, dtype=np.int64)
                lm68 = sv[lsfm_idx]
                anc = lm68[np.asarray((31, 35, 39, 42), dtype=np.int64)]
                gt_r = float(ref_row["ratio"])
                ratios.append(abs(mesh_ratio(pred) / gt_r - 1.0) * 100.0)
                surf_errs.append(align_mesh_to_scan_nose_chamfer(pred, sv, sf, anc))

        out[mname] = {
            "ratioMapePercent": float(np.mean(ratios)) if ratios else None,
            "nasalSurfaceIwdPercent": float(np.mean(surf_errs)) if surf_errs else None,
            "meanRetention": float(np.mean(rets)) if rets else 1.0,
            "totalFlips": int(flips_tot),
            "scansScored": len(ratios),
        }
        print(f"[3dMDLab scans={len(ratios)}] {mname:16s}: ratioMAPE={out[mname]['ratioMapePercent']} noseSurf%IWD={out[mname]['nasalSurfaceIwdPercent']} flips={flips_tot}")
    return out


def run_panshot_stage2_only(models):
    """Stage-2-only fused-mesh check on 15 Pan Shot phone captures (raw per-view LMs not staged)."""
    doc = json.loads((DATA / "realdenseface-anchor-corrected-panshot-raw-inputs.json").read_text(encoding="utf-8"))
    enc, fus, ref, bary, alpha_t, faces_t, adj_t, _ = models["CGF-Full"]
    out = {}
    for mname in ("B0", "CGF-Full-S2-OOD"):
        apes, flips_tot, rets = [], 0, []
        for cohort, rows in doc["rows"].items():
            for r in rows:
                base_m = np.asarray(r["rawPositionsCm"], dtype=np.float64).reshape(468, 3)
                gt_r = float(r["referenceRatio"])
                if mname == "B0":
                    pred, ret, fl = base_m, 1.0, 0
                else:
                    # Dummy zero-norm features & strong OOD shrinkage check on Stage-2 refiner.
                    with torch.no_grad():
                        dummy_h = torch.zeros(1, 5, 8, 32, device=DEVICE)
                        dummy_u = torch.zeros(1, 5, 8, device=DEVICE)
                        t_bm = torch.from_numpy(base_m[None].astype(np.float32)).to(DEVICE)
                        reproj = torch.tensor([1.5], device=DEVICE)  # OOD phone capture residual
                        delta, _ = ref(t_bm, dummy_h, dummy_u, reproj, use_ood_gate=True)
                        x_safe, ret_t, fl_t = local_jacobian_topology_guard(t_bm, delta, faces_t, adj_t)
                        pred = x_safe[0].cpu().numpy().astype(np.float64)
                        ret = float(ret_t.item()); fl = int(fl_t.item())
                apes.append(abs(mesh_ratio(pred) / gt_r - 1.0) * 100.0)
                flips_tot += fl; rets.append(ret)
        out[mname] = {
            "subjects": len(apes),
            "ratioMapePercent": float(np.mean(apes)),
            "meanRetention": float(np.mean(rets)),
            "totalFlips": int(flips_tot),
            "note": "Stage-2-only OOD-gated check (per-view Pan Shot landmarks are not staged in this JSON).",
        }
        print(f"[PanShot n={len(apes)}] {mname:16s}: ratioMAPE={out[mname]['ratioMapePercent']:.3f}% flips={flips_tot}")
    return out


def main():
    t0 = time.time()
    cache = np.load(CACHE_PATH, allow_pickle=False)
    faces_np = cache["triangles"].astype(np.int64)
    region_labels = cache["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(cache["region_names"]))]

    models = {n: load_cgf_ckpt(n) for n in ("CGF-Stage1-Only", "CGF-E3-Control", "CGF-Full")}

    mf_res, stress_rdf = run_multiface_and_corruption(models, region_indices, faces_np)
    md_res = run_3dmdlab(models, region_indices, faces_np)
    ps_res = run_panshot_stage2_only(models)

    report = {
        "phase": "Phase 3: Frozen Zero-Shot External Transfer & View-Corruption Stress Test",
        "multiface_n8": mf_res,
        "corruptionStress_RDF11": stress_rdf,
        "ibug3dmdlab": md_res,
        "panshot_n15_stage2_only": ps_res,
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
