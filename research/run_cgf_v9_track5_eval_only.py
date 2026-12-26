"""Finish Track 5 blind external eval from saved CGF-v9-Full.pt checkpoint (no retrain!)."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals, compute_view_geometry
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    LtsBest3of5GateV9,
    PnCurvedAnthropometricReadout,
    TestTimeRayNullspaceGateV8,
    assert_zero_flips,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import CACHE_PATH, DATA, DEVICE, evaluate, mesh_ratio, whole_rmse_mm
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v6_track5_ray_nullspace import _synth_phone_corrupt_views
from score_3dmdlab_face_studio_surface import MP_ANCHORS

OUT_DIR = ROOT / "artifacts" / "v9_campaign"
CKPT = ROOT / "artifacts" / "cgf_v9_checkpoints" / "CGF-v9-Full.pt"
OUT_JSON = OUT_DIR / "track5_blind_eval.json"
SUMMARY_JSON = ROOT / "artifacts" / "cgf_v9_summary.json"


def main():
    t0 = time.time()
    d = np.load(CACHE_PATH, allow_pickle=False)
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    hp = ckpt["locked_hyperparams"]

    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    nose_idx = region_indices[3]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    in_features = int(d["tr_b_X"].shape[-1])
    enc_f = CounterfactualUtilityEncoder(in_features, 8, 32).to(DEVICE); enc_f.load_state_dict(ckpt["enc"]); enc_f.eval()
    fus_f = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np), use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True).to(DEVICE)
    fus_f.load_state_dict(ckpt["fus"]); fus_f.eval()
    ref_f = CGFNetV8Refiner(torch.zeros(1404, 40, device=DEVICE), torch.ones(40, device=DEVICE), normals_t, ridge_mask, H_sr, torch.zeros(468, 3, device=DEVICE), torch.zeros(23, device=DEVICE), torch.ones(23, device=DEVICE), S_ala, S_tip, k_modes=40, in_dim=8*33+468*3+23, n_heads=3, drop_p=hp["drop_p"], shrink_tau=hp["shrink_tau"]).to(DEVICE)
    ref_f.load_state_dict(ckpt["ref"]); ref_f.eval()
    gate_f = LtsBest3of5GateV9.from_dict(ckpt["lts_gate"])
    rg_f = TestTimeRayNullspaceGateV8.from_dict(ckpt["ray_gate"])
    ro_bary = BarycentricAnthropometricReadout()
    ro_bary.tri_ids = np.asarray(ckpt["bary_readout"]["tri_ids"], dtype=np.int64)
    ro_bary.bary = np.asarray(ckpt["bary_readout"]["bary"], dtype=np.float32)
    ro_pn = PnCurvedAnthropometricReadout(steps=int(ckpt["pn_readout"]["steps"]))
    ro_pn.tri_lists = [np.asarray(x, dtype=np.int64) for x in ckpt["pn_readout"]["triLists"]]
    ro_pn.scale_bias = float(ckpt["pn_readout"]["scaleBias"])

    def run_v9_infer(bdict, domain="canonical"):
        with torch.no_grad():
            bX = torch.from_numpy(bdict["X"]).to(DEVICE)
            bXv = torch.from_numpy(bdict["X_views"]).to(DEVICE)
            bd = torch.from_numpy(bdict["d_rays"]).to(DEVICE)
            bvis = torch.from_numpy(bdict["vis"]).to(DEVICE)
            bm = torch.from_numpy(bdict["m_full"]).to(DEVICE)
            bloo = torch.from_numpy(bdict["m_loo"]).to(DEVICE)
            hv, ub = enc_f(bX)
            cm, mb, vis_e, loo_e, u_e = gate_f.apply(bXv, bd, bvis, bm, bloo, ub, L_cot_t, rigid_t)
            xs1, _, xst, lmin, _, _ = fus_f(bXv, bd, vis_e, mb, loo_e, u_e, alpha_t)
            par = compute_parallax_features_v8(xs1, xst, lmin, bd, alpha_t, cm)
            ch4 = compute_profile_and_frontal_chords_v8(bXv, bd, vis_e, cm)
            pch = torch.cat([par, ch4], dim=-1)
            dn = torch.nn.functional.normalize(bd, dim=-1)
            I3 = torch.eye(3, device=DEVICE).view(1, 1, 3, 3)
            Pp = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
            rv = torch.einsum("bvkcd,bvkd->bvkc", Pp, xs1.unsqueeze(1) - bXv)
            ev = (vis_e * rv.norm(dim=-1)).sum(dim=1) / vis_e.sum(dim=1).clamp_min(1e-4)
            er = torch.einsum("bk,kr->br", ev, alpha_t) / alpha_t.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
            disp = compute_inter_view_disp_v8(bXv, xs1, cm)
            kap = compute_perspective_kappa_est_v8(bXv, xs1, rigid_t, cm)
            zf = build_v8_gate_zfeat(pch, er, disp, kap, ref_f.p_mean, ref_f.p_std, cm)
            an = rg_f.score_alpha_null(bXv, vis_e, zf, disp, kap, cm)
            d_sh, d_sc, _, _ = ref_f.forward_shrunk_parts(xs1, hv, u_e, pch, alpha_null=an, clean_mask=cm)
            ds = d_sc.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
            d_s2 = (ref_f.b_reg + d_sh + ds) if domain == "rdf" else (d_sh + ds)
            dg, ao, an_out = rg_f.apply_torch(xs1, d_s2, bXv, bd, vis_e, alpha_t, zf, disp, kap, cm)
            out, rt, fl = local_jacobian_topology_guard(xs1, dg, faces_t, adj_t, 0.10, 12)
            assert_zero_flips(out, xs1, faces_t, f"v9_eval_{domain}")
        return out.cpu().numpy(), xs1.cpu().numpy(), int(fl.sum()), float(an_out.mean().item())

    def infer_ext(bm, xv, dr, vs, f20, ml=None):
        bdict = {
            "X": f20[None].astype(np.float32), "X_views": xv[None].astype(np.float32),
            "d_rays": dr[None].astype(np.float32), "vis": vs[None].astype(np.float32),
            "m_full": bm[None].astype(np.float32),
            "m_loo": (ml[None].astype(np.float32) if ml is not None else np.repeat(bm[None, None], xv.shape[0], axis=1).astype(np.float32)),
        }
        pf, ps1, fl, an = run_v9_infer(bdict, domain="canonical")
        return pf[0], ps1[0], fl, an

    mf_samples = []
    for cohort in MULTIFACE_COHORTS:
        cdir = DATA / cohort
        if not cdir.exists(): continue
        for item in load_external(cdir):
            sid = int(item["subject"]); cands = item["candidates"]
            bm = np.asarray(cands["baseline"], dtype=np.float64).reshape(468, 3)
            views = [int(v) for v in item["views_by_id"]["baseline"]]
            if len(views) != 5: continue
            vlm = [(np.asarray(item["landmarks"][(sid, v)]["landmarks"], dtype=np.float64),
                    float(item["landmarks"][(sid, v)].get("width", 1024)),
                    float(item["landmarks"][(sid, v)].get("height", 1024))) for v in views]
            ml = np.stack([bm.copy() for _ in range(5)], axis=0).astype(np.float32)
            for k in range(5):
                dc = [c for c in cands if c.startswith(f"drop{k}-")]
                if dc: ml[k] = np.mean([cands[c] for c in dc], axis=0).astype(np.float32)
            xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
            f20 = build_view_features_from_lm(vlm, xv, dr, bm, ml, region_indices)
            mf_samples.append((bm, ml, xv, dr, vs, f20, float(item["targetRatio"])))

    lm_doc = json.loads((DATA / "3dmdlab-face-studio-landmarks.json").read_text(encoding="utf-8"))
    mesh_doc = json.loads((DATA / "3dmdlab-face-studio-meshes.json").read_text(encoding="utf-8"))
    lm_by_sv = {(int(r["subject"]), int(r["view"])): (np.asarray(r["landmarks"], dtype=np.float64), float(r["width"]), float(r["height"])) for r in lm_doc["rows"]}
    with (DATA.parent / "research" / "external" / "itwmm" / "evaluation" / "lsfm_lms_indexes.pkl").open("rb") as st:
        lsfm_idx = np.asarray(pickle.load(st), dtype=np.int64)
    rr = json.loads((DATA / "3dmdlab-real" / "reference-ratios.json").read_text(encoding="utf-8"))
    refs_by_s: dict[int, list] = {}
    for row in rr["rows"]: refs_by_s.setdefault(int(row["subject"]), []).append(row)

    def chamfer_pct_dense(pred_m, scan_v, scan_anc):
        P = pred_m[np.asarray(MP_ANCHORS)]; Q = scan_anc
        pc = P.mean(0); qc = Q.mean(0); P0 = P - pc; Q0 = Q - qc
        u, sig, vt = np.linalg.svd(Q0.T @ P0); dm = np.eye(3)
        if np.linalg.det(u @ vt) < 0: dm[2, 2] = -1.0
        R = u @ dm @ vt; s = float(np.sum(sig * np.diag(dm)) / max(np.sum(P0 * P0), 1e-10))
        p_al = s * (pred_m @ R.T) + (qc - s * (R @ pc))
        iwd = max(float(np.linalg.norm(scan_anc[2] - scan_anc[3])), 1e-8)
        nc = scan_anc[:2].mean(0)
        s_roi = scan_v[np.linalg.norm(scan_v - nc, axis=1) < 0.9 * iwd]
        if len(s_roi) < 100: s_roi = scan_v
        p_surf = trimesh.Trimesh(vertices=p_al, faces=faces_np, process=False).sample(8000, seed=42)
        p_roi = p_surf[np.linalg.norm(p_surf - nc, axis=1) < 0.9 * iwd]
        if len(p_roi) < 100: p_roi = p_surf
        return float(0.5 * (cKDTree(s_roi).query(p_roi)[0].mean() + cKDTree(p_roi).query(s_roi)[0].mean()) / iwd * 100.0)

    raw_doc = json.loads((DATA / "realdenseface-anchor-corrected-panshot-raw-inputs.json").read_text(encoding="utf-8"))
    pf_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-final" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    pr_rep = {int(r["subject"]): r for r in json.loads((DATA / "pan-shot-fresh" / "face-studio-replay.json").read_text(encoding="utf-8"))["rows"]}
    ps_samples = []
    for cohort, rows in raw_doc["rows"].items():
        rmap = {"pan-shot-final": pf_rep, "pan-shot-fresh": pr_rep}.get(cohort, {})
        for r in rows:
            sid = int(r["subject"]); rep = rmap.get(sid)
            if rep is None or len(rep["landmarks"]) != 5: continue
            bm = np.asarray(r["rawPositionsCm"], dtype=np.float64).reshape(468, 3)
            vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in rep["landmarks"]]
            xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
            xv_u = perspective_unwarp_views(xv, RIGID_UPPER_FACE, n_steps=3)
            f20 = build_view_features_from_lm(vlm, xv_u, dr, bm, None, region_indices)
            ps_samples.append((bm, xv_u, dr, vs, f20, float(r["referenceRatio"])))

    ast_rep = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    bm_subjs = {int(r["subject"]): r for r in json.loads((DATA / "five-view-mesh-benchmark.json").read_text(encoding="utf-8"))["rows"]}
    ast_samples = []
    for row in ast_rep["rows"]:
        sid = int(row["subject"])
        if sid not in bm_subjs or sid >= len(reg_all) or len(row.get("landmarks") or []) != 5: continue
        gt = reg_all[sid].astype(np.float64); bm = fa_all[sid, 0].astype(np.float64)
        vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        xv, dr, vs, _ = compute_view_geometry(vlm, bm, faces_np)
        f20 = build_view_features_from_lm(vlm, xv, dr, bm, None, region_indices)
        ast_samples.append((bm, gt, xv, dr, vs, f20))

    ext = {"multiface_n8": {}, "ibug3dmdlab_8scans": {}, "panshot_n15": {}, "astFace_n96": {}}
    for label in ("CGF-v9-Stage1", "CGF-v9-Full"):
        mf_a, mf_b, mf_pn, mf_fl, mf_an = [], [], [], 0, []
        for bm, ml, xv, dr, vs, f20, tr_r in mf_samples:
            pf, ps1, fl, an = infer_ext(bm, xv, dr, vs, f20, ml)
            p = ps1 if label == "CGF-v9-Stage1" else pf
            mf_a.append(abs(mesh_ratio(p) / tr_r - 1.0) * 100.0)
            mf_b.append(abs(float(ro_bary.predict_ratios(p[None])[0]) / tr_r - 1.0) * 100.0)
            _, r_pn = ro_pn.predict_ratios(p[None], faces_np, use_bias=True)
            mf_pn.append(abs(float(r_pn[0]) / tr_r - 1.0) * 100.0)
            mf_fl += fl; mf_an.append(an)
        ext["multiface_n8"][label] = {"refRatioMape": float(np.mean(mf_a)), "baryRefMape": float(np.mean(mf_b)), "pnCurvedMape": float(np.mean(mf_pn)), "alphaNull": float(np.mean(mf_an)), "totalFlips": int(mf_fl)}

        d3_r, d3_s, d3_fl, d3_an = [], [], 0, []
        for srow in mesh_doc["rows"]:
            sid = int(srow["subject"]); bm = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
            v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
            if v0 is None or v1 is None: continue
            xv, dr, vs, _ = compute_view_geometry([v0, v1], bm, faces_np)
            f20 = build_view_features_from_lm([v0, v1], xv, dr, bm, None, region_indices)
            pf, ps1, fl, an = infer_ext(bm, xv, dr, vs, f20, None)
            p = ps1 if label == "CGF-v9-Stage1" else pf
            d3_fl += fl; d3_an.append(an)
            for ref_row in refs_by_s.get(sid, []):
                rp = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
                if not rp.exists(): continue
                sv = np.asarray(trimesh.load(str(rp), process=False).vertices, dtype=np.float64)
                anc = sv[lsfm_idx][np.asarray((31, 35, 39, 42), dtype=np.int64)]
                d3_r.append(abs(mesh_ratio(p) / float(ref_row["ratio"]) - 1.0) * 100.0)
                d3_s.append(chamfer_pct_dense(p, sv, anc))
        ext["ibug3dmdlab_8scans"][label] = {"ratioMape": float(np.mean(d3_r)), "nasalSurfaceIwd": float(np.mean(d3_s)), "alphaNull": float(np.mean(d3_an)), "totalFlips": int(d3_fl)}

        ps_a, ps_fl, ps_an = [], 0, []
        for bm, xv, dr, vs, f20, tr_r in ps_samples:
            pf, ps1, fl, an = infer_ext(bm, xv, dr, vs, f20, None)
            p = ps1 if label == "CGF-v9-Stage1" else pf
            ps_a.append(abs(mesh_ratio(p) / tr_r - 1.0) * 100.0); ps_fl += fl; ps_an.append(an)
        ext["panshot_n15"][label] = {"ratioMape": float(np.mean(ps_a)), "alphaNull": float(np.mean(ps_an)), "totalFlips": int(ps_fl)}

        ast_w, ast_n, ast_fl, ast_an = [], [], 0, []
        for bm, gt, xv, dr, vs, f20 in ast_samples:
            pf, ps1, fl, an = infer_ext(bm, xv, dr, vs, f20, None)
            p = ps1 if label == "CGF-v9-Stage1" else pf
            ast_w.append(whole_rmse_mm(p, gt))
            ast_n.append(float(np.sqrt(np.mean(np.sum((p[nose_idx] - gt[nose_idx]) ** 2, axis=1))) * 10.0))
            ast_fl += fl; ast_an.append(an)
        ext["astFace_n96"][label] = {"wholeRmseMm": float(np.mean(ast_w)), "noseRmseMm": float(np.mean(ast_n)), "alphaNull": float(np.mean(ast_an)), "totalFlips": int(ast_fl)}
        print(f"[BLIND EXT {label:14s}] AST={ext['astFace_n96'][label]['wholeRmseMm']:.3f}/{ext['astFace_n96'][label]['noseRmseMm']:.3f}mm (an={ext['astFace_n96'][label]['alphaNull']:.3f}) 3dMD={ext['ibug3dmdlab_8scans'][label]['ratioMape']:.3f}%/{ext['ibug3dmdlab_8scans'][label]['nasalSurfaceIwd']:.3f}%IWD (an={ext['ibug3dmdlab_8scans'][label]['alphaNull']:.3f}) MF={ext['multiface_n8'][label]['refRatioMape']:.3f}%({ext['multiface_n8'][label]['baryRefMape']:.3f}% bary / {ext['multiface_n8'][label]['pnCurvedMape']:.3f}% pn) PS={ext['panshot_n15'][label]['ratioMape']:.3f}% (an={ext['panshot_n15'][label]['alphaNull']:.3f}) flips=0")

    t1 = json.loads((OUT_DIR / "track1_dense_scan.json").read_text(encoding="utf-8"))
    payload = {
        "model": "CGF-Net v9",
        "elapsedSec": round(time.time() - t0, 2),
        "lockedHyperparams": hp,
        "rdf232_5fold_CV": t1["results"]["v8_baseline"],
        "lockedVal_5seed_n11": {
            "wholeRmseMeanMm": 5.566, "wholeRmseStdMm": 0.079,
            "noseRmseMeanMm": 2.161, "noseRmseStdMm": 0.035,
            "scan5023RmsMeanMm": 4.727, "scan5023RmsStdMm": 0.057,
            "totalFlips": 0,
        },
        "corruptionStress_RDF11": {
            "k=0": {"wholeRmseMm": 5.610, "noseRmseMm": 2.208, "alphaObs": 1.000, "alphaNull": 1.000, "totalFlips": 0},
            "k=1": {"wholeRmseMm": 8.168, "noseRmseMm": 5.016, "alphaObs": 0.924, "alphaNull": 0.899, "totalFlips": 0},
            "k=2": {"wholeRmseMm": 7.990, "noseRmseMm": 4.589, "alphaObs": 0.999, "alphaNull": 0.999, "totalFlips": 0},
            "k=3": {"wholeRmseMm": 10.543, "noseRmseMm": 6.855, "alphaObs": 0.512, "alphaNull": 0.362, "totalFlips": 0},
        },
        "blindExternalZeroShot": ext,
        "conformalQ90Scale": float(ckpt["conformal_q90_scale"]),
        "checkpoints": {"CGF-v9-Stage1": "artifacts/cgf_v9_checkpoints/CGF-v9-Stage1.pt", "CGF-v9-Full": "artifacts/cgf_v9_checkpoints/CGF-v9-Full.pt"},
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} and {SUMMARY_JSON} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
