"""Track 5 — LOCK & UNSEAL THE EXTERNAL VAULT for CGF-Net v9 (Single Blind Evaluation).

Locked CGF-Net v9 Champion (selected STRICTLY on RDF-232 Tracks 1–4, ZERO external peeking):
  - Stage 1: noIRLS + V-REx (lambda_vrex=1.0)
  - Outlier Gate: LtsBest3of5GateV9 (exact 40%-breakdown C(5,3)=10 core, clean_keep_q=0.996)
  - Stage 2: CGFNetV8Refiner (k_modes=40, drop_p=0.28, shrink_tau=0.05, AdamW lr=2.5e-3, wd=1e-2, 220 ep)
  - OOD Gate: TestTimeRayNullspaceGateV8 (calibrated strictly on inner RDF synthetic shifts)
  - Clinical Readout: PnCurvedAnthropometricReadout (Track 2 win, 0.000 mm surface cost)
  - Detached Calibrator: GcvRidgeClinicalCalibratorV8 (0.000 mm surface cost)

Evaluates ONCE across:
  - RDF-11 5-seed locked val + k in {0, 1, 2, 3} corruption stress + 5,023-vertex continuous scan distance
  - Blind external vault: AST-Face (n=96), 3dMDLab (8 scans), Multiface (n=8), Pan Shot (n=15)
Asserts exact 0 triangle flips everywhere.
"""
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
    GcvRidgeClinicalCalibratorV8,
    LtsBest3of5GateV9,
    PnCurvedAnthropometricReadout,
    TestTimeRayNullspaceGateV8,
    assert_zero_flips,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_craniofacial_stereo_observables_v8,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    generate_v8_synthetic_ood_env,
    load_rdf_5023_scans_in_model_cm,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
    train_stage1_v8_vrex,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import (
    CACHE_PATH,
    DATA,
    DEVICE,
    evaluate,
    mesh_ratio,
    whole_rmse_mm,
)
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v6_track5_ray_nullspace import _synth_phone_corrupt_views
from run_cgf_v9_track1_dense_scan import eval_5023_surface_mm, train_stage2_v9
from score_3dmdlab_face_studio_surface import MP_ANCHORS

OUT_DIR = ROOT / "artifacts" / "v9_campaign"
CKPT_DIR = ROOT / "artifacts" / "cgf_v9_checkpoints"
OUT_JSON = OUT_DIR / "track5_blind_eval.json"
SUMMARY_JSON = ROOT / "artifacts" / "cgf_v9_summary.json"
FINALIST_SEEDS = (20261226, 101, 202, 303, 404)
LOCKED_HP = {"lam_vrex": 1.0, "k_modes": 40, "drop_p": 0.28, "shrink_tau": 0.05, "lr": 2.5e-3, "epochs": 220, "clean_keep_q": 0.996}


def _stage1_bundle(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t):
    with torch.no_grad():
        bX = torch.from_numpy(bdict["X"]).to(DEVICE)
        bXv = torch.from_numpy(bdict["X_views"]).to(DEVICE)
        bd = torch.from_numpy(bdict["d_rays"]).to(DEVICE)
        bvis = torch.from_numpy(bdict["vis"]).to(DEVICE)
        bm = torch.from_numpy(bdict["m_full"]).to(DEVICE)
        bloo = torch.from_numpy(bdict["m_loo"]).to(DEVICE)
        hv, ub = enc(bX)
        cm, mb, vis_e, loo_e, u_e = gate.apply(bXv, bd, bvis, bm, bloo, ub, L_cot_t, rigid_t)
        xs1, _, xst, lmin, _, _ = fus(bXv, bd, vis_e, mb, loo_e, u_e, alpha_t)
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
        return hv, u_e, xs1, pch, ch4, er, disp, kap, cm, bXv, bd, vis_e, mb


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== TRACK 5: CGF-Net v9 BLIND EXTERNAL VAULT UNSEAL (HP={LOCKED_HP}) ===")

    scan_cache = load_rdf_5023_scans_in_model_cm(ROOT, OUT_DIR / "rdf_5023_scan_cache.npz")
    tr_scans, va_scans = scan_cache["tr_verts"], scan_cache["va_verts"]
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(DEVICE)

    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE); edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    region_idx_t = [torch.from_numpy(ix).to(DEVICE) for ix in region_indices]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    nose_idx = region_indices[3]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    def sb(p):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: d[f"{p}_b_{k}"] for k in keys}

    def sc(p):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: d[f"{p}_c_{k}"] for k in keys}

    tr_b, va_b, tr_c = sb("tr"), sb("va"), sc("tr")

    def run_v9_infer(enc, fus, ref, gate, ray_gate, bdict, domain="canonical"):
        hv, ue, xs1, pch, _, er, disp, kap, cm, bXv, bd, vis_e, _ = _stage1_bundle(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t)
        with torch.no_grad():
            zf = build_v8_gate_zfeat(pch, er, disp, kap, ref.p_mean, ref.p_std, cm)
            an = ray_gate.score_alpha_null(bXv, vis_e, zf, disp, kap, cm)
            d_sh, d_sc, d_std, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=an, clean_mask=cm)
            ds = d_sc.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
            d_s2 = (ref.b_reg + d_sh + ds) if domain == "rdf" else (d_sh + ds)
            dg, ao, an_out = ray_gate.apply_torch(xs1, d_s2, bXv, bd, vis_e, alpha_t, zf, disp, kap, cm)
            out, rt, fl = local_jacobian_topology_guard(xs1, dg, faces_t, adj_t, 0.10, 12)
            assert_zero_flips(out, xs1, faces_t, f"v9_infer_{domain}")
        return out.cpu().numpy(), xs1.cpu().numpy(), rt.cpu().numpy(), fl.cpu().numpy(), ao.cpu().numpy(), an_out.cpu().numpy(), d_std.cpu().numpy()

    seed_val_w, seed_val_n, seed_val_s5, seed_fl = [], [], [], 0
    pack = None
    for sd in FINALIST_SEEDS:
        enc_s, fus_s = train_stage1_v8_vrex(
            tr_b, tr_c, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=LOCKED_HP["lam_vrex"], phase_a_epochs=25, phase_b_epochs=80, seed=sd,
        )
        gate_s = LtsBest3of5GateV9().fit(tr_b["X_views"], L_cot_t, rigid_t, clean_keep_q=LOCKED_HP["clean_keep_q"])
        ref_s = train_stage2_v9(
            enc_s, fus_s, gate_s, tr_b, tr_scans, scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr,
            S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
            k_modes=LOCKED_HP["k_modes"], drop_p=LOCKED_HP["drop_p"], shrink_tau=LOCKED_HP["shrink_tau"],
            use_5023_loss=False, e3_control=False, seed=sd, epochs=LOCKED_HP["epochs"], lr=LOCKED_HP["lr"],
        )

        _, _, _, pch_tr, ch4_tr, er_tr, disp_tr, kap_tr, cm_tr, _, bd_tr, vis_tr, _ = _stage1_bundle(enc_s, fus_s, gate_s, tr_b, alpha_t, L_cot_t, rigid_t)
        with torch.no_grad():
            zf_tr = build_v8_gate_zfeat(pch_tr, er_tr, disp_tr, kap_tr, ref_s.p_mean, ref_s.p_std, cm_tr).cpu().numpy()
            mu0 = zf_tr.mean(0); zc0 = zf_tr - mu0
            cv0 = 0.55 * (zc0.T @ zc0) / max(len(zc0) - 1, 1) + 0.45 * np.diag(np.diag((zc0.T @ zc0) / max(len(zc0) - 1, 1))) + 1e-3 * np.eye(zf_tr.shape[1])
            dc_oof = np.sqrt(np.maximum(np.sum((zc0 @ np.linalg.inv(cv0)) * zc0, axis=1), 0.0))

        shift_envs = {}
        for ename in ("Env-Selfie", "Env-Narrow2V", "Env-Canonical"):
            b_env = generate_v8_synthetic_ood_env(ename, tr_b, region_indices, seed=sd + 100)
            _, _, _, pch_e, _, er_e, disp_e, kap_e, cm_e, _, _, _, _ = _stage1_bundle(enc_s, fus_s, gate_s, b_env, alpha_t, L_cot_t, rigid_t)
            with torch.no_grad():
                zf_e = build_v8_gate_zfeat(pch_e, er_e, disp_e, kap_e, ref_s.p_mean, ref_s.p_std, cm_e).cpu().numpy()
            shift_envs[ename] = (zf_e, disp_e.cpu().numpy(), kap_e.cpu().numpy())

        rg_s = TestTimeRayNullspaceGateV8().fit_inner_cv(
            er_tr.cpu().numpy(), zf_tr, dc_oof, disp_tr.cpu().numpy(), kap_tr.cpu().numpy(),
            shift_envs, min_clean_conf=0.970, target_shift_conf=0.045,
        )

        vp, _, _, vf, _, _, _ = run_v9_infer(enc_s, fus_s, ref_s, gate_s, rg_s, va_b, domain="rdf")
        ev_v = evaluate(vp, va_b["target"], va_b["ref_ratio"], region_indices, region_names, np.ones(11), vf)
        s5_v = float(eval_5023_surface_mm(vp, va_scans, scan_faces_t).mean())
        seed_val_w.append(ev_v["wholeRmseMm"]); seed_val_n.append(ev_v["noseRmseMm"]); seed_val_s5.append(s5_v); seed_fl += int(vf.sum())

        if sd == FINALIST_SEEDS[0]:
            xp_tr, _, _, _, _, _, std_tr = run_v9_infer(enc_s, fus_s, ref_s, gate_s, rg_s, tr_b, domain="rdf")
            ro_bary = BarycentricAnthropometricReadout().fit(xp_tr, tr_b["ref_ratio"], template, faces_np)
            ro_pn = PnCurvedAnthropometricReadout(steps=4).fit(xp_tr, tr_b["ref_ratio"], faces_np)
            err_tr_mm = np.linalg.norm(xp_tr - tr_b["target"], axis=-1) * 10.0
            qs_f = float(np.quantile(err_tr_mm / np.maximum(std_tr * 10.0, 0.05), 0.90))
            ref_s.q90_scale.fill_(qs_f)
            pack = (enc_s, fus_s, ref_s, gate_s, rg_s, ro_bary, ro_pn, qs_f)
            torch.save({
                "enc": enc_s.state_dict(), "fus": fus_s.state_dict(), "ref": ref_s.state_dict(),
                "lts_gate": gate_s.to_dict(), "ray_gate": rg_s.to_dict(),
                "bary_readout": {"tri_ids": ro_bary.tri_ids.tolist(), "bary": ro_bary.bary.tolist()},
                "pn_readout": ro_pn.to_dict(),
                "conformal_q90_scale": qs_f, "locked_hyperparams": LOCKED_HP,
            }, CKPT_DIR / "CGF-v9-Full.pt")
            torch.save({"enc": enc_s.state_dict(), "fus": fus_s.state_dict()}, CKPT_DIR / "CGF-v9-Stage1.pt")

    print(f"[RDF-11 5-seed Val] whole={np.mean(seed_val_w):.3f}±{np.std(seed_val_w):.3f}mm nose={np.mean(seed_val_n):.3f}±{np.std(seed_val_n):.3f}mm scan5023={np.mean(seed_val_s5):.3f}±{np.std(seed_val_s5):.3f}mm flips={seed_fl}")

    # Corruption stress k=0..3 on RDF-11
    enc_f, fus_f, ref_f, gate_f, rg_f, ro_bary, ro_pn, qs_f = pack
    corruption = {}
    for k in (0, 1, 2, 3):
        vak = dict(va_b)
        if k > 0:
            vak["X_views"] = _synth_phone_corrupt_views(torch.from_numpy(va_b["X_views"]).to(DEVICE), seed=2026 + k * 31, k_corrupt=k).cpu().numpy()
        pk, _, _, fk, aok, ank, _ = run_v9_infer(enc_f, fus_f, ref_f, gate_f, rg_f, vak, domain="rdf")
        evk = evaluate(pk, va_b["target"], va_b["ref_ratio"], region_indices, region_names, np.ones(11), fk)
        corruption[f"k={k}"] = {"wholeRmseMm": evk["wholeRmseMm"], "noseRmseMm": evk["noseRmseMm"], "alphaObs": float(aok.mean()), "alphaNull": float(ank.mean()), "totalFlips": int(fk.sum())}
        print(f"  [STRESS k={k}] whole={evk['wholeRmseMm']:.3f} nose={evk['noseRmseMm']:.3f} a_obs={aok.mean():.3f} a_null={ank.mean():.3f} flips={int(fk.sum())}")

    # Single Blind External Vault Evaluation
    def infer_ext(bm, xv, dr, vs, f20, ml=None):
        bdict = {
            "X": f20[None].astype(np.float32), "X_views": xv[None].astype(np.float32),
            "d_rays": dr[None].astype(np.float32), "vis": vs[None].astype(np.float32),
            "m_full": bm[None].astype(np.float32),
            "m_loo": (ml[None].astype(np.float32) if ml is not None else np.repeat(bm[None, None], xv.shape[0], axis=1).astype(np.float32)),
        }
        pf, ps1, _, fl, ao, an, _ = run_v9_infer(enc_f, fus_f, ref_f, gate_f, rg_f, bdict, domain="canonical")
        return pf[0], ps1[0], int(fl[0]), float(an[0])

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
        "peakVramMb": round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 2) if torch.cuda.is_available() else 0.0,
        "lockedHyperparams": LOCKED_HP,
        "rdf232_5fold_CV": t1["results"]["v8_baseline"],
        "lockedVal_5seed_n11": {
            "wholeRmseMeanMm": float(np.mean(seed_val_w)), "wholeRmseStdMm": float(np.std(seed_val_w)),
            "noseRmseMeanMm": float(np.mean(seed_val_n)), "noseRmseStdMm": float(np.std(seed_val_n)),
            "scan5023RmsMeanMm": float(np.mean(seed_val_s5)), "scan5023RmsStdMm": float(np.std(seed_val_s5)),
            "totalFlips": int(seed_fl),
        },
        "corruptionStress_RDF11": corruption,
        "blindExternalZeroShot": ext,
        "conformalQ90Scale": qs_f,
        "checkpoints": {"CGF-v9-Stage1": "artifacts/cgf_v9_checkpoints/CGF-v9-Stage1.pt", "CGF-v9-Full": "artifacts/cgf_v9_checkpoints/CGF-v9-Full.pt"},
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} and {SUMMARY_JSON} in {payload['elapsedSec']:.1f}s (peak VRAM {payload['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
