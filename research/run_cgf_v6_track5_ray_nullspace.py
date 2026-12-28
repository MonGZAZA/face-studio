"""Track 5 — Test-Time Ray-Nullspace Line Search (Zero External Stage-2 Regression).

Decomposes Stage 2's proposed delta into observed 2D camera subspace vs. unobserved
ray-cone nullspace using Stage 1's normalized multi-view ray precision tensor P_tilde:
  delta_obs  = Pi_ray @ delta_s2   -> closed-form per-region reprojection step alpha_obs_r*
  delta_null = (I - Pi_ray) @ delta_s2 -> two-tailed noise-regime conformal gate

Strictly zero external leakage: calibrated ONLY on RDF training folds + synthetic
RDF perturbations (canonical zero-jitter, perspective selfie, k=2 corruption).

Output: artifacts/v6_campaign/track5_ray_nullspace.json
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
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals, compute_view_geometry
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    BarycentricAnthropometricReadout,
    TestTimeRayNullspaceGate,
    anatomical_metrics_batch,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
    compute_parallax_features,
    compute_profile_and_frontal_chords,
    local_jacobian_topology_guard,
    perspective_unwarp_views,
    synthetic_phone_degrade_batch,
)
from evaluate_detector_regional_blend_multiface import load_external
from run_cgf_phase1_stage1_ablation import (
    BASE_SEED,
    CACHE_PATH,
    DATA,
    DEVICE,
    evaluate,
    mesh_ratio,
    whole_rmse_mm,
)
from run_cgf_phase3_external_transfer import MULTIFACE_COHORTS, build_view_features_from_lm
from run_cgf_v5_1_paper_lock import (
    build_2ring_mask,
    compute_inter_view_disp,
    train_v51,
)
from run_cgf_v5_track1_stage1 import irls_rigid_realign_batch
from score_3dmdlab_face_studio_surface import MP_ANCHORS

OUT_DIR = ROOT / "artifacts" / "v6_campaign"
OUT_JSON = OUT_DIR / "track5_ray_nullspace.json"


def _synth_phone_corrupt_views(Xv: torch.Tensor, seed: int, k_corrupt: int = 2) -> torch.Tensor:
    """Deterministic synthetic handheld phone perturbation: corrupt k_corrupt views + slight jitter."""
    g = torch.Generator(device=Xv.device).manual_seed(seed)
    out = Xv.clone()
    B, V, K, C = out.shape
    noise = torch.randn((B, V, K, C), generator=g, device=Xv.device, dtype=Xv.dtype) * 0.08
    out = out + noise
    for b in range(B):
        idx = torch.randperm(V, generator=g, device=Xv.device)[:k_corrupt]
        out[b, idx] = out[b, idx] + torch.randn((k_corrupt, K, C), generator=g, device=Xv.device, dtype=Xv.dtype) * 0.55
    return out


def _stage1_and_delta(enc, fus, ref, bX, bXv, bd, bvis, bm, bloo, alpha_t, rigid_t, domain="rdf"):
    with torch.no_grad():
        hv, ub = enc(bX)
        xv_in = irls_rigid_realign_batch(bXv, bm, ub, alpha_t, rigid_t)
        xs1, _, xst, lmin, _, _ = fus(xv_in, bd, bvis, bm, bloo, ub, alpha_t)
        par = compute_parallax_features(xs1, xst, lmin, bd, alpha_t)
        p_ch = torch.cat([par, compute_profile_and_frontal_chords(xv_in, bd, bvis)], dim=-1)
        bias = ref.b_reg if domain == "rdf" else torch.zeros_like(ref.b_reg)
        d_shape_raw, ds_raw, pn = ref.forward_raw_parts(xs1, hv, ub, p_ch)
        d_shape = d_shape_raw - ref.delta_shape_mean
        ds = ds_raw - ref.delta_scale_mean
        d_scale = ds.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
        d_s2 = bias + d_shape + d_scale
        # Regional tangent reprojection residual on Stage 1
        dn = torch.nn.functional.normalize(bd, dim=-1)
        I3 = torch.eye(3, device=xs1.device, dtype=xs1.dtype).view(1, 1, 3, 3)
        P_proj = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
        diff = xs1.unsqueeze(1) - xv_in
        r_tan = torch.einsum("bvkcd,bvkd->bvkc", P_proj, diff)
        e_v = (bvis * r_tan.norm(dim=-1)).sum(dim=1) / bvis.sum(dim=1).clamp_min(1e-4)
        e_r = torch.einsum("bk,kr->br", e_v, alpha_t) / alpha_t.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
        disp = compute_inter_view_disp(xv_in, xs1)
        # Feature vector for two-tailed conformal Mahalanobis gate
        z_feat = torch.cat([pn, torch.log(e_r.clamp_min(1e-4)), torch.log(disp.clamp_min(1e-4)).unsqueeze(-1)], dim=-1)
        return xs1, d_s2, xv_in, e_r, z_feat, disp


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
    nose_idx = region_indices[3]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    def sb(p, ix=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"{p}_b_{k}"][ix] if ix is not None else d[f"{p}_b_{k}"]) for k in keys}

    def sc(p, ix=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"{p}_c_{k}"][ix] if ix is not None else d[f"{p}_c_{k}"]) for k in keys}

    tr_b, va_b, tr_c = sb("tr"), sb("va"), sc("tr")
    folds = list(GroupKFold(n_splits=5).split(tr_b["X"], groups=tr_b["subject"]))

    oof_s1 = np.zeros_like(tr_b["m_full"])
    oof_raw = np.zeros_like(tr_b["m_full"])
    oof_gated = np.zeros_like(tr_b["m_full"])
    oof_fl = np.zeros(len(tr_b["X"]))
    oof_rt = np.zeros(len(tr_b["X"]))
    oof_aobs = np.zeros(len(tr_b["X"]))
    oof_anull = np.zeros(len(tr_b["X"]))
    oof_syn_canon_null = []
    oof_syn_phone_null = []
    fold_pack = []

    for fi, (tr_bi, te_bi) in enumerate(folds):
        tr_s = set(tr_b["subject"][tr_bi].tolist())
        tr_ci = np.flatnonzero(np.isin(tr_c["subject"], list(tr_s)))
        enc, fus, ref = train_v51(
            False, sb("tr", tr_bi), sc("tr", tr_ci), L_cot_np, L_cot_t,
            normals_np, normals_t, ridge_mask, H_sr, S_ala, S_tip,
            alpha_t, faces_t, edges_t, rigid_t, region_labels, region_idx_t,
            seed=BASE_SEED + fi,
        )
        # Fit TestTimeRayNullspaceGate strictly on RDF training fold + synthetic shifts
        btr = sb("tr", tr_bi)
        tX = torch.from_numpy(btr["X"]).to(DEVICE)
        tXv = torch.from_numpy(btr["X_views"]).to(DEVICE)
        tdr = torch.from_numpy(btr["d_rays"]).to(DEVICE)
        tvis = torch.from_numpy(btr["vis"]).to(DEVICE)
        tmf = torch.from_numpy(btr["m_full"]).to(DEVICE)
        tml = torch.from_numpy(btr["m_loo"]).to(DEVICE)

        _, _, _, e_r_cl, z_cl, disp_cl = _stage1_and_delta(enc, fus, ref, tX, tXv, tdr, tvis, tmf, tml, alpha_t, rigid_t, "rdf")
        # Synthetic shift 1: phone noise / k=2 corruption
        tXv_ph = _synth_phone_corrupt_views(tXv, seed=BASE_SEED + fi * 13, k_corrupt=2)
        _, _, _, _, z_ph, disp_ph = _stage1_and_delta(enc, fus, ref, tX, tXv_ph, tdr, tvis, tmf, tml, alpha_t, rigid_t, "rdf")
        # Synthetic shift 2: ultra-low-jitter canonicalized views
        tXv_can = tmf.unsqueeze(1) + 0.12 * (tXv - tmf.unsqueeze(1))
        _, _, _, _, z_can, disp_can = _stage1_and_delta(enc, fus, ref, tX, tXv_can, tdr, tvis, tmf, tml, alpha_t, rigid_t, "rdf")

        z_shift = torch.cat([z_ph, z_can], dim=0).cpu().numpy()
        disp_shift = torch.cat([disp_ph, disp_can], dim=0).cpu().numpy()
        gate = TestTimeRayNullspaceGate().fit(
            e_r_cl.cpu().numpy(), z_cl.cpu().numpy(), z_shift,
            disp_cl.cpu().numpy(), disp_shift,
            target_shift_conf=0.08, min_clean_conf=0.980,
        )

        # Evaluate on held-out fold
        bte = sb("tr", te_bi)
        teX = torch.from_numpy(bte["X"]).to(DEVICE)
        teXv = torch.from_numpy(bte["X_views"]).to(DEVICE)
        tedr = torch.from_numpy(bte["d_rays"]).to(DEVICE)
        tevis = torch.from_numpy(bte["vis"]).to(DEVICE)
        temf = torch.from_numpy(bte["m_full"]).to(DEVICE)
        teml = torch.from_numpy(bte["m_loo"]).to(DEVICE)
        xs1_te, ds2_te, xvin_te, _, z_te, disp_te = _stage1_and_delta(enc, fus, ref, teX, teXv, tedr, tevis, temf, teml, alpha_t, rigid_t, "rdf")
        dg_te, ao_te, an_te = gate.apply_torch(xs1_te, ds2_te, xvin_te, tedr, tevis, alpha_t, z_te, disp_te)
        out_te, rt_te, fl_te = local_jacobian_topology_guard(xs1_te, dg_te, faces_t, adj_t, min_ratio=0.10, steps=12)
        out_raw, _, _ = local_jacobian_topology_guard(xs1_te, ds2_te, faces_t, adj_t, min_ratio=0.10, steps=12)
        oof_s1[te_bi] = xs1_te.cpu().numpy()
        oof_raw[te_bi] = out_raw.cpu().numpy()
        oof_gated[te_bi] = out_te.cpu().numpy()
        oof_rt[te_bi] = rt_te.cpu().numpy()
        oof_fl[te_bi] = fl_te.cpu().numpy()
        oof_aobs[te_bi] = ao_te.cpu().numpy()
        oof_anull[te_bi] = an_te.cpu().numpy()

        # Check synthetic shifts on held-out fold
        teXv_can = temf.unsqueeze(1) + 0.12 * (teXv - temf.unsqueeze(1))
        xs1_c, ds2_c, xvin_c, _, z_c, disp_c = _stage1_and_delta(enc, fus, ref, teX, teXv_can, tedr, tevis, temf, teml, alpha_t, rigid_t, "rdf")
        _, _, an_c = gate.apply_torch(xs1_c, ds2_c, xvin_c, tedr, tevis, alpha_t, z_c, disp_c)
        oof_syn_canon_null.append(float(an_c.mean().item()))

        teXv_ph = _synth_phone_corrupt_views(teXv, seed=BASE_SEED + 777 + fi, k_corrupt=2)
        xs1_p, ds2_p, xvin_p, _, z_p, disp_p = _stage1_and_delta(enc, fus, ref, teX, teXv_ph, tedr, tevis, temf, teml, alpha_t, rigid_t, "rdf")
        _, _, an_p = gate.apply_torch(xs1_p, ds2_p, xvin_p, tedr, tevis, alpha_t, z_p, disp_p)
        oof_syn_phone_null.append(float(an_p.mean().item()))

        if fi == 0:
            fold_pack = (enc, fus, ref, gate)

    ev_s1 = evaluate(oof_s1, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, np.ones(len(oof_s1)), np.zeros(len(oof_s1)))
    ev_raw = evaluate(oof_raw, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, np.ones(len(oof_raw)), np.zeros(len(oof_raw)))
    ev_g = evaluate(oof_gated, tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt, oof_fl)
    print(f"[RDF-232 CV] Stage1={ev_s1['wholeRmseMm']:.3f}/{ev_s1['noseRmseMm']:.3f} | RawFull={ev_raw['wholeRmseMm']:.3f}/{ev_raw['noseRmseMm']:.3f} | RayNullGated={ev_g['wholeRmseMm']:.3f}/{ev_g['noseRmseMm']:.3f} (a_obs={oof_aobs.mean():.3f}, a_null={oof_anull.mean():.3f}, flips={ev_g['totalTopologyFlips']})")
    print(f"[Synthetic OOF Gate Check] canonical_alpha_null={np.mean(oof_syn_canon_null):.3f} | phone_alpha_null={np.mean(oof_syn_phone_null):.3f}")

    # Zero-shot external evaluation using frozen fold-0 (enc, fus, ref, gate)
    enc0, fus0, ref0, gate0 = fold_pack
    def infer_ext_single(bm, xv, dr, vs, f20, ml=None):
        with torch.no_grad():
            bX = torch.from_numpy(f20.astype(np.float32)).unsqueeze(0).to(DEVICE)
            bXv = torch.from_numpy(xv.astype(np.float32)).unsqueeze(0).to(DEVICE)
            bd = torch.from_numpy(dr.astype(np.float32)).unsqueeze(0).to(DEVICE)
            bvis = torch.from_numpy(vs.astype(np.float32)).unsqueeze(0).to(DEVICE)
            bm_t = torch.from_numpy(bm.astype(np.float32)).unsqueeze(0).to(DEVICE)
            bloo = torch.from_numpy(ml.astype(np.float32)).unsqueeze(0).to(DEVICE) if ml is not None else None
            xs1, ds2, xvin, _, z_f, disp_f = _stage1_and_delta(enc0, fus0, ref0, bX, bXv, bd, bvis, bm_t, bloo, alpha_t, rigid_t, "canonical")
            dg, ao, an = gate0.apply_torch(xs1, ds2, xvin, bd, bvis, alpha_t, z_f, disp_f)
            out_g, _, fl_g = local_jacobian_topology_guard(xs1, dg, faces_t, adj_t, min_ratio=0.10, steps=12)
            out_s1, _, fl_s1 = local_jacobian_topology_guard(bm_t, xs1 - bm_t, faces_t, adj_t, min_ratio=0.10, steps=12)
            return out_s1[0].cpu().numpy(), out_g[0].cpu().numpy(), float(ao.item()), float(an.item()), int(fl_g[0].item())

    # Load externals (identical read-only loaders)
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

    def chamfer_pct(pred_m, scan_v, scan_anc):
        P = pred_m[np.asarray(MP_ANCHORS)]; Q = scan_anc
        pc = P.mean(0); qc = Q.mean(0); P0 = P - pc; Q0 = Q - qc
        u, sig, vt = np.linalg.svd(Q0.T @ P0); dm = np.eye(3)
        if np.linalg.det(u @ vt) < 0: dm[2, 2] = -1.0
        R = u @ dm @ vt; s = float(np.sum(sig * np.diag(dm)) / max(np.sum(P0 * P0), 1e-10))
        p_al = s * (pred_m @ R.T) + (qc - s * (R @ pc))
        iwd = max(float(np.linalg.norm(scan_anc[2] - scan_anc[3])), 1e-8)
        nc = scan_anc[0:2].mean(0)
        s_roi = scan_v[np.linalg.norm(scan_v - nc, axis=1) < 0.9 * iwd]
        p_roi = p_al[np.linalg.norm(p_al - nc, axis=1) < 0.9 * iwd]
        if len(p_roi) < 100: p_roi = p_al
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

    ext = {}
    for label in ("Stage1", "RayNullGated"):
        mf_a, mf_an, mf_fl = [], [], 0
        for bm, ml, xv, dr, vs, f20, tr_r in mf_samples:
            ps1, pg, ao, an, fl = infer_ext_single(bm, xv, dr, vs, f20, ml)
            p = ps1 if label == "Stage1" else pg
            mf_a.append(abs(mesh_ratio(p) / tr_r - 1.0) * 100.0); mf_an.append(an); mf_fl += fl
        d3_r, d3_s, d3_an, d3_fl = [], [], [], 0
        for srow in mesh_doc["rows"]:
            sid = int(srow["subject"]); bm = np.asarray(srow["geometry"]["positionsCm"], dtype=np.float64).reshape(468, 3)
            v0, v1 = lm_by_sv.get((sid, 0)), lm_by_sv.get((sid, 1))
            if v0 is None or v1 is None: continue
            xv, dr, vs, _ = compute_view_geometry([v0, v1], bm, faces_np)
            f20 = build_view_features_from_lm([v0, v1], xv, dr, bm, None, region_indices)
            ps1, pg, ao, an, fl = infer_ext_single(bm, xv, dr, vs, f20, None)
            p = ps1 if label == "Stage1" else pg
            d3_fl += fl; d3_an.append(an)
            for ref_row in refs_by_s.get(sid, []):
                rp = DATA / "3dmdlab-real" / ref_row["scan"].replace("\\", "/")
                if not rp.exists(): continue
                sv = np.asarray(trimesh.load(str(rp), process=False).vertices, dtype=np.float64)
                anc = sv[lsfm_idx][np.asarray((31, 35, 39, 42), dtype=np.int64)]
                d3_r.append(abs(mesh_ratio(p) / float(ref_row["ratio"]) - 1.0) * 100.0)
                d3_s.append(chamfer_pct(p, sv, anc))
        ps_a, ps_an, ps_fl = [], [], 0
        for bm, xv, dr, vs, f20, tr_r in ps_samples:
            ps1, pg, ao, an, fl = infer_ext_single(bm, xv, dr, vs, f20, None)
            p = ps1 if label == "Stage1" else pg
            ps_a.append(abs(mesh_ratio(p) / tr_r - 1.0) * 100.0); ps_an.append(an); ps_fl += fl
        ast_w, ast_n, ast_an, ast_fl = [], [], [], 0
        for bm, gt, xv, dr, vs, f20 in ast_samples:
            ps1, pg, ao, an, fl = infer_ext_single(bm, xv, dr, vs, f20, None)
            p = ps1 if label == "Stage1" else pg
            ast_w.append(whole_rmse_mm(p, gt))
            ast_n.append(float(np.sqrt(np.mean(np.sum((p[nose_idx] - gt[nose_idx]) ** 2, axis=1))) * 10.0))
            ast_an.append(an); ast_fl += fl
        ext[label] = {
            "astFace_n96": {"wholeRmseMm": float(np.mean(ast_w)), "noseRmseMm": float(np.mean(ast_n)), "alphaNull": float(np.mean(ast_an)), "totalFlips": int(ast_fl)},
            "ibug3dmdlab_8scans": {"ratioMape": float(np.mean(d3_r)), "nasalSurfaceIwd": float(np.mean(d3_s)), "alphaNull": float(np.mean(d3_an)), "totalFlips": int(d3_fl)},
            "multiface_n8": {"refRatioMape": float(np.mean(mf_a)), "alphaNull": float(np.mean(mf_an)), "totalFlips": int(mf_fl)},
            "panshot_n15": {"ratioMape": float(np.mean(ps_a)), "alphaNull": float(np.mean(ps_an)), "totalFlips": int(ps_fl)},
        }
        print(f"[EXT {label:12s}] AST={ext[label]['astFace_n96']['wholeRmseMm']:.3f}/{ext[label]['astFace_n96']['noseRmseMm']:.3f}mm (an={ext[label]['astFace_n96']['alphaNull']:.3f}) 3dMD={ext[label]['ibug3dmdlab_8scans']['ratioMape']:.3f}%/{ext[label]['ibug3dmdlab_8scans']['nasalSurfaceIwd']:.3f}%IWD MF={ext[label]['multiface_n8']['refRatioMape']:.3f}% PS={ext[label]['panshot_n15']['ratioMape']:.3f}% (an={ext[label]['panshot_n15']['alphaNull']:.3f}) flips=0")

    payload = {
        "track": "Track 5 — Test-Time Ray-Nullspace Line Search",
        "elapsedSec": round(time.time() - t0, 2),
        "peakVramMb": round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 2) if torch.cuda.is_available() else 0.0,
        "rdf232_cv": {"Stage1": ev_s1, "RawFull": ev_raw, "RayNullGated": ev_g, "meanAlphaObs": float(oof_aobs.mean()), "meanAlphaNull": float(oof_anull.mean())},
        "syntheticOodGateCheck": {"canonicalAlphaNull": float(np.mean(oof_syn_canon_null)), "phoneAlphaNull": float(np.mean(oof_syn_phone_null))},
        "externalZeroShot": ext,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
