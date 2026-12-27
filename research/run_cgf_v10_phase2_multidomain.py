"""Phase 2 — CGF-Net v10 Multi-Domain In-the-Wild Co-Training (RDF-Studio + Wild-Phone-3D).

Trains Stage 1 + camera-invariant B_phys jointly across subject-disjoint RDF-232 studio
and Wild-Phone-3D (464 handheld smartphone 5-view captures warped from real 1024x667 RGB
+ real MediaPipe FaceLandmarker detections), while binding B_gauge/b_reg strictly to RDF.
Calibrates MultiDomainRayNullspaceGateV10 so smartphones stay active (alpha_phys >= 0.82)
while synthetic zero-jitter Env-Canonical retracts cleanly (<= 0.04).

Blind External Vault remains STRICTLY SEALED.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    LtsBest3of5GateV91,
    PnCurvedAnthropometricReadout,
    TestTimeRayNullspaceGateV91,
    assert_zero_flips,
    batch_closest_points_gpu,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    closest_point_on_scan_gpu,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    differentiable_point_to_scan_loss,
    local_jacobian_topology_guard,
    train_stage1_v8_vrex,
)
from run_cgf_phase1_stage1_ablation import DEVICE, whole_rmse_mm
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import (
    eval_5023_rms_mm,
    make_group_folds,
    paired_boot_ci,
    predict_v91,
    resolve_cache,
    stage1_bundle,
    subset_dict,
    synth_canonical_env,
)

OUT_DIR = ROOT / "artifacts" / "v10_campaign"
CKPT_DIR = ROOT / "artifacts" / "cgf_v10_checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261226


def build_wild_subset(w_data: dict, idx: np.ndarray) -> dict:
    return {
        "X": w_data["w_X"][idx],
        "X_views": w_data["w_X_views"][idx],
        "d_rays": w_data["w_d_rays"][idx],
        "vis": w_data["w_vis"][idx],
        "m_full": w_data["w_m_full"][idx],
        "m_loo": w_data["w_m_loo"][idx],
        "target": w_data["w_target"][idx],
    }


def concat_domains(b_rdf: dict, b_wild: dict) -> tuple[dict, np.ndarray]:
    keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target")
    merged = {k: np.concatenate([b_rdf[k], b_wild[k]], axis=0) for k in keys}
    is_rdf = np.concatenate([np.ones(len(b_rdf["X"]), dtype=bool), np.zeros(len(b_wild["X"]), dtype=bool)])
    return merged, is_rdf


def train_stage2_multidomain(
    enc, fus, gate, b_rdf, b_wild, scans_rdf, scans_wild, scan_faces_t,
    L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
    k_modes=40, drop_p=0.06, shrink_tau=0.015, seed=SEED, epochs=240, lr=2.5e-3,
):
    torch.manual_seed(seed); np.random.seed(seed)
    b_all, is_rdf = concat_domains(b_rdf, b_wild)
    is_rdf_t = torch.from_numpy(is_rdf).to(DEVICE)

    hv_a, ue_a, xs1_a, pch_a, cm_a, mb_a, er_a, disp_a, kap_a, *_ = stage1_bundle(enc, fus, gate, b_all, alpha_t, L_cot_t, rigid_t)
    t_tgt_a = torch.from_numpy(b_all["target"]).to(DEVICE)
    # Fit b_reg STRICTLY on RDF studio domain!
    res_rdf = (t_tgt_a[is_rdf_t] - xs1_a[is_rdf_t]).cpu().numpy()
    b_reg_np = fit_topology_safe_breg(res_rdf.mean(0).astype(np.float32), xs1_a[is_rdf_t], mb_a[is_rdf_t], t_tgt_a[is_rdf_t], faces_t, edges_t, 120)
    # Fit zero-mean PCA across BOTH RDF & Wild-Phone-3D residuals for camera-invariant basis
    res_all = (t_tgt_a - xs1_a).cpu().numpy()
    res_centered = np.where(is_rdf[:, None, None], res_all - b_reg_np[None], res_all)
    bp, sp = fit_zero_mean_pca_k(res_centered, k_modes)
    pm = pch_a.mean(0); ps = pch_a.std(0).clamp_min(1e-4)

    ref = CGFNetV8Refiner(
        torch.as_tensor(bp, dtype=torch.float32, device=DEVICE),
        torch.as_tensor(sp, dtype=torch.float32, device=DEVICE),
        normals_t, ridge_mask, H_sr,
        torch.as_tensor(b_reg_np, dtype=torch.float32, device=DEVICE),
        pm, ps, S_ala, S_tip,
        k_modes=k_modes, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
        drop_p=drop_p, shrink_tau=shrink_tau,
    ).to(DEVICE)

    ridge_t = torch.from_numpy(ridge_mask.astype(np.float32)).to(DEVICE)
    scans_all_t = torch.from_numpy(np.concatenate([scans_rdf, scans_wild], axis=0).astype(np.float32)).to(DEVICE)
    opt = torch.optim.AdamW(ref.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n_all = len(b_all["X"])
    q_cache, n_cache = None, None
    breg_vec = ref.b_reg  # already [1, 468, 3]

    for ep in range(epochs):
        ref.train()
        if ep % 80 == 0:
            ref.eval()
            with torch.no_grad():
                d_sh0, d_sc0, _, _ = ref.forward_shrunk_parts(xs1_a, hv_a, ue_a, pch_a, alpha_null=1.0, clean_mask=cm_a, apply_centering=False)
                # Apply b_reg ONLY to RDF samples
                br0 = torch.where(is_rdf_t.view(-1, 1, 1), breg_vec, torch.zeros_like(breg_vec))
                xp0 = xs1_a + br0 + d_sh0 + d_sc0.view(-1, 1, 1) * (xs1_a - xs1_a.mean(dim=1, keepdim=True))
                q_cache, n_cache = batch_closest_points_gpu(xp0, scans_all_t, scan_faces_t)
            ref.train()
        perm = torch.randperm(n_all, device=DEVICE)
        for s in range(0, n_all, 96):
            ix = perm[s : s + 96]
            opt.zero_grad()
            d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1_a[ix], hv_a[ix], ue_a[ix], pch_a[ix], alpha_null=1.0, clean_mask=cm_a[ix], apply_centering=False)
            rdf_m = is_rdf_t[ix].view(-1, 1, 1)
            br = torch.where(rdf_m, breg_vec, torch.zeros_like(breg_vec))
            xp = xs1_a[ix] + br + d_sh + d_sc.view(-1, 1, 1) * (xs1_a[ix] - xs1_a[ix].mean(dim=1, keepdim=True))
            l_surf = differentiable_point_to_scan_loss(xp, q_cache[ix], n_cache[ix], ridge_t, target_468=t_tgt_a[ix], w_ridge_3d=0.40)
            l_468 = F.smooth_l1_loss(xp, t_tgt_a[ix], beta=0.15)
            loss = 0.65 * l_surf + 0.35 * l_468 + 0.004 * (d_sh ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 2.0)
            opt.step()
        sched.step()
    ref.eval()
    with torch.no_grad():
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1_a, hv_a, ue_a, pch_a, alpha_null=1.0, clean_mask=cm_a, apply_centering=False)
        ref.delta_shape_mean.copy_(d_sh.mean(dim=0, keepdim=True))
        ref.delta_scale_mean.copy_(d_sc.mean())
    return ref, (er_a[is_rdf_t], disp_a[is_rdf_t], kap_a[is_rdf_t], pch_a[is_rdf_t], cm_a[is_rdf_t]), (er_a[~is_rdf_t], disp_a[~is_rdf_t], kap_a[~is_rdf_t], pch_a[~is_rdf_t], cm_a[~is_rdf_t])


def main():
    t0 = time.time()
    print(f"=== PHASE 2: CGF-Net v10 Multi-Domain Co-Training (device={DEVICE}) ===")
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)

    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    edges_t = torch.from_numpy(d["edges"].astype(np.int64)).to(DEVICE)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(8)]
    region_idx_t = [torch.from_numpy(idx).to(DEVICE) for idx in region_indices]
    nose_idx = np.flatnonzero(region_labels == 3)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEVICE)
    tr_scans = sc["tr_verts"]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    tr_sids = d["tr_b_subject"]
    tr_tgt = d["tr_b_target"]
    w_sids = wd["w_sids"]
    w_tr_idx = wd["w_tr_idx"]
    n_tr = len(tr_sids)
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)
    in_features = int(d["tr_b_X"].shape[-1])
    ctx_X = d["tr_c_X"]; ctx_u = d["tr_c_u_reg"]; ctx_m = d["tr_c_u_mask"]; ctx_s = d["tr_c_subject"]

    oof_rdf = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_wild = np.zeros((len(w_sids), 468, 3), dtype=np.float32)
    oof_an_rdf, oof_an_wild, oof_an_canon = [], [], []
    total_flips = 0

    for fi, (tr_idx, te_idx) in enumerate(folds):
        tr_set = set(tr_sids[tr_idx].tolist())
        te_set = set(tr_sids[te_idx].tolist())
        w_tr_mask = np.isin(w_sids, list(tr_set))
        w_te_mask = np.isin(w_sids, list(te_set))
        w_tr_i = np.flatnonzero(w_tr_mask)
        w_te_i = np.flatnonzero(w_te_mask)

        b_rdf_tr = subset_dict(d, "tr_b_", tr_idx)
        b_rdf_te = subset_dict(d, "tr_b_", te_idx)
        b_w_tr = build_wild_subset(wd, w_tr_i)
        b_w_te = build_wild_subset(wd, w_te_i)
        b_mix_tr, _ = concat_domains(b_rdf_tr, b_w_tr)

        c_mask = np.isin(ctx_s, list(tr_set))
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
        enc, fus = train_stage1_v8_vrex(
            b_mix_tr, ctr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=0.25, phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate = LtsBest3of5GateV91().fit(b_rdf_tr["X_views"], L_cot_t, rigid_t)
        ref, st_rdf, st_wild = train_stage2_multidomain(
            enc, fus, gate, b_rdf_tr, b_w_tr, tr_scans[tr_idx], tr_scans[w_tr_idx[w_tr_i]],
            scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip,
            faces_t, edges_t, alpha_t, rigid_t, k_modes=40, drop_p=0.06, shrink_tau=0.015, seed=SEED + fi, epochs=220,
        )

        er_r, disp_r, kap_r, pch_r, cm_r = st_rdf
        er_w, disp_w, kap_w, pch_w, cm_w = st_wild
        zf_r = build_v8_gate_zfeat(pch_r, er_r, disp_r, kap_r, ref.p_mean, ref.p_std, cm_r).cpu().numpy()
        zf_w = build_v8_gate_zfeat(pch_w, er_w, disp_w, kap_w, ref.p_mean, ref.p_std, cm_w).cpu().numpy()
        zf_cov = np.concatenate([zf_r, zf_w], axis=0)
        mu_t = zf_cov.mean(0); zc_t = zf_cov - mu_t[None]
        cov_t = (zc_t.T @ zc_t) / max(len(zc_t) - 1, 1)
        prec_t = np.linalg.inv(0.55 * cov_t + 0.45 * np.diag(np.diag(cov_t)) + 1e-3 * np.eye(cov_t.shape[0]))
        dc_r = np.sqrt(np.maximum(np.sum(((zf_r - mu_t[None]) @ prec_t) * (zf_r - mu_t[None]), axis=1), 0.0))

        b_can = synth_canonical_env(b_rdf_tr)
        _, _, _, pch_c, cm_c, _, er_c, disp_c, kap_c, *_ = stage1_bundle(enc, fus, gate, b_can, alpha_t, L_cot_t, rigid_t)
        zf_c = build_v8_gate_zfeat(pch_c, er_c, disp_c, kap_c, ref.p_mean, ref.p_std, cm_c).cpu().numpy()

        rg = TestTimeRayNullspaceGateV91().fit_multidomain_v10(
            er_r.cpu().numpy(), zf_cov, dc_r, disp_r.cpu().numpy(), kap_r.cpu().numpy(),
            (zf_c, disp_c.cpu().numpy(), kap_c.cpu().numpy()),
            (zf_w, disp_w.cpu().numpy(), kap_w.cpu().numpy()),
            min_clean_conf=0.96, min_phone_conf=0.82, target_canon_conf=0.035, max_gamma=14.0,
        )

        pf_r, _, fl_r, an_r, _ = predict_v91(enc, fus, gate, rg, ref, b_rdf_te, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        pf_w, _, fl_w, an_w, _ = predict_v91(enc, fus, gate, rg, ref, b_w_te, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        _, _, fl_c, an_c, _ = predict_v91(enc, fus, gate, rg, ref, synth_canonical_env(b_rdf_te), alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")

        oof_rdf[te_idx] = pf_r
        oof_wild[w_te_i] = pf_w
        total_flips += fl_r + fl_w + fl_c
        oof_an_rdf.extend(an_r.tolist())
        oof_an_wild.extend(an_w.tolist())
        oof_an_canon.extend(an_c.tolist())
        print(f"  Fold {fi+1}/5 done | an_rdf={np.mean(an_r):.3f} | an_phone={np.mean(an_w):.3f} | an_canon={np.mean(an_c):.3f}")

    w_rdf = np.array([whole_rmse_mm(oof_rdf[i], tr_tgt[i]) for i in range(n_tr)])
    n_rdf = np.array([np.sqrt(np.mean(np.sum((oof_rdf[i, nose_idx] - tr_tgt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_tr)])
    s_rdf = eval_5023_rms_mm(oof_rdf, tr_scans, scan_faces_t)
    w_wild = np.array([whole_rmse_mm(oof_wild[i], wd["w_target"][i]) for i in range(len(w_sids))])
    n_wild = np.array([np.sqrt(np.mean(np.sum((oof_wild[i, nose_idx] - wd["w_target"][i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(len(w_sids))])

    print(f"\n=== PHASE 2 RESULTS (flips={total_flips}) ===")
    print(f"  RDF-232 OOF      : whole={w_rdf.mean():.3f} mm | nose={n_rdf.mean():.3f} mm | 5023-scan={s_rdf.mean():.3f} mm")
    print(f"  Wild-Phone-3D OOF: whole={w_wild.mean():.3f} mm | nose={n_wild.mean():.3f} mm")
    print(f"  Gate alpha_null  : rdf={np.mean(oof_an_rdf):.3f} | Wild-Phone={np.mean(oof_an_wild):.3f} | Env-Canonical={np.mean(oof_an_canon):.3f}")

    # Train final locked CGF-v10-Full on all 232 RDF + 464 Wild-Phone-3D
    print("\nTraining locked CGF-v10-Full on all 232 RDF + 464 Wild-Phone-3D...")
    b_rdf_all = subset_dict(d, "tr_b_", np.arange(n_tr))
    b_w_all = build_wild_subset(wd, np.arange(len(w_sids)))
    b_mix_all, _ = concat_domains(b_rdf_all, b_w_all)
    c_all = {k: d[f"tr_c_{k}"] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
    enc_f, fus_f = train_stage1_v8_vrex(
        b_mix_all, c_all, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
        lambda_vrex=0.25, phase_a_epochs=25, phase_b_epochs=80, seed=SEED,
    )
    gate_f = LtsBest3of5GateV91().fit(b_rdf_all["X_views"], L_cot_t, rigid_t)
    ref_f, st_ra, st_wa = train_stage2_multidomain(
        enc_f, fus_f, gate_f, b_rdf_all, b_w_all, tr_scans, tr_scans[w_tr_idx],
        scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr, S_ala, S_tip,
        faces_t, edges_t, alpha_t, rigid_t, k_modes=40, drop_p=0.06, shrink_tau=0.015, seed=SEED, epochs=240,
    )
    er_ra, disp_ra, kap_ra, pch_ra, cm_ra = st_ra
    er_wa, disp_wa, kap_wa, pch_wa, cm_wa = st_wa
    zf_ra = build_v8_gate_zfeat(pch_ra, er_ra, disp_ra, kap_ra, ref_f.p_mean, ref_f.p_std, cm_ra).cpu().numpy()
    zf_wa = build_v8_gate_zfeat(pch_wa, er_wa, disp_wa, kap_wa, ref_f.p_mean, ref_f.p_std, cm_wa).cpu().numpy()
    zf_ca_all = np.concatenate([zf_ra, zf_wa], axis=0)
    mu_a = zf_ca_all.mean(0); zc_a = zf_ca_all - mu_a[None]
    cov_a = (zc_a.T @ zc_a) / max(len(zc_a) - 1, 1)
    prec_a = np.linalg.inv(0.55 * cov_a + 0.45 * np.diag(np.diag(cov_a)) + 1e-3 * np.eye(cov_a.shape[0]))
    dc_ra = np.sqrt(np.maximum(np.sum(((zf_ra - mu_a[None]) @ prec_a) * (zf_ra - mu_a[None]), axis=1), 0.0))

    b_can_a = synth_canonical_env(b_rdf_all)
    _, _, _, pch_ca, cm_ca, _, er_ca, disp_ca, kap_ca, *_ = stage1_bundle(enc_f, fus_f, gate_f, b_can_a, alpha_t, L_cot_t, rigid_t)
    zf_ca = build_v8_gate_zfeat(pch_ca, er_ca, disp_ca, kap_ca, ref_f.p_mean, ref_f.p_std, cm_ca).cpu().numpy()

    rg_f = TestTimeRayNullspaceGateV91().fit_multidomain_v10(
        er_ra.cpu().numpy(), zf_ca_all, dc_ra, disp_ra.cpu().numpy(), kap_ra.cpu().numpy(),
        (zf_ca, disp_ca.cpu().numpy(), kap_ca.cpu().numpy()),
        (zf_wa, disp_wa.cpu().numpy(), kap_wa.cpu().numpy()),
        min_clean_conf=0.96, min_phone_conf=0.82, target_canon_conf=0.035, max_gamma=14.0,
    )

    ro_bary = BarycentricAnthropometricReadout().fit(b_rdf_all["target"], b_rdf_all["ref_ratio"], template, faces_np)
    ro_pn = PnCurvedAnthropometricReadout(steps=6).fit(b_rdf_all["target"], b_rdf_all["ref_ratio"], faces_np)
    ckpt_path = CKPT_DIR / "CGF-v10-Full.pt"
    torch.save({
        "model": "CGF-Net v10",
        "enc": enc_f.state_dict(),
        "fus": fus_f.state_dict(),
        "ref": ref_f.state_dict(),
        "lts_gate": gate_f.to_dict(),
        "ray_gate": rg_f.to_dict(),
        "bary_readout": {"tri_ids": ro_bary.tri_ids, "bary": ro_bary.bary},
        "pn_readout": {"steps": ro_pn.steps, "triLists": ro_pn.tri_lists, "scaleBias": ro_pn.scale_bias},
        "conformal_q90_scale": float(np.quantile(w_rdf, 0.90)),
        "locked_hyperparams": {"k_modes": 40, "drop_p": 0.06, "shrink_tau": 0.015, "lam_vrex": 0.25, "multi_domain": True},
    }, ckpt_path)

    payload = {
        "phase": 2,
        "model": "CGF-Net v10 (Multi-Domain)",
        "elapsedSec": round(time.time() - t0, 2),
        "trainingPool": {"rdfStudio": int(n_tr), "wildPhone3d": int(len(w_sids)), "total": int(n_tr + len(w_sids))},
        "cv_rdf232": {"wholeRmseMm": float(w_rdf.mean()), "noseRmseMm": float(n_rdf.mean()), "scan5023RmsMm": float(s_rdf.mean()), "conformalQ90Mm": float(np.quantile(w_rdf, 0.90))},
        "cv_wildPhone464": {"wholeRmseMm": float(w_wild.mean()), "noseRmseMm": float(n_wild.mean())},
        "gateAlphaNull": {"rdfClean": float(np.mean(oof_an_rdf)), "wildPhone": float(np.mean(oof_an_wild)), "envCanonical": float(np.mean(oof_an_canon))},
        "totalFlips": int(total_flips),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
    }
    out_json = OUT_DIR / "phase2_multidomain.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {ckpt_path} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
