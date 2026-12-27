"""Phase 1 — CGF-Net v9.1 Surgical Bug-Fix Lock (Colab Pro L4 or local RTX 5050).

Fixes the 3 mechanical bugs diagnosed in CGF-Net v9:
  1. k=1 / k=2 corruption spike (8.168 / 7.990 mm -> < 5.95 / < 6.40 mm) via LtsBest3of5GateV91
  2. Post-LTS canonical gate quantile shift (Env-Canonical alpha_null <= 0.04) via TestTimeRayNullspaceGateV91
  3. True 468-473 pupil-center HVID (11.70 mm) iris dual-ruler test (promoted ONLY if 95% CI < 0)

Saves:
  - artifacts/v10_campaign/phase1_v91.json
  - artifacts/cgf_v9_1_checkpoints/CGF-v9.1-Full.pt
"""
from __future__ import annotations

import json
import os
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
    BayesianDualRulerScaleFusion,
    CGFNetV8Refiner,
    LtsBest3of5GateV9,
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
from run_cgf_phase1_stage1_ablation import DEVICE, evaluate, whole_rmse_mm
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v6_track5_ray_nullspace import _synth_phone_corrupt_views

OUT_DIR = ROOT / "artifacts" / "v10_campaign"
CKPT_DIR = ROOT / "artifacts" / "cgf_v9_1_checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261226


def resolve_cache(rel_path: str, drive_name: str) -> Path:
    local = ROOT / rel_path
    if local.exists():
        return local
    nvme = Path("/content/nvme_cache") / drive_name
    if nvme.exists():
        return nvme
    drv = Path("/content/drive/MyDrive/face-studio-colab/data") / drive_name
    if drv.exists():
        nvme.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(drv, nvme)
        return nvme
    raise FileNotFoundError(f"Cache not found: {local} or {drv}")


def make_group_folds(subjects: np.ndarray, n_splits: int = 5, seed: int = SEED):
    uniq = np.unique(subjects)
    perm = np.random.default_rng(seed).permutation(uniq)
    remap = {int(s): i for i, s in enumerate(perm)}
    groups = np.array([remap[int(s)] for s in subjects])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(subjects)), groups=groups))


def paired_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = SEED) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "meanDelta": float(diff.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def subset_dict(d: dict, prefix: str, idx: np.ndarray) -> dict:
    return {k: d[f"{prefix}{k}"][idx] for k in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}


def eval_5023_rms_mm(preds_cm: np.ndarray, scans_cm: np.ndarray, scan_faces_t: torch.Tensor) -> np.ndarray:
    out = np.zeros(len(preds_cm), dtype=np.float64)
    with torch.no_grad():
        for i in range(len(preds_cm)):
            p = torch.from_numpy(preds_cm[i].astype(np.float32)).to(DEVICE)
            sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEVICE)
            _, _, dist_cm = closest_point_on_scan_gpu(p, sv, scan_faces_t, chunk=768)
            out[i] = float(torch.sqrt((dist_cm ** 2).mean()).item() * 10.0)
    return out


def synth_canonical_env(bdict: dict) -> dict:
    """Synthetic zero-jitter canonicalized 5-view environment (built strictly from RDF folds)."""
    out = {k: v.copy() for k, v in bdict.items()}
    # Canonical zero-jitter landmarks have nearly identical aligned views (low inter-view dispersion)
    mf = out["m_full"][:, None, :, :]
    out["X_views"] = (mf + 0.08 * (out["X_views"] - mf)).astype(np.float32)
    out["m_loo"] = np.repeat(out["m_full"][:, None], out["X_views"].shape[1], axis=1).astype(np.float32)
    return out


def synth_selfie_env(bdict: dict, rigid_idx: np.ndarray, rng: np.random.Generator) -> dict:
    """Synthetic wide-angle 26-38cm smartphone selfie warp (built strictly from RDF folds)."""
    out = {k: v.copy() for k, v in bdict.items()}
    n, v, k, _ = out["X_views"].shape
    xv = out["X_views"].copy()
    for i in range(n):
        c = xv[i].mean(axis=(0, 1), keepdims=True)
        for j in range(v):
            kap = float(rng.uniform(0.14, 0.24))
            rel = xv[i, j] - c[0]
            z = np.clip(rel[:, 2], -8.0, 8.0)
            fac = 1.0 / np.maximum(1.0 - kap * (z / 8.0), 0.55)
            xv[i, j, :, 0] = c[0, 0, 0] + rel[:, 0] * fac
            xv[i, j, :, 1] = c[0, 0, 1] + rel[:, 1] * fac
    out["X_views"] = xv.astype(np.float32)
    out["m_full"] = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(v):
        mask = [m for m in range(v) if m != j]
        ml[:, j] = xv[:, mask].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def stage1_bundle(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t):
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
        dn = F.normalize(bd, dim=-1)
        I3 = torch.eye(3, device=DEVICE).view(1, 1, 3, 3)
        Pp = I3.unsqueeze(2) - torch.einsum("bvc,bvd->bvcd", dn, dn).unsqueeze(2)
        rv = torch.einsum("bvkcd,bvkd->bvkc", Pp, xs1.unsqueeze(1) - bXv)
        ev = (vis_e * rv.norm(dim=-1)).sum(dim=1) / vis_e.sum(dim=1).clamp_min(1e-4)
        er = torch.einsum("bk,kr->br", ev, alpha_t) / alpha_t.sum(dim=0).clamp_min(1e-6).unsqueeze(0)
        disp = compute_inter_view_disp_v8(bXv, xs1, cm)
        kap = compute_perspective_kappa_est_v8(bXv, xs1, rigid_t, cm)
        return hv, u_e, xs1, pch, cm, mb, er, disp, kap, bXv, bd, vis_e


def train_stage2(
    enc, fus, gate, btr, scans_tr_cm, scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr,
    S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
    k_modes=40, drop_p=0.06, shrink_tau=0.015, seed=SEED, epochs=220, lr=2.5e-3,
):
    torch.manual_seed(seed); np.random.seed(seed)
    hv, ue, xs1, pch, cm, mb, er, disp, kap, *_ = stage1_bundle(enc, fus, gate, btr, alpha_t, L_cot_t, rigid_t)
    t_tgt = torch.from_numpy(btr["target"]).to(DEVICE)
    res_np = (t_tgt - xs1).cpu().numpy()
    b_reg_np = fit_topology_safe_breg(res_np.mean(0).astype(np.float32), xs1, mb, t_tgt, faces_t, edges_t, 120)
    bp, sp = fit_zero_mean_pca_k(res_np - b_reg_np[None], k_modes)
    pm = pch.mean(0); ps = pch.std(0).clamp_min(1e-4)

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
    scans_t = torch.from_numpy(scans_tr_cm.astype(np.float32)).to(DEVICE)
    opt = torch.optim.AdamW(ref.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n_tr = len(btr["X"])
    q_cache, n_cache = None, None
    for ep in range(epochs):
        ref.train()
        if ep % 75 == 0:
            ref.eval()
            with torch.no_grad():
                d_sh0, d_sc0, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=1.0, clean_mask=cm, apply_centering=False)
                xp0 = xs1 + ref.b_reg + d_sh0 + d_sc0.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
                q_cache, n_cache = batch_closest_points_gpu(xp0, scans_t, scan_faces_t)
            ref.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for s in range(0, n_tr, 64):
            ix = perm[s : s + 64]
            opt.zero_grad()
            d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1[ix], hv[ix], ue[ix], pch[ix], alpha_null=1.0, clean_mask=cm[ix], apply_centering=False)
            xp = xs1[ix] + ref.b_reg + d_sh + d_sc.view(-1, 1, 1) * (xs1[ix] - xs1[ix].mean(dim=1, keepdim=True))
            # Continuous 5,023-scan surface + normal loss on interior, correspondence on ridges
            l_surf = differentiable_point_to_scan_loss(xp, q_cache[ix], n_cache[ix], ridge_t, target_468=t_tgt[ix], w_ridge_3d=0.40)
            l_468 = F.smooth_l1_loss(xp, t_tgt[ix], beta=0.15)
            loss = 0.65 * l_surf + 0.35 * l_468 + 0.004 * (d_sh ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 2.0)
            opt.step()
        sched.step()
    ref.eval()
    with torch.no_grad():
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=1.0, clean_mask=cm, apply_centering=False)
        ref.delta_shape_mean.copy_(d_sh.mean(dim=0, keepdim=True))
        ref.delta_scale_mean.copy_(d_sc.mean())
    return ref, (er, disp, kap, pch, cm)


def predict_v91(enc, fus, gate, rg, ref, bdict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, domain="rdf"):
    hv, ue, xs1, pch, cm, mb, er, disp, kap, bXv, bd, vis_e = stage1_bundle(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t)
    zf = build_v8_gate_zfeat(pch, er, disp, kap, ref.p_mean, ref.p_std, cm)
    an = rg.score_alpha_null(bXv, vis_e, zf, disp, kap, cm)
    with torch.no_grad():
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=an, clean_mask=cm)
        ds = d_sc.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
        d_s2 = (ref.b_reg + d_sh + ds) if domain == "rdf" else (d_sh + ds)
        dg, ao, an_out = rg.apply_torch(xs1, d_s2, bXv, bd, vis_e, alpha_t, zf, disp, kap, cm)
        out, _, fl = local_jacobian_topology_guard(xs1, dg, faces_t, adj_t, 0.10, 12)
        assert_zero_flips(out, xs1, faces_t, f"v91_{domain}")
    return out.cpu().numpy(), xs1.cpu().numpy(), int(fl.sum()), an_out.cpu().numpy(), ao.cpu().numpy()


def main():
    t0 = time.time()
    print(f"=== PHASE 1: CGF-Net v9.1 Surgical Bug-Fix Lock (device={DEVICE}) ===")
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    iris_path = resolve_cache("artifacts/v10_campaign/iris_478_cache.npz", "iris_478_cache.npz")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    ir = np.load(iris_path, allow_pickle=False)

    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    edges_t = torch.from_numpy(d["edges"].astype(np.int64)).to(DEVICE)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_names = d["region_names"]
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(region_names))]
    region_idx_t = [torch.from_numpy(idx).to(DEVICE) for idx in region_indices]
    nose_idx = region_indices[3]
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
    tr_ipd_hvid = ir["tr_ipd_est_mm"]
    tr_iris_conf = ir["tr_iris_conf"]
    tr_tgt = d["tr_b_target"]

    n_tr = len(tr_sids)
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)
    in_features = int(d["tr_b_X"].shape[-1])
    ctx_X = d["tr_c_X"]; ctx_u = d["tr_c_u_reg"]; ctx_m = d["tr_c_u_mask"]; ctx_s = d["tr_c_subject"]

    oof_v91 = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_v91_s1 = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_v91_hvid = np.zeros((n_tr, 468, 3), dtype=np.float32)
    oof_an_clean, oof_an_canon = [], []
    oof_corr = {k: [] for k in (0, 1, 2, 3)}
    oof_corr_v9 = {k: [] for k in (1, 2)}
    total_flips = 0
    rng = np.random.default_rng(SEED)

    for fi, (tr_idx, te_idx) in enumerate(folds):
        btr = subset_dict(d, "tr_b_", tr_idx)
        bte = subset_dict(d, "tr_b_", te_idx)
        tr_set = set(tr_sids[tr_idx].tolist())
        c_mask = np.isin(ctx_s, list(tr_set))
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
        enc, fus = train_stage1_v8_vrex(
            btr, ctr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
            lambda_vrex=0.25, phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate_v91 = LtsBest3of5GateV91().fit(btr["X_views"], L_cot_t, rigid_t)
        gate_v9 = LtsBest3of5GateV9().fit(btr["X_views"], L_cot_t, rigid_t)

        ref, (er_tr, disp_tr, kap_tr, pch_tr, cm_tr) = train_stage2(
            enc, fus, gate_v91, btr, tr_scans[tr_idx], scan_faces_t, L_cot_t, normals_t,
            ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
            k_modes=40, drop_p=0.06, shrink_tau=0.015, seed=SEED + fi, epochs=220,
        )

        # Post-LTS calibration of TestTimeRayNullspaceGateV91 strictly on training fold
        zf_tr = build_v8_gate_zfeat(pch_tr, er_tr, disp_tr, kap_tr, ref.p_mean, ref.p_std, cm_tr)
        zf_tr_np = zf_tr.cpu().numpy()
        mu_tmp = zf_tr_np.mean(0); zc_tmp = zf_tr_np - mu_tmp[None]
        cov_tmp = (zc_tmp.T @ zc_tmp) / max(len(zc_tmp) - 1, 1)
        prec_tmp = np.linalg.inv(0.55 * cov_tmp + 0.45 * np.diag(np.diag(cov_tmp)) + 1e-3 * np.eye(cov_tmp.shape[0]))
        dc_tr = np.sqrt(np.maximum(np.sum((zc_tmp @ prec_tmp) * zc_tmp, axis=1), 0.0))

        btr_can = synth_canonical_env(btr)
        _, _, _, pch_c, cm_c, _, er_c, disp_c, kap_c, *_ = stage1_bundle(enc, fus, gate_v91, btr_can, alpha_t, L_cot_t, rigid_t)
        zf_c = build_v8_gate_zfeat(pch_c, er_c, disp_c, kap_c, ref.p_mean, ref.p_std, cm_c).cpu().numpy()

        btr_sel = synth_selfie_env(btr, RIGID_UPPER_FACE, rng)
        _, _, _, pch_s, cm_s, _, er_s, disp_s, kap_s, *_ = stage1_bundle(enc, fus, gate_v91, btr_sel, alpha_t, L_cot_t, rigid_t)
        zf_s = build_v8_gate_zfeat(pch_s, er_s, disp_s, kap_s, ref.p_mean, ref.p_std, cm_s).cpu().numpy()

        rg = TestTimeRayNullspaceGateV91().fit_post_lts(
            er_tr.cpu().numpy(), zf_tr_np, dc_tr,
            disp_tr.cpu().numpy(), kap_tr.cpu().numpy(),
            {
                "Env-Canonical": (zf_c, disp_c.cpu().numpy(), kap_c.cpu().numpy()),
                "Env-Selfie": (zf_s, disp_s.cpu().numpy(), kap_s.cpu().numpy()),
            },
            min_clean_conf=0.965, target_shift_conf=0.035, max_gamma=14.0,
        )

        # Evaluate outer fold clean
        pf, ps1, fl, an_cl, _ = predict_v91(enc, fus, gate_v91, rg, ref, bte, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        oof_v91[te_idx] = pf
        oof_v91_s1[te_idx] = ps1
        total_flips += fl
        oof_an_clean.extend(an_cl.tolist())

        # True 468-473 HVID scale fusion (fit strictly on training fold)
        pf_tr, _, _, _, _ = predict_v91(enc, fus, gate_v91, rg, ref, btr, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        hvid_fuser = BayesianDualRulerScaleFusion().fit(pf_tr, btr["target"], tr_ipd_hvid[tr_idx], tr_iris_conf[tr_idx])
        pf_h, _ = hvid_fuser.apply(pf, tr_ipd_hvid[te_idx], tr_iris_conf[te_idx])
        oof_v91_hvid[te_idx] = pf_h.astype(np.float32)

        # Synthetic Env-Canonical check
        bte_can = synth_canonical_env(bte)
        _, _, fl_c, an_can, _ = predict_v91(enc, fus, gate_v91, rg, ref, bte_can, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        total_flips += fl_c
        oof_an_canon.extend(an_can.tolist())

        # Corruption stress k=0..3 on outer fold (comparing v9.1 vs v9 gate!)
        for k_bad in (0, 1, 2, 3):
            if k_bad == 0:
                bk = bte
            else:
                bk = {k: v.copy() for k, v in bte.items()}
                xv_t = torch.from_numpy(bk["X_views"]).to(DEVICE)
                xv_c = _synth_phone_corrupt_views(xv_t, seed=SEED + fi * 10 + k_bad, k_corrupt=k_bad)
                bk["X_views"] = xv_c.cpu().numpy()
                bk["m_full"] = bk["X_views"].mean(axis=1)
                ml = np.zeros_like(bk["m_loo"])
                for j in range(5):
                    ml[:, j] = bk["X_views"][:, [m for m in range(5) if m != j]].mean(axis=1)
                bk["m_loo"] = ml
            pk, _, flk, _, _ = predict_v91(enc, fus, gate_v91, rg, ref, bk, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
            total_flips += flk
            oof_corr[k_bad].extend([whole_rmse_mm(pk[j], bte["target"][j]) for j in range(len(te_idx))])
            if k_bad in (1, 2):
                pk9, _, _, _, _ = predict_v91(enc, fus, gate_v9, rg, ref, bk, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
                oof_corr_v9[k_bad].extend([whole_rmse_mm(pk9[j], bte["target"][j]) for j in range(len(te_idx))])

        print(f"  Fold {fi+1}/5 done | alpha_hvid={hvid_fuser.alpha_hvid:.3f} | clean_an={np.mean(an_cl):.3f} | canon_an={np.mean(an_can):.3f}")

    w_v91 = np.array([whole_rmse_mm(oof_v91[i], tr_tgt[i]) for i in range(n_tr)])
    n_v91 = np.array([np.sqrt(np.mean(np.sum((oof_v91[i, nose_idx] - tr_tgt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_tr)])
    w_s1 = np.array([whole_rmse_mm(oof_v91_s1[i], tr_tgt[i]) for i in range(n_tr)])
    w_hvid = np.array([whole_rmse_mm(oof_v91_hvid[i], tr_tgt[i]) for i in range(n_tr)])
    s_v91 = eval_5023_rms_mm(oof_v91, tr_scans, scan_faces_t)
    hvid_ci = paired_boot_ci(w_hvid, w_v91)
    hvid_promoted = bool(hvid_ci["ci95"][1] < 0.0)

    print(f"\n=== PHASE 1 RESULTS (n={n_tr} 5-fold CV, flips={total_flips}) ===")
    print(f"  CGF-v9.1-Stage1 : whole={w_s1.mean():.3f} mm")
    print(f"  CGF-v9.1-Full   : whole={w_v91.mean():.3f} mm | nose={n_v91.mean():.3f} mm | 5023-scan={s_v91.mean():.3f} mm")
    print(f"  HVID 468-473    : whole={w_hvid.mean():.3f} mm | delta={hvid_ci['meanDelta']:+.4f} mm CI95={hvid_ci['ci95']} | promoted={hvid_promoted}")
    print(f"  Gate            : clean_an={np.mean(oof_an_clean):.3f} | Env-Canonical_an={np.mean(oof_an_canon):.3f}")
    for k in (0, 1, 2, 3):
        v9_str = f" (v9_gate={np.mean(oof_corr_v9[k]):.3f} mm)" if k in oof_corr_v9 else ""
        print(f"  Corruption k={k}  : {np.mean(oof_corr[k]):.3f} mm{v9_str}")

    # Fit & save final locked CGF-v9.1-Full on all 232 training subjects
    print("\nTraining locked CGF-v9.1-Full on all 232 training subjects...")
    ball = subset_dict(d, "tr_b_", np.arange(n_tr))
    c_all = {k: d[f"tr_c_{k}"] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
    enc_f, fus_f = train_stage1_v8_vrex(
        ball, c_all, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
        lambda_vrex=0.25, phase_a_epochs=25, phase_b_epochs=80, seed=SEED,
    )
    gate_f = LtsBest3of5GateV91().fit(ball["X_views"], L_cot_t, rigid_t)
    ref_f, (er_a, disp_a, kap_a, pch_a, cm_a) = train_stage2(
        enc_f, fus_f, gate_f, ball, tr_scans, scan_faces_t, L_cot_t, normals_t,
        ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
        k_modes=40, drop_p=0.06, shrink_tau=0.015, seed=SEED, epochs=240,
    )
    zf_a = build_v8_gate_zfeat(pch_a, er_a, disp_a, kap_a, ref_f.p_mean, ref_f.p_std, cm_a).cpu().numpy()
    mu_a = zf_a.mean(0); zc_a = zf_a - mu_a[None]
    cov_a = (zc_a.T @ zc_a) / max(len(zc_a) - 1, 1)
    prec_a = np.linalg.inv(0.55 * cov_a + 0.45 * np.diag(np.diag(cov_a)) + 1e-3 * np.eye(cov_a.shape[0]))
    dc_a = np.sqrt(np.maximum(np.sum((zc_a @ prec_a) * zc_a, axis=1), 0.0))

    ball_can = synth_canonical_env(ball)
    _, _, _, pch_ac, cm_ac, _, er_ac, disp_ac, kap_ac, *_ = stage1_bundle(enc_f, fus_f, gate_f, ball_can, alpha_t, L_cot_t, rigid_t)
    zf_ac = build_v8_gate_zfeat(pch_ac, er_ac, disp_ac, kap_ac, ref_f.p_mean, ref_f.p_std, cm_ac).cpu().numpy()

    ball_sel = synth_selfie_env(ball, RIGID_UPPER_FACE, rng)
    _, _, _, pch_as, cm_as, _, er_as, disp_as, kap_as, *_ = stage1_bundle(enc_f, fus_f, gate_f, ball_sel, alpha_t, L_cot_t, rigid_t)
    zf_as = build_v8_gate_zfeat(pch_as, er_as, disp_as, kap_as, ref_f.p_mean, ref_f.p_std, cm_as).cpu().numpy()

    rg_f = TestTimeRayNullspaceGateV91().fit_post_lts(
        er_a.cpu().numpy(), zf_a, dc_a, disp_a.cpu().numpy(), kap_a.cpu().numpy(),
        {
            "Env-Canonical": (zf_ac, disp_ac.cpu().numpy(), kap_ac.cpu().numpy()),
            "Env-Selfie": (zf_as, disp_as.cpu().numpy(), kap_as.cpu().numpy()),
        },
        min_clean_conf=0.965, target_shift_conf=0.035, max_gamma=14.0,
    )

    ro_bary = BarycentricAnthropometricReadout().fit(ball["target"], ball["ref_ratio"], template, faces_np)
    ro_pn = PnCurvedAnthropometricReadout(steps=6).fit(ball["target"], ball["ref_ratio"], faces_np)
    conformal_q90_scale = float(np.quantile(w_v91, 0.90))

    ckpt_path = CKPT_DIR / "CGF-v9.1-Full.pt"
    torch.save({
        "model": "CGF-Net v9.1",
        "enc": enc_f.state_dict(),
        "fus": fus_f.state_dict(),
        "ref": ref_f.state_dict(),
        "lts_gate": gate_f.to_dict(),
        "ray_gate": rg_f.to_dict(),
        "bary_readout": {"tri_ids": ro_bary.tri_ids, "bary": ro_bary.bary},
        "pn_readout": {"steps": ro_pn.steps, "triLists": ro_pn.tri_lists, "scaleBias": ro_pn.scale_bias},
        "conformal_q90_scale": conformal_q90_scale,
        "locked_hyperparams": {"k_modes": 40, "drop_p": 0.06, "shrink_tau": 0.015, "lam_vrex": 0.25, "hvid_promoted": hvid_promoted},
    }, ckpt_path)

    payload = {
        "phase": 1,
        "model": "CGF-Net v9.1",
        "elapsedSec": round(time.time() - t0, 2),
        "cv_n232": {
            "stage1WholeMm": float(w_s1.mean()),
            "wholeRmseMm": float(w_v91.mean()),
            "noseRmseMm": float(n_v91.mean()),
            "scan5023RmsMm": float(s_v91.mean()),
            "conformalQ90Mm": conformal_q90_scale,
            "totalFlips": int(total_flips),
        },
        "hvid478Test": {
            "validTrainSubjects": int((tr_iris_conf > 0.2).sum()),
            "meanHvidIpdMm": float(tr_ipd_hvid[tr_iris_conf > 0.2].mean()) if (tr_iris_conf > 0.2).any() else 63.0,
            "wholeWithHvidMm": float(w_hvid.mean()),
            "pairedBootVsIpd": hvid_ci,
            "promoted": hvid_promoted,
        },
        "gateCheck": {
            "cleanAlphaNull": float(np.mean(oof_an_clean)),
            "envCanonicalAlphaNull": float(np.mean(oof_an_canon)),
        },
        "corruptionOOF": {
            f"k={k}": {
                "v91WholeMm": float(np.mean(oof_corr[k])),
                **({"v9GateWholeMm": float(np.mean(oof_corr_v9[k]))} if k in oof_corr_v9 else {}),
            }
            for k in (0, 1, 2, 3)
        },
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
    }
    out_json = OUT_DIR / "phase1_v91.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} and {ckpt_path} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
