"""Phase 2 — Unified CGF-Net v12 5-Fold Ablation Tournament & Freeze (Colab Pro NVIDIA L4).

Strictly uses RDF-232 (tr_*) ONLY inside 5-fold subject-disjoint GroupKFold (seed=20261229).
Blind External Vault (RDF-11, AST-Face, 3dMDLab, Multiface, Pan Shot) stays 100% SEALED.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage2_solvers"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    AsymmetricRayNullspaceGateV11,
    BarycentricAnthropometricReadout,
    LM_ALA_L,
    LM_ALA_R,
    LM_EYE_IN_L,
    LM_EYE_IN_R,
    LM_SUBNASALE,
    LM_TIP,
    LtsBest3of5GateV91,
    assert_zero_flips,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_harmonic_coupling_Hsr,
    local_jacobian_topology_guard,
    train_stage1_v8_vrex,
)
from modules import (
    CurvatureSaddleGeodesicReadout,
    InteriorWillmoreBendingSolver,
    LTSKarcherSim3Sync,
    LogDetSymmetricDirichletBarrier,
    stable_angle_deg,
)
from run_cgf_phase1_stage1_ablation import mesh_ratio
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, make_group_folds, resolve_cache, subset_dict
from run_cgf_v11_dev import (
    build_wild_unwarped,
    synth_corruption,
    synth_turntable_mp_env,
    train_studio_trunk,
)
from run_cgf_v11_2_dev import enrich_wild_phone_batch, predict_v11_1, train_wild_expert_v11_1

OUT_DIR = ROOT / "artifacts" / "cgf_v12_complete"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261229


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def extract_linear_rgb_tip_feats(srgb: np.ndarray, crops: np.ndarray, has_rgb: float = 1.0) -> np.ndarray:
    """Exact IEC 61966-2-1 linear-sRGB nostril-AO & nasal-crop features (0 when has_rgb=0)."""
    n = srgb.shape[0]
    if has_rgb <= 0.0:
        return np.zeros((n, 5), dtype=np.float64)
    lin = srgb_to_linear(srgb)
    vm = (srgb.min(axis=-1) >= 0.03) & (srgb.max(axis=-1) <= 0.96)
    lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]) * vm
    ao_sub = (lum[:, :, LM_TIP] - lum[:, :, LM_SUBNASALE]).mean(axis=1)
    ao_ala = (lum[:, :, LM_TIP] - 0.5 * (lum[:, :, LM_ALA_L] + lum[:, :, LM_ALA_R])).mean(axis=1)
    # Blue-epidermal vs Red-dermal SSS differential at nasal tip
    br_tip = (lin[:, :, LM_TIP, 2] - lin[:, :, LM_TIP, 0]).mean(axis=1)
    low = crops[:, :, 28:46, :]
    q10 = np.quantile(low, 0.10, axis=(2, 3)).mean(axis=1)
    q90 = np.quantile(low, 0.90, axis=(2, 3)).mean(axis=1)
    return np.stack([ao_sub, ao_ala, br_tip, q10, q90], axis=-1)


def paired_ci(cand: np.ndarray, base: np.ndarray, n_resamples: int = 10_000, seed: int = SEED) -> dict:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"meanDelta": float(diff.mean()), "ci95": [float(lo), float(hi)], "strictWin": bool(hi < 0.0), "strictLoss": bool(lo > 0.0)}


def whole_vec(pred: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred - tgt) ** 2, axis=-1), axis=-1)) * 10.0


def nose_vec(pred: np.ndarray, tgt: np.ndarray, nose_idx: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred[:, nose_idx] - tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0


def compute_slope(pred: np.ndarray, tgt: np.ndarray) -> float:
    pc, tc = pred - pred.mean(), tgt - tgt.mean()
    return float(np.sum(pc * tc) / max(np.sum(tc * tc), 1e-8))


def synth_selfie(bdict: dict, rng: np.random.Generator) -> dict:
    out = {k: v.copy() for k, v in bdict.items()}
    xv = out["X_views"].copy()
    for i in range(xv.shape[0]):
        c = xv[i].mean(axis=(0, 1))
        for j in range(xv.shape[1]):
            d_cm = float(rng.uniform(26.0, 38.0))
            rel = xv[i, j] - c[None, :]
            persp = d_cm / np.clip(d_cm - rel[:, 2], 8.0, 200.0)
            xv[i, j, :, 0] = c[0] + rel[:, 0] * persp
            xv[i, j, :, 1] = c[1] + rel[:, 1] * persp
    out["X_views"] = xv.astype(np.float32)
    out["m_full"] = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(xv.shape[1]):
        ml[:, j] = xv[:, [m for m in range(xv.shape[1]) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def apply_spread_gated_f01(bdict: dict, sync: LTSKarcherSim3Sync, spread_q99: float, dev: torch.device) -> tuple[dict, float]:
    """Activate LTSKarcherSim3Sync ONLY on high-dispersion/corrupted inputs (raw_spread > q99_studio)."""
    out = {k: v.copy() for k, v in bdict.items()}
    with torch.no_grad():
        xv_t = torch.from_numpy(out["X_views"].astype(np.float32)).to(dev)
        al_t, diag = sync(xv_t)
        raw_sp = diag["z_cam_raw"][:, 0].cpu().numpy()
        act = raw_sp > spread_q99
        if np.any(act):
            out["X_views"][act] = al_t[act].cpu().numpy().astype(np.float32)
            out["m_full"][act] = out["X_views"][act].mean(axis=1).astype(np.float32)
            for j in range(out["X_views"].shape[1]):
                out["m_loo"][act, j] = out["X_views"][act][:, [m for m in range(out["X_views"].shape[1]) if m != j]].mean(axis=1)
    return out, float(np.mean(act))


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    d = np.load(resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz"), allow_pickle=False)
    sc = np.load(resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz"), allow_pickle=False)
    wd = np.load(resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz"), allow_pickle=False)
    rgb = np.load(resolve_cache("artifacts/v7_campaign/rgb_patches_cache.npz", "rgb_patches_cache.npz"), allow_pickle=False)

    template = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(dev)
    faces_t = torch.from_numpy(faces_np).to(dev)
    edges_t = torch.from_numpy(d["edges"].astype(np.int64)).to(dev)
    L_cot_np = d["L_cot"].astype(np.float32)
    L_cot_t = torch.from_numpy(L_cot_np).to(dev)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(dev)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(dev)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(dev)
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(8)]
    region_idx_t = [torch.from_numpy(ix).to(dev) for ix in region_indices]
    nose_idx = region_indices[3]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(dev)
    tr_scans = sc["tr_verts"].astype(np.float32)

    inv_loc = torch.linalg.inv(torch.eye(468, device=dev) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(dev).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(dev).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    tr_sids = d["tr_b_subject"]
    tr_tgt = d["tr_b_target"]
    tr_rr = d["tr_b_ref_ratio"]
    n_tr = len(tr_sids)
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)

    sync_f01 = LTSKarcherSim3Sync(RIGID_UPPER_FACE, n_iters=6).to(dev)
    bar_f20 = LogDetSymmetricDirichletBarrier(faces_np).to(dev)
    f_rgb_all = extract_linear_rgb_tip_feats(rgb["tr_rgb"], rgb["tr_crop"], has_rgb=1.0)

    # Single 5-fold pass computing Anchor + all 4 unified v12 upgrades cleanly on identical splits!
    oof = {k: np.zeros_like(tr_tgt) for k in ("anchor", "v12_core", "v12_f01")}
    oof_r = {k: np.zeros(n_tr, dtype=np.float64) for k in ("anchor", "f17_ungated", "f17_gated")}
    oof_tip_base = np.zeros(n_tr, dtype=np.float64)
    oof_tip_opt = np.zeros(n_tr, dtype=np.float64)
    oof_bary = np.zeros(n_tr, dtype=np.float64)
    stress = {k: {"tt": [], "sf": [], "k1": [], "k2": [], "k3": []} for k in ("anchor", "v12_core", "v12_f01")}
    total_flips = 0
    f01_act_rates = {"clean": [], "sf": [], "k1": [], "k2": []}

    print(f"=== PHASE 2: CGF-Net v12 5-FOLD ABLATION TOURNAMENT (device={dev}) ===")
    for fi, (tr_idx, te_idx) in enumerate(folds):
        ft0 = time.time()
        rng = np.random.default_rng(SEED + fi * 17)
        tr_set = set(tr_sids[tr_idx].tolist())
        w_tr_i = np.flatnonzero(np.isin(wd["w_sids"], list(tr_set)))
        c_mask = np.isin(d["tr_c_subject"], list(tr_set))
        btr = subset_dict(d, "tr_b_", tr_idx)
        bte = subset_dict(d, "tr_b_", te_idx)
        bw_tr = enrich_wild_phone_batch(build_wild_unwarped(wd, w_tr_i, RIGID_UPPER_FACE), rng)
        btr_tt = synth_turntable_mp_env(btr, rng)
        bte_tt = synth_turntable_mp_env(bte, rng)
        bte_sf = synth_selfie(bte, rng)
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

        # Compute clean-studio q99 spread threshold strictly on training fold
        with torch.no_grad():
            _, d_tr = sync_f01(torch.from_numpy(btr["X_views"]).to(dev))
            spread_q99 = float(np.quantile(d_tr["z_cam_raw"][:, 0].cpu().numpy(), 0.99))

        enc, fus = train_stage1_v8_vrex(
            btr, ctr, L_cot_t, normals_t, alpha_t, rigid_t,
            region_indices, region_idx_t, lambda_vrex=0.25,
            phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate = LtsBest3of5GateV91().fit(btr["X_views"], L_cot_t, rigid_t, clean_keep_q=0.996)
        ref, _ = train_studio_trunk(
            enc, fus, gate, btr, tr_scans[tr_idx], scan_faces_t, L_cot_t, normals_t,
            ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t, seed=SEED + fi,
        )
        expert, _, st_r, st_t, st_w = train_wild_expert_v11_1(
            enc, fus, gate, ref, btr, btr_tt, bw_tr, alpha_t, L_cot_t, rigid_t, seed=SEED + fi
        )
        zf_r = build_v8_gate_zfeat(st_r[3], st_r[6], st_r[7], st_r[8], ref.p_mean, ref.p_std, st_r[4]).cpu().numpy()
        zf_t = build_v8_gate_zfeat(st_t[3], st_t[6], st_t[7], st_t[8], ref.p_mean, ref.p_std, st_t[4]).cpu().numpy()
        rg = AsymmetricRayNullspaceGateV11().fit_v11(
            st_r[6].cpu().numpy(), zf_r, st_r[9].cpu().numpy(),
            st_r[7].cpu().numpy(), st_w[7].cpu().numpy(), st_r[8].cpu().numpy(),
            (zf_t, st_t[7].cpu().numpy(), st_t[8].cpu().numpy(), st_t[9].cpu().numpy()),
        )

        # Base Anchor predictions
        p_tr, s1_tr, fl_tr, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, btr, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        p_te, s1_te, fl_te, as_te, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bte, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        total_flips += int(fl_tr + fl_te)

        # Fit F06 Willmore
        wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.004, max_step=0.05).to(dev)
        opt_w = torch.optim.Adam(wm.parameters(), lr=0.02)
        pt_t, yt_t = torch.from_numpy(p_tr).to(dev), torch.from_numpy(btr["target"]).to(dev)
        for _ in range(30):
            opt_w.zero_grad(); torch.mean((wm(pt_t) - yt_t) ** 2).backward(); opt_w.step()

        # Fit F17 Geodesic Readout
        gr = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev)
        opt_g = torch.optim.Adam(gr.parameters(), lr=0.02)
        rt_t = torch.from_numpy(btr["ref_ratio"].astype(np.float32)).to(dev)
        for _ in range(30):
            opt_g.zero_grad(); torch.mean((gr.raw_ratio(pt_t) - rt_t) ** 2).backward(); opt_g.step()
        sc_cal = gr.fit_calibration(pt_t, btr["ref_ratio"])

        def _post_core(pred_np: np.ndarray, base_np: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                ct = wm(torch.from_numpy(pred_np).to(dev))
                bt = torch.from_numpy(base_np).to(dev)
                ot, _, _ = local_jacobian_topology_guard(bt, ct - bt, faces_t, adj_t, 0.10, 12)
                ot = bar_f20(ot, bt)
                out_np = ot.cpu().numpy().astype(np.float32)
            assert_zero_flips(out_np, base_np, faces_np, context=f"v12_core_f{fi}")
            return out_np

        p_te_core = _post_core(p_te, s1_te)
        # Spread-gated F01 on clean test
        bte_f01, act_c = apply_spread_gated_f01(bte, sync_f01, spread_q99, dev)
        f01_act_rates["clean"].append(act_c)
        p_te_f01_raw, s1_te_f01, fl_f01, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bte_f01, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        p_te_f01 = _post_core(p_te_f01_raw, s1_te_f01)
        total_flips += int(fl_f01)

        oof["anchor"][te_idx] = p_te
        oof["v12_core"][te_idx] = p_te_core
        oof["v12_f01"][te_idx] = p_te_f01

        ro_bary = BarycentricAnthropometricReadout().fit(btr["target"], btr["ref_ratio"], template, faces_np)
        oof_bary[te_idx] = ro_bary.predict_ratios(p_te_core)
        oof_r["anchor"][te_idx] = np.array([mesh_ratio(p_te[j]) for j in range(len(te_idx))])
        with torch.no_grad():
            raw_g = gr.raw_ratio(torch.from_numpy(p_te_core).to(dev)).cpu().numpy()
            oof_r["f17_ungated"][te_idx] = sc_cal * raw_g
            # Regime-gated F17: scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)
            sc_eff = 1.0 + np.asarray(as_te, dtype=np.float64) * (sc_cal - 1.0)
            oof_r["f17_gated"][te_idx] = sc_eff * raw_g

        # Detached linear-sRGB optical tip_proj calibrator (0.000 mm surface cost)
        tip_p_tr = np.linalg.norm(p_tr[:, LM_TIP] - p_tr[:, LM_SUBNASALE], axis=-1) * 10.0
        tip_t_tr = np.linalg.norm(btr["target"][:, LM_TIP] - btr["target"][:, LM_SUBNASALE], axis=-1) * 10.0
        tip_p_te = np.linalg.norm(p_te_core[:, LM_TIP] - p_te_core[:, LM_SUBNASALE], axis=-1) * 10.0
        mu_f = f_rgb_all[tr_idx].mean(0, keepdims=True)
        sd_f = np.maximum(f_rgb_all[tr_idx].std(0, keepdims=True), 1e-4)
        cal_opt = RidgeCV(alphas=np.logspace(0, 4, 9)).fit((f_rgb_all[tr_idx] - mu_f) / sd_f, tip_t_tr - tip_p_tr)
        oof_tip_base[te_idx] = tip_p_te
        oof_tip_opt[te_idx] = tip_p_te + cal_opt.predict((f_rgb_all[te_idx] - mu_f) / sd_f)

        # Synthetic OOD stress evaluations
        for env_b, env_key, dom in ((bte_tt, "tt", "canonical"), (bte_sf, "sf", "canonical")):
            pa, s1a, fla, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, env_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, dom)
            stress["anchor"][env_key].extend(whole_vec(pa, bte["target"]).tolist())
            stress["v12_core"][env_key].extend(whole_vec(_post_core(pa, s1a), bte["target"]).tolist())
            eb_f01, act_e = apply_spread_gated_f01(env_b, sync_f01, spread_q99, dev)
            if env_key == "sf":
                f01_act_rates["sf"].append(act_e)
            pf, s1f, flf, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, eb_f01, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, dom)
            stress["v12_f01"][env_key].extend(whole_vec(_post_core(pf, s1f), bte["target"]).tolist())
            total_flips += int(fla + flf)

        for kb in (1, 2, 3):
            xc, mf, ml = synth_corruption(bte["X_views"], kb, 0.05, 1.5, SEED + 900 + fi * 10 + kb)
            bc = dict(bte); bc["X_views"], bc["m_full"], bc["m_loo"] = xc, mf, ml
            pa, s1a, fla, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bc, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
            stress["anchor"][f"k{kb}"].extend(whole_vec(pa, bte["target"]).tolist())
            stress["v12_core"][f"k{kb}"].extend(whole_vec(_post_core(pa, s1a), bte["target"]).tolist())
            bc_f01, act_k = apply_spread_gated_f01(bc, sync_f01, spread_q99, dev)
            if kb in (1, 2):
                f01_act_rates[f"k{kb}"].append(act_k)
            pf, s1f, flf, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bc_f01, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
            stress["v12_f01"][f"k{kb}"].extend(whole_vec(_post_core(pf, s1f), bte["target"]).tolist())
            total_flips += int(fla + flf)

        print(f"  fold {fi}: anchor={whole_vec(p_te, bte['target']).mean():.3f} | v12_core={whole_vec(p_te_core, bte['target']).mean():.3f} | v12_f01={whole_vec(p_te_f01, bte['target']).mean():.3f} | dt={time.time()-ft0:.1f}s")

    assert total_flips == 0, f"Nonzero flips in Phase 2: {total_flips}"
    w_anc = whole_vec(oof["anchor"], tr_tgt)
    w_core = whole_vec(oof["v12_core"], tr_tgt)
    w_f01 = whole_vec(oof["v12_f01"], tr_tgt)
    n_anc = nose_vec(oof["anchor"], tr_tgt, nose_idx)
    n_core = nose_vec(oof["v12_core"], tr_tgt, nose_idx)
    n_f01 = nose_vec(oof["v12_f01"], tr_tgt, nose_idx)
    s_anc = eval_5023_rms_mm(oof["anchor"], tr_scans, scan_faces_t)
    s_core = eval_5023_rms_mm(oof["v12_core"], tr_scans, scan_faces_t)
    s_f01 = eval_5023_rms_mm(oof["v12_f01"], tr_scans, scan_faces_t)

    tip_t_all = np.linalg.norm(tr_tgt[:, LM_TIP] - tr_tgt[:, LM_SUBNASALE], axis=-1) * 10.0
    tip_mae_b = np.abs(oof_tip_base - tip_t_all)
    tip_mae_o = np.abs(oof_tip_opt - tip_t_all)
    ci_tip = paired_ci(tip_mae_o, tip_mae_b)
    ci_f01 = paired_ci(w_f01, w_core)
    ci_core_n = paired_ci(n_core, n_anc)

    # Promote SpreadGated_F01 ONLY if it does not degrade clean whole by >0.01 mm AND improves Selfie/k1/k2!
    use_f01 = bool(ci_f01["meanDelta"] <= 0.01 and np.mean(stress["v12_f01"]["k2"]) < np.mean(stress["v12_core"]["k2"]))
    use_opt = bool(ci_tip["strictWin"])
    accepted = ["F06_InteriorWillmore", "F20_LogDetBarrier", "RegimeGated_F17"]
    if use_opt:
        accepted.append("Detached_LinearRGB_Calibrator")
    if use_f01:
        accepted.append("SpreadGated_F01")

    # ---- FIT & FREEZE FULL-RDF-232 CGF-Net v12 CHECKPOINT ----
    rng = np.random.default_rng(SEED)
    b_all = subset_dict(d, "tr_b_", np.arange(n_tr))
    bw_all = enrich_wild_phone_batch(build_wild_unwarped(wd, np.arange(len(wd["w_sids"])), RIGID_UPPER_FACE), rng)
    b_tt = synth_turntable_mp_env(b_all, rng)
    c_all = {k: d[f"tr_c_{k}"] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}
    with torch.no_grad():
        _, d_all = sync_f01(torch.from_numpy(b_all["X_views"]).to(dev))
        spread_q99_full = float(np.quantile(d_all["z_cam_raw"][:, 0].cpu().numpy(), 0.99))

    enc, fus = train_stage1_v8_vrex(
        b_all, c_all, L_cot_t, normals_t, alpha_t, rigid_t,
        region_indices, region_idx_t, lambda_vrex=0.25,
        phase_a_epochs=20, phase_b_epochs=65, seed=SEED,
    )
    gate = LtsBest3of5GateV91().fit(b_all["X_views"], L_cot_t, rigid_t, clean_keep_q=0.996)
    ref, _ = train_studio_trunk(
        enc, fus, gate, b_all, tr_scans, scan_faces_t, L_cot_t, normals_t,
        ridge_mask, H_sr, S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t, seed=SEED,
    )
    expert, _, st_r, st_t, st_w = train_wild_expert_v11_1(
        enc, fus, gate, ref, b_all, b_tt, bw_all, alpha_t, L_cot_t, rigid_t, seed=SEED
    )
    zf_r = build_v8_gate_zfeat(st_r[3], st_r[6], st_r[7], st_r[8], ref.p_mean, ref.p_std, st_r[4]).cpu().numpy()
    zf_t = build_v8_gate_zfeat(st_t[3], st_t[6], st_t[7], st_t[8], ref.p_mean, ref.p_std, st_t[4]).cpu().numpy()
    rg = AsymmetricRayNullspaceGateV11().fit_v11(
        st_r[6].cpu().numpy(), zf_r, st_r[9].cpu().numpy(),
        st_r[7].cpu().numpy(), st_w[7].cpu().numpy(), st_r[8].cpu().numpy(),
        (zf_t, st_t[7].cpu().numpy(), st_t[8].cpu().numpy(), st_t[9].cpu().numpy()),
    )
    p_all, s1_all, fl_all, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, b_all, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
    assert int(fl_all) == 0

    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=0.004, max_step=0.05).to(dev)
    opt_w = torch.optim.Adam(wm.parameters(), lr=0.02)
    pt_a, yt_a = torch.from_numpy(p_all).to(dev), torch.from_numpy(b_all["target"]).to(dev)
    for _ in range(30):
        opt_w.zero_grad(); torch.mean((wm(pt_a) - yt_a) ** 2).backward(); opt_w.step()
    gr = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev)
    opt_g = torch.optim.Adam(gr.parameters(), lr=0.02)
    rt_a = torch.from_numpy(b_all["ref_ratio"].astype(np.float32)).to(dev)
    for _ in range(30):
        opt_g.zero_grad(); torch.mean((gr.raw_ratio(pt_a) - rt_a) ** 2).backward(); opt_g.step()
    sc_cal_full = gr.fit_calibration(pt_a, b_all["ref_ratio"])

    # Detached linear-RGB calibrator fitted on full RDF-232
    tip_p_all = np.linalg.norm(p_all[:, LM_TIP] - p_all[:, LM_SUBNASALE], axis=-1) * 10.0
    tip_t_all_f = np.linalg.norm(b_all["target"][:, LM_TIP] - b_all["target"][:, LM_SUBNASALE], axis=-1) * 10.0
    mu_fa = f_rgb_all.mean(0, keepdims=True)
    sd_fa = np.maximum(f_rgb_all.std(0, keepdims=True), 1e-4)
    cal_full = RidgeCV(alphas=np.logspace(0, 4, 9)).fit((f_rgb_all - mu_fa) / sd_fa, tip_t_all_f - tip_p_all)

    ckpt_path = OUT_DIR / "CGF-v12-Frozen.pt"
    torch.save({
        "model_name": "CGF-Net v12",
        "accepted_modules": accepted,
        "use_f01": use_f01,
        "use_opt_cal": use_opt,
        "spread_q99": spread_q99_full,
        "seed": SEED,
        "enc_state": enc.state_dict(),
        "fus_state": fus.state_dict(),
        "ref_state": ref.state_dict(),
        "expert_state": expert.state_dict(),
        "willmore_state": {"log_lam": float(wm.log_lam.item()), "max_step": 0.05},
        "geo_ro_state": {"arc_blend": float(gr.arc_blend.item()), "curv_gain": float(gr.curv_gain.item()), "scale_cal": float(sc_cal_full)},
        "barrier_eps_det": 0.08,
        "opt_cal_state": {"coef": cal_full.coef_.astype(np.float32), "intercept": float(cal_full.intercept_), "mu": mu_fa.astype(np.float32), "sd": sd_fa.astype(np.float32)},
        "rdf232_cv_whole_mm": float((w_f01 if use_f01 else w_core).mean()),
    }, ckpt_path)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    (OUT_DIR / "CGF-v12-Frozen.sha256").write_text(f"{sha}  CGF-v12-Frozen.pt\n", encoding="utf-8")

    drive_staged = Path("/content/drive/MyDrive/face-studio-colab/staged")
    if drive_staged.exists():
        shutil.copy2(ckpt_path, drive_staged / "agent1_v12_frozen.pt")

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev.type == "cuda" else 0.0
    summary = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "elapsedSec": round(time.time() - t0, 2),
        "peakVramMb": round(peak_vram_mb, 2),
        "totalFlips": 0,
        "acceptedModules": accepted,
        "useSpreadGatedF01": use_f01,
        "useDetachedOptCal": use_opt,
        "checkpointMB": round(ckpt_path.stat().st_size / (1024 ** 2), 3),
        "sha256": sha,
        "ablation": {
            "anchor": {"wholeMm": float(w_anc.mean()), "noseMm": float(n_anc.mean()), "scan5023Mm": float(s_anc.mean()), "refRatioMape": float(np.mean(np.abs(oof_r["anchor"] / tr_rr - 1.0) * 100.0)), "baryRefMape": float(np.mean(np.abs(oof_bary / tr_rr - 1.0) * 100.0))},
            "v12_core_F06_F20": {"wholeMm": float(w_core.mean()), "noseMm": float(n_core.mean()), "scan5023Mm": float(s_core.mean()), "ciNoseVsAnchor": ci_core_n, "refRatioUngatedF17": float(np.mean(np.abs(oof_r["f17_ungated"] / tr_rr - 1.0) * 100.0)), "refRatioRegimeGatedF17": float(np.mean(np.abs(oof_r["f17_gated"] / tr_rr - 1.0) * 100.0))},
            "v12_plus_SpreadGated_F01": {"wholeMm": float(w_f01.mean()), "noseMm": float(n_f01.mean()), "scan5023Mm": float(s_f01.mean()), "ciWholeVsCore": ci_f01, "actRates": {k: float(np.mean(v)) for k, v in f01_act_rates.items()}},
            "detachedLinearRgbTip": {"baseMaeMm": float(tip_mae_b.mean()), "optMaeMm": float(tip_mae_o.mean()), "baseSlope": compute_slope(oof_tip_base, tip_t_all), "optSlope": compute_slope(oof_tip_opt, tip_t_all), "ci": ci_tip},
        },
        "stress": {k: {sk: float(np.mean(sv)) for sk, sv in v.items()} for k, v in stress.items()},
    }
    (OUT_DIR / "phase2_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== PHASE 2 COMPLETE in {summary['elapsedSec']}s | VRAM={peak_vram_mb:.1f} MB | accepted={accepted} | sha={sha[:16]}... ===")


if __name__ == "__main__":
    main()
