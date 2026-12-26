"""Track 1 — Continuous Point-to-5,023-Triangle Scan Training + De-Underfitting.

Builds artifacts/v9_campaign/rdf_5023_scan_cache.npz (strictly RDF-232 + RDF-11) and runs
5-fold subject-disjoint GroupKFold comparing:
  - v8_baseline   (drop_p=0.28, shrink_tau=0.05, lam_vrex=1.0, vertex loss)
  - v9_deunderfit (drop_p=0.06, shrink_tau=0.015, lam_vrex=0.25, vertex loss)
  - v9_5023_surf  (drop_p=0.06, shrink_tau=0.015, lam_vrex=0.25, Point-to-5,023-Scan normal loss!)
  - v9_e3_control (unsupervised random-attention control on exact same v9 Stage 1 & 5,023 scan loss)

Reports BOTH mapped-468 RMSE AND exact continuous 5,023-vertex scan point-to-triangle distance
with 10,000-resample paired bootstrap 95% CIs vs v9_e3_control.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    LtsBest3of5GateV9,
    assert_zero_flips,
    batch_closest_points_gpu,
    build_fiber_bundle_masks,
    closest_point_on_scan_gpu,
    compute_harmonic_coupling_Hsr,
    compute_parallax_features_v8,
    compute_profile_and_frontal_chords_v8,
    differentiable_point_to_scan_loss,
    load_rdf_5023_scans_in_model_cm,
    local_jacobian_topology_guard,
    train_stage1_v8_vrex,
)
from run_cgf_v3_suite import fit_topology_safe_breg
from run_cgf_v4_phase3_pareto import fit_zero_mean_pca_k
from run_cgf_phase1_stage1_ablation import (
    CACHE_PATH,
    DEVICE,
    evaluate,
)
from sklearn.model_selection import GroupKFold

def make_group_folds(subjects, n_splits=5, seed=20261226):
    uniq = np.unique(subjects)
    perm = np.random.default_rng(seed).permutation(uniq)
    remap = {int(s): i for i, s in enumerate(perm)}
    groups = np.array([remap[int(s)] for s in subjects])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(subjects)), groups=groups))
from run_cgf_v5_1_paper_lock import build_2ring_mask

OUT_DIR = ROOT / "artifacts" / "v9_campaign"
OUT_JSON = OUT_DIR / "track1_dense_scan.json"
SEED = 20261226


def paired_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261226) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "meanDelta": float(diff.mean()),
        "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def eval_5023_surface_mm(preds_cm: np.ndarray, scans_cm: np.ndarray, faces_t: torch.Tensor) -> np.ndarray:
    """Exact point-to-5,023-triangle RMS distance (mm) per subject."""
    out = np.zeros(len(preds_cm), dtype=np.float64)
    with torch.no_grad():
        for i in range(len(preds_cm)):
            p = torch.from_numpy(preds_cm[i].astype(np.float32)).to(DEVICE)
            sv = torch.from_numpy(scans_cm[i].astype(np.float32)).to(DEVICE)
            _, _, dist_cm = closest_point_on_scan_gpu(p, sv, faces_t, chunk=768)
            out[i] = float(torch.sqrt((dist_cm ** 2).mean()).item() * 10.0)
    return out


def _stage1_bundle_v9(enc, fus, gate, bdict, alpha_t, L_cot_t, rigid_t):
    with torch.no_grad():
        bX = torch.from_numpy(bdict["X"]).to(DEVICE)
        bXv = torch.from_numpy(bdict["X_views"]).to(DEVICE)
        bd = torch.from_numpy(bdict["d_rays"]).to(DEVICE)
        bvis = torch.from_numpy(bdict["vis"]).to(DEVICE)
        bm = torch.from_numpy(bdict["m_full"]).to(DEVICE)
        bloo = torch.from_numpy(bdict["m_loo"]).to(DEVICE)
        hv, ub = enc(bX)
        if gate is not None:
            cm, mb, vis_e, loo_e, u_e = gate.apply(bXv, bd, bvis, bm, bloo, ub, L_cot_t, rigid_t)
        else:
            cm = torch.ones((len(bX), bXv.shape[1]), device=DEVICE)
            mb, vis_e, loo_e, u_e = bm, bvis, bloo, ub
        xs1, _, xst, lmin, _, _ = fus(bXv, bd, vis_e, mb, loo_e, u_e, alpha_t)
        par = compute_parallax_features_v8(xs1, xst, lmin, bd, alpha_t, cm)
        ch4 = compute_profile_and_frontal_chords_v8(bXv, bd, vis_e, cm)
        pch = torch.cat([par, ch4], dim=-1)
        return hv, u_e, xs1, pch, cm, mb


def train_stage2_v9(
    enc, fus, gate, btr, scans_tr_cm, scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr,
    S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
    k_modes=40, drop_p=0.06, shrink_tau=0.015, use_5023_loss=False,
    e3_control=False, seed=SEED, epochs=220, lr=2.5e-3,
):
    torch.manual_seed(seed); np.random.seed(seed)
    hv, ue, xs1, pch, cm, mb = _stage1_bundle_v9(enc, fus, gate, btr, alpha_t, L_cot_t, rigid_t)
    if e3_control:
        # Unsupervised utility ablation (uniform utility logits)
        ue = torch.zeros_like(ue)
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
    scans_t = torch.from_numpy(scans_tr_cm.astype(np.float32)).to(DEVICE) if use_5023_loss else None
    opt = torch.optim.AdamW(ref.parameters(), lr=lr, weight_decay=2e-3 if drop_p < 0.15 else 1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n_tr = len(btr["X"])
    q_cache, n_cache = None, None

    for ep in range(epochs):
        ref.train()
        if use_5023_loss and (ep % 75 == 0):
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
            d_sh, d_sc, _, _ = ref.forward_shrunk_parts(
                xs1[ix], hv[ix], ue[ix], pch[ix], alpha_null=1.0, clean_mask=cm[ix], apply_centering=False
            )
            xp = xs1[ix] + ref.b_reg + d_sh + d_sc.view(-1, 1, 1) * (xs1[ix] - xs1[ix].mean(dim=1, keepdim=True))
            if use_5023_loss:
                l_surf = differentiable_point_to_scan_loss(
                    xp, q_cache[ix], n_cache[ix], ridge_t, target_468=t_tgt[ix], w_ridge_3d=0.40
                )
                l_468 = F.smooth_l1_loss(xp, t_tgt[ix], beta=0.15)
                loss = 0.65 * l_surf + 0.35 * l_468
            else:
                loss = F.smooth_l1_loss(xp, t_tgt[ix], beta=0.15)
            # Small curvature smoothness regularization
            loss = loss + 0.004 * (d_sh ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 2.0)
            opt.step()
        sched.step()

    ref.eval()
    with torch.no_grad():
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1, hv, ue, pch, alpha_null=1.0, clean_mask=cm, apply_centering=False)
        ref.delta_shape_mean.copy_(d_sh.mean(dim=0, keepdim=True))
        ref.delta_scale_mean.copy_(d_sc.mean())
    return ref


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scan_cache = load_rdf_5023_scans_in_model_cm(ROOT, OUT_DIR / "rdf_5023_scan_cache.npz")
    tr_scans = scan_cache["tr_verts"]
    scan_faces_t = torch.from_numpy(scan_cache["faces"].astype(np.int64)).to(DEVICE)
    print(f"Loaded 5,023-scan cache: tr={tr_scans.shape}, faces={scan_faces_t.shape}")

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

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    def sb(idx=None):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: (d[f"tr_b_{k}"] if idx is None else d[f"tr_b_{k}"][idx]) for k in keys}

    def sc(idx=None):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: (d[f"tr_c_{k}"] if idx is None else d[f"tr_c_{k}"][idx]) for k in keys}

    tr_b, tr_c = sb(), sc()
    folds = make_group_folds(tr_b["subject"], 5, SEED)

    configs = [
        ("v8_baseline",   dict(lam_vrex=1.00, drop_p=0.28, shrink_tau=0.050, use_5023_loss=False, e3_control=False)),
        ("v9_deunderfit", dict(lam_vrex=0.25, drop_p=0.06, shrink_tau=0.015, use_5023_loss=False, e3_control=False)),
        ("v9_5023_surf",  dict(lam_vrex=0.25, drop_p=0.06, shrink_tau=0.015, use_5023_loss=True,  e3_control=False)),
        ("v9_e3_control", dict(lam_vrex=0.25, drop_p=0.06, shrink_tau=0.015, use_5023_loss=True,  e3_control=True)),
    ]

    oof_preds = {name: np.zeros_like(tr_b["target"]) for name, _ in configs}
    oof_rt = {name: np.zeros(len(tr_b["X"]), dtype=np.float32) for name, _ in configs}
    oof_fl = {name: np.zeros(len(tr_b["X"]), dtype=np.int64) for name, _ in configs}
    oof_bary = {name: np.zeros(len(tr_b["X"]), dtype=np.float64) for name, _ in configs}
    tr_rmses = {name: [] for name, _ in configs}

    # Share Stage 1 per fold across identical lam_vrex values
    for fi, (tr_bi, te_bi) in enumerate(folds):
        btr, bte = sb(tr_bi), sb(te_bi)
        tr_s = set(btr["subject"].tolist())
        ctr = sc(np.flatnonzero(np.isin(tr_c["subject"], list(tr_s))))
        fseed = SEED + fi * 37
        s1_cache = {}
        for lam in (1.00, 0.25):
            enc_l, fus_l = train_stage1_v8_vrex(
                btr, ctr, L_cot_t, normals_t, alpha_t, rigid_t, region_indices, region_idx_t,
                lambda_vrex=lam, phase_a_epochs=20, phase_b_epochs=65, seed=fseed,
            )
            gate_l = LtsBest3of5GateV9().fit(btr["X_views"], L_cot_t, rigid_t, clean_keep_q=0.996)
            s1_cache[lam] = (enc_l, fus_l, gate_l)

        for name, cfg in configs:
            enc, fus, gate = s1_cache[cfg["lam_vrex"]]
            ref = train_stage2_v9(
                enc, fus, gate, btr, tr_scans[tr_bi], scan_faces_t, L_cot_t, normals_t, ridge_mask, H_sr,
                S_ala, S_tip, faces_t, edges_t, alpha_t, rigid_t,
                k_modes=40, drop_p=cfg["drop_p"], shrink_tau=cfg["shrink_tau"],
                use_5023_loss=cfg["use_5023_loss"], e3_control=cfg["e3_control"], seed=fseed,
            )
            with torch.no_grad():
                hv_tr, ue_tr, xs1_tr, pch_tr, cm_tr, _ = _stage1_bundle_v9(enc, fus, gate, btr, alpha_t, L_cot_t, rigid_t)
                if cfg["e3_control"]: ue_tr = torch.zeros_like(ue_tr)
                d_sh_tr, d_sc_tr, _, _ = ref.forward_shrunk_parts(xs1_tr, hv_tr, ue_tr, pch_tr, alpha_null=1.0, clean_mask=cm_tr)
                ds_tr = d_sc_tr.view(-1, 1, 1) * (xs1_tr - xs1_tr.mean(dim=1, keepdim=True))
                xp_tr, _, _ = local_jacobian_topology_guard(xs1_tr, ref.b_reg + d_sh_tr + ds_tr, faces_t, adj_t, 0.10, 12)
                tr_rmses[name].append(float(torch.sqrt(((xp_tr - torch.from_numpy(btr["target"]).to(DEVICE)) ** 2).sum(dim=-1).mean()).item() * 10.0))

                hv_te, ue_te, xs1_te, pch_te, cm_te, _ = _stage1_bundle_v9(enc, fus, gate, bte, alpha_t, L_cot_t, rigid_t)
                if cfg["e3_control"]: ue_te = torch.zeros_like(ue_te)
                d_sh_te, d_sc_te, _, _ = ref.forward_shrunk_parts(xs1_te, hv_te, ue_te, pch_te, alpha_null=1.0, clean_mask=cm_te)
                ds_te = d_sc_te.view(-1, 1, 1) * (xs1_te - xs1_te.mean(dim=1, keepdim=True))
                xp_te, rt_te, fl_te = local_jacobian_topology_guard(xs1_te, ref.b_reg + d_sh_te + ds_te, faces_t, adj_t, 0.10, 12)
                assert_zero_flips(xp_te, xs1_te, faces_t, f"v9_t1_{name}_f{fi}")

            ro = BarycentricAnthropometricReadout().fit(xp_tr.cpu().numpy(), btr["ref_ratio"], template, faces_np)

            xp_np = xp_te.cpu().numpy()
            oof_preds[name][te_bi] = xp_np
            oof_rt[name][te_bi] = rt_te.cpu().numpy()
            oof_fl[name][te_bi] = fl_te.cpu().numpy()
            oof_bary[name][te_bi] = np.abs(ro.predict_ratios(xp_np) / bte["ref_ratio"] - 1.0) * 100.0
        print(f"  [fold {fi}] done")

    results = {}
    surf_5023 = {}
    whole_err = {}
    for name, _ in configs:
        ev = evaluate(oof_preds[name], tr_b["target"], tr_b["ref_ratio"], region_indices, region_names, oof_rt[name], oof_fl[name])
        ev["baryRefMape"] = float(oof_bary[name].mean())
        ev["trainOofGapMm"] = float(ev["wholeRmseMm"] - np.mean(tr_rmses[name]))
        s5023 = eval_5023_surface_mm(oof_preds[name], tr_scans, scan_faces_t)
        surf_5023[name] = s5023
        whole_err[name] = np.sqrt(np.mean(np.sum((oof_preds[name] - tr_b["target"]) ** 2, axis=-1), axis=1)) * 10.0
        ev["scan5023RmsMm"] = float(s5023.mean())
        results[name] = ev
        print(f"[{name:14s}] whole={ev['wholeRmseMm']:.3f} nose={ev['noseRmseMm']:.3f} scan5023={ev['scan5023RmsMm']:.3f}mm tgt={ev['targetRatioMapePercent']:.3f}% bary={ev['baryRefMape']:.3f}% gap={ev['trainOofGapMm']:+.3f}mm tip/alar={ev['tipProjSlope']:.3f}/{ev['alarSlope']:.3f} flips={ev['totalTopologyFlips']}")

    boot = {
        "v9_5023_vs_v8_wholeMm": paired_boot_ci(whole_err["v9_5023_surf"], whole_err["v8_baseline"]),
        "v9_5023_vs_e3_wholeMm": paired_boot_ci(whole_err["v9_5023_surf"], whole_err["v9_e3_control"]),
        "v9_5023_vs_e3_scan5023Mm": paired_boot_ci(surf_5023["v9_5023_surf"], surf_5023["v9_e3_control"]),
        "v9_5023_vs_deunderfit_scan5023Mm": paired_boot_ci(surf_5023["v9_5023_surf"], surf_5023["v9_deunderfit"]),
    }
    print("Paired bootstrap 95% CIs:", json.dumps(boot, indent=2))

    payload = {
        "track": "Track 1 — Continuous 5,023-Scan Training + De-Underfitting",
        "elapsedSec": round(time.time() - t0, 2),
        "peakVramMb": round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 2) if torch.cuda.is_available() else 0.0,
        "results": results,
        "pairedBootstrap": boot,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {payload['elapsedSec']:.1f}s (peak VRAM {payload['peakVramMb']:.1f} MB)")


if __name__ == "__main__":
    main()
