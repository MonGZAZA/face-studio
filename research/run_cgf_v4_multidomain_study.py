"""Phase 4 Supplementary: Isolated Multi-Domain Co-Training Study (RDF-232 + AST-Face 5-Fold).

Strictly isolated script & output (NEVER overwrites zero-shot CGF-v4 checkpoints).
Tests whether the intrinsic physical subspace B_phys transfers identically across
studio (RDF-232) and canonical (AST-Face n=96) domains under 5-fold subject-disjoint CV.

Output: artifacts/v4_campaign/phase_4_multidomain.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_view_geometry
from cgf_net import (
    CGFNetV4Refiner,
    build_fiber_bundle_masks,
    compute_face_scale_features,
    compute_parallax_features,
    jacobian_barrier_loss,
    local_jacobian_topology_guard,
    project_to_phys_np,
)
from run_cgf_phase1_stage1_ablation import BASE_SEED, CACHE_PATH, DATA, DEVICE, whole_rmse_mm
from run_cgf_phase3_external_transfer import build_view_features_from_lm
from run_cgf_v4_phase1_stage1 import train_s1
from run_cgf_v4_phase3_pareto import fit_barrier_safe_b0_and_affine, fit_zero_mean_pca_k

OUT_JSON = ROOT / "artifacts" / "v4_campaign" / "phase_4_multidomain.json"


def main():
    t0 = time.time()
    d = np.load(CACHE_PATH, allow_pickle=False)
    template = d["template"]
    faces_np = d["triangles"].astype(np.int64)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    edges_t = torch.from_numpy(d["edges"]).to(DEVICE)
    L_cot_t = torch.from_numpy(d["L_cot"]).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE)
    aperture_t = torch.from_numpy(d["aperture_mask"]).to(DEVICE)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(len(d["region_names"]))]
    nose_idx = region_indices[3]

    def slice_b(p):
        keys = ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")
        return {k: d[f"{p}_b_{k}"] for k in keys}

    def slice_c(p):
        keys = ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")
        return {k: d[f"{p}_c_{k}"] for k in keys}

    tr_b = slice_b("tr"); tr_c = slice_c("tr")
    # Load AST-Face (n=96)
    ast_rep = json.loads((DATA / "ast-face-five-photo-ratio-replay.json").read_text(encoding="utf-8"))
    reg_all = np.fromfile(DATA / "ast-face" / "registered.f32", dtype=np.float32).reshape(-1, 468, 3)
    fa_all = np.fromfile(DATA / "ast-face" / "fused_arc.f32", dtype=np.float32).reshape(len(reg_all), 3, 468, 3)
    bm = json.loads((DATA / "five-view-mesh-benchmark.json").read_text(encoding="utf-8"))
    bm_subjs = {int(r["subject"]): r for r in bm["rows"]}

    ast_f20, ast_xv, ast_dr, ast_vs, ast_mf, ast_gt = [], [], [], [], [], []
    for row in ast_rep["rows"]:
        sid = int(row["subject"])
        if sid not in bm_subjs or sid >= len(reg_all) or len(row["landmarks"]) != 5: continue
        gt = reg_all[sid].astype(np.float32); base_m = fa_all[sid, 0].astype(np.float32)
        vlm = [(np.asarray(lm, dtype=np.float64).reshape(468, 3), 1024.0, 1024.0) for lm in row["landmarks"]]
        xv, dr, vs, _ = compute_view_geometry(vlm, base_m.astype(np.float64), faces_np)
        f20 = build_view_features_from_lm(vlm, xv, dr, base_m.astype(np.float64), None, region_indices)
        ast_f20.append(f20); ast_xv.append(xv); ast_dr.append(dr); ast_vs.append(vs); ast_mf.append(base_m); ast_gt.append(gt)

    ast_f20 = np.stack(ast_f20); ast_xv = np.stack(ast_xv); ast_dr = np.stack(ast_dr)
    ast_vs = np.stack(ast_vs); ast_mf = np.stack(ast_mf); ast_gt = np.stack(ast_gt)
    n_ast = len(ast_gt)

    # Train shared Stage 1 on RDF-232 (isolated study)
    enc, fus = train_s1("v4-Stage1-Rational", tr_b, tr_c, L_cot_t, alpha_t, seed=BASE_SEED)
    ridge_mask, _, normals_np = build_fiber_bundle_masks(region_labels, template, faces_np)

    t_rX = torch.from_numpy(tr_b["X"]).to(DEVICE)
    t_rXv = torch.from_numpy(tr_b["X_views"]).to(DEVICE)
    t_rdr = torch.from_numpy(tr_b["d_rays"]).to(DEVICE)
    t_rvs = torch.from_numpy(tr_b["vis"]).to(DEVICE)
    t_rmf = torch.from_numpy(tr_b["m_full"]).to(DEVICE)
    t_rml = torch.from_numpy(tr_b["m_loo"]).to(DEVICE)
    t_rtg = torch.from_numpy(tr_b["target"]).to(DEVICE)

    t_aX = torch.from_numpy(ast_f20).float().to(DEVICE)
    t_aXv = torch.from_numpy(ast_xv).float().to(DEVICE)
    t_adr = torch.from_numpy(ast_dr).float().to(DEVICE)
    t_avs = torch.from_numpy(ast_vs).float().to(DEVICE)
    t_amf = torch.from_numpy(ast_mf).float().to(DEVICE)
    t_agt = torch.from_numpy(ast_gt).float().to(DEVICE)

    with torch.no_grad():
        hr, ur = enc(t_rX)
        xr_s1, _, xr_st, lr_min, ucr, sjr = fus(t_rXv, t_rdr, t_rvs, t_rmf, t_rml, ur, alpha_t)
        pr = compute_parallax_features(xr_s1, xr_st, lr_min, t_rdr, alpha_t)

        ha, ua = enc(t_aX)
        xa_s1, _, xa_st, la_min, uca, sja = fus(t_aXv, t_adr, t_avs, t_amf, None, ua, alpha_t)
        pa = compute_parallax_features(xa_s1, xa_st, la_min, t_adr, alpha_t)

    kf = KFold(n_splits=5, shuffle=True, random_state=BASE_SEED)
    ast_oof = np.zeros_like(ast_gt)
    ast_s1_oof = xa_s1.cpu().numpy()
    flips_total = 0

    for fi, (a_tr, a_te) in enumerate(kf.split(np.arange(n_ast))):
        torch.manual_seed(BASE_SEED + fi)
        b0_np, B_aff_np, sc_m, sc_s = fit_barrier_safe_b0_and_affine(xr_s1, t_rmf, t_rtg, faces_t, edges_t)
        with torch.no_grad():
            asc = (compute_face_scale_features(xr_s1) - torch.from_numpy(sc_m).to(DEVICE)) / torch.from_numpy(sc_s).to(DEVICE)
            b_aff = torch.from_numpy(b0_np).to(DEVICE).unsqueeze(0) + torch.einsum("bf,fvc->bvc", asc, torch.from_numpy(B_aff_np).to(DEVICE))
            res_r = (t_rtg - xr_s1 - b_aff).cpu().numpy()
        res_phys = project_to_phys_np(res_r, normals_np, ridge_mask)
        res_gauge = res_r - res_phys
        bp, sp = fit_zero_mean_pca_k(res_phys, 32)
        bg, sg = fit_zero_mean_pca_k(res_gauge, 16)

        ref = CGFNetV4Refiner(
            torch.from_numpy(bp), torch.from_numpy(sp), torch.from_numpy(bg), torch.from_numpy(sg),
            L_cot_t.cpu(), aperture_t.cpu(), torch.from_numpy(normals_np), torch.from_numpy(ridge_mask),
            torch.from_numpy(b0_np), torch.from_numpy(B_aff_np), torch.from_numpy(sc_m), torch.from_numpy(sc_s),
            pr.mean(dim=0).cpu(), pr.std(dim=0).clamp_min(1e-4).cpu(),
        ).to(DEVICE)

        opt = torch.optim.AdamW(ref.parameters(), lr=2.5e-3, weight_decay=2e-4)
        a_tr_t = torch.from_numpy(a_tr).to(DEVICE)
        ref.train()
        for _ in range(100):
            # RDF step (domain='rdf')
            dr_tot, dr_p, _, _ = ref(xr_s1, hr, ur, pr, ucr, sjr, domain="rdf", use_ood_gate=False, apply_centering=False)
            l_rdf = ((xr_s1 + dr_tot - t_rtg) ** 2).mean()
            # AST canonical step (domain='canonical', NO gauge!)
            da_tot, _, _, _ = ref(xa_s1[a_tr_t], ha[a_tr_t], ua[a_tr_t], pa[a_tr_t], uca[a_tr_t], sja[a_tr_t], domain="canonical", use_ood_gate=False, apply_centering=False)
            l_ast = ((xa_s1[a_tr_t] + da_tot - t_agt[a_tr_t]) ** 2).mean()
            l_topo = jacobian_barrier_loss(xa_s1[a_tr_t] + da_tot, t_amf[a_tr_t], faces_t, edges_t, rho_min=0.22, beta=0.04, lambda_edge=0.5)
            loss = l_rdf + 1.5 * l_ast + 0.08 * l_topo + 0.5 * (dr_p.mean(dim=0) ** 2).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0); opt.step()

        ref.eval()
        with torch.no_grad():
            a_te_t = torch.from_numpy(a_te).to(DEVICE)
            dt, _, _, _ = ref(xa_s1[a_te_t], ha[a_te_t], ua[a_te_t], pa[a_te_t], uca[a_te_t], sja[a_te_t], domain="canonical", use_ood_gate=False, apply_centering=False)
            xr_p = xa_s1[a_te_t] + dt
            xs, _, fl = local_jacobian_topology_guard(t_amf[a_te_t], xr_p - t_amf[a_te_t], faces_t, adj_t)
            ast_oof[a_te] = xs.cpu().numpy()
            flips_total += int(fl.sum().item())

    b0_w = float(np.mean([whole_rmse_mm(ast_mf[i], ast_gt[i]) for i in range(n_ast)]))
    s1_w = float(np.mean([whole_rmse_mm(ast_s1_oof[i], ast_gt[i]) for i in range(n_ast)]))
    co_w = float(np.mean([whole_rmse_mm(ast_oof[i], ast_gt[i]) for i in range(n_ast)]))
    b0_n = float(np.mean([np.sqrt(np.mean(np.sum((ast_mf[i, nose_idx] - ast_gt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_ast)]))
    s1_n = float(np.mean([np.sqrt(np.mean(np.sum((ast_s1_oof[i, nose_idx] - ast_gt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_ast)]))
    co_n = float(np.mean([np.sqrt(np.mean(np.sum((ast_oof[i, nose_idx] - ast_gt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(n_ast)]))

    out = {
        "phase": "Phase 4 Supplementary — Isolated Multi-Domain Co-Training Study (RDF-232 + AST-Face 5-Fold)",
        "note": "Isolated study: zero-shot CGF-v4 checkpoints are NOT overwritten.",
        "n_ast_subjects": n_ast,
        "B0": {"wholeRmseMm": b0_w, "noseRmseMm": b0_n},
        "v4_Stage1_zeroShot": {"wholeRmseMm": s1_w, "noseRmseMm": s1_n},
        "v4_Full_coTrained_5fold": {"wholeRmseMm": co_w, "noseRmseMm": co_n, "totalFlips": flips_total},
        "runtimeSeconds": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
