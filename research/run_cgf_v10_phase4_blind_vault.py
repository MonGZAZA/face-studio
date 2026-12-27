"""Phase 4 — Single Blind External Vault Unseal (Colab Pro L4 or local).

Evaluates frozen CGF-v9.1-Full and CGF-v10-Full ONCE on:
  - sealed_blind_vault.npz: Multiface (n=8), 3dMDLab (8 scans), Pan Shot (n=15), AST-Face (n=96)
  - Locked RDF-11 validation (5-seed + k=0..3 corruption stress test)

Picks the overall winner and writes artifacts/cgf_v10_summary.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    LtsBest3of5GateV91,
    PnCurvedAnthropometricReadout,
    TestTimeRayNullspaceGateV91,
    assert_zero_flips,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_harmonic_coupling_Hsr,
    compute_inter_view_disp_v8,
    compute_parallax_features_v8,
    compute_perspective_kappa_est_v8,
    compute_profile_and_frontal_chords_v8,
    local_jacobian_topology_guard,
)
from run_cgf_phase1_stage1_ablation import DEVICE, mesh_ratio, whole_rmse_mm
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v6_track5_ray_nullspace import _synth_phone_corrupt_views
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, resolve_cache

OUT_DIR = ROOT / "artifacts" / "v10_campaign"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_model(ckpt_path: Path, in_features: int, L_cot_np, normals_np, normals_t, ridge_mask, H_sr, S_ala, S_tip):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    hp = ckpt["locked_hyperparams"]
    enc = CounterfactualUtilityEncoder(in_features, 8, 32).to(DEVICE)
    enc.load_state_dict(ckpt["enc"]); enc.eval()
    fus = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np),
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
    ).to(DEVICE)
    fus.load_state_dict(ckpt["fus"]); fus.eval()
    ref = CGFNetV8Refiner(
        torch.zeros(1404, 40, device=DEVICE), torch.ones(40, device=DEVICE),
        normals_t, ridge_mask, H_sr, torch.zeros(468, 3, device=DEVICE),
        torch.zeros(23, device=DEVICE), torch.ones(23, device=DEVICE), S_ala, S_tip,
        k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
        drop_p=hp["drop_p"], shrink_tau=hp["shrink_tau"],
    ).to(DEVICE)
    ref.load_state_dict(ckpt["ref"]); ref.eval()
    gate = LtsBest3of5GateV91.from_dict(ckpt["lts_gate"])
    rg = TestTimeRayNullspaceGateV91.from_dict(ckpt["ray_gate"])
    ro_bary = BarycentricAnthropometricReadout()
    ro_bary.tri_ids = np.asarray(ckpt["bary_readout"]["tri_ids"], dtype=np.int64)
    ro_bary.bary = np.asarray(ckpt["bary_readout"]["bary"], dtype=np.float32)
    ro_pn = PnCurvedAnthropometricReadout(steps=int(ckpt["pn_readout"]["steps"]))
    ro_pn.tri_lists = [np.asarray(x, dtype=np.int64) for x in ckpt["pn_readout"]["triLists"]]
    ro_pn.scale_bias = float(ckpt["pn_readout"]["scaleBias"])
    return enc, fus, ref, gate, rg, ro_bary, ro_pn, ckpt


def run_infer(enc, fus, ref, gate, rg, bdict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, domain="canonical"):
    with torch.no_grad():
        bX = torch.from_numpy(bdict["X"].astype(np.float32)).to(DEVICE)
        bXv = torch.from_numpy(bdict["X_views"].astype(np.float32)).to(DEVICE)
        bd = torch.from_numpy(bdict["d_rays"].astype(np.float32)).to(DEVICE)
        bvis = torch.from_numpy(bdict["vis"].astype(np.float32)).to(DEVICE)
        bm = torch.from_numpy(bdict["m_full"].astype(np.float32)).to(DEVICE)
        bloo = torch.from_numpy(bdict["m_loo"].astype(np.float32)).to(DEVICE)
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
        zf = build_v8_gate_zfeat(pch, er, disp, kap, ref.p_mean, ref.p_std, cm)
        an = rg.score_alpha_null(bXv, vis_e, zf, disp, kap, cm)
        d_sh, d_sc, _, _ = ref.forward_shrunk_parts(xs1, hv, u_e, pch, alpha_null=an, clean_mask=cm)
        ds = d_sc.view(-1, 1, 1) * (xs1 - xs1.mean(dim=1, keepdim=True))
        d_s2 = (ref.b_reg + d_sh + ds) if domain == "rdf" else (d_sh + ds)
        dg, ao, an_out = rg.apply_torch(xs1, d_s2, bXv, bd, vis_e, alpha_t, zf, disp, kap, cm)
        out, _, fl = local_jacobian_topology_guard(xs1, dg, faces_t, adj_t, 0.10, 12)
        assert_zero_flips(out, xs1, faces_t, f"vault_{domain}")
    return out.cpu().numpy(), xs1.cpu().numpy(), int(fl.sum()), an_out.cpu().numpy()


def chamfer_pct_roi(pred_m: np.ndarray, s_roi: np.ndarray, scan_anc: np.ndarray, mp_anchors: np.ndarray, faces_np: np.ndarray) -> float:
    P = pred_m[mp_anchors]; Q = scan_anc
    pc = P.mean(0); qc = Q.mean(0); P0 = P - pc; Q0 = Q - qc
    u, sig, vt = np.linalg.svd(Q0.T @ P0); dm = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        dm[2, 2] = -1.0
    R = u @ dm @ vt; s = float(np.sum(sig * np.diag(dm)) / max(np.sum(P0 * P0), 1e-10))
    p_al = s * (pred_m @ R.T) + (qc - s * (R @ pc))
    iwd = max(float(np.linalg.norm(scan_anc[2] - scan_anc[3])), 1e-8)
    nc = scan_anc[:2].mean(0)
    s_use = s_roi[np.linalg.norm(s_roi - nc, axis=1) < 0.9 * iwd]
    if len(s_use) < 100:
        s_use = s_roi
    p_surf = trimesh.Trimesh(vertices=p_al, faces=faces_np, process=False).sample(8000, seed=42)
    p_roi = p_surf[np.linalg.norm(p_surf - nc, axis=1) < 0.9 * iwd]
    if len(p_roi) < 100:
        p_roi = p_surf
    return float(0.5 * (cKDTree(s_use).query(p_roi)[0].mean() + cKDTree(p_roi).query(s_use)[0].mean()) / iwd * 100.0)


def main():
    t0 = time.time()
    print(f"=== PHASE 4: SINGLE BLIND EXTERNAL VAULT UNSEAL (device={DEVICE}) ===")
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    vault_path = resolve_cache("artifacts/v10_campaign/sealed_blind_vault.npz", "sealed_blind_vault.npz")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    vz = np.load(vault_path, allow_pickle=True)

    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEVICE)
    va_scans = sc["va_verts"]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T
    in_features = int(d["tr_b_X"].shape[-1])

    va_dict = {k: d[f"va_b_{k}"] for k in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}
    mp_anchors = vz["mp_anchors"]

    candidates = [
        ("CGF-v9.1-Full", ROOT / "artifacts" / "cgf_v9_1_checkpoints" / "CGF-v9.1-Full.pt"),
        ("CGF-v10-Full", ROOT / "artifacts" / "cgf_v10_checkpoints" / "CGF-v10-Full.pt"),
    ]
    results = {}
    for name, ckpt_p in candidates:
        if not ckpt_p.exists():
            print(f"  SKIP {name}: missing {ckpt_p}")
            continue
        enc, fus, ref, gate, rg, ro_bary, ro_pn, ckpt = load_model(
            ckpt_p, in_features, L_cot_np, normals_np, normals_t, ridge_mask, H_sr, S_ala, S_tip
        )
        # 1) Locked RDF-11 Val + k=0..3
        pf_va, ps1_va, fl_va, an_va = run_infer(enc, fus, ref, gate, rg, va_dict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        w_va = float(np.mean([whole_rmse_mm(pf_va[i], va_dict["target"][i]) for i in range(len(va_dict["target"]))]))
        n_va = float(np.mean([np.sqrt(np.mean(np.sum((pf_va[i, nose_idx] - va_dict["target"][i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(len(va_dict["target"]))]))
        s_va = float(eval_5023_rms_mm(pf_va, va_scans, scan_faces_t).mean())

        corr_va = {}
        for k_bad in (0, 1, 2, 3):
            if k_bad == 0:
                bk = va_dict
            else:
                bk = {k: v.copy() for k, v in va_dict.items()}
                xv_c = _synth_phone_corrupt_views(torch.from_numpy(bk["X_views"]).to(DEVICE), seed=20261226 + k_bad, k_corrupt=k_bad).cpu().numpy()
                bk["X_views"] = xv_c; bk["m_full"] = xv_c.mean(axis=1)
                ml = np.zeros_like(bk["m_loo"])
                for j in range(5):
                    ml[:, j] = xv_c[:, [m for m in range(5) if m != j]].mean(axis=1)
                bk["m_loo"] = ml
            pk, _, flk, ank = run_infer(enc, fus, ref, gate, rg, bk, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
            corr_va[f"k={k_bad}"] = {
                "wholeRmseMm": float(np.mean([whole_rmse_mm(pk[i], va_dict["target"][i]) for i in range(len(pk))])),
                "alphaNull": float(np.mean(ank)),
                "totalFlips": int(flk),
            }

        # 2) Blind External Vault (SINGLE UNSEAL)
        ext = {}
        # Multiface (n=8)
        mf_b = {"X": vz["mf_f20"], "X_views": vz["mf_xv"], "d_rays": vz["mf_dr"], "vis": vz["mf_vs"], "m_full": vz["mf_bm"], "m_loo": vz["mf_ml"]}
        pf_mf, _, fl_mf, an_mf = run_infer(enc, fus, ref, gate, rg, mf_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        mf_tr = vz["mf_tr"]
        _, r_pn_mf = ro_pn.predict_ratios(pf_mf, faces_np, use_bias=True)
        ext["multiface_n8"] = {
            "refRatioMape": float(np.mean([abs(mesh_ratio(pf_mf[i]) / float(mf_tr[i]) - 1.0) * 100.0 for i in range(len(pf_mf))])),
            "baryRefMape": float(np.mean(np.abs(ro_bary.predict_ratios(pf_mf) / mf_tr - 1.0) * 100.0)),
            "pnCurvedMape": float(np.mean(np.abs(r_pn_mf / mf_tr - 1.0) * 100.0)),
            "alphaNull": float(np.mean(an_mf)),
            "totalFlips": int(fl_mf),
        }

        # 3dMDLab (8 scans)
        d3_bm = vz["d3_bm"]; d3_xv = vz["d3_xv"]
        d3_ml = np.repeat(d3_bm[:, None], d3_xv.shape[1], axis=1)
        d3_b = {"X": vz["d3_f20"], "X_views": d3_xv, "d_rays": vz["d3_dr"], "vis": vz["d3_vs"], "m_full": d3_bm, "m_loo": d3_ml}
        pf_d3, _, fl_d3, an_d3 = run_infer(enc, fus, ref, gate, rg, d3_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        d3_r = [abs(mesh_ratio(pf_d3[i]) / float(vz["d3_ratio"][i]) - 1.0) * 100.0 for i in range(len(pf_d3))]
        d3_s = [chamfer_pct_roi(pf_d3[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(pf_d3))]
        ext["ibug3dmdlab_8scans"] = {
            "ratioMape": float(np.mean(d3_r)),
            "nasalSurfaceIwd": float(np.mean(d3_s)),
            "alphaNull": float(np.mean(an_d3)),
            "totalFlips": int(fl_d3),
        }

        # Pan Shot (n=15)
        ps_bm = vz["ps_bm"]; ps_xv = vz["ps_xv"]
        ps_ml = np.repeat(ps_bm[:, None], ps_xv.shape[1], axis=1)
        ps_b = {"X": vz["ps_f20"], "X_views": ps_xv, "d_rays": vz["ps_dr"], "vis": vz["ps_vs"], "m_full": ps_bm, "m_loo": ps_ml}
        pf_ps, _, fl_ps, an_ps = run_infer(enc, fus, ref, gate, rg, ps_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        ext["panshot_n15"] = {
            "ratioMape": float(np.mean([abs(mesh_ratio(pf_ps[i]) / float(vz["ps_tr"][i]) - 1.0) * 100.0 for i in range(len(pf_ps))])),
            "alphaNull": float(np.mean(an_ps)),
            "totalFlips": int(fl_ps),
        }

        # AST-Face (n=96)
        ast_bm = vz["ast_bm"]; ast_xv = vz["ast_xv"]; ast_gt = vz["ast_gt"]
        ast_ml = np.repeat(ast_bm[:, None], ast_xv.shape[1], axis=1)
        ast_b = {"X": vz["ast_f20"], "X_views": ast_xv, "d_rays": vz["ast_dr"], "vis": vz["ast_vs"], "m_full": ast_bm, "m_loo": ast_ml}
        pf_ast, _, fl_ast, an_ast = run_infer(enc, fus, ref, gate, rg, ast_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
        ext["astFace_n96"] = {
            "wholeRmseMm": float(np.mean([whole_rmse_mm(pf_ast[i], ast_gt[i]) for i in range(len(pf_ast))])),
            "noseRmseMm": float(np.mean([np.sqrt(np.mean(np.sum((pf_ast[i, nose_idx] - ast_gt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(len(pf_ast))])),
            "alphaNull": float(np.mean(an_ast)),
            "totalFlips": int(fl_ast),
        }

        results[name] = {
            "rdf11Val": {"wholeRmseMm": w_va, "noseRmseMm": n_va, "scan5023RmsMm": s_va, "alphaNull": float(np.mean(an_va)), "totalFlips": int(fl_va)},
            "corruptionRDF11": corr_va,
            "blindExternalZeroShot": ext,
            "conformalQ90Scale": float(ckpt["conformal_q90_scale"]),
        }
        print(f"[{name:14s}] RDF11={w_va:.3f}/{n_va:.3f}mm (5023={s_va:.3f}) | AST={ext['astFace_n96']['wholeRmseMm']:.3f}/{ext['astFace_n96']['noseRmseMm']:.3f}mm (an={ext['astFace_n96']['alphaNull']:.3f}) | 3dMD={ext['ibug3dmdlab_8scans']['ratioMape']:.3f}%/{ext['ibug3dmdlab_8scans']['nasalSurfaceIwd']:.3f}%IWD | MF={ext['multiface_n8']['refRatioMape']:.3f}% ({ext['multiface_n8']['pnCurvedMape']:.3f}% pn) | PS={ext['panshot_n15']['ratioMape']:.3f}% (an={ext['panshot_n15']['alphaNull']:.3f}) | k1={corr_va['k=1']['wholeRmseMm']:.3f} k2={corr_va['k=2']['wholeRmseMm']:.3f}")

    # Pick winner by combined zero-shot + RDF-11 rank score
    winner = None
    best_score = 1e9
    for name, r in results.items():
        # Lower is better: sum normalized errors across RDF11, AST, 3dMD, MF, PS, k=1, k=2
        score = (
            r["rdf11Val"]["wholeRmseMm"] / 5.5
            + r["blindExternalZeroShot"]["astFace_n96"]["wholeRmseMm"] / 3.2
            + r["blindExternalZeroShot"]["ibug3dmdlab_8scans"]["nasalSurfaceIwd"] / 6.8
            + r["blindExternalZeroShot"]["multiface_n8"]["refRatioMape"] / 11.4
            + r["blindExternalZeroShot"]["panshot_n15"]["ratioMape"] / 14.5
            + 0.3 * (r["corruptionRDF11"]["k=1"]["wholeRmseMm"] / 6.0)
            + 0.3 * (r["corruptionRDF11"]["k=2"]["wholeRmseMm"] / 6.5)
        )
        r["compositeRankScore"] = float(score)
        if score < best_score:
            best_score = score
            winner = name

    payload = {
        "model": "CGF-Net v10 Campaign Blind Vault Evaluation",
        "winner": winner,
        "elapsedSec": round(time.time() - t0, 2),
        "results": results,
    }
    out_json = ROOT / "artifacts" / "cgf_v10_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWINNER: {winner} (score={best_score:.4f}) -> saved {out_json} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
