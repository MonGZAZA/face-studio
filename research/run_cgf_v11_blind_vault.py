"""Step 5 — Single Blind External Vault Unseal for CGF-Net v11 (Colab Pro NVIDIA L4).

Evaluates frozen CGF-v11-Full ONCE on:
  - sealed_blind_vault.npz: Multiface (n=8), 3dMDLab (8 scans), Pan Shot (n=15), AST-Face (n=96)
  - Locked RDF-11 validation (whole, nose, 5,023-scan RMS, pure & compound k=0..3)
Compares directly against saved CGF-v9.1-Full & CGF-v10-Full summary numbers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
    AsymmetricRayNullspaceGateV11,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    LtsBest3of5GateV11,
    NormalGuidedNasalRefinerV11,
    PnCurvedAnthropometricReadout,
    ScanNormalMicroDistillerV10,
    WildLoRAAdapterV11,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
)
from run_cgf_phase1_stage1_ablation import DEVICE, mesh_ratio, whole_rmse_mm
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, resolve_cache
from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi
from run_cgf_v11_dev import predict_v11, synth_corruption

OUT_DIR = ROOT / "artifacts" / "v11_campaign"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    print(f"=== STEP 5: CGF-Net v11 SINGLE BLIND EXTERNAL VAULT UNSEAL (device={DEVICE}) ===")
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")
    vault_path = resolve_cache("artifacts/v10_campaign/sealed_blind_vault.npz", "sealed_blind_vault.npz")
    ckpt_path = resolve_cache("artifacts/cgf_v11_checkpoints/CGF-v11-Full.pt", "CGF-v11-Full.pt")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)
    vz = np.load(vault_path, allow_pickle=True)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    hp = ckpt["locked_hyperparams"]

    template = d["template"]; faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(DEVICE)
    faces_t = torch.from_numpy(faces_np).to(DEVICE)
    L_cot_np = d["L_cot"]; L_cot_t = torch.from_numpy(L_cot_np).to(DEVICE)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(DEVICE); alpha_t = torch.from_numpy(d["region_alpha"]).to(DEVICE)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(DEVICE)
    region_labels = d["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    nose_idx_t = torch.from_numpy(nose_idx).to(DEVICE)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEVICE)
    va_scans = sc["va_verts"]; va_crops = wd["va_hp_crops"]

    inv_loc = torch.linalg.inv(torch.eye(468, device=DEVICE) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(DEVICE).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(DEVICE).view(468, 1)
    m_nose = torch.zeros((468, 1), device=DEVICE); m_nose[nose_idx_t] = 1.0
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T
    S_nose = (m_nose * inv_loc) * m_nose.T

    in_features = int(d["tr_b_X"].shape[-1])
    enc = CounterfactualUtilityEncoder(in_features, 8, 32).to(DEVICE); enc.load_state_dict(ckpt["enc"]); enc.eval()
    fus = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np), use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True).to(DEVICE)
    fus.load_state_dict(ckpt["fus"]); fus.eval()
    ref = CGFNetV8Refiner(torch.zeros(1404, 40, device=DEVICE), torch.ones(40, device=DEVICE), normals_t, ridge_mask, H_sr, torch.zeros(468, 3, device=DEVICE), torch.zeros(23, device=DEVICE), torch.ones(23, device=DEVICE), S_ala, S_tip, k_modes=40, in_dim=8*33+468*3+23, n_heads=3, drop_p=hp["drop_p"], shrink_tau=hp["shrink_tau"]).to(DEVICE)
    ref.load_state_dict(ckpt["ref"]); ref.eval()
    lora = WildLoRAAdapterV11(in_dim=8*33+468*3+23, k_modes=40, rank=int(hp["lora_rank"]), cam_dim=6).to(DEVICE)
    lora.load_state_dict(ckpt["lora"]); lora.eval()
    nasal = NormalGuidedNasalRefinerV11(S_nose, in_dim=9).to(DEVICE)
    nasal.load_state_dict(ckpt["nasal"]); nasal.eval()
    distiller = ScanNormalMicroDistillerV10(out_dim=9).to(DEVICE)
    distiller.load_state_dict(ckpt["distiller"]); distiller.eval()
    gate = LtsBest3of5GateV11.from_dict(ckpt["lts_gate"])
    rg = AsymmetricRayNullspaceGateV11.from_dict(ckpt["ray_gate"])
    ro_bary = BarycentricAnthropometricReadout()
    ro_bary.tri_ids = np.asarray(ckpt["bary_readout"]["tri_ids"], dtype=np.int64)
    ro_bary.bary = np.asarray(ckpt["bary_readout"]["bary"], dtype=np.float32)
    ro_pn = PnCurvedAnthropometricReadout(steps=int(ckpt["pn_readout"]["steps"]))
    ro_pn.tri_lists = [np.asarray(x, dtype=np.int64) for x in ckpt["pn_readout"]["triLists"]]
    ro_pn.scale_bias = float(ckpt["pn_readout"]["scaleBias"])

    # 1) Locked RDF-11 Val (with RGB crops) + pure & compound corruption
    va_dict = {k: d[f"va_b_{k}"] for k in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}
    pf_va, _, fl_va, an_va, ag_va, gw_va = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, va_dict, va_crops, True, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
    w_va = float(np.mean([whole_rmse_mm(pf_va[i], va_dict["target"][i]) for i in range(len(pf_va))]))
    n_va = float(np.mean([np.sqrt(np.mean(np.sum((pf_va[i, nose_idx] - va_dict["target"][i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(len(pf_va))]))
    s_va = float(eval_5023_rms_mm(pf_va, va_scans, scan_faces_t).mean())

    corr_pure, corr_comp = {}, {}
    for k_bad in (0, 1, 2, 3):
        for bg_j, store in ((0.0, corr_pure), (0.08, corr_comp)):
            bk = {k: v.copy() for k, v in va_dict.items()}
            xv, mf, ml = synth_corruption(bk["X_views"], k_bad, bg_j, 0.55, 20261227 + k_bad)
            bk["X_views"] = xv; bk["m_full"] = mf; bk["m_loo"] = ml
            pk, _, flk, ank, _, _ = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, bk, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
            store[f"k={k_bad}"] = {
                "wholeRmseMm": float(np.mean([whole_rmse_mm(pk[i], va_dict["target"][i]) for i in range(len(pk))])),
                "alphaNull": float(np.mean(ank)),
                "totalFlips": int(flk),
            }

    # 2) Blind External Vault (SINGLE UNSEAL, canonical domain, has_rgb=0)
    mp_anchors = vz["mp_anchors"]
    ext = {}

    mf_b = {"X": vz["mf_f20"], "X_views": vz["mf_xv"], "d_rays": vz["mf_dr"], "vis": vz["mf_vs"], "m_full": vz["mf_bm"], "m_loo": vz["mf_ml"]}
    pf_mf, _, fl_mf, an_mf, ag_mf, gw_mf = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, mf_b, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    mf_tr = vz["mf_tr"]; _, r_pn_mf = ro_pn.predict_ratios(pf_mf, faces_np, use_bias=True)
    ext["multiface_n8"] = {
        "refRatioMape": float(np.mean([abs(mesh_ratio(pf_mf[i]) / float(mf_tr[i]) - 1.0) * 100.0 for i in range(len(pf_mf))])),
        "baryRefMape": float(np.mean(np.abs(ro_bary.predict_ratios(pf_mf) / mf_tr - 1.0) * 100.0)),
        "pnCurvedMape": float(np.mean(np.abs(r_pn_mf / mf_tr - 1.0) * 100.0)),
        "alphaNull": float(np.mean(an_mf)), "alphaGauge": float(np.mean(ag_mf)), "gWild": float(np.mean(gw_mf)), "totalFlips": int(fl_mf),
    }

    d3_bm = vz["d3_bm"]; d3_xv = vz["d3_xv"]
    d3_b = {"X": vz["d3_f20"], "X_views": d3_xv, "d_rays": vz["d3_dr"], "vis": vz["d3_vs"], "m_full": d3_bm, "m_loo": np.repeat(d3_bm[:, None], d3_xv.shape[1], axis=1)}
    pf_d3, _, fl_d3, an_d3, ag_d3, gw_d3 = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, d3_b, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    ext["ibug3dmdlab_8scans"] = {
        "ratioMape": float(np.mean([abs(mesh_ratio(pf_d3[i]) / float(vz["d3_ratio"][i]) - 1.0) * 100.0 for i in range(len(pf_d3))])),
        "nasalSurfaceIwd": float(np.mean([chamfer_pct_roi(pf_d3[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(pf_d3))])),
        "alphaNull": float(np.mean(an_d3)), "alphaGauge": float(np.mean(ag_d3)), "gWild": float(np.mean(gw_d3)), "totalFlips": int(fl_d3),
    }

    ps_bm = vz["ps_bm"]; ps_xv = vz["ps_xv"]
    ps_b = {"X": vz["ps_f20"], "X_views": ps_xv, "d_rays": vz["ps_dr"], "vis": vz["ps_vs"], "m_full": ps_bm, "m_loo": np.repeat(ps_bm[:, None], ps_xv.shape[1], axis=1)}
    pf_ps, _, fl_ps, an_ps, ag_ps, gw_ps = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, ps_b, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    ext["panshot_n15"] = {
        "ratioMape": float(np.mean([abs(mesh_ratio(pf_ps[i]) / float(vz["ps_tr"][i]) - 1.0) * 100.0 for i in range(len(pf_ps))])),
        "alphaNull": float(np.mean(an_ps)), "alphaGauge": float(np.mean(ag_ps)), "gWild": float(np.mean(gw_ps)), "totalFlips": int(fl_ps),
    }

    ast_bm = vz["ast_bm"]; ast_xv = vz["ast_xv"]; ast_gt = vz["ast_gt"]
    ast_b = {"X": vz["ast_f20"], "X_views": ast_xv, "d_rays": vz["ast_dr"], "vis": vz["ast_vs"], "m_full": ast_bm, "m_loo": np.repeat(ast_bm[:, None], ast_xv.shape[1], axis=1)}
    pf_ast, _, fl_ast, an_ast, ag_ast, gw_ast = predict_v11(enc, fus, gate, rg, ref, lora, nasal, distiller, ast_b, None, False, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    ext["astFace_n96"] = {
        "wholeRmseMm": float(np.mean([whole_rmse_mm(pf_ast[i], ast_gt[i]) for i in range(len(pf_ast))])),
        "noseRmseMm": float(np.mean([np.sqrt(np.mean(np.sum((pf_ast[i, nose_idx] - ast_gt[i, nose_idx]) ** 2, axis=1))) * 10.0 for i in range(len(pf_ast))])),
        "alphaNull": float(np.mean(an_ast)), "alphaGauge": float(np.mean(ag_ast)), "gWild": float(np.mean(gw_ast)), "totalFlips": int(fl_ast),
    }

    score = (
        w_va / 5.5
        + ext["astFace_n96"]["wholeRmseMm"] / 3.2
        + ext["ibug3dmdlab_8scans"]["nasalSurfaceIwd"] / 6.8
        + ext["multiface_n8"]["refRatioMape"] / 11.4
        + ext["panshot_n15"]["ratioMape"] / 14.5
        + 0.3 * (corr_comp["k=1"]["wholeRmseMm"] / 6.0)
        + 0.3 * (corr_comp["k=2"]["wholeRmseMm"] / 6.5)
    )

    print(f"[CGF-v11-Full ] RDF11={w_va:.3f}/{n_va:.3f}mm (5023={s_va:.3f}, gW={np.mean(gw_va):.3f}) | AST={ext['astFace_n96']['wholeRmseMm']:.3f}/{ext['astFace_n96']['noseRmseMm']:.3f}mm (an={ext['astFace_n96']['alphaNull']:.3f}, ag={ext['astFace_n96']['alphaGauge']:.3f}, gW={ext['astFace_n96']['gWild']:.3f}) | 3dMD={ext['ibug3dmdlab_8scans']['ratioMape']:.3f}%/{ext['ibug3dmdlab_8scans']['nasalSurfaceIwd']:.3f}%IWD | MF={ext['multiface_n8']['refRatioMape']:.3f}% ({ext['multiface_n8']['baryRefMape']:.3f}% bary) | PS={ext['panshot_n15']['ratioMape']:.3f}% (an={ext['panshot_n15']['alphaNull']:.3f}, gW={ext['panshot_n15']['gWild']:.3f}) | pure k1={corr_pure['k=1']['wholeRmseMm']:.3f} k2={corr_pure['k=2']['wholeRmseMm']:.3f} | comp k1={corr_comp['k=1']['wholeRmseMm']:.3f} k2={corr_comp['k=2']['wholeRmseMm']:.3f} | SCORE={score:.4f}")

    payload = {
        "model": "CGF-Net v11",
        "elapsedSec": round(time.time() - t0, 2),
        "compositeRankScore": float(score),
        "rdf11Val": {"wholeRmseMm": w_va, "noseRmseMm": n_va, "scan5023RmsMm": s_va, "alphaNull": float(np.mean(an_va)), "alphaGauge": float(np.mean(ag_va)), "gWild": float(np.mean(gw_va)), "totalFlips": int(fl_va)},
        "corruptionPureRDF11": corr_pure,
        "corruptionCompoundRDF11": corr_comp,
        "blindExternalZeroShot": ext,
        "conformalQ90Scale": float(ckpt["conformal_q90_scale"]),
    }
    out_json = ROOT / "artifacts" / "cgf_v11_summary.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_json} in {payload['elapsedSec']:.1f}s")


if __name__ == "__main__":
    main()
