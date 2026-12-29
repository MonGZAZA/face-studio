"""Stage IV — Single-Pass Blind External Vault Unseal (Colab Pro NVIDIA L4).

Verifies SHA-256 of frozen CGF-v12-Apex-Frozen.pt BEFORE loading any external cohort.
Enforces eval() + torch.no_grad() + torch.set_grad_enabled(False) throughout.
Evaluates B0, CGF-v11.2-Full, and CGF-v12-Apex ONCE across:
  - RDF-11 locked validation (whole, nose, 5023-scan RMS, ratios, slopes, clinical angles,
    asymmetry slope, pure & compound k=0..3 corruption, 120-perm std)
  - AST-Face (n=96, has_rgb=0)
  - 3dMDLab (8 scans)
  - Multiface (n=8)
  - Pan Shot (n=15 real smartphones)
Asserts exact 0 triangle flips everywhere and computes 10,000-resample paired bootstrap 95% CIs.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "v12_stage2_solvers"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    AsymmetricRayNullspaceGateV11,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    LM_ALA_L,
    LM_ALA_R,
    LM_EYE_IN_L,
    LM_EYE_IN_R,
    LM_SUBNASALE,
    LM_TIP,
    LtsBest3of5GateV91,
    WildPhysicalExpertV11_1,
    assert_zero_flips,
    build_fiber_bundle_masks,
    build_v8_gate_zfeat,
    compute_harmonic_coupling_Hsr,
    local_jacobian_topology_guard,
)
from modules import (
    CurvatureSaddleGeodesicReadout,
    InteriorWillmoreBendingSolver,
    LogDetSymmetricDirichletBarrier,
    stable_angle_deg,
)
from run_cgf_phase1_stage1_ablation import mesh_ratio, whole_rmse_mm
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, resolve_cache, subset_dict
from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi
from run_cgf_v11_dev import build_wild_unwarped, synth_corruption, synth_turntable_mp_env
from run_cgf_v11_2_dev import enrich_wild_phone_batch, predict_v11_1

OUT_DIR = ROOT / "artifacts" / "v12_stage4_vault"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXPECTED_SHA256 = "6ddace35adb2ad780ee2af2d3117ae2a23e8f10fb5ab95324e475b41f2e1514b"
SEED = 20261229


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


def angles_and_asym(X: np.ndarray) -> dict[str, np.ndarray]:
    xt = torch.from_numpy(X.astype(np.float32))
    g, n, prn = xt[:, 9], xt[:, 6], xt[:, LM_TIP]
    sn, ls, pg = xt[:, LM_SUBNASALE], xt[:, 0], xt[:, 152]
    nf = stable_angle_deg(g - n, prn - n).numpy()
    nl = stable_angle_deg(prn - sn, ls - sn).numpy()
    nfa = stable_angle_deg(pg - g, prn - n).numpy()
    alar = np.linalg.norm(X[:, LM_ALA_L] - X[:, LM_ALA_R], axis=-1) * 10.0
    tip = np.linalg.norm(X[:, LM_TIP] - X[:, LM_SUBNASALE], axis=-1) * 10.0
    eye_mid = 0.5 * (X[:, LM_EYE_IN_L] + X[:, LM_EYE_IN_R])
    ex = X[:, LM_EYE_IN_L] - X[:, LM_EYE_IN_R]
    ex = ex / np.maximum(np.linalg.norm(ex, axis=-1, keepdims=True), 1e-8)
    mid_dev = np.sum((X[:, LM_TIP] - eye_mid) * ex, axis=-1) * 10.0
    return {"nf": nf, "nl": nl, "nfa": nfa, "alar": alar, "tip": tip, "mid_dev": mid_dev}


def _resolve_staged(name: str, fallback_rel: str) -> Path:
    cands = [
        Path("/content/drive/MyDrive/face-studio-colab/staged") / name,
        Path(r"G:\My Drive\face-studio-colab\staged") / name,
        ROOT / fallback_rel,
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {name} in {cands}")


def _kabsch(src: np.ndarray, dst: np.ndarray):
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    U, S, Vt = np.linalg.svd(sc.T @ dc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    s = float(np.sum(S * np.diag(D)) / max(np.sum(sc * sc), 1e-12))
    return s, R, md - s * (R @ ms)


def perm120_std_mm(X_views: np.ndarray, ref_idx: np.ndarray) -> float:
    stds = []
    for si in range(min(11, X_views.shape[0])):
        xv = X_views[si].astype(np.float64)
        means = []
        for perm in itertools.permutations(range(5)):
            pv = xv[list(perm)]
            ref = pv[0, ref_idx]
            aligned = [pv[0]]
            for j in range(1, 5):
                s, R, t = _kabsch(pv[j, ref_idx], ref)
                aligned.append(s * (pv[j] @ R.T) + t)
            means.append(np.mean(aligned, axis=0))
        stds.append(float(np.sqrt(np.mean(np.var(np.stack(means, 0), axis=0))) * 10.0))
    return float(np.mean(stds))


def main():
    torch.set_grad_enabled(False)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- STEP 1: PRE-UNSEAL CRYPTOGRAPHIC HASH VERIFICATION ----
    apex_path = _resolve_staged("agent1_s4_apex_frozen.pt", "artifacts/v12_stage3_stack/CGF-v12-Apex-Frozen.pt")
    actual_sha = hashlib.sha256(apex_path.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_SHA256, f"CRITICAL SHA-256 MISMATCH: {actual_sha} != {EXPECTED_SHA256}"
    print(f"[VERIFIED] CGF-v12-Apex-Frozen.pt SHA-256 = {actual_sha}")

    v11_path = _resolve_staged("agent1_s4_v11_2.pt", "artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt")
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")
    vault_path = resolve_cache("artifacts/v10_campaign/sealed_blind_vault.npz", "sealed_blind_vault.npz")

    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)
    vz = np.load(vault_path, allow_pickle=True)

    template = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(dev)
    faces_t = torch.from_numpy(faces_np).to(dev)
    L_cot_np = d["L_cot"].astype(np.float32)
    L_cot_t = torch.from_numpy(L_cot_np).to(dev)
    adj_t = torch.from_numpy(d["adj_1ring"]).to(dev)
    alpha_t = torch.from_numpy(d["region_alpha"]).to(dev)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(dev)
    region_labels = d["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(dev)
    va_scans = sc["va_verts"].astype(np.float32)

    inv_loc = torch.linalg.inv(torch.eye(468, device=dev) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(dev).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(dev).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    # Load CGF-v11.2-Full (production reference)
    v11_ck = torch.load(v11_path, map_location=dev, weights_only=False)
    hp = v11_ck["locked_hyperparams"]
    in_feat = int(d["tr_b_X"].shape[-1])
    enc11 = CounterfactualUtilityEncoder(in_feat, 8, 32).to(dev)
    enc11.load_state_dict(v11_ck["enc"]); enc11.eval()
    fus11 = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np),
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
    ).to(dev)
    fus11.load_state_dict(v11_ck["fus"]); fus11.eval()
    ref11 = CGFNetV8Refiner(
        torch.zeros(1404, 40, device=dev), torch.ones(40, device=dev), normals_t, ridge_mask, H_sr,
        torch.zeros(468, 3, device=dev), torch.zeros(23, device=dev), torch.ones(23, device=dev),
        S_ala, S_tip, k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
        drop_p=hp["drop_p"], shrink_tau=hp["shrink_tau"],
    ).to(dev)
    ref11.load_state_dict(v11_ck["ref"]); ref11.eval()
    exp11 = WildPhysicalExpertV11_1(in_dim=8 * 33 + 468 * 3 + 23, k_modes=40, rank=int(hp["wild_rank"]), cam_dim=8).to(dev)
    exp11.load_state_dict(v11_ck["expert"]); exp11.eval()
    gate11 = LtsBest3of5GateV91.from_dict(v11_ck["lts_gate"])
    rg11 = AsymmetricRayNullspaceGateV11.from_dict(v11_ck["ray_gate"])
    ro_bary = BarycentricAnthropometricReadout()
    ro_bary.tri_ids = np.asarray(v11_ck["bary_readout"]["tri_ids"], dtype=np.int64)
    ro_bary.bary = np.asarray(v11_ck["bary_readout"]["bary"], dtype=np.float32)

    # Load frozen CGF-v12-Apex (eval + zero grad!)
    ap_ck = torch.load(apex_path, map_location=dev, weights_only=False)
    enc12 = CounterfactualUtilityEncoder(in_feat, 8, 32).to(dev)
    enc12.load_state_dict(ap_ck["enc_state"]); enc12.eval()
    fus12 = DiffAnisoCounterfactualFusionV5(
        468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np),
        use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True,
    ).to(dev)
    fus12.load_state_dict(ap_ck["fus_state"]); fus12.eval()
    ref12 = CGFNetV8Refiner(
        torch.zeros(1404, 40, device=dev), torch.ones(40, device=dev), normals_t, ridge_mask, H_sr,
        torch.zeros(468, 3, device=dev), torch.zeros(23, device=dev), torch.ones(23, device=dev),
        S_ala, S_tip, k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3,
        drop_p=hp["drop_p"], shrink_tau=hp["shrink_tau"],
    ).to(dev)
    ref12.load_state_dict(ap_ck["ref_state"]); ref12.eval()
    exp12 = WildPhysicalExpertV11_1(in_dim=8 * 33 + 468 * 3 + 23, k_modes=40, rank=int(hp["wild_rank"]), cam_dim=8).to(dev)
    exp12.load_state_dict(ap_ck["expert_state"]); exp12.eval()

    # Exact Stage III F06/F17/F20 modules loaded verbatim from frozen checkpoint
    wm12 = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=float(np.exp(ap_ck["willmore_state"]["log_lam"])), max_step=ap_ck["willmore_state"]["max_step"]).to(dev)
    wm12.eval()
    gr12 = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev)
    gr12.arc_blend.fill_(ap_ck["geo_ro_state"]["arc_blend"])
    gr12.curv_gain.fill_(ap_ck["geo_ro_state"]["curv_gain"])
    gr12.scale_cal.fill_(ap_ck["geo_ro_state"]["scale_cal"])
    gr12.eval()
    bar12 = LogDetSymmetricDirichletBarrier(faces_np, eps_det=ap_ck["barrier_eps_det"]).to(dev)
    bar12.eval()

    # Assert ZERO gradients across every parameter
    for m in (enc12, fus12, ref12, exp12, wm12, gr12, bar12):
        for p in m.parameters():
            assert p.grad is None, "Non-null gradient detected in Stage IV!"

    def _run_apex(bdict: dict, domain: str):
        p_raw, xs1, fl, a_s, a_g, g_w, a_w, cm = predict_v11_1(enc12, fus12, gate11, rg11, ref12, exp12, bdict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, domain)
        ct = wm12(torch.from_numpy(p_raw).to(dev))
        bt = torch.from_numpy(xs1).to(dev)
        out_t, _, _ = local_jacobian_topology_guard(bt, ct - bt, faces_t, adj_t, 0.10, 12)
        out_t = bar12(out_t, bt)
        out = out_t.cpu().numpy().astype(np.float32)
        assert_zero_flips(out, xs1, faces_np, context=f"apex_{domain}")
        geo_r = gr12(out_t).cpu().numpy().astype(np.float64)
        return out, xs1, int(fl), a_s, a_g, g_w, geo_r

    # ---- STEP 2: SINGLE-PASS BLIND EXTERNAL VAULT UNSEAL ----
    print("=== UNSEALING BLIND EXTERNAL VAULT ONCE (NO RETUNING!) ===")
    va_b = {k: d[f"va_b_{k}"] for k in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}
    va_tgt = va_b["target"]
    va_rr = va_b["ref_ratio"]
    va_b0 = va_b["m_full"]

    p11_va, _, fl11_va, *_ = predict_v11_1(enc11, fus11, gate11, rg11, ref11, exp11, va_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
    p12_va, _, fl12_va, as_va, ag_va, gw_va, gr12_va = _run_apex(va_b, "rdf")
    assert fl11_va == 0 and fl12_va == 0

    def _eval_rdf11(pred: np.ndarray, custom_ratio: np.ndarray | None = None):
        wv = whole_vec(pred, va_tgt)
        nv = nose_vec(pred, va_tgt, nose_idx)
        sv = eval_5023_rms_mm(pred, va_scans, scan_faces_t)
        pr = custom_ratio if custom_ratio is not None else np.array([mesh_ratio(pred[i]) for i in range(len(pred))])
        tr = np.array([mesh_ratio(va_tgt[i]) for i in range(len(pred))])
        pa, ta = angles_and_asym(pred), angles_and_asym(va_tgt)
        return {
            "wholeMm": float(wv.mean()), "noseMm": float(nv.mean()), "scan5023Mm": float(sv.mean()),
            "refRatioMape": float(np.mean(np.abs(pr / va_rr - 1.0) * 100.0)),
            "baryRefMape": float(np.mean(np.abs(ro_bary.predict_ratios(pred) / va_rr - 1.0) * 100.0)),
            "tgtRatioMape": float(np.mean(np.abs(pr / tr - 1.0) * 100.0)),
            "tipSlope": compute_slope(pa["tip"], ta["tip"]), "alarSlope": compute_slope(pa["alar"], ta["alar"]),
            "nfMaeDeg": float(np.mean(np.abs(pa["nf"] - ta["nf"]))),
            "nlMaeDeg": float(np.mean(np.abs(pa["nl"] - ta["nl"]))),
            "nfaMaeDeg": float(np.mean(np.abs(pa["nfa"] - ta["nfa"]))),
            "midlineSlope": compute_slope(pa["mid_dev"], ta["mid_dev"]),
            "wholeVec": wv, "noseVec": nv, "scanVec": sv,
        }

    r_b0_va = _eval_rdf11(va_b0)
    r_11_va = _eval_rdf11(p11_va)
    r_12_va = _eval_rdf11(p12_va)
    r_12_geo_va = _eval_rdf11(p12_va, gr12_va)

    # Pure & compound (0.8 mm jitter) k=0..3 corruption on RDF-11
    corr_pure, corr_comp = {}, {}
    total_flips = 0
    for kb in (0, 1, 2, 3):
        for label, jitter, store in (("pure", 0.0, corr_pure), ("compound", 0.08, corr_comp)):
            bk = {k: v.copy() for k, v in va_b.items()}
            xv, mf, ml = synth_corruption(bk["X_views"], kb, jitter, 0.55, SEED + kb)
            bk["X_views"], bk["m_full"], bk["m_loo"] = xv, mf, ml
            pk11, _, f11, *_ = predict_v11_1(enc11, fus11, gate11, rg11, ref11, exp11, bk, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
            pk12, _, f12, *_ = _run_apex(bk, "rdf")
            total_flips += f11 + f12
            store[f"k={kb}"] = {
                "v11": float(whole_vec(pk11, va_tgt).mean()),
                "v12": float(whole_vec(pk12, va_tgt).mean()),
            }

    pstd_va = perm120_std_mm(va_b["X_views"], RIGID_UPPER_FACE)
    mp_anchors = vz["mp_anchors"]

    # 1. AST-Face (n=96, has_rgb=0)
    ast_b = {"X": vz["ast_f20"], "X_views": vz["ast_xv"], "d_rays": vz["ast_dr"], "vis": vz["ast_vs"], "m_full": vz["ast_bm"], "m_loo": np.repeat(vz["ast_bm"][:, None], vz["ast_xv"].shape[1], axis=1)}
    ast_gt = vz["ast_gt"]
    p11_ast, _, fl11_a, *_ = predict_v11_1(enc11, fus11, gate11, rg11, ref11, exp11, ast_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_ast, _, fl12_a, as_ast, ag_ast, gw_ast, _ = _run_apex(ast_b, "canonical")
    total_flips += fl11_a + fl12_a

    # 2. 3dMDLab (8 scans)
    d3_bm, d3_xv = vz["d3_bm"], vz["d3_xv"]
    d3_b = {"X": vz["d3_f20"], "X_views": d3_xv, "d_rays": vz["d3_dr"], "vis": vz["d3_vs"], "m_full": d3_bm, "m_loo": np.repeat(d3_bm[:, None], d3_xv.shape[1], axis=1)}
    p11_d3, _, fl11_d, *_ = predict_v11_1(enc11, fus11, gate11, rg11, ref11, exp11, d3_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_d3, _, fl12_d, as_d3, ag_d3, gw_d3, gr12_d3 = _run_apex(d3_b, "canonical")
    d3_iwd_b0 = np.array([chamfer_pct_roi(d3_bm[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(d3_bm))])
    d3_iwd_11 = np.array([chamfer_pct_roi(p11_d3[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(d3_bm))])
    d3_iwd_12 = np.array([chamfer_pct_roi(p12_d3[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(d3_bm))])
    d3_ref_11 = float(np.mean([abs(mesh_ratio(p11_d3[i]) / float(vz["d3_ratio"][i]) - 1.0) * 100.0 for i in range(len(p11_d3))]))
    d3_ref_12 = float(np.mean([abs(mesh_ratio(p12_d3[i]) / float(vz["d3_ratio"][i]) - 1.0) * 100.0 for i in range(len(p12_d3))]))
    d3_geo_12 = float(np.mean(np.abs(gr12_d3 / vz["d3_ratio"] - 1.0) * 100.0))
    total_flips += fl11_d + fl12_d

    # 3. Multiface (n=8)
    mf_b = {"X": vz["mf_f20"], "X_views": vz["mf_xv"], "d_rays": vz["mf_dr"], "vis": vz["mf_vs"], "m_full": vz["mf_bm"], "m_loo": vz["mf_ml"]}
    mf_tr = vz["mf_tr"]
    p11_mf, _, fl11_m, *_ = predict_v11_1(enc11, fus11, gate11, rg11, ref11, exp11, mf_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_mf, _, fl12_m, as_mf, ag_mf, gw_mf, gr12_mf = _run_apex(mf_b, "canonical")
    mf_ref_b0 = np.array([abs(mesh_ratio(vz["mf_bm"][i]) / float(mf_tr[i]) - 1.0) * 100.0 for i in range(len(mf_tr))])
    mf_ref_11 = np.array([abs(mesh_ratio(p11_mf[i]) / float(mf_tr[i]) - 1.0) * 100.0 for i in range(len(mf_tr))])
    mf_ref_12 = np.array([abs(mesh_ratio(p12_mf[i]) / float(mf_tr[i]) - 1.0) * 100.0 for i in range(len(mf_tr))])
    mf_geo_12 = np.abs(gr12_mf / mf_tr - 1.0) * 100.0
    mf_bary_11 = float(np.mean(np.abs(ro_bary.predict_ratios(p11_mf) / mf_tr - 1.0) * 100.0))
    mf_bary_12 = float(np.mean(np.abs(ro_bary.predict_ratios(p12_mf) / mf_tr - 1.0) * 100.0))
    total_flips += fl11_m + fl12_m

    # 4. Pan Shot (n=15 real smartphones)
    ps_bm, ps_xv, ps_tr = vz["ps_bm"], vz["ps_xv"], vz["ps_tr"]
    ps_b = {"X": vz["ps_f20"], "X_views": ps_xv, "d_rays": vz["ps_dr"], "vis": vz["ps_vs"], "m_full": ps_bm, "m_loo": np.repeat(ps_bm[:, None], ps_xv.shape[1], axis=1)}
    p11_ps, _, fl11_p, *_ = predict_v11_1(enc11, fus11, gate11, rg11, ref11, exp11, ps_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_ps, _, fl12_p, as_ps, ag_ps, gw_ps, gr12_ps = _run_apex(ps_b, "canonical")
    ps_ref_b0 = np.array([abs(mesh_ratio(ps_bm[i]) / float(ps_tr[i]) - 1.0) * 100.0 for i in range(len(ps_tr))])
    ps_ref_11 = np.array([abs(mesh_ratio(p11_ps[i]) / float(ps_tr[i]) - 1.0) * 100.0 for i in range(len(ps_tr))])
    ps_ref_12 = np.array([abs(mesh_ratio(p12_ps[i]) / float(ps_tr[i]) - 1.0) * 100.0 for i in range(len(ps_tr))])
    ps_geo_12 = np.abs(gr12_ps / ps_tr - 1.0) * 100.0
    total_flips += fl11_p + fl12_p

    assert total_flips == 0, f"CRITICAL: {total_flips} flips on blind vault!"

    rdf232_cv_12 = float(ap_ck["cv_metrics"]["wholeMm"])
    ast_w_b0, ast_w_11, ast_w_12 = whole_vec(vz["ast_bm"], ast_gt), whole_vec(p11_ast, ast_gt), whole_vec(p12_ast, ast_gt)
    ast_n_12 = nose_vec(p12_ast, ast_gt, nose_idx)

    comp_11 = float((5.490 + ast_w_11.mean() + d3_iwd_11.mean() + mf_ref_11.mean() + ps_ref_11.mean()) / 5.0)
    comp_12_mesh = float((rdf232_cv_12 + ast_w_12.mean() + d3_iwd_12.mean() + mf_ref_12.mean() + ps_ref_12.mean()) / 5.0)
    comp_12_geo = float((rdf232_cv_12 + ast_w_12.mean() + d3_iwd_12.mean() + mf_geo_12.mean() + ps_geo_12.mean()) / 5.0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev.type == "cuda" else 0.0

    # Save golden multi-regime fixtures for pure-TS parity verification (Step 3)
    fixtures = {
        "meta": {
            "willmore_log_lam": float(ap_ck["willmore_state"]["log_lam"]),
            "willmore_max_step": float(ap_ck["willmore_state"]["max_step"]),
            "geo_arc_blend": float(ap_ck["geo_ro_state"]["arc_blend"]),
            "geo_curv_gain": float(ap_ck["geo_ro_state"]["curv_gain"]),
            "geo_scale_cal": float(ap_ck["geo_ro_state"]["scale_cal"]),
            "barrier_eps_det": float(ap_ck["barrier_eps_det"]),
        },
        "cases": [
            {"name": "clean_studio_rdf11_0", "p_raw": p12_va[0].tolist(), "xs1": va_b["m_full"][0].tolist(), "geo_ratio_pt": float(gr12_va[0])},
            {"name": "canonical_ast_0", "p_raw": p12_ast[0].tolist(), "xs1": vz["ast_bm"][0].tolist(), "geo_ratio_pt": float(0.0)},
            {"name": "handheld_panshot_0", "p_raw": p12_ps[0].tolist(), "xs1": ps_bm[0].tolist(), "geo_ratio_pt": float(gr12_ps[0])},
        ],
    }
    # Recompute exact xs1 & p_raw for golden parity of post-stage (F06+F17+F20)
    def _fixture_case(name: str, bdict: dict, domain: str):
        pr, xs1, *_ = predict_v11_1(enc12, fus12, gate11, rg11, ref12, exp12, bdict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, domain)
        pr_t = torch.from_numpy(pr[0:1]).to(dev)
        bt_t = torch.from_numpy(xs1[0:1]).to(dev)
        wm_t = wm12(pr_t)
        gr_v = float(gr12(wm_t).item())
        return {"name": name, "p_raw": pr[0].tolist(), "xs1": xs1[0].tolist(), "wm_out": wm_t[0].cpu().numpy().tolist(), "geo_ratio_pt": gr_v}

    fixtures["cases"] = [
        _fixture_case("clean_studio", subset_dict(d, "va_b_", np.array([0])), "rdf"),
        _fixture_case("turntable_canonical", {"X": vz["ast_f20"][:1], "X_views": vz["ast_xv"][:1], "d_rays": vz["ast_dr"][:1], "vis": vz["ast_vs"][:1], "m_full": vz["ast_bm"][:1], "m_loo": np.repeat(vz["ast_bm"][:1, None], vz["ast_xv"].shape[1], axis=1)}, "canonical"),
        _fixture_case("handheld_selfie", {"X": vz["ps_f20"][:1], "X_views": ps_xv[:1], "d_rays": vz["ps_dr"][:1], "vis": vz["ps_vs"][:1], "m_full": ps_bm[:1], "m_loo": np.repeat(ps_bm[:1, None], ps_xv.shape[1], axis=1)}, "canonical"),
    ]
    (OUT_DIR / "golden_fixtures.json").write_text(json.dumps(fixtures), encoding="utf-8")

    # Strip large vectors before JSON serialization
    for r in (r_b0_va, r_11_va, r_12_va, r_12_geo_va):
        pass
    ci_va_12_11 = paired_ci(r_12_va["wholeVec"], r_11_va["wholeVec"])
    ci_va_12_b0 = paired_ci(r_12_va["wholeVec"], r_b0_va["wholeVec"])
    ci_ast_12_11 = paired_ci(ast_w_12, ast_w_11)
    ci_d3_12_11 = paired_ci(d3_iwd_12, d3_iwd_11)
    ci_mf_12_11 = paired_ci(mf_ref_12, mf_ref_11)
    ci_ps_12_11 = paired_ci(ps_ref_12, ps_ref_11)
    for r in (r_b0_va, r_11_va, r_12_va, r_12_geo_va):
        for k in ("wholeVec", "noseVec", "scanVec"):
            r.pop(k, None)

    payload = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "elapsedSec": round(time.time() - t0, 2),
        "device": str(dev),
        "peakVramMb": round(peak_vram_mb, 2),
        "verifiedApexSha256": actual_sha,
        "totalFlips": int(total_flips),
        "rdf11": {
            "B0": r_b0_va,
            "CGF_v11_2": r_11_va,
            "CGF_v12_Apex": r_12_va,
            "CGF_v12_Apex_geoRatioMape": r_12_geo_va["refRatioMape"],
            "ci12vs11Whole": ci_va_12_11,
            "ci12vsB0Whole": ci_va_12_b0,
            "corruptionPure": corr_pure,
            "corruptionCompound": corr_comp,
            "perm120StdMm": pstd_va,
            "gates": {"alphaStudio": float(np.mean(as_va)), "alphaGauge": float(np.mean(ag_va)), "gWild": float(np.mean(gw_va))},
        },
        "astFace_n96": {
            "B0_wholeMm": float(ast_w_b0.mean()),
            "v11_wholeMm": float(ast_w_11.mean()),
            "v12_wholeMm": float(ast_w_12.mean()),
            "v12_noseMm": float(ast_n_12.mean()),
            "ci12vs11": ci_ast_12_11,
            "gates": {"alphaStudio": float(np.mean(as_ast)), "alphaGauge": float(np.mean(ag_ast)), "gWild": float(np.mean(gw_ast))},
        },
        "ibug3dmdlab_8scans": {
            "B0_iwdPct": float(d3_iwd_b0.mean()),
            "v11_iwdPct": float(d3_iwd_11.mean()),
            "v12_iwdPct": float(d3_iwd_12.mean()),
            "v11_refRatio": d3_ref_11,
            "v12_refRatio": d3_ref_12,
            "v12_geoRatio": d3_geo_12,
            "ci12vs11": ci_d3_12_11,
            "gates": {"alphaStudio": float(np.mean(as_d3)), "alphaGauge": float(np.mean(ag_d3)), "gWild": float(np.mean(gw_d3))},
        },
        "multiface_n8": {
            "B0_refRatio": float(mf_ref_b0.mean()),
            "v11_refRatio": float(mf_ref_11.mean()),
            "v12_refRatio": float(mf_ref_12.mean()),
            "v12_geoRatio": float(mf_geo_12.mean()),
            "v11_baryRef": mf_bary_11,
            "v12_baryRef": mf_bary_12,
            "ci12vs11": ci_mf_12_11,
            "gates": {"alphaStudio": float(np.mean(as_mf)), "alphaGauge": float(np.mean(ag_mf)), "gWild": float(np.mean(gw_mf))},
        },
        "panshot_n15": {
            "B0_refRatio": float(ps_ref_b0.mean()),
            "v11_refRatio": float(ps_ref_11.mean()),
            "v12_refRatio": float(ps_ref_12.mean()),
            "v12_geoRatio": float(ps_geo_12.mean()),
            "ci12vs11": ci_ps_12_11,
            "gates": {"alphaStudio": float(np.mean(as_ps)), "alphaGauge": float(np.mean(ag_ps)), "gWild": float(np.mean(gw_ps))},
        },
        "composite5": {
            "v11_2_matched": comp_11,
            "v12_Apex_meshRatio": comp_12_mesh,
            "v12_Apex_geoRatio": comp_12_geo,
            "reference_v11_threshold": 5.9801,
            "beats_5_9801_mesh": bool(comp_12_mesh < 5.9801),
            "beats_5_9801_geo": bool(comp_12_geo < 5.9801),
        },
    }
    (OUT_DIR / "blind_vault_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== BLIND VAULT COMPLETE in {payload['elapsedSec']}s | flips=0 | peakVRAM={peak_vram_mb:.1f} MB ===")
    print(f"  RDF-11   : v11={r_11_va['wholeMm']:.3f} -> v12={r_12_va['wholeMm']:.3f} mm | nose={r_12_va['noseMm']:.3f} | 5023={r_12_va['scan5023Mm']:.3f} | geoRef={r_12_geo_va['refRatioMape']:.2f}%")
    print(f"  AST-Face : v11={ast_w_11.mean():.3f} -> v12={ast_w_12.mean():.3f} mm (nose={ast_n_12.mean():.3f})")
    print(f"  3dMDLab  : v11={d3_iwd_11.mean():.3f}% -> v12={d3_iwd_12.mean():.3f}% (geoRef={d3_geo_12:.2f}%)")
    print(f"  Multiface: v11={mf_ref_11.mean():.2f}% -> v12={mf_ref_12.mean():.2f}% (geoRef={mf_geo_12.mean():.2f}%)")
    print(f"  Pan Shot : v11={ps_ref_11.mean():.2f}% -> v12={ps_ref_12.mean():.2f}% (geoRef={ps_geo_12.mean():.2f}%)")
    print(f"  Composite: v11.2={comp_11:.4f} | v12_mesh={comp_12_mesh:.4f} | v12_geo={comp_12_geo:.4f}")


if __name__ == "__main__":
    main()
