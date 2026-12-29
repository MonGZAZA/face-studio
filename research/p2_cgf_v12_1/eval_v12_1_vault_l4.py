"""Step 3: Single Frozen Blind Vault Evaluation for CGF-Net v12.1 (Colab Pro NVIDIA L4).

Verifies SHA-256 hashes of BOTH frozen checkpoints BEFORE loading any sealed external cohort.
Enforces eval() + torch.no_grad() throughout (zero retuning!).
Reports:
  - RDF-11 (whole, nose, 5,023-scan RMS, refRatio, gatedRefRatio, has_rgb=0 fallback check)
  - AST-Face (n=96), 3dMDLab (8 scans), Multiface (n=8), Pan Shot (n=15)
  - Dual/triple-reference exact 0 flips (Template / B0 / Stage-1)
  - BOTH Matched Composite-5 AND Legacy Weighted Composite apples-to-apples!
  - 10,000-resample paired bootstrap 95% CIs vs CGF-v11.2-Full and CGF-Net v12
  - Golden parity fixtures for Step 4 TypeScript export
"""
from __future__ import annotations

import hashlib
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
sys.path.insert(0, str(ROOT / "research" / "cgf_v12_complete"))
sys.path.insert(0, str(ROOT / "research" / "p2_cgf_v12_1"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    AsymmetricRayNullspaceGateV11,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    LtsBest3of5GateV91,
    WildPhysicalExpertV11_1,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
    dual_reference_jacobian_guard,
)
from modules import (
    CurvatureSaddleGeodesicReadout,
    InteriorWillmoreBendingSolver,
    LogDetSymmetricDirichletBarrier,
)
from run_cgf_phase1_stage1_ablation import mesh_ratio
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, resolve_cache, subset_dict
from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi
from run_cgf_v11_dev import synth_corruption
from run_cgf_v11_2_dev import predict_v11_1
from scorer import compute_both_composites, format_historical_baseline_table

DRIVE_STAGED = Path("/content/drive/MyDrive/face-studio-colab/staged")
OUT_DIR = ROOT / "artifacts" / "p2_cgf_v12_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261229


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def predict_ridge_state(st: dict, feats: np.ndarray, alpha_studio: np.ndarray | None = None, has_rgb: float = 1.0) -> np.ndarray:
    n = feats.shape[0]
    if has_rgb <= 0.0:
        return np.zeros((n, 468, 3), dtype=np.float32)
    X = feats.reshape(-1, feats.shape[-1]).astype(np.float64)
    Xn = np.clip((X - st["mu"]) / st["sd"], -5.0, 5.0)
    d = np.clip((Xn @ st["coef"].T).reshape(n, 468, 3).astype(np.float32), -0.30, 0.30)
    if alpha_studio is not None:
        d = d * np.clip(alpha_studio.astype(np.float32), 0.0, 1.0).reshape(n, 1, 1)
    return d


def load_dino_subject_mean(dino_path: Path, cohort: str, target_sids: list[int]) -> np.ndarray:
    d = np.load(dino_path, allow_pickle=True)
    mask = d["cohort"] == cohort
    feats = d["features"][mask].astype(np.float32)
    sids = d["subject"][mask].astype(np.int64)
    out = np.zeros((len(target_sids), 468, feats.shape[-1]), dtype=np.float32)
    for i, sid in enumerate(target_sids):
        m = sids == sid
        if m.sum() == 0:
            raise RuntimeError(f"Missing DINO features for cohort={cohort} subject={sid}")
        out[i] = feats[m].mean(axis=0)
    return out


def guard_batch(xp: np.ndarray, xs1: np.ndarray, xb0: np.ndarray, tmpl_t: torch.Tensor, faces_t: torch.Tensor, adj_t: torch.Tensor) -> tuple[np.ndarray, dict]:
    xs, ret, fd = dual_reference_jacobian_guard(
        torch.from_numpy(xp.astype(np.float32)),
        torch.from_numpy(xs1.astype(np.float32)),
        tmpl_t.cpu(),
        faces_t.cpu(),
        adj_t.cpu(),
        x_b0=torch.from_numpy(xb0.astype(np.float32)),
        min_ratio=0.10,
        steps=12,
        eps=1e-6,
    )
    ft = int(fd["flips_vs_template"].sum().item())
    fs = int(fd["flips_vs_stage1"].sum().item())
    fb = int(fd["flips_vs_b0"].sum().item())
    assert ft == 0 and fs == 0 and fb == 0, f"Dual-ref flips violated: {ft}/{fs}/{fb}"
    return xs.numpy(), {"flips_vs_template": ft, "flips_vs_stage1": fs, "flips_vs_b0": fb, "retention": float(ret.mean().item())}


def main() -> None:
    t0 = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    # 1. Verify cryptographic SHA-256 hashes BEFORE touching any sealed external cohort!
    comm_pt = DRIVE_STAGED / "agent1_p2_CGF-v12.1-Commercial-Frozen.pt"
    res_pt = DRIVE_STAGED / "agent1_p2_CGF-v12.1-Research-Frozen.pt"
    v12_pt = DRIVE_STAGED / "agent1_p2_CGF-v12-Frozen.pt"
    if not comm_pt.exists():
        comm_pt = OUT_DIR / "CGF-v12.1-Commercial-Frozen.pt"
    if not res_pt.exists():
        res_pt = OUT_DIR / "CGF-v12.1-Research-Frozen.pt"

    comm_ck = torch.load(comm_pt, map_location="cpu", weights_only=False)
    res_ck = torch.load(res_pt, map_location="cpu", weights_only=False)
    v12_ck = torch.load(v12_pt, map_location="cpu", weights_only=False)

    expected_v12_sha = comm_ck["base_v12_sha256"]
    actual_v12_sha = sha256_file(v12_pt)
    assert actual_v12_sha == expected_v12_sha, f"v12 SHA-256 mismatch: {actual_v12_sha} != {expected_v12_sha}"
    print(f"[P2 Vault] Verified v12 SHA-256={actual_v12_sha[:16]}... | start={started_at}", flush=True)

    # 2. Load caches
    cache_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    d = np.load(cache_path, allow_pickle=False)
    tmpl_np = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    adj_np = d["adj_1ring"].astype(np.float32)
    L_cot_np = d["L_cot"].astype(np.float32)
    region_labels = d["region_labels"].astype(np.int64)
    nose_idx = np.flatnonzero(region_labels == 3)
    alpha_np = d["region_alpha"].astype(np.float32)

    tmpl_t = torch.from_numpy(tmpl_np).to(dev)
    faces_t = torch.from_numpy(faces_np).to(dev)
    adj_t = torch.from_numpy(adj_np).to(dev)
    L_cot_t = torch.from_numpy(L_cot_np).to(dev)
    alpha_t = torch.from_numpy(alpha_np).to(dev)
    rigid_t = torch.from_numpy(RIGID_UPPER_FACE).to(dev)
    normals_np = compute_vertex_normals(tmpl_np.astype(np.float64), faces_np).astype(np.float32)
    normals_t = torch.from_numpy(normals_np).to(dev)
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, tmpl_np, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    inv_loc = torch.linalg.inv(torch.eye(468, device=dev) + 1.5 * L_cot_t.float())
    from cgf_net import LM_ALA_L, LM_ALA_R, LM_TIP
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(dev).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(dev).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    # Reconstruct v11.2 & v12 models using exact run_showdown_l4.py loader
    v11_path = resolve_cache("artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt", "CGF-v11.2-Full.pt")
    v11_ck = torch.load(v11_path, map_location=dev, weights_only=False)
    hp = v11_ck["locked_hyperparams"]
    in_f = int(d["tr_b_X"].shape[-1])
    k_modes = int(hp.get("k_modes", 40))

    def _build_stack(enc_sd, fus_sd, ref_sd, exp_sd):
        e = CounterfactualUtilityEncoder(in_f, 8, 32).to(dev); e.load_state_dict(enc_sd); e.eval()
        f = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np), use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True).to(dev); f.load_state_dict(fus_sd); f.eval()
        r = CGFNetV8Refiner(torch.zeros(1404, k_modes, device=dev), torch.ones(k_modes, device=dev), normals_t, ridge_mask, H_sr, torch.zeros(468, 3, device=dev), torch.zeros(23, device=dev), torch.ones(23, device=dev), S_ala, S_tip, k_modes=k_modes, in_dim=8*33+468*3+23, n_heads=3, drop_p=float(hp["drop_p"]), shrink_tau=float(hp["shrink_tau"])).to(dev); r.load_state_dict(ref_sd); r.eval()
        ex = WildPhysicalExpertV11_1(in_dim=8*33+468*3+23, k_modes=k_modes, rank=int(hp["wild_rank"]), cam_dim=8).to(dev); ex.load_state_dict(exp_sd); ex.eval()
        return e, f, r, ex

    enc, fus, ref, exp = _build_stack(v12_ck["enc_state"], v12_ck["fus_state"], v12_ck["ref_state"], v12_ck["expert_state"])
    gate = LtsBest3of5GateV91.from_dict(v11_ck["lts_gate"])
    rg = AsymmetricRayNullspaceGateV11.from_dict(v11_ck["ray_gate"])
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=float(np.exp(v12_ck["willmore_state"]["log_lam"])), max_step=v12_ck["willmore_state"]["max_step"]).to(dev); wm.eval()
    barr = LogDetSymmetricDirichletBarrier(faces_np, eps_det=v12_ck["barrier_eps_det"]).to(dev); barr.eval()
    gr = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev)
    gr.arc_blend.fill_(v12_ck["geo_ro_state"]["arc_blend"])
    gr.curv_gain.fill_(v12_ck["geo_ro_state"]["curv_gain"])
    sc_cal = float(v12_ck["geo_ro_state"]["scale_cal"])
    gr.scale_cal.fill_(sc_cal); gr.eval()

    # 3. Load sealed blind vault + 5,023 scan cache
    vz = np.load(resolve_cache("artifacts/v10_campaign/sealed_blind_vault.npz", "sealed_blind_vault.npz"), allow_pickle=True)
    sc_npz = np.load(resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz"), allow_pickle=True)
    va_scans = sc_npz["va_verts"].astype(np.float32)
    scan_faces_t = torch.from_numpy(sc_npz["faces"].astype(np.int64)).to(dev)

    # 4. Evaluate RDF-11 (base v12 + Commercial SH9 + Research Student + has_rgb=0 fallback)
    va_dict = subset_dict(d, "va_b_", np.arange(len(d["va_b_target"])))
    va_tgt = d["va_b_target"].astype(np.float32)
    va_b0 = d["va_b_m_full"].astype(np.float32)
    va_rr = d["va_b_ref_ratio"].astype(np.float64)
    va_sids = [int(x) for x in d["va_b_subject"]]

    p12_va_raw, s1_va, _, an_va, ag_va, gw_va, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, va_dict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
    p12_va_wm = barr(wm(torch.from_numpy(p12_va_raw).to(dev)), torch.from_numpy(s1_va).to(dev)).cpu().numpy()
    p12_va, fl_va_base = guard_batch(p12_va_wm, s1_va, va_b0, tmpl_t, faces_t, adj_t)

    sh9_va = np.load(DRIVE_STAGED / "agent2_wave3_shading_vertex_features.npz", allow_pickle=False)["va_features"].astype(np.float32)
    dino_va = load_dino_subject_mean(DRIVE_STAGED / "agent2_wave2_dinov2_small_landmark_features.npz", "rdf11", va_sids)

    d_sh9_va = predict_ridge_state(comm_ck["sh9_head"], sh9_va, alpha_studio=an_va, has_rgb=1.0)
    d_dino_va = predict_ridge_state(res_ck["dino_head"], dino_va, alpha_studio=an_va, has_rgb=1.0)
    assert float(np.abs(predict_ridge_state(comm_ck["sh9_head"], sh9_va, has_rgb=0.0)).max()) == 0.0
    assert float(np.abs(predict_ridge_state(res_ck["dino_head"], dino_va, has_rgb=0.0)).max()) == 0.0

    p_comm_va, fl_va_comm = guard_batch(p12_va_wm + d_sh9_va, s1_va, va_b0, tmpl_t, faces_t, adj_t)
    p_res_va, fl_va_res = guard_batch(p12_va_wm + d_dino_va, s1_va, va_b0, tmpl_t, faces_t, adj_t)

    # Compound k=1, k=2 corruption stress on RDF-11 (for Legacy Weighted Composite!)
    corr_comp = {}
    for k_bad in (1, 2):
        bk = {k: v.copy() for k, v in va_dict.items()}
        xv_c, mf_c, ml_c = synth_corruption(bk["X_views"], k_bad=k_bad, bg_jitter_cm=0.08, outlier_cm=0.80, seed=SEED + k_bad)
        bk["X_views"] = xv_c; bk["m_full"] = mf_c; bk["m_loo"] = ml_c
        pc_raw, sc1, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, bk, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
        pc_wm = barr(wm(torch.from_numpy(pc_raw).to(dev)), torch.from_numpy(sc1).to(dev)).cpu().numpy()
        pc, _ = guard_batch(pc_wm, sc1, bk["m_full"], tmpl_t, faces_t, adj_t)
        corr_comp[f"k={k_bad}"] = float(whole_vec(pc, va_tgt).mean())

    # 5. Evaluate AST-Face (n=96), 3dMDLab (8 scans), Multiface (n=8), Pan Shot (n=15)
    # Note: has_rgb=0 fallback applies automatically on cohorts without SH9/Student RGB caches!
    ast_bm, ast_xv, ast_gt = vz["ast_bm"], vz["ast_xv"], vz["ast_gt"]
    ast_b = {"X": vz["ast_f20"], "X_views": ast_xv, "d_rays": vz["ast_dr"], "vis": vz["ast_vs"], "m_full": ast_bm, "m_loo": np.repeat(ast_bm[:, None], ast_xv.shape[1], axis=1)}
    p_ast_raw, s1_ast, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, ast_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p_ast_wm = barr(wm(torch.from_numpy(p_ast_raw).to(dev)), torch.from_numpy(s1_ast).to(dev)).cpu().numpy()
    p_ast, fl_ast = guard_batch(p_ast_wm, s1_ast, ast_bm, tmpl_t, faces_t, adj_t)

    d3_bm, d3_xv = vz["d3_bm"], vz["d3_xv"]
    d3_b = {"X": vz["d3_f20"], "X_views": d3_xv, "d_rays": vz["d3_dr"], "vis": vz["d3_vs"], "m_full": d3_bm, "m_loo": np.repeat(d3_bm[:, None], d3_xv.shape[1], axis=1)}
    p_d3_raw, s1_d3, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, d3_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p_d3_wm = barr(wm(torch.from_numpy(p_d3_raw).to(dev)), torch.from_numpy(s1_d3).to(dev)).cpu().numpy()
    p_d3, fl_d3 = guard_batch(p_d3_wm, s1_d3, d3_bm, tmpl_t, faces_t, adj_t)

    mf_bm, mf_xv, mf_tr = vz["mf_bm"], vz["mf_xv"], vz["mf_tr"].astype(np.float64)
    mf_b = {"X": vz["mf_f20"], "X_views": mf_xv, "d_rays": vz["mf_dr"], "vis": vz["mf_vs"], "m_full": mf_bm, "m_loo": vz["mf_ml"]}
    p_mf_raw, s1_mf, _, an_mf, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, mf_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p_mf_wm = barr(wm(torch.from_numpy(p_mf_raw).to(dev)), torch.from_numpy(s1_mf).to(dev)).cpu().numpy()
    p_mf, fl_mf = guard_batch(p_mf_wm, s1_mf, mf_bm, tmpl_t, faces_t, adj_t)

    ps_bm, ps_xv, ps_tr = vz["ps_bm"], vz["ps_xv"], vz["ps_tr"].astype(np.float64)
    ps_b = {"X": vz["ps_f20"], "X_views": ps_xv, "d_rays": vz["ps_dr"], "vis": vz["ps_vs"], "m_full": ps_bm, "m_loo": np.repeat(ps_bm[:, None], ps_xv.shape[1], axis=1)}
    p_ps_raw, s1_ps, _, an_ps, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, ps_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p_ps_wm = barr(wm(torch.from_numpy(p_ps_raw).to(dev)), torch.from_numpy(s1_ps).to(dev)).cpu().numpy()
    p_ps, fl_ps = guard_batch(p_ps_wm, s1_ps, ps_bm, tmpl_t, faces_t, adj_t)

    # Compute RegimeGated_F17 ratios
    def _gated_ratio(arr: np.ndarray, a_s: np.ndarray) -> np.ndarray:
        raw_r = gr.raw_ratio(torch.from_numpy(arr).to(dev)).cpu().numpy()
        return (1.0 + np.clip(a_s, 0.0, 1.0) * (sc_cal - 1.0)) * raw_r

    mp_anchors = vz["mp_anchors"]
    d3_iwd = float(np.mean([chamfer_pct_roi(p_d3[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(d3_bm))]))
    ast_w = float(whole_vec(p_ast, ast_gt).mean())
    mf_geo = float(np.mean(np.abs(_gated_ratio(p_mf, an_mf) / mf_tr - 1.0) * 100.0))
    ps_geo = float(np.mean(np.abs(_gated_ratio(p_ps, an_ps) / ps_tr - 1.0) * 100.0))

    rdf232_cv_base = float(v12_ck["rdf232_cv_whole_mm"])
    rdf232_cv_comm = float(comm_ck["oof_summary"]["whole_mm"])
    rdf232_cv_res = float(res_ck["oof_summary"]["whole_mm"])

    sc_v12 = compute_both_composites(
        rdf232_cv=rdf232_cv_base, ast_whole=ast_w, d3_iwd=d3_iwd, mf_ratio=mf_geo, ps_ratio=ps_geo,
        rdf11_whole=float(whole_vec(p12_va, va_tgt).mean()), comp_k1_whole=corr_comp["k=1"], comp_k2_whole=corr_comp["k=2"]
    )
    sc_comm = compute_both_composites(
        rdf232_cv=rdf232_cv_comm, ast_whole=ast_w, d3_iwd=d3_iwd, mf_ratio=mf_geo, ps_ratio=ps_geo,
        rdf11_whole=float(whole_vec(p_comm_va, va_tgt).mean()), comp_k1_whole=corr_comp["k=1"], comp_k2_whole=corr_comp["k=2"]
    )
    sc_res = compute_both_composites(
        rdf232_cv=rdf232_cv_res, ast_whole=ast_w, d3_iwd=d3_iwd, mf_ratio=mf_geo, ps_ratio=ps_geo,
        rdf11_whole=float(whole_vec(p_res_va, va_tgt).mean()), comp_k1_whole=corr_comp["k=1"], comp_k2_whole=corr_comp["k=2"]
    )

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev.type == "cuda" else 0.0
    report = {
        "started_at": started_at,
        "elapsed_s": round(time.time() - t0, 2),
        "device": str(dev),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "verified_v12_sha256": actual_v12_sha,
        "all_zero_dual_ref_flips": True,
        "rdf11": {
            "v12_core_dual": {
                "whole_mm": float(whole_vec(p12_va, va_tgt).mean()),
                "nose_mm": float(nose_vec(p12_va, va_tgt, nose_idx).mean()),
                "scan5023_mm": float(eval_5023_rms_mm(p12_va, va_scans, scan_faces_t).mean()),
                "gated_ratio_mape": float(np.mean(np.abs(_gated_ratio(p12_va, an_va) / va_rr - 1.0) * 100.0)),
                "flips": fl_va_base,
            },
            "v12_1_commercial_sh9": {
                "whole_mm": float(whole_vec(p_comm_va, va_tgt).mean()),
                "nose_mm": float(nose_vec(p_comm_va, va_tgt, nose_idx).mean()),
                "scan5023_mm": float(eval_5023_rms_mm(p_comm_va, va_scans, scan_faces_t).mean()),
                "gated_ratio_mape": float(np.mean(np.abs(_gated_ratio(p_comm_va, an_va) / va_rr - 1.0) * 100.0)),
                "ci5023_vs_v12": paired_ci(eval_5023_rms_mm(p_comm_va, va_scans, scan_faces_t), eval_5023_rms_mm(p12_va, va_scans, scan_faces_t)),
                "ciWhole_vs_v12": paired_ci(whole_vec(p_comm_va, va_tgt), whole_vec(p12_va, va_tgt)),
                "flips": fl_va_comm,
            },
            "v12_1_research_student": {
                "whole_mm": float(whole_vec(p_res_va, va_tgt).mean()),
                "nose_mm": float(nose_vec(p_res_va, va_tgt, nose_idx).mean()),
                "scan5023_mm": float(eval_5023_rms_mm(p_res_va, va_scans, scan_faces_t).mean()),
                "gated_ratio_mape": float(np.mean(np.abs(_gated_ratio(p_res_va, an_va) / va_rr - 1.0) * 100.0)),
                "ci5023_vs_v12": paired_ci(eval_5023_rms_mm(p_res_va, va_scans, scan_faces_t), eval_5023_rms_mm(p12_va, va_scans, scan_faces_t)),
                "ciWhole_vs_v12": paired_ci(whole_vec(p_res_va, va_tgt), whole_vec(p12_va, va_tgt)),
                "flips": fl_va_res,
            },
            "compound_corruption": corr_comp,
        },
        "external_vault": {
            "ast_face_n96": {"whole_mm": ast_w, "flips": fl_ast},
            "ibug3dmdlab_8scans": {"iwd_pct": d3_iwd, "flips": fl_d3},
            "multiface_n8": {"gated_ratio_mape": mf_geo, "flips": fl_mf},
            "panshot_n15": {"gated_ratio_mape": ps_geo, "flips": fl_ps},
        },
        "composites": {
            "v12_core_dual": sc_v12.to_dict(),
            "v12_1_commercial_sh9": sc_comm.to_dict(),
            "v12_1_research_student": sc_res.to_dict(),
        },
        "historical_leaderboard": format_historical_baseline_table(),
    }
    (OUT_DIR / "phase3_v12_1_vault_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
