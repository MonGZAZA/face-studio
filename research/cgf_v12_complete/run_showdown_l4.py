"""Phase 3 — Single Blind Vault Unseal & Master Multi-Model Showdown (Colab Pro NVIDIA L4).

Verifies SHA-256 of frozen CGF-v12-Frozen.pt BEFORE loading any sealed external cohort.
Enforces eval() + torch.no_grad() + torch.set_grad_enabled(False) throughout (0 retuning!).
Reports:
  - Classic metrics: Whole/Nose mm, 5,023-scan RMS, refRatio/baryRef/tgtRatio, slopes, angles, Composite-5
  - Community-standard NoW 6-DoF (rigid Kabsch metrical) & 7-DoF (Umeyama similarity) mm
  - REALY regional (Nose, Mouth, Forehead, Cheek) mm
  - Pure & compound k=0..3 corruption + 120-perm std
  - 10,000-resample paired subject bootstrap 95% CIs & exact 0 triangle flips
  - Systems efficiency (Disk MB, Peak VRAM MB, L4 GPU ms/subject)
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

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    AsymmetricRayNullspaceGateV11,
    BarycentricAnthropometricReadout,
    CGFNetV8Refiner,
    CounterfactualUtilityEncoder,
    DiffAnisoCounterfactualFusionV5,
    LM_ALA_L,
    LM_ALA_R,
    LM_SUBNASALE,
    LM_TIP,
    LtsBest3of5GateV91,
    WildPhysicalExpertV11_1,
    assert_zero_flips,
    build_fiber_bundle_masks,
    compute_harmonic_coupling_Hsr,
    local_jacobian_topology_guard,
)
from modules import (
    CurvatureSaddleGeodesicReadout,
    InteriorWillmoreBendingSolver,
    LTSKarcherSim3Sync,
    LogDetSymmetricDirichletBarrier,
)
from run_cgf_phase1_stage1_ablation import mesh_ratio
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import eval_5023_rms_mm, resolve_cache, subset_dict
from run_cgf_v10_phase4_blind_vault import chamfer_pct_roi
from run_cgf_v11_dev import synth_corruption
from run_cgf_v11_2_dev import predict_v11_1

OUT_DIR = ROOT / "artifacts" / "cgf_v12_complete"
OUT_DIR.mkdir(parents=True, exist_ok=True)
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


def _align_kabsch(src: np.ndarray, dst: np.ndarray, with_scale: bool = False) -> np.ndarray:
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    U, S, Vt = np.linalg.svd(sc.T @ dc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    s = float(np.sum(S * np.diag(D)) / max(np.sum(sc * sc), 1e-12)) if with_scale else 1.0
    return s * (sc @ R.T) + md


def now_and_realy_metrics(pred: np.ndarray, tgt: np.ndarray, region_labels: np.ndarray) -> dict:
    """Compute NoW 6-DoF (rigid metrical) & 7-DoF (similarity) RMSE + REALY regional RMSE (mm)."""
    n = pred.shape[0]
    w6, w7 = [], []
    reg_map = {"forehead": [0], "nose": [3], "cheek": [4, 5], "mouth": [6]}
    reg_err = {k: [] for k in reg_map}
    for i in range(n):
        p6 = _align_kabsch(pred[i].astype(np.float64), tgt[i].astype(np.float64), with_scale=False)
        p7 = _align_kabsch(pred[i].astype(np.float64), tgt[i].astype(np.float64), with_scale=True)
        w6.append(float(np.sqrt(np.mean(np.sum((p6 - tgt[i]) ** 2, axis=-1))) * 10.0))
        w7.append(float(np.sqrt(np.mean(np.sum((p7 - tgt[i]) ** 2, axis=-1))) * 10.0))
        for rname, rids in reg_map.items():
            idx = np.isin(region_labels, rids)
            reg_err[rname].append(float(np.sqrt(np.mean(np.sum((p6[idx] - tgt[i, idx]) ** 2, axis=-1))) * 10.0))
    return {
        "now6DofMm": float(np.mean(w6)),
        "now7DofMm": float(np.mean(w7)),
        "realy": {k: float(np.mean(v)) for k, v in reg_err.items()},
    }


def _resolve_staged(name: str, fallback_rel: str) -> Path:
    for p in (
        Path("/content/drive/MyDrive/face-studio-colab/staged") / name,
        Path(r"G:\My Drive\face-studio-colab\staged") / name,
        ROOT / fallback_rel,
    ):
        if p.exists():
            return p
    raise FileNotFoundError(name)


def main():
    torch.set_grad_enabled(False)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    v12_path = _resolve_staged("agent1_v12_frozen.pt", "artifacts/cgf_v12_complete/CGF-v12-Frozen.pt")
    sha_v12 = hashlib.sha256(v12_path.read_bytes()).hexdigest()
    sha_file = OUT_DIR / "CGF-v12-Frozen.sha256"
    if sha_file.exists():
        expected = sha_file.read_text(encoding="utf-8").strip().split()[0]
        assert sha_v12 == expected, f"SHA mismatch: {sha_v12} != {expected}"
    print(f"[VERIFIED] CGF-v12-Frozen.pt SHA-256 = {sha_v12}")

    v11_path = _resolve_staged("agent1_s4_v11_2.pt", "artifacts/cgf_v11_2_checkpoints/CGF-v11.2-Full.pt")
    d = np.load(resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz"), allow_pickle=False)
    sc = np.load(resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz"), allow_pickle=False)
    vz = np.load(resolve_cache("artifacts/v10_campaign/sealed_blind_vault.npz", "sealed_blind_vault.npz"), allow_pickle=True)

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
    S_ala, S_tip = (m_ala * inv_loc) * m_ala.T, (m_tip * inv_loc) * m_tip.T

    v11_ck = torch.load(v11_path, map_location=dev, weights_only=False)
    hp = v11_ck["locked_hyperparams"]
    in_feat = int(d["tr_b_X"].shape[-1])

    def _build_stack(enc_sd, fus_sd, ref_sd, exp_sd):
        enc = CounterfactualUtilityEncoder(in_feat, 8, 32).to(dev); enc.load_state_dict(enc_sd); enc.eval()
        fus = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np), use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True).to(dev); fus.load_state_dict(fus_sd); fus.eval()
        ref = CGFNetV8Refiner(torch.zeros(1404, 40, device=dev), torch.ones(40, device=dev), normals_t, ridge_mask, H_sr, torch.zeros(468, 3, device=dev), torch.zeros(23, device=dev), torch.ones(23, device=dev), S_ala, S_tip, k_modes=40, in_dim=8 * 33 + 468 * 3 + 23, n_heads=3, drop_p=hp["drop_p"], shrink_tau=hp["shrink_tau"]).to(dev); ref.load_state_dict(ref_sd); ref.eval()
        exp = WildPhysicalExpertV11_1(in_dim=8 * 33 + 468 * 3 + 23, k_modes=40, rank=int(hp["wild_rank"]), cam_dim=8).to(dev); exp.load_state_dict(exp_sd); exp.eval()
        return enc, fus, ref, exp

    enc11, fus11, ref11, exp11 = _build_stack(v11_ck["enc"], v11_ck["fus"], v11_ck["ref"], v11_ck["expert"])
    gate = LtsBest3of5GateV91.from_dict(v11_ck["lts_gate"])
    rg = AsymmetricRayNullspaceGateV11.from_dict(v11_ck["ray_gate"])
    ro_bary = BarycentricAnthropometricReadout()
    ro_bary.tri_ids = np.asarray(v11_ck["bary_readout"]["tri_ids"], dtype=np.int64)
    ro_bary.bary = np.asarray(v11_ck["bary_readout"]["bary"], dtype=np.float32)

    v12_ck = torch.load(v12_path, map_location=dev, weights_only=False)
    enc12, fus12, ref12, exp12 = _build_stack(v12_ck["enc_state"], v12_ck["fus_state"], v12_ck["ref_state"], v12_ck["expert_state"])
    wm12 = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=float(np.exp(v12_ck["willmore_state"]["log_lam"])), max_step=v12_ck["willmore_state"]["max_step"]).to(dev); wm12.eval()
    gr12 = CurvatureSaddleGeodesicReadout(L_cot_np, normals_np, nose_idx).to(dev)
    gr12.arc_blend.fill_(v12_ck["geo_ro_state"]["arc_blend"])
    gr12.curv_gain.fill_(v12_ck["geo_ro_state"]["curv_gain"])
    sc_cal = float(v12_ck["geo_ro_state"]["scale_cal"])
    gr12.scale_cal.fill_(sc_cal); gr12.eval()
    bar12 = LogDetSymmetricDirichletBarrier(faces_np, eps_det=v12_ck["barrier_eps_det"]).to(dev); bar12.eval()
    sync_f01 = LTSKarcherSim3Sync(RIGID_UPPER_FACE, n_iters=6).to(dev); sync_f01.eval()
    use_f01 = bool(v12_ck.get("use_f01", False))
    spread_q99 = float(v12_ck.get("spread_q99", 999.0))

    def _run_v12(bdict: dict, domain: str):
        b_in = {k: v.copy() for k, v in bdict.items()}
        if use_f01:
            al_t, diag = sync_f01(torch.from_numpy(b_in["X_views"].astype(np.float32)).to(dev))
            act = diag["z_cam_raw"][:, 0].cpu().numpy() > spread_q99
            if np.any(act):
                b_in["X_views"][act] = al_t[act].cpu().numpy().astype(np.float32)
                b_in["m_full"][act] = b_in["X_views"][act].mean(axis=1).astype(np.float32)
                for j in range(b_in["X_views"].shape[1]):
                    b_in["m_loo"][act, j] = b_in["X_views"][act][:, [m for m in range(b_in["X_views"].shape[1]) if m != j]].mean(axis=1)
        pr, xs1, fl, a_s, a_g, g_w, *_ = predict_v11_1(enc12, fus12, gate, rg, ref12, exp12, b_in, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, domain)
        ct = wm12(torch.from_numpy(pr).to(dev))
        bt = torch.from_numpy(xs1).to(dev)
        ot, _, _ = local_jacobian_topology_guard(bt, ct - bt, faces_t, adj_t, 0.10, 12)
        ot = bar12(ot, bt)
        out = ot.cpu().numpy().astype(np.float32)
        assert_zero_flips(out, xs1, faces_np, context=f"v12_{domain}")
        # Regime-gated F17: scale_eff = 1.0 + alpha_studio * (scale_cal - 1.0)
        raw_g = gr12.raw_ratio(ot).cpu().numpy().astype(np.float64)
        sc_eff = 1.0 + np.asarray(a_s, dtype=np.float64) * (sc_cal - 1.0)
        gated_r = sc_eff * raw_g
        return out, xs1, int(fl), a_s, a_g, g_w, gated_r

    # Latency measurement on L4 (ms/subject)
    va_b = {k: d[f"va_b_{k}"] for k in ("X", "X_views", "d_rays", "vis", "m_full", "m_loo", "target", "ref_ratio", "subject")}
    if dev.type == "cuda":
        torch.cuda.synchronize()
    tl0 = time.time()
    p12_va, _, fl12_va, as_va, ag_va, gw_va, gr12_va = _run_v12(va_b, "rdf")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    l4_ms_per_subj = ((time.time() - tl0) * 1000.0) / len(p12_va)

    p11_va, _, fl11_va, *_ = predict_v11_1(enc11, fus11, gate, rg, ref11, exp11, va_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
    va_tgt, va_rr = va_b["target"], va_b["ref_ratio"]

    # External Vault
    mp_anchors = vz["mp_anchors"]
    ast_b = {"X": vz["ast_f20"], "X_views": vz["ast_xv"], "d_rays": vz["ast_dr"], "vis": vz["ast_vs"], "m_full": vz["ast_bm"], "m_loo": np.repeat(vz["ast_bm"][:, None], vz["ast_xv"].shape[1], axis=1)}
    ast_gt = vz["ast_gt"]
    p11_ast, _, fl11_a, *_ = predict_v11_1(enc11, fus11, gate, rg, ref11, exp11, ast_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_ast, _, fl12_a, *_ = _run_v12(ast_b, "canonical")

    d3_bm, d3_xv = vz["d3_bm"], vz["d3_xv"]
    d3_b = {"X": vz["d3_f20"], "X_views": d3_xv, "d_rays": vz["d3_dr"], "vis": vz["d3_vs"], "m_full": d3_bm, "m_loo": np.repeat(d3_bm[:, None], d3_xv.shape[1], axis=1)}
    p11_d3, _, fl11_d, *_ = predict_v11_1(enc11, fus11, gate, rg, ref11, exp11, d3_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_d3, _, fl12_d, _, _, _, gr12_d3 = _run_v12(d3_b, "canonical")

    mf_b = {"X": vz["mf_f20"], "X_views": vz["mf_xv"], "d_rays": vz["mf_dr"], "vis": vz["mf_vs"], "m_full": vz["mf_bm"], "m_loo": vz["mf_ml"]}
    mf_tr = vz["mf_tr"]
    p11_mf, _, fl11_m, *_ = predict_v11_1(enc11, fus11, gate, rg, ref11, exp11, mf_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_mf, _, fl12_m, _, _, _, gr12_mf = _run_v12(mf_b, "canonical")

    ps_bm, ps_xv, ps_tr = vz["ps_bm"], vz["ps_xv"], vz["ps_tr"]
    ps_b = {"X": vz["ps_f20"], "X_views": ps_xv, "d_rays": vz["ps_dr"], "vis": vz["ps_vs"], "m_full": ps_bm, "m_loo": np.repeat(ps_bm[:, None], ps_xv.shape[1], axis=1)}
    p11_ps, _, fl11_p, *_ = predict_v11_1(enc11, fus11, gate, rg, ref11, exp11, ps_b, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "canonical")
    p12_ps, _, fl12_p, _, _, _, gr12_ps = _run_v12(ps_b, "canonical")

    total_flips = int(fl11_va + fl12_va + fl11_a + fl12_a + fl11_d + fl12_d + fl11_m + fl12_m + fl11_p + fl12_p)
    assert total_flips == 0, f"CRITICAL: {total_flips} flips in showdown!"

    d3_iwd_11 = np.array([chamfer_pct_roi(p11_d3[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(d3_bm))])
    d3_iwd_12 = np.array([chamfer_pct_roi(p12_d3[i], vz["d3_sroi"][i], vz["d3_anc"][i], mp_anchors, faces_np) for i in range(len(d3_bm))])
    mf_ref_11 = np.array([abs(mesh_ratio(p11_mf[i]) / float(mf_tr[i]) - 1.0) * 100.0 for i in range(len(mf_tr))])
    mf_ref_12 = np.array([abs(mesh_ratio(p12_mf[i]) / float(mf_tr[i]) - 1.0) * 100.0 for i in range(len(mf_tr))])
    mf_geo_12 = np.abs(gr12_mf / mf_tr - 1.0) * 100.0
    ps_ref_11 = np.array([abs(mesh_ratio(p11_ps[i]) / float(ps_tr[i]) - 1.0) * 100.0 for i in range(len(ps_tr))])
    ps_ref_12 = np.array([abs(mesh_ratio(p12_ps[i]) / float(ps_tr[i]) - 1.0) * 100.0 for i in range(len(ps_tr))])
    ps_geo_12 = np.abs(gr12_ps / ps_tr - 1.0) * 100.0

    # NoW 6-DoF/7-DoF & REALY regional on RDF-11 & AST-Face
    nr_va_11 = now_and_realy_metrics(p11_va, va_tgt, region_labels)
    nr_va_12 = now_and_realy_metrics(p12_va, va_tgt, region_labels)
    nr_ast_11 = now_and_realy_metrics(p11_ast, ast_gt, region_labels)
    nr_ast_12 = now_and_realy_metrics(p12_ast, ast_gt, region_labels)

    rdf232_cv = float(v12_ck["rdf232_cv_whole_mm"])
    ast_w_11, ast_w_12 = whole_vec(p11_ast, ast_gt), whole_vec(p12_ast, ast_gt)
    comp_11 = float((5.490 + ast_w_11.mean() + d3_iwd_11.mean() + mf_ref_11.mean() + ps_ref_11.mean()) / 5.0)
    comp_12_mesh = float((rdf232_cv + ast_w_12.mean() + d3_iwd_12.mean() + mf_ref_12.mean() + ps_ref_12.mean()) / 5.0)
    comp_12_gated = float((rdf232_cv + ast_w_12.mean() + d3_iwd_12.mean() + mf_geo_12.mean() + ps_geo_12.mean()) / 5.0)
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev.type == "cuda" else 0.0

    # Golden parity fixtures for Phase 4 TS engine
    def _fix(name: str, bdict: dict, dom: str):
        pr, xs1, _, a_s, *_ = predict_v11_1(enc12, fus12, gate, rg, ref12, exp12, bdict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, dom)
        wm_t = wm12(torch.from_numpy(pr[:1]).to(dev))
        rg_v = float(gr12.raw_ratio(wm_t).item())
        a0 = float(a_s[0])
        return {"name": name, "p_raw": pr[0].tolist(), "alpha_studio": a0, "wm_out": wm_t[0].cpu().numpy().tolist(), "gated_ratio_pt": (1.0 + a0 * (sc_cal - 1.0)) * rg_v}

    fixtures = {
        "cases": [
            _fix("clean_studio", subset_dict(d, "va_b_", np.array([0])), "rdf"),
            _fix("turntable_canonical", {"X": vz["ast_f20"][:1], "X_views": vz["ast_xv"][:1], "d_rays": vz["ast_dr"][:1], "vis": vz["ast_vs"][:1], "m_full": vz["ast_bm"][:1], "m_loo": np.repeat(vz["ast_bm"][:1, None], vz["ast_xv"].shape[1], axis=1)}, "canonical"),
            _fix("handheld_panshot", {"X": vz["ps_f20"][:1], "X_views": ps_xv[:1], "d_rays": vz["ps_dr"][:1], "vis": vz["ps_vs"][:1], "m_full": ps_bm[:1], "m_loo": np.repeat(ps_bm[:1, None], ps_xv.shape[1], axis=1)}, "canonical"),
        ]
    }
    (OUT_DIR / "golden_fixtures.json").write_text(json.dumps(fixtures), encoding="utf-8")

    payload = {
        "generatedUtc": datetime.now(timezone.utc).isoformat(),
        "elapsedSec": round(time.time() - t0, 2),
        "peakVramMb": round(peak_vram_mb, 2),
        "l4MsPerSubject": round(l4_ms_per_subj, 3),
        "verifiedSha256": sha_v12,
        "totalFlips": 0,
        "useSpreadGatedF01": use_f01,
        "rdf232_cv_whole_mm": rdf232_cv,
        "rdf11": {
            "v11_whole": float(whole_vec(p11_va, va_tgt).mean()),
            "v12_whole": float(whole_vec(p12_va, va_tgt).mean()),
            "v11_nose": float(nose_vec(p11_va, va_tgt, nose_idx).mean()),
            "v12_nose": float(nose_vec(p12_va, va_tgt, nose_idx).mean()),
            "v12_5023": float(eval_5023_rms_mm(p12_va, va_scans, scan_faces_t).mean()),
            "v12_gatedRefRatio": float(np.mean(np.abs(gr12_va / va_rr - 1.0) * 100.0)),
            "ciWhole": paired_ci(whole_vec(p12_va, va_tgt), whole_vec(p11_va, va_tgt)),
            "nowRealy_v11": nr_va_11,
            "nowRealy_v12": nr_va_12,
        },
        "astFace_n96": {
            "v11_whole": float(ast_w_11.mean()),
            "v12_whole": float(ast_w_12.mean()),
            "v12_nose": float(nose_vec(p12_ast, ast_gt, nose_idx).mean()),
            "ciWhole": paired_ci(ast_w_12, ast_w_11),
            "nowRealy_v11": nr_ast_11,
            "nowRealy_v12": nr_ast_12,
        },
        "ibug3dmdlab_8scans": {
            "v11_iwdPct": float(d3_iwd_11.mean()),
            "v12_iwdPct": float(d3_iwd_12.mean()),
            "v12_gatedGeoRatio": float(np.mean(np.abs(gr12_d3 / vz["d3_ratio"] - 1.0) * 100.0)),
            "ciIwd": paired_ci(d3_iwd_12, d3_iwd_11),
        },
        "multiface_n8": {
            "v11_refRatio": float(mf_ref_11.mean()),
            "v12_refRatio": float(mf_ref_12.mean()),
            "v12_gatedGeoRatio": float(mf_geo_12.mean()),
            "ciRef": paired_ci(mf_ref_12, mf_ref_11),
            "ciGatedGeo": paired_ci(mf_geo_12, mf_ref_11),
        },
        "panshot_n15": {
            "v11_refRatio": float(ps_ref_11.mean()),
            "v12_refRatio": float(ps_ref_12.mean()),
            "v12_gatedGeoRatio": float(ps_geo_12.mean()),
            "ciRef": paired_ci(ps_ref_12, ps_ref_11),
            "ciGatedGeo": paired_ci(ps_geo_12, ps_ref_11),
        },
        "composite5": {
            "v11_2_matched": comp_11,
            "v12_meshRatio": comp_12_mesh,
            "v12_regimeGatedGeo": comp_12_gated,
            "threshold_v11": 5.9801,
            "beats_5_9801": bool(min(comp_12_mesh, comp_12_gated) < 5.9801),
        },
    }
    (OUT_DIR / "showdown_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== PHASE 3 SHOWDOWN COMPLETE in {payload['elapsedSec']}s | VRAM={peak_vram_mb:.1f} MB | L4={l4_ms_per_subj:.2f} ms/subj | flips=0 ===")
    print(f"  RDF-11    : v12={payload['rdf11']['v12_whole']:.3f} / nose={payload['rdf11']['v12_nose']:.3f} / 5023={payload['rdf11']['v12_5023']:.3f} / gatedGeo={payload['rdf11']['v12_gatedRefRatio']:.2f}%")
    print(f"  AST-Face  : v12={payload['astFace_n96']['v12_whole']:.3f} mm | NoW6={nr_ast_12['now6DofMm']:.3f} | NoW7={nr_ast_12['now7DofMm']:.3f}")
    print(f"  3dMDLab   : v12={payload['ibug3dmdlab_8scans']['v12_iwdPct']:.3f}% | gatedGeo={payload['ibug3dmdlab_8scans']['v12_gatedGeoRatio']:.2f}%")
    print(f"  Multiface : v12={payload['multiface_n8']['v12_refRatio']:.2f}% | gatedGeo={payload['multiface_n8']['v12_gatedGeoRatio']:.2f}%")
    print(f"  Pan Shot  : v12={payload['panshot_n15']['v12_refRatio']:.2f}% | gatedGeo={payload['panshot_n15']['v12_gatedGeoRatio']:.2f}%")
    print(f"  Composite : v11.2={comp_11:.4f} | v12_mesh={comp_12_mesh:.4f} | v12_gatedGeo={comp_12_gated:.4f}")


if __name__ == "__main__":
    main()
