"""Step 1 — Extract v12 Exact MediaPipe alpha_mp_gate + Dual-Cloud Separate Feature Cache.

Loads frozen CGF-v12-Frozen.pt + CGF-v11.2-Full.pt (read-only) on RDF-232 to get:
  - X_base_MP (B0), X_v12_base (v12 guarded mesh), s1_v12, and alpha_mp_gate (an).
Rigidly aligns eigen-damped Stage1-GLR-663 (from v13.3 cache) into X_base_MP's frame via Sim(3)
on upper-face rigid anchors (separate heteroscedastic clouds — NEVER early-concatenated SVD!).

ZERO vault reads! RDF-11 & sealed_blind_vault.npz remain 100% SEALED.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "v12_stage2_solvers"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v12_complete"))
sys.path.insert(0, str(REPO_ROOT / "research" / "p2_cgf_v12_1"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v13_glr"))

from build_cgf_geometric_cache import RIGID_UPPER_FACE, compute_vertex_normals
from cgf_net import (
    LM_ALA_L,
    LM_ALA_R,
    LM_TIP,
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
from modules import InteriorWillmoreBendingSolver, LogDetSymmetricDirichletBarrier
from run_cgf_v5_1_paper_lock import build_2ring_mask
from run_cgf_v10_phase1_v91 import subset_dict
from run_cgf_v11_2_dev import predict_v11_1

_s2_v13 = import_module("02_stage1_glr_native")

V13_2_ART = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
V13_3_ART = REPO_ROOT / "artifacts" / "cgf_v13_3_glr"
OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_5_hybrid"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_v12_stack(d: np.lib.npyio.NpzFile, dev: torch.device):
    tmpl_np = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    adj_np = d["adj_1ring"].astype(np.float32)
    L_cot_np = d["L_cot"].astype(np.float32)
    region_labels = d["region_labels"].astype(np.int64)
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
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(dev).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(dev).view(468, 1)
    S_ala = (m_ala * inv_loc) * m_ala.T
    S_tip = (m_tip * inv_loc) * m_tip.T

    v11_ck = torch.load(REPO_ROOT / "artifacts" / "cgf_v11_2_checkpoints" / "CGF-v11.2-Full.pt", map_location=dev, weights_only=False)
    v12_ck = torch.load(REPO_ROOT / "artifacts" / "cgf_v12_complete" / "CGF-v12-Frozen.pt", map_location=dev, weights_only=False)
    hp = v11_ck["locked_hyperparams"]
    in_f = int(d["tr_b_X"].shape[-1])
    k_modes = int(hp.get("k_modes", 40))

    enc = CounterfactualUtilityEncoder(in_f, 8, 32).to(dev); enc.load_state_dict(v12_ck["enc_state"]); enc.eval()
    fus = DiffAnisoCounterfactualFusionV5(468, 8, L_cot=torch.from_numpy(L_cot_np), vertex_normals=torch.from_numpy(normals_np), use_coalition=True, use_rim=True, use_neff_gate=True, use_persp_rays=True).to(dev); fus.load_state_dict(v12_ck["fus_state"]); fus.eval()
    ref = CGFNetV8Refiner(torch.zeros(1404, k_modes, device=dev), torch.ones(k_modes, device=dev), normals_t, ridge_mask, H_sr, torch.zeros(468, 3, device=dev), torch.zeros(23, device=dev), torch.ones(23, device=dev), S_ala, S_tip, k_modes=k_modes, in_dim=8*33+468*3+23, n_heads=3, drop_p=float(hp["drop_p"]), shrink_tau=float(hp["shrink_tau"])).to(dev); ref.load_state_dict(v12_ck["ref_state"]); ref.eval()
    exp = WildPhysicalExpertV11_1(in_dim=8*33+468*3+23, k_modes=k_modes, rank=int(hp["wild_rank"]), cam_dim=8).to(dev); exp.load_state_dict(v12_ck["expert_state"]); exp.eval()
    gate = LtsBest3of5GateV91.from_dict(v11_ck["lts_gate"])
    rg = AsymmetricRayNullspaceGateV11.from_dict(v11_ck["ray_gate"])
    wm = InteriorWillmoreBendingSolver(L_cot_np, faces_np, init_lam=float(np.exp(v12_ck["willmore_state"]["log_lam"])), max_step=v12_ck["willmore_state"]["max_step"]).to(dev); wm.eval()
    barr = LogDetSymmetricDirichletBarrier(faces_np, eps_det=v12_ck["barrier_eps_det"]).to(dev); barr.eval()
    return enc, fus, gate, rg, ref, exp, wm, barr, (tmpl_t, faces_t, adj_t, L_cot_t, alpha_t, rigid_t)


def align_glr663_to_mp(P_663: np.ndarray, X_mp: np.ndarray, canon_663: np.ndarray, rigid_idx_663: np.ndarray, W_geo: np.ndarray) -> np.ndarray:
    """Rigid Sim(3) alignment of GLR-663 into MediaPipe X_base_MP frame via upper-face rigid anchors."""
    # Map GLR-663 rigid subset through W_geo onto MP 468 rigid frame
    X_glr_468 = W_geo @ (P_663 - canon_663)
    # Match on RIGID_UPPER_FACE vertices
    src_r = X_glr_468[RIGID_UPPER_FACE].astype(np.float64)
    dst_r = (X_mp[RIGID_UPPER_FACE] - X_mp[RIGID_UPPER_FACE].mean(0, keepdims=True)).astype(np.float64)
    _, s, R, _ = _s2_v13.kabsch_sim3(src_r + canon_663[rigid_idx_663].mean(0), X_mp[RIGID_UPPER_FACE].astype(np.float64), with_scale=True)
    c_src = (P_663[rigid_idx_663]).mean(0)
    c_dst = X_mp[RIGID_UPPER_FACE].mean(0)
    return (s * ((P_663 - c_src) @ R.T) + c_dst).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    d = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    me = np.load(V13_3_ART / "v13_3_multienv_dev_cache.npz", allow_pickle=False)
    wgeo_z = np.load(V13_2_ART / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)
    rigid_idx_663 = wgeo_z["rigid_idx"].astype(np.int64)
    W_geo = wgeo_z["W_geo"].astype(np.float32)

    enc, fus, gate, rg, ref, exp, wm, barr, (tmpl_t, faces_t, adj_t, L_cot_t, alpha_t, rigid_t) = load_v12_stack(d, dev)
    n = len(d["tr_b_target"])
    tr_dict = subset_dict(d, "tr_b_", np.arange(n))
    p12_raw, s1_tr, _, an_tr, ag_tr, gw_tr, *_ = predict_v11_1(enc, fus, gate, rg, ref, exp, tr_dict, alpha_t, L_cot_t, rigid_t, faces_t, adj_t, "rdf")
    p12_wm = barr(wm(torch.from_numpy(p12_raw).to(dev)), torch.from_numpy(s1_tr).to(dev)).cpu().numpy()
    b0_tr = d["tr_b_m_full"].astype(np.float32)
    p12_safe, _, _ = dual_reference_jacobian_guard(torch.from_numpy(p12_wm), torch.from_numpy(s1_tr), tmpl_t.cpu(), faces_t.cpu(), adj_t.cpu(), x_b0=torch.from_numpy(b0_tr))
    p12_np = p12_safe.numpy()

    # Align eigen-damped Stage1-GLR-663 into MP B0 frame for env0 & env3
    P663_e0 = np.stack([align_glr663_to_mp(me["env0_clean5_P663"][i], b0_tr[i], canon_663, rigid_idx_663, W_geo) for i in range(n)])
    P663_e3 = np.stack([align_glr663_to_mp(me["env3_selfie_P663"][i], b0_tr[i], canon_663, rigid_idx_663, W_geo) for i in range(n)])

    out_npz = OUT_DIR / "v13_5_hybrid_dev_cache.npz"
    np.savez_compressed(
        out_npz,
        tr_sids=d["tr_b_subject"].astype(np.int64),
        X_b0=b0_tr,
        X_v12=p12_np,
        s1_v12=s1_tr.astype(np.float32),
        alpha_mp_gate=an_tr.astype(np.float32),
        alpha_gauge_v12=ag_tr.astype(np.float32),
        g_wild_v12=gw_tr.astype(np.float32),
        P663_e0=P663_e0,
        P663_e3=P663_e3,
        nobs_e0=me["env0_clean5_nobs"].astype(np.float32),
        nobs_e3=me["env3_selfie_nobs"].astype(np.float32),
        zcam_e0=me["env0_clean5_zcam"].astype(np.float32),
        zcam_e3=me["env3_selfie_zcam"].astype(np.float32),
    )
    meta = {
        "started_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_subjects": n,
        "mean_alpha_mp_gate": round(float(an_tr.mean()), 4),
        "mean_v12_whole_mm": round(float(np.mean(np.sqrt(np.mean(np.sum((p12_np - d["tr_b_target"]) ** 2, axis=-1), axis=-1)) * 10.0)), 3),
        "mean_b0_whole_mm": round(float(np.mean(np.sqrt(np.mean(np.sum((b0_tr - d["tr_b_target"]) ** 2, axis=-1), axis=-1)) * 10.0)), 3),
        "cache_mb": round(out_npz.stat().st_size / 1e6, 2),
    }
    (OUT_DIR / "step1_cache_audit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("[Step 1 v13.5] DONE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
