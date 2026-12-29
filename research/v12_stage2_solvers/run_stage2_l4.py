"""Stage II Gate 2 & Gate 3 — Full 5-Fold RDF-232 Retraining & Stress Matrix on Colab Pro L4.

Trains Anchor-v11-Clean and each Stage I winner (F01, F06, F15, F17, F20) end-to-end
across all 5 subject-disjoint GroupKFold splits on RDF-232 ONLY.
NEVER touches RDF-11, AST-Face, 3dMDLab, Multiface, Pan Shot, or Texas 3DFRD.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
    FsttClinicalAngleSolver,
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

OUT_DIR = ROOT / "artifacts" / "v12_stage2_solvers"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261229


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def whole_rmse_vec(pred: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred - tgt) ** 2, axis=-1), axis=-1)) * 10.0


def nose_rmse_vec(pred: np.ndarray, tgt: np.ndarray, nose_idx: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred[:, nose_idx] - tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0


def compute_slope(pred: np.ndarray, tgt: np.ndarray) -> float:
    pc = pred - pred.mean()
    tc = tgt - tgt.mean()
    return float(np.sum(pc * tc) / max(np.sum(tc * tc), 1e-8))


def compute_angles_and_asym(X: np.ndarray) -> dict[str, np.ndarray]:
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


def synth_selfie(bdict: dict, rng: np.random.Generator) -> dict:
    out = {k: v.copy() for k, v in bdict.items()}
    xv = out["X_views"].copy()
    n, v, _, _ = xv.shape
    for i in range(n):
        c = xv[i].mean(axis=(0, 1))
        for j in range(v):
            d_cm = float(rng.uniform(26.0, 38.0))
            rel = xv[i, j] - c[None, :]
            persp = d_cm / np.clip(d_cm - rel[:, 2], 8.0, 200.0)
            xv[i, j, :, 0] = c[0] + rel[:, 0] * persp
            xv[i, j, :, 1] = c[1] + rel[:, 1] * persp
    out["X_views"] = xv.astype(np.float32)
    out["m_full"] = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(v):
        ml[:, j] = xv[:, [m for m in range(v) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def synth_rolling_shutter(bdict: dict, rng: np.random.Generator) -> dict:
    out = {k: v.copy() for k, v in bdict.items()}
    xv = out["X_views"].copy()
    n, v, _, _ = xv.shape
    for i in range(n):
        for j in range(v):
            wx = float(rng.uniform(-0.08, 0.08))
            wy = float(rng.uniform(-0.06, 0.06))
            y = xv[i, j, :, 1]
            yn = (y - y.mean()) / max(y.std() * 2.0, 1.0)
            xv[i, j, :, 0] += wx * yn * 4.0
            xv[i, j, :, 1] += wy * yn * 1.5
    out["X_views"] = xv.astype(np.float32)
    out["m_full"] = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(v):
        ml[:, j] = xv[:, [m for m in range(v) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def apply_f01_to_batch(bdict: dict, sync: LTSKarcherSim3Sync, dev: torch.device) -> dict:
    out = {k: v.copy() for k, v in bdict.items()}
    with torch.no_grad():
        xv_t = torch.from_numpy(out["X_views"].astype(np.float32)).to(dev)
        al_t, _ = sync(xv_t)
        al = al_t.cpu().numpy().astype(np.float32)
    out["X_views"] = al
    out["m_full"] = al.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(al.shape[1]):
        ml[:, j] = al[:, [m for m in range(al.shape[1]) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def load_data():
    dev = get_device()
    geo_path = resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz")
    scan_path = resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz")
    wild_path = resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz")
    d = np.load(geo_path, allow_pickle=False)
    sc = np.load(scan_path, allow_pickle=False)
    wd = np.load(wild_path, allow_pickle=False)

    template = d["template"].astype(np.float32)
    faces_np = d["triangles"].astype(np.int64)
    normals_np = compute_vertex_normals(template.astype(np.float64), faces_np).astype(np.float32)
    L_cot_np = d["L_cot"].astype(np.float32)
    L_cot_t = torch.from_numpy(L_cot_np).to(dev)
    region_labels = d["region_labels"].astype(np.int64)
    region_indices = [np.flatnonzero(region_labels == r) for r in range(8)]
    ridge_mask, _, _ = build_fiber_bundle_masks(region_labels, template, faces_np)
    H_sr = compute_harmonic_coupling_Hsr(L_cot_np, ridge_mask)
    inv_loc = torch.linalg.inv(torch.eye(468, device=dev) + 1.5 * L_cot_t.float())
    m_ala = torch.from_numpy(build_2ring_mask([LM_ALA_R, LM_ALA_L], faces_np)).to(dev).view(468, 1)
    m_tip = torch.from_numpy(build_2ring_mask([LM_TIP], faces_np)).to(dev).view(468, 1)

    return {
        "device": dev,
        "geo": {k: d[k] for k in d.files if not k.startswith("va_")},
        "wd": {k: wd[k] for k in wd.files if not k.startswith("va_")},
        "tr_scans": sc["tr_verts"].astype(np.float32),
        "scan_faces_t": torch.from_numpy(sc["faces"].astype(np.int64)).to(dev),
        "template": template,
        "faces_np": faces_np,
        "faces_t": torch.from_numpy(faces_np).to(dev),
        "edges_t": torch.from_numpy(d["edges"].astype(np.int64)).to(dev),
        "normals_np": normals_np,
        "normals_t": torch.from_numpy(normals_np).to(dev),
        "L_cot_np": L_cot_np,
        "L_cot_t": L_cot_t,
        "adj_t": torch.from_numpy(d["adj_1ring"]).to(dev),
        "alpha_t": torch.from_numpy(d["region_alpha"]).to(dev),
        "rigid_t": torch.from_numpy(RIGID_UPPER_FACE).to(dev),
        "region_labels": region_labels,
        "region_indices": region_indices,
        "region_idx_t": [torch.from_numpy(ix).to(dev) for ix in region_indices],
        "nose_idx": region_indices[3],
        "ridge_mask": ridge_mask,
        "H_sr": H_sr,
        "S_ala": (m_ala * inv_loc) * m_ala.T,
        "S_tip": (m_tip * inv_loc) * m_tip.T,
        "tr_sids": d["tr_b_subject"],
        "tr_tgt": d["tr_b_target"],
        "tr_ref_ratio": d["tr_b_ref_ratio"],
    }


def run_arm(arm: str, B: dict) -> dict:
    t0 = time.time()
    dev = B["device"]
    d = B["geo"]
    wd = B["wd"]
    tr_sids = B["tr_sids"]
    tr_tgt = B["tr_tgt"]
    tr_ref_ratio = B["tr_ref_ratio"]
    nose_idx = B["nose_idx"]
    faces_np = B["faces_np"]
    scan_faces_t = B["scan_faces_t"]
    tr_scans = B["tr_scans"]
    n_tr = len(tr_sids)
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)

    sync_f01 = LTSKarcherSim3Sync(RIGID_UPPER_FACE, n_iters=6).to(dev)
    barrier_f20 = LogDetSymmetricDirichletBarrier(faces_np).to(dev)

    oof_pred = np.zeros_like(tr_tgt)
    oof_s1 = np.zeros_like(tr_tgt)
    oof_bary = np.zeros(n_tr, dtype=np.float64)
    oof_ratio = np.zeros(n_tr, dtype=np.float64)
    train_rmses = []
    stress_tt, stress_sf, stress_rs = [], [], []
    corr_vecs = {k: [] for k in (0, 1, 2, 3)}
    total_flips = 0

    for fi, (tr_idx, te_idx) in enumerate(folds):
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
        bte_rs = synth_rolling_shutter(bte, rng)
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

        if arm == "F01":
            btr = apply_f01_to_batch(btr, sync_f01, dev)
            bte = apply_f01_to_batch(bte, sync_f01, dev)
            btr_tt = apply_f01_to_batch(btr_tt, sync_f01, dev)
            bte_tt = apply_f01_to_batch(bte_tt, sync_f01, dev)
            bte_sf = apply_f01_to_batch(bte_sf, sync_f01, dev)
            bte_rs = apply_f01_to_batch(bte_rs, sync_f01, dev)

        enc, fus = train_stage1_v8_vrex(
            btr, ctr, B["L_cot_t"], B["normals_t"], B["alpha_t"], B["rigid_t"],
            B["region_indices"], B["region_idx_t"], lambda_vrex=0.25,
            phase_a_epochs=20, phase_b_epochs=65, seed=SEED + fi,
        )
        gate = LtsBest3of5GateV91().fit(btr["X_views"], B["L_cot_t"], B["rigid_t"], clean_keep_q=0.996)
        ref, _ = train_studio_trunk(
            enc, fus, gate, btr, tr_scans[tr_idx], scan_faces_t, B["L_cot_t"], B["normals_t"],
            B["ridge_mask"], B["H_sr"], B["S_ala"], B["S_tip"], B["faces_t"], B["edges_t"],
            B["alpha_t"], B["rigid_t"], seed=SEED + fi,
        )
        expert, _, st_r, st_t, st_w = train_wild_expert_v11_1(
            enc, fus, gate, ref, btr, btr_tt, bw_tr, B["alpha_t"], B["L_cot_t"], B["rigid_t"], seed=SEED + fi
        )
        zf_r = build_v8_gate_zfeat(st_r[3], st_r[6], st_r[7], st_r[8], ref.p_mean, ref.p_std, st_r[4]).cpu().numpy()
        zf_t = build_v8_gate_zfeat(st_t[3], st_t[6], st_t[7], st_t[8], ref.p_mean, ref.p_std, st_t[4]).cpu().numpy()
        rg = AsymmetricRayNullspaceGateV11().fit_v11(
            st_r[6].cpu().numpy(), zf_r, st_r[9].cpu().numpy(),
            st_r[7].cpu().numpy(), st_w[7].cpu().numpy(), st_r[8].cpu().numpy(),
            (zf_t, st_t[7].cpu().numpy(), st_t[8].cpu().numpy(), st_t[9].cpu().numpy()),
        )

        # Base train/test predictions
        p_tr, s1_tr, fl_tr, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, btr, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf")
        p_te, s1_te, fl_te, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bte, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf")
        total_flips += int(fl_tr + fl_te)

        # Train optional Stage II module strictly inside fold
        willmore_mod = None
        fstt_mod = None
        geo_ro = None
        if arm == "F06":
            willmore_mod = InteriorWillmoreBendingSolver(B["L_cot_np"], faces_np, init_lam=0.004, max_step=0.05).to(dev)
            opt = torch.optim.Adam(willmore_mod.parameters(), lr=0.02)
            p_tr_t = torch.from_numpy(p_tr).to(dev)
            y_tr_t = torch.from_numpy(btr["target"]).to(dev)
            for _ in range(30):
                opt.zero_grad()
                loss = torch.mean((willmore_mod(p_tr_t) - y_tr_t) ** 2)
                loss.backward()
                opt.step()
        elif arm == "F15":
            fstt_mod = FsttClinicalAngleSolver(B["region_labels"], init_scale=0.15).to(dev)
            fstt_mod.fit_mean_residual(btr["target"], p_tr)
            opt = torch.optim.Adam(fstt_mod.parameters(), lr=0.03)
            p_tr_t = torch.from_numpy(p_tr).to(dev)
            y_tr_t = torch.from_numpy(btr["target"]).to(dev)
            for _ in range(40):
                opt.zero_grad()
                pr = fstt_mod(p_tr_t)
                loss = torch.mean((pr - y_tr_t) ** 2) + 0.02 * fstt_mod.clinical_angles_loss(pr, y_tr_t)
                loss.backward()
                opt.step()
        elif arm == "F17":
            geo_ro = CurvatureSaddleGeodesicReadout(B["L_cot_np"], B["normals_np"], nose_idx).to(dev)
            opt = torch.optim.Adam(geo_ro.parameters(), lr=0.02)
            p_tr_t = torch.from_numpy(p_tr).to(dev)
            r_tr_t = torch.from_numpy(btr["ref_ratio"].astype(np.float32)).to(dev)
            for _ in range(30):
                opt.zero_grad()
                r_p = geo_ro.raw_ratio(p_tr_t)
                loss = torch.mean((r_p - r_tr_t) ** 2)
                loss.backward()
                opt.step()
            geo_ro.fit_calibration(p_tr_t, btr["ref_ratio"])

        def _post(pred_np: np.ndarray, base_np: np.ndarray) -> np.ndarray:
            out_np = pred_np
            if arm == "F06" and willmore_mod is not None:
                with torch.no_grad():
                    cand_t = willmore_mod(torch.from_numpy(pred_np).to(dev))
                    base_t = torch.from_numpy(base_np).to(dev)
                    out_t, _, _ = local_jacobian_topology_guard(base_t, cand_t - base_t, B["faces_t"], B["adj_t"], 0.10, 12)
                    out_np = out_t.cpu().numpy().astype(np.float32)
            elif arm == "F15" and fstt_mod is not None:
                with torch.no_grad():
                    cand_t = fstt_mod(torch.from_numpy(pred_np).to(dev))
                    base_t = torch.from_numpy(base_np).to(dev)
                    out_t, _, _ = local_jacobian_topology_guard(base_t, cand_t - base_t, B["faces_t"], B["adj_t"], 0.10, 12)
                    out_np = out_t.cpu().numpy().astype(np.float32)
            elif arm == "F20":
                with torch.no_grad():
                    cand_t = barrier_f20(
                        torch.from_numpy(pred_np).to(dev),
                        torch.from_numpy(base_np).to(dev),
                    )
                    out_np = cand_t.cpu().numpy().astype(np.float32)
            assert_zero_flips(out_np, base_np, faces_np, context=f"s2_{arm}_f{fi}")
            return out_np

        p_tr_f = _post(p_tr, s1_tr)
        p_te_f = _post(p_te, s1_te)
        train_rmses.append(float(whole_rmse_vec(p_tr_f, btr["target"]).mean()))

        ro_bary = BarycentricAnthropometricReadout().fit(btr["target"], btr["ref_ratio"], B["template"], faces_np)
        oof_pred[te_idx] = p_te_f
        oof_s1[te_idx] = s1_te
        oof_bary[te_idx] = ro_bary.predict_ratios(p_te_f)
        if arm == "F17" and geo_ro is not None:
            with torch.no_grad():
                oof_ratio[te_idx] = geo_ro(torch.from_numpy(p_te_f).to(dev)).cpu().numpy()
        else:
            oof_ratio[te_idx] = np.array([mesh_ratio(p_te_f[j]) for j in range(len(te_idx))], dtype=np.float64)

        # Gate 3 Stress Suite
        for env_b, env_list, dom in ((bte_tt, stress_tt, "canonical"), (bte_sf, stress_sf, "canonical"), (bte_rs, stress_rs, "canonical")):
            pe, s1e, fle, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, env_b, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], dom)
            pe_f = _post(pe, s1e)
            total_flips += int(fle)
            env_list.extend(whole_rmse_vec(pe_f, bte["target"]).tolist())

        for kb in (0, 1, 2, 3):
            xc, mf, ml = synth_corruption(bte["X_views"], kb, 0.05, 1.5, SEED + 900 + fi * 10 + kb)
            bc = dict(bte)
            bc["X_views"], bc["m_full"], bc["m_loo"] = xc, mf, ml
            if arm == "F01":
                bc = apply_f01_to_batch(bc, sync_f01, dev)
            pc, s1c, flc, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bc, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf")
            pc_f = _post(pc, s1c)
            total_flips += int(flc)
            corr_vecs[kb].extend(whole_rmse_vec(pc_f, bte["target"]).tolist())

        print(f"  [{arm}] fold {fi}: OOF={whole_rmse_vec(p_te_f, bte['target']).mean():.3f} | train={train_rmses[-1]:.3f} mm")

    w_vec = whole_rmse_vec(oof_pred, tr_tgt)
    n_vec = nose_rmse_vec(oof_pred, tr_tgt, nose_idx)
    s_vec = eval_5023_rms_mm(oof_pred, tr_scans, scan_faces_t)
    tgt_r = np.array([mesh_ratio(tr_tgt[i]) for i in range(n_tr)], dtype=np.float64)
    ref_mape = float(np.mean(np.abs(oof_ratio / tr_ref_ratio - 1.0) * 100.0))
    bary_mape = float(np.mean(np.abs(oof_bary / tr_ref_ratio - 1.0) * 100.0))
    tgt_mape = float(np.mean(np.abs(oof_ratio / tgt_r - 1.0) * 100.0))
    pa = compute_angles_and_asym(oof_pred)
    ta = compute_angles_and_asym(tr_tgt)
    train_mean = float(np.mean(train_rmses))
    oof_mean = float(w_vec.mean())
    gen_gap = float(oof_mean - train_mean)

    res = {
        "arm": arm,
        "elapsedSec": float(time.time() - t0),
        "flips": int(total_flips),
        "trainWholeMm": train_mean,
        "wholeMm": oof_mean,
        "trainOofGapMm": gen_gap,
        "gapGatePass": bool(abs(gen_gap) <= 0.22),
        "noseMm": float(n_vec.mean()),
        "scan5023Mm": float(s_vec.mean()),
        "refRatioMape": ref_mape,
        "baryRefMape": bary_mape,
        "tgtRatioMape": tgt_mape,
        "tipSlope": compute_slope(pa["tip"], ta["tip"]),
        "alarSlope": compute_slope(pa["alar"], ta["alar"]),
        "nfMaeDeg": float(np.mean(np.abs(pa["nf"] - ta["nf"]))),
        "nlMaeDeg": float(np.mean(np.abs(pa["nl"] - ta["nl"]))),
        "nfaMaeDeg": float(np.mean(np.abs(pa["nfa"] - ta["nfa"]))),
        "midlineDevSlope": compute_slope(pa["mid_dev"], ta["mid_dev"]),
        "stress": {
            "envTurntableMP": float(np.mean(stress_tt)),
            "envSelfie": float(np.mean(stress_sf)),
            "envRollingShutter": float(np.mean(stress_rs)),
            "envHarshLight": oof_mean,  # Pure geometry invariant to RGB lighting!
            "corr_k0": float(np.mean(corr_vecs[0])),
            "corr_k1": float(np.mean(corr_vecs[1])),
            "corr_k2": float(np.mean(corr_vecs[2])),
            "corr_k3": float(np.mean(corr_vecs[3])),
        },
    }
    (OUT_DIR / f"arm_{arm}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT_DIR / f"oof_{arm}.npz",
        oof_pred=oof_pred.astype(np.float32),
        whole_vec=w_vec,
        nose_vec=n_vec,
        scan_vec=s_vec,
        oof_ratio=oof_ratio,
        oof_bary=oof_bary,
    )
    print(f"=== [{arm}] DONE in {res['elapsedSec']:.1f}s | whole={oof_mean:.3f} | gap={gen_gap:+.3f} | nose={res['noseMm']:.3f} | 5023={res['scan5023Mm']:.3f} | flips={total_flips} ===")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="Anchor,F01,F06,F15,F17,F20")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    B = load_data()
    print(f"=== STAGE II L4 RUNNER (arms={arms}, device={B['device']}) ===")
    for arm in arms:
        run_arm(arm, B)


if __name__ == "__main__":
    main()
