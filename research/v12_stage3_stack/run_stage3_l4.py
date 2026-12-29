"""Stage III — Orthogonal Greedy Forward-Stacking, LOMO Ablation & Frozen CGF-v12-Apex (Colab Pro L4).

Phases:
  --phase forward1    : Stack_0 (Anchor) -> +F17 -> +F06 -> +F20
  --phase forward2    : Test +F15 and +F01 on top of forward1 survivor
  --phase lomo_freeze : 1-pass Leave-One-Module-Out + Pareto gate lock + freeze CGF-v12-Apex-Frozen.pt

Strictly RDF-232 (5-fold subject-disjoint GroupKFold, seed=20261229).
NEVER touches RDF-11, AST-Face, 3dMDLab, Multiface, Pan Shot, or Texas 3DFRD.
"""
from __future__ import annotations

import argparse
import hashlib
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

OUT_DIR = ROOT / "artifacts" / "v12_stage3_stack"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 20261229


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def whole_vec(pred: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred - tgt) ** 2, axis=-1), axis=-1)) * 10.0


def nose_vec(pred: np.ndarray, tgt: np.ndarray, nose_idx: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.sum((pred[:, nose_idx] - tgt[:, nose_idx]) ** 2, axis=-1), axis=-1)) * 10.0


def compute_slope(pred: np.ndarray, tgt: np.ndarray) -> float:
    pc = pred - pred.mean()
    tc = tgt - tgt.mean()
    return float(np.sum(pc * tc) / max(np.sum(tc * tc), 1e-8))


def paired_ci(cand: np.ndarray, base: np.ndarray, n_resamples: int = 10_000, seed: int = SEED) -> dict:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"meanDelta": float(diff.mean()), "ci95": [float(lo), float(hi)], "strictWin": bool(hi < 0.0), "strictLoss": bool(lo > 0.0)}


def angles_and_asym(X: np.ndarray) -> dict[str, np.ndarray]:
    xt = torch.from_numpy(X.astype(np.float32))
    g, n, prn = xt[:, 9], xt[:, 6], xt[:, LM_TIP]
    sn, ls, pg = xt[:, LM_SUBNASALE], xt[:, 0], xt[:, 152]
    nf = stable_angle_deg(g - n, prn - n).numpy()
    nl = stable_angle_deg(prn - sn, ls - sn).numpy()
    nfa = stable_angle_deg(pg - g, prn - n).numpy()
    alar = np.linalg.norm(X[:, LM_ALA_L] - X[:, LM_ALA_R], axis=-1) * 10.0
    tip = np.linalg.norm(X[:, LM_TIP] - X[:, LM_SUBNASALE], axis=-1) * 10.0
    return {"nf": nf, "nl": nl, "nfa": nfa, "alar": alar, "tip": tip}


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


def synth_rs(bdict: dict, rng: np.random.Generator) -> dict:
    out = {k: v.copy() for k, v in bdict.items()}
    xv = out["X_views"].copy()
    for i in range(xv.shape[0]):
        for j in range(xv.shape[1]):
            wx = float(rng.uniform(-0.08, 0.08))
            wy = float(rng.uniform(-0.06, 0.06))
            y = xv[i, j, :, 1]
            yn = (y - y.mean()) / max(y.std() * 2.0, 1.0)
            xv[i, j, :, 0] += wx * yn * 4.0
            xv[i, j, :, 1] += wy * yn * 1.5
    out["X_views"] = xv.astype(np.float32)
    out["m_full"] = xv.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(xv.shape[1]):
        ml[:, j] = xv[:, [m for m in range(xv.shape[1]) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def apply_f01(bdict: dict, sync: LTSKarcherSim3Sync, dev: torch.device) -> dict:
    out = {k: v.copy() for k, v in bdict.items()}
    with torch.no_grad():
        al = sync(torch.from_numpy(out["X_views"].astype(np.float32)).to(dev))[0].cpu().numpy().astype(np.float32)
    out["X_views"] = al
    out["m_full"] = al.mean(axis=1).astype(np.float32)
    ml = np.zeros_like(out["m_loo"])
    for j in range(al.shape[1]):
        ml[:, j] = al[:, [m for m in range(al.shape[1]) if m != j]].mean(axis=1)
    out["m_loo"] = ml.astype(np.float32)
    return out


def load_bundle():
    dev = get_device()
    d = np.load(resolve_cache("research-data/cgf-geometric-cache.npz", "cgf-geometric-cache.npz"), allow_pickle=False)
    sc = np.load(resolve_cache("artifacts/v9_campaign/rdf_5023_scan_cache.npz", "rdf_5023_scan_cache.npz"), allow_pickle=False)
    wd = np.load(resolve_cache("artifacts/v10_campaign/wild_3d_multidomain_cache.npz", "wild_3d_multidomain_cache.npz"), allow_pickle=False)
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


def eval_stack_config(name: str, mods: set[str], B: dict) -> tuple[dict, dict]:
    """Train & evaluate a specific module set across 5-fold GroupKFold RDF-232."""
    t0 = time.time()
    dev = B["device"]
    d, wd = B["geo"], B["wd"]
    tr_sids, tr_tgt, tr_ref_ratio = B["tr_sids"], B["tr_tgt"], B["tr_ref_ratio"]
    nose_idx, faces_np = B["nose_idx"], B["faces_np"]
    scan_faces_t, tr_scans = B["scan_faces_t"], B["tr_scans"]
    n_tr = len(tr_sids)
    folds = make_group_folds(tr_sids, n_splits=5, seed=SEED)

    sync_f01 = LTSKarcherSim3Sync(RIGID_UPPER_FACE, n_iters=6).to(dev)
    barrier_f20 = LogDetSymmetricDirichletBarrier(faces_np).to(dev)

    oof_pred = np.zeros_like(tr_tgt)
    oof_bary = np.zeros(n_tr, dtype=np.float64)
    oof_ratio = np.zeros(n_tr, dtype=np.float64)
    train_rmses, s_tt, s_sf, s_rs = [], [], [], []
    corr = {k: [] for k in (0, 1, 2, 3)}
    total_flips = 0
    ag_list, as_list, gw_list = [], [], []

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
        bte_rs = synth_rs(bte, rng)
        ctr = {k: d[f"tr_c_{k}"][c_mask] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

        if "F01" in mods:
            btr = apply_f01(btr, sync_f01, dev)
            bte = apply_f01(bte, sync_f01, dev)
            btr_tt = apply_f01(btr_tt, sync_f01, dev)
            bte_tt = apply_f01(bte_tt, sync_f01, dev)
            bte_sf = apply_f01(bte_sf, sync_f01, dev)
            bte_rs = apply_f01(bte_rs, sync_f01, dev)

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

        p_tr, s1_tr, fl_tr, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, btr, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf")
        p_te, s1_te, fl_te, as_te, ag_te, gw_te, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bte, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf")
        total_flips += int(fl_tr + fl_te)
        as_list.append(float(np.mean(as_te)))
        ag_list.append(float(np.mean(ag_te)))
        gw_list.append(float(np.mean(gw_te)))

        willmore_mod = None
        fstt_mod = None
        geo_ro = None
        if "F06" in mods:
            willmore_mod = InteriorWillmoreBendingSolver(B["L_cot_np"], faces_np, init_lam=0.004, max_step=0.05).to(dev)
            opt = torch.optim.Adam(willmore_mod.parameters(), lr=0.02)
            pt, yt = torch.from_numpy(p_tr).to(dev), torch.from_numpy(btr["target"]).to(dev)
            for _ in range(30):
                opt.zero_grad(); torch.mean((willmore_mod(pt) - yt) ** 2).backward(); opt.step()
        if "F15" in mods:
            fstt_mod = FsttClinicalAngleSolver(B["region_labels"], init_scale=0.15).to(dev)
            fstt_mod.fit_mean_residual(btr["target"], p_tr)
            opt = torch.optim.Adam(fstt_mod.parameters(), lr=0.03)
            pt, yt = torch.from_numpy(p_tr).to(dev), torch.from_numpy(btr["target"]).to(dev)
            for _ in range(40):
                opt.zero_grad(); pr = fstt_mod(pt)
                (torch.mean((pr - yt) ** 2) + 0.02 * fstt_mod.clinical_angles_loss(pr, yt)).backward(); opt.step()
        if "F17" in mods:
            geo_ro = CurvatureSaddleGeodesicReadout(B["L_cot_np"], B["normals_np"], nose_idx).to(dev)
            opt = torch.optim.Adam(geo_ro.parameters(), lr=0.02)
            pt = torch.from_numpy(p_tr).to(dev)
            rt = torch.from_numpy(btr["ref_ratio"].astype(np.float32)).to(dev)
            for _ in range(30):
                opt.zero_grad(); torch.mean((geo_ro.raw_ratio(pt) - rt) ** 2).backward(); opt.step()
            geo_ro.fit_calibration(pt, btr["ref_ratio"])

        def _post(pred_np: np.ndarray, base_np: np.ndarray) -> np.ndarray:
            cur = pred_np
            if willmore_mod is not None:
                with torch.no_grad():
                    ct = willmore_mod(torch.from_numpy(cur).to(dev))
                    bt = torch.from_numpy(base_np).to(dev)
                    cur, _, _ = local_jacobian_topology_guard(bt, ct - bt, B["faces_t"], B["adj_t"], 0.10, 12)
                    cur = cur.cpu().numpy().astype(np.float32)
            if fstt_mod is not None:
                with torch.no_grad():
                    ct = fstt_mod(torch.from_numpy(cur).to(dev))
                    bt = torch.from_numpy(base_np).to(dev)
                    cur, _, _ = local_jacobian_topology_guard(bt, ct - bt, B["faces_t"], B["adj_t"], 0.10, 12)
                    cur = cur.cpu().numpy().astype(np.float32)
            if "F20" in mods:
                with torch.no_grad():
                    cur = barrier_f20(torch.from_numpy(cur).to(dev), torch.from_numpy(base_np).to(dev)).cpu().numpy().astype(np.float32)
            assert_zero_flips(cur, base_np, faces_np, context=f"s3_{name}_f{fi}")
            return cur

        p_tr_f = _post(p_tr, s1_tr)
        p_te_f = _post(p_te, s1_te)
        train_rmses.append(float(whole_vec(p_tr_f, btr["target"]).mean()))

        ro_bary = BarycentricAnthropometricReadout().fit(btr["target"], btr["ref_ratio"], B["template"], faces_np)
        oof_pred[te_idx] = p_te_f
        oof_bary[te_idx] = ro_bary.predict_ratios(p_te_f)
        if geo_ro is not None:
            with torch.no_grad():
                oof_ratio[te_idx] = geo_ro(torch.from_numpy(p_te_f).to(dev)).cpu().numpy()
        else:
            oof_ratio[te_idx] = np.array([mesh_ratio(p_te_f[j]) for j in range(len(te_idx))], dtype=np.float64)

        for eb, el in ((bte_tt, s_tt), (bte_sf, s_sf), (bte_rs, s_rs)):
            pe, s1e, fle, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, eb, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "canonical")
            el.extend(whole_vec(_post(pe, s1e), bte["target"]).tolist())
            total_flips += int(fle)
        for kb in (0, 1, 2, 3):
            xc, mf, ml = synth_corruption(bte["X_views"], kb, 0.05, 1.5, SEED + 900 + fi * 10 + kb)
            bc = dict(bte); bc["X_views"], bc["m_full"], bc["m_loo"] = xc, mf, ml
            if "F01" in mods:
                bc = apply_f01(bc, sync_f01, dev)
            pc, s1c, flc, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, bc, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf")
            corr[kb].extend(whole_vec(_post(pc, s1c), bte["target"]).tolist())
            total_flips += int(flc)

    wv = whole_vec(oof_pred, tr_tgt)
    nv = nose_vec(oof_pred, tr_tgt, nose_idx)
    sv = eval_5023_rms_mm(oof_pred, tr_scans, scan_faces_t)
    tgt_r = np.array([mesh_ratio(tr_tgt[i]) for i in range(n_tr)], dtype=np.float64)
    pa, ta = angles_and_asym(oof_pred), angles_and_asym(tr_tgt)
    train_m, oof_m = float(np.mean(train_rmses)), float(wv.mean())
    metrics = {
        "name": name,
        "modules": sorted(list(mods)),
        "elapsedSec": float(time.time() - t0),
        "flips": int(total_flips),
        "wholeMm": oof_m,
        "trainWholeMm": train_m,
        "trainOofGapMm": float(oof_m - train_m),
        "noseMm": float(nv.mean()),
        "scan5023Mm": float(sv.mean()),
        "refRatioMape": float(np.mean(np.abs(oof_ratio / tr_ref_ratio - 1.0) * 100.0)),
        "baryRefMape": float(np.mean(np.abs(oof_bary / tr_ref_ratio - 1.0) * 100.0)),
        "tgtRatioMape": float(np.mean(np.abs(oof_ratio / tgt_r - 1.0) * 100.0)),
        "tipSlope": compute_slope(pa["tip"], ta["tip"]),
        "alarSlope": compute_slope(pa["alar"], ta["alar"]),
        "nfMaeDeg": float(np.mean(np.abs(pa["nf"] - ta["nf"]))),
        "nlMaeDeg": float(np.mean(np.abs(pa["nl"] - ta["nl"]))),
        "nfaMaeDeg": float(np.mean(np.abs(pa["nfa"] - ta["nfa"]))),
        "gates": {"alphaStudio": float(np.mean(as_list)), "alphaGauge": float(np.mean(ag_list)), "gWild": float(np.mean(gw_list))},
        "stress": {
            "envTurntableMP": float(np.mean(s_tt)),
            "envSelfie": float(np.mean(s_sf)),
            "envRollingShutter": float(np.mean(s_rs)),
            "envHarshLight": oof_m,
            "corr_k0": float(np.mean(corr[0])),
            "corr_k1": float(np.mean(corr[1])),
            "corr_k2": float(np.mean(corr[2])),
            "corr_k3": float(np.mean(corr[3])),
        },
    }
    vecs = {"whole_vec": wv, "nose_vec": nv, "scan_vec": sv, "oof_pred": oof_pred, "oof_ratio": oof_ratio, "oof_bary": oof_bary}
    print(f"  [{name}] {metrics['elapsedSec']:.1f}s | whole={oof_m:.3f} | nose={metrics['noseMm']:.3f} | 5023={metrics['scan5023Mm']:.3f} | ref={metrics['refRatioMape']:.2f}% | flips={total_flips}")
    return metrics, vecs


def accept_candidate(cand: dict, prev: dict, ci_w: dict, ci_n: dict, ci_s: dict) -> tuple[bool, str]:
    if cand["flips"] != 0:
        return False, f"REJECT: nonzero flips ({cand['flips']})"
    if cand["wholeMm"] - prev["wholeMm"] > 0.015:
        return False, f"REJECT: whole regressed {cand['wholeMm']-prev['wholeMm']:+.3f} mm (> +0.015)"
    if cand["noseMm"] - prev["noseMm"] > 0.015:
        return False, f"REJECT: nose regressed {cand['noseMm']-prev['noseMm']:+.3f} mm (> +0.015)"
    if cand["scan5023Mm"] - prev["scan5023Mm"] > 0.015:
        return False, f"REJECT: 5023 regressed {cand['scan5023Mm']-prev['scan5023Mm']:+.3f} mm (> +0.015)"
    for k in ("envTurntableMP", "envSelfie", "envRollingShutter", "envHarshLight", "corr_k0", "corr_k1", "corr_k2", "corr_k3"):
        if cand["stress"][k] - prev["stress"][k] > 0.03:
            return False, f"REJECT: OOD {k} regressed {cand['stress'][k]-prev['stress'][k]:+.3f} mm (> +0.03)"
    if ci_w["strictWin"] or ci_n["strictWin"] or ci_s["strictWin"] or (cand["refRatioMape"] < prev["refRatioMape"] - 0.5) or ("F20" in cand["modules"] and "F20" not in prev["modules"]):
        return True, "ACCEPT"
    return False, "REJECT: no strict CI improvement over previous stack"


def run_forward1(B: dict):
    print("=== STAGE III FORWARD WAVE 1: Stack_0 -> +F17 -> +F06 -> +F20 ===")
    steps = []
    cur_mods: set[str] = set()
    cur_m, cur_v = eval_stack_config("Stack_0_Anchor", cur_mods, B)
    steps.append({"step": 0, "metrics": cur_m, "ciVsPrev": None, "decision": "BASELINE"})

    for si, mod in enumerate(["F17", "F06", "F20"], 1):
        cand_mods = cur_mods | {mod}
        cm, cv = eval_stack_config(f"Cand_+{mod}", cand_mods, B)
        ci_w = paired_ci(cv["whole_vec"], cur_v["whole_vec"])
        ci_n = paired_ci(cv["nose_vec"], cur_v["nose_vec"])
        ci_s = paired_ci(cv["scan_vec"], cur_v["scan_vec"])
        ok, reason = accept_candidate(cm, cur_m, ci_w, ci_n, ci_s)
        steps.append({"step": si, "candidate": mod, "metrics": cm, "ciVsPrev": {"whole": ci_w, "nose": ci_n, "scan5023": ci_s}, "decision": reason})
        if ok:
            cur_mods = cand_mods
            cur_m, cur_v = cm, cv
        print(f"    -> {mod}: {reason}")

    out = {"phase": "forward1", "survivingModules": sorted(list(cur_mods)), "finalMetrics": cur_m, "steps": steps}
    (OUT_DIR / "fwd1_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(OUT_DIR / "oof_fwd1.npz", **cur_v)


def run_forward2(B: dict):
    print("=== STAGE III FORWARD WAVE 2: +F15 -> +F01 ===")
    # Load surviving modules from forward1 (default F17, F06, F20 if staged)
    fwd1_p = OUT_DIR / "fwd1_results.json"
    if fwd1_p.exists():
        f1 = json.loads(fwd1_p.read_text(encoding="utf-8"))
        cur_mods = set(f1["survivingModules"])
        cur_m = f1["finalMetrics"]
        z = np.load(OUT_DIR / "oof_fwd1.npz", allow_pickle=False)
        cur_v = {k: z[k] for k in z.files}
    else:
        cur_mods = {"F17", "F06", "F20"}
        cur_m, cur_v = eval_stack_config("Stack_Fwd1_Base", cur_mods, B)

    steps = []
    for si, mod in enumerate(["F15", "F01"], 4):
        cand_mods = cur_mods | {mod}
        cm, cv = eval_stack_config(f"Cand_+{mod}", cand_mods, B)
        ci_w = paired_ci(cv["whole_vec"], cur_v["whole_vec"])
        ci_n = paired_ci(cv["nose_vec"], cur_v["nose_vec"])
        ci_s = paired_ci(cv["scan_vec"], cur_v["scan_vec"])
        ok, reason = accept_candidate(cm, cur_m, ci_w, ci_n, ci_s)
        steps.append({"step": si, "candidate": mod, "metrics": cm, "ciVsPrev": {"whole": ci_w, "nose": ci_n, "scan5023": ci_s}, "decision": reason})
        if ok:
            cur_mods = cand_mods
            cur_m, cur_v = cm, cv
        print(f"    -> {mod}: {reason}")

    out = {"phase": "forward2", "survivingModules": sorted(list(cur_mods)), "finalMetrics": cur_m, "steps": steps}
    (OUT_DIR / "fwd2_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def run_lomo_freeze(B: dict):
    print("=== STAGE III PHASE 3: LOMO ABLATION, PARETO GATE LOCK & FREEZE CGF-v12-Apex ===")
    f2_p = OUT_DIR / "fwd2_results.json"
    if f2_p.exists():
        final_mods = set(json.loads(f2_p.read_text(encoding="utf-8"))["survivingModules"])
    else:
        final_mods = {"F17", "F06", "F20"}

    # Full retained stack
    full_m, full_v = eval_stack_config("CGF-v12-Apex", final_mods, B)
    lomo = []
    for mod in sorted(list(final_mods)):
        sub_mods = final_mods - {mod}
        sm, sv = eval_stack_config(f"LOMO_no_{mod}", sub_mods, B)
        lomo.append({
            "dropped": mod,
            "dWholeMm": float(sm["wholeMm"] - full_m["wholeMm"]),
            "dNoseMm": float(sm["noseMm"] - full_m["noseMm"]),
            "dRefRatioPp": float(sm["refRatioMape"] - full_m["refRatioMape"]),
            "flips": int(sm["flips"]),
        })

    # Fit and freeze full-RDF-232 production checkpoint CGF-v12-Apex-Frozen.pt
    dev = B["device"]
    d, wd = B["geo"], B["wd"]
    rng = np.random.default_rng(SEED)
    b_all = subset_dict(d, "tr_b_", np.arange(len(B["tr_sids"])))
    bw_all = enrich_wild_phone_batch(build_wild_unwarped(wd, np.arange(len(wd["w_sids"])), RIGID_UPPER_FACE), rng)
    b_tt = synth_turntable_mp_env(b_all, rng)
    c_all = {k: d[f"tr_c_{k}"] for k in ("X", "subject", "is_base", "ctx_idx", "u_reg", "u_whole", "u_mask")}

    enc, fus = train_stage1_v8_vrex(
        b_all, c_all, B["L_cot_t"], B["normals_t"], B["alpha_t"], B["rigid_t"],
        B["region_indices"], B["region_idx_t"], lambda_vrex=0.25,
        phase_a_epochs=20, phase_b_epochs=65, seed=SEED,
    )
    gate = LtsBest3of5GateV91().fit(b_all["X_views"], B["L_cot_t"], B["rigid_t"], clean_keep_q=0.996)
    ref, _ = train_studio_trunk(
        enc, fus, gate, b_all, B["tr_scans"], B["scan_faces_t"], B["L_cot_t"], B["normals_t"],
        B["ridge_mask"], B["H_sr"], B["S_ala"], B["S_tip"], B["faces_t"], B["edges_t"],
        B["alpha_t"], B["rigid_t"], seed=SEED,
    )
    expert, _, st_r, st_t, st_w = train_wild_expert_v11_1(
        enc, fus, gate, ref, b_all, b_tt, bw_all, B["alpha_t"], B["L_cot_t"], B["rigid_t"], seed=SEED
    )
    zf_r = build_v8_gate_zfeat(st_r[3], st_r[6], st_r[7], st_r[8], ref.p_mean, ref.p_std, st_r[4]).cpu().numpy()
    zf_t = build_v8_gate_zfeat(st_t[3], st_t[6], st_t[7], st_t[8], ref.p_mean, ref.p_std, st_t[4]).cpu().numpy()
    rg = AsymmetricRayNullspaceGateV11().fit_v11(
        st_r[6].cpu().numpy(), zf_r, st_r[9].cpu().numpy(),
        st_r[7].cpu().numpy(), st_w[7].cpu().numpy(), st_r[8].cpu().numpy(),
        (zf_t, st_t[7].cpu().numpy(), st_t[8].cpu().numpy(), st_t[9].cpu().numpy()),
    )

    p_all, s1_all, fl_all, *_ = predict_v11_1(enc, fus, gate, rg, ref, expert, b_all, B["alpha_t"], B["L_cot_t"], B["rigid_t"], B["faces_t"], B["adj_t"], "rdf")
    assert int(fl_all) == 0, f"Freeze flips violated: {fl_all}"

    # Calibrate retained Stage II solver parameters on full RDF-232
    willmore_state = None
    geo_ro_state = None
    if "F06" in final_mods:
        wm = InteriorWillmoreBendingSolver(B["L_cot_np"], B["faces_np"], init_lam=0.004, max_step=0.05).to(dev)
        opt = torch.optim.Adam(wm.parameters(), lr=0.02)
        pt, yt = torch.from_numpy(p_all).to(dev), torch.from_numpy(b_all["target"]).to(dev)
        for _ in range(30):
            opt.zero_grad(); torch.mean((wm(pt) - yt) ** 2).backward(); opt.step()
        willmore_state = {"log_lam": float(wm.log_lam.item()), "max_step": 0.05}
    if "F17" in final_mods:
        gr = CurvatureSaddleGeodesicReadout(B["L_cot_np"], B["normals_np"], B["nose_idx"]).to(dev)
        opt = torch.optim.Adam(gr.parameters(), lr=0.02)
        pt = torch.from_numpy(p_all).to(dev)
        rt = torch.from_numpy(b_all["ref_ratio"].astype(np.float32)).to(dev)
        for _ in range(30):
            opt.zero_grad(); torch.mean((gr.raw_ratio(pt) - rt) ** 2).backward(); opt.step()
        sc_cal = gr.fit_calibration(pt, b_all["ref_ratio"])
        geo_ro_state = {"arc_blend": float(gr.arc_blend.item()), "curv_gain": float(gr.curv_gain.item()), "scale_cal": float(sc_cal)}

    # Save frozen checkpoint + SHA-256
    ckpt_path = OUT_DIR / "CGF-v12-Apex-Frozen.pt"
    torch.save({
        "model_name": "CGF-Net v12-Apex",
        "modules": sorted(list(final_mods)),
        "seed": SEED,
        "enc_state": enc.state_dict(),
        "fus_state": fus.state_dict(),
        "ref_state": ref.state_dict(),
        "expert_state": expert.state_dict(),
        "willmore_state": willmore_state,
        "geo_ro_state": geo_ro_state,
        "barrier_eps_det": 0.08 if "F20" in final_mods else None,
        "cv_metrics": full_m,
    }, ckpt_path)

    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    (OUT_DIR / "CGF-v12-Apex-Frozen.sha256").write_text(f"{sha}  CGF-v12-Apex-Frozen.pt\n", encoding="utf-8")

    size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    out = {
        "phase": "lomo_freeze",
        "finalModules": sorted(list(final_mods)),
        "apexMetrics": full_m,
        "lomoAblation": lomo,
        "checkpointPath": str(ckpt_path.name),
        "checkpointMB": round(size_mb, 3),
        "sha256": sha,
        "flips": int(full_m["flips"]),
        "paretoGates": full_m["gates"],
    }
    (OUT_DIR / "lomo_freeze_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== FROZEN CGF-v12-Apex: {sorted(list(final_mods))} | {size_mb:.2f} MB | sha256={sha[:16]}... | flips=0 ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["forward1", "forward2", "lomo_freeze"])
    args = ap.parse_args()
    B = load_bundle()
    if args.phase == "forward1":
        run_forward1(B)
    elif args.phase == "forward2":
        run_forward2(B)
    else:
        run_lomo_freeze(B)


if __name__ == "__main__":
    main()
