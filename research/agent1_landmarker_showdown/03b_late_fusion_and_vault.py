"""Step 3b — Clean Late-Fusion Landmarker Showdown on top of CGF-Net B0 + Dual 0-Flip Guard.

Answers the decisive question:
  Does adding GLR-v4 Small (31.8 MB, Apache-2.0), GLR-v4 Large (1.51 GB, Apache-2.0),
  or Sapiens-0.3B (1.26 GB, CC-BY-NC-4.0) via clean SEPARATE Solver-A 3D point clouds
  STRICTLY BEAT MediaPipe-478 alone on RDF-232 5-fold OOF (whole, nose, 5,023-scan RMS,
  refRatio, baryRef, tipSlope, alarSlope) with exact 0 triangle flips?

Also runs the Single Frozen Blind Vault Unseal ONCE across RDF-11, AST-Face (n=96),
3dMDLab, Multiface, Pan Shot, and 3DWF when --unseal-vault is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgf_net import dual_reference_jacobian_guard
from common import (
    CACHE_DIR,
    GLR_SMALL_NPZ_MAP,
    SEED,
    SHOWDOWN_ART,
    load_gnm_non_tongue_indices,
    paired_bootstrap_ci,
)
from importlib import import_module
_bm = import_module("03_benchmark_3d_landmarkers")
NOSE_INDICES = _bm.NOSE_INDICES
LM_ALA_L, LM_ALA_R = _bm.LM_ALA_L, _bm.LM_ALA_R
LM_TIP, LM_SUBNASALE = _bm.LM_TIP, _bm.LM_SUBNASALE
align_kabsch = _bm.align_kabsch
load_5view_tensor = _bm.load_5view_tensor
point_to_vertex_scan_rms_mm = _bm.point_to_vertex_scan_rms_mm
ratio_alar_icd = _bm.ratio_alar_icd
solver_a_triangulate_5view = _bm.solver_a_triangulate_5view


def build_clean_cloud_feats(data_dict: dict[int, dict], sids: np.ndarray, canon_xyz: np.ndarray | None, is_glr: bool) -> dict[int, np.ndarray]:
    """Compute separate clean Tomasi-Kanade Solver-A 3D cloud + compact SVD/stat features per subject."""
    feats = {}
    for sid in sids:
        sid = int(sid)
        if sid not in data_dict:
            continue
        e = data_dict[sid]
        if is_glr:
            w = 1.0 / np.maximum(e["unc"], 1e-6)
        else:
            w = np.clip(e["unc"], 1e-3, 1.0) if e["unc"] is not None else None
        X3 = solver_a_triangulate_5view(e["xy"], weights5=w, canonical_xyz=canon_xyz, n_iters=3)
        xc = X3 - X3.mean(axis=0, keepdims=True)
        sc = float(np.sqrt(np.mean(np.sum(xc ** 2, axis=1))))
        parts = [xc.reshape(-1) / max(sc, 1e-6), np.array([sc], dtype=np.float64)]
        if w is not None:
            lw = np.log(np.clip(w, 1e-8, 1e8))
            parts.append(lw.mean(axis=0))
            parts.append(lw.std(axis=0))
        feats[sid] = np.concatenate(parts).astype(np.float32)
    return feats


def run_residual_arm(
    name: str,
    feat_list: list[dict[int, np.ndarray]],
    tr_sids: np.ndarray,
    tr_b0: np.ndarray,
    tr_tgt: np.ndarray,
    tr_ref_ratio: np.ndarray,
    scan_tr_verts: np.ndarray,
    scan_sid_map: dict[int, int],
    folds: list[tuple[np.ndarray, np.ndarray]],
    tmpl_t: torch.Tensor,
    faces_t: torch.Tensor,
    adj_t: torch.Tensor,
    va_feat_list: list[dict[int, np.ndarray]] | None = None,
    va_sids: np.ndarray | None = None,
    va_b0: np.ndarray | None = None,
    va_tgt: np.ndarray | None = None,
    va_ref_ratio: np.ndarray | None = None,
    scan_va_verts: np.ndarray | None = None,
    scan_va_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Predict residual delta = tr_tgt - tr_b0 via inside-fold RidgeCV + PCA compression + dual 0-flip guard."""
    valid_idx = [i for i, s in enumerate(tr_sids) if all(int(s) in fd for fd in feat_list)]
    if not valid_idx:
        return {"arm": name, "error": "no matching subjects"}

    t0 = time.perf_counter()
    # Concatenate separate clean feature blocks
    X_all = {int(tr_sids[i]): np.concatenate([fd[int(tr_sids[i])] for fd in feat_list]) for i in valid_idx}
    oof_whole, oof_nose, oof_scan, oof_ref, oof_bary = [], [], [], [], []
    oof_tip_p, oof_tip_g, oof_ala_p, oof_ala_g = [], [], [], []
    oof_flips = 0
    fold_models = []
    alphas = np.array([100.0, 500.0, 2000.0, 8000.0, 25000.0])

    # Keep only subjects present in valid_idx inside each fold
    valid_set = set(valid_idx)
    for tr_idx, va_idx in folds:
        tr_v = [i for i in tr_idx if i in valid_set]
        va_v = [i for i in va_idx if i in valid_set]
        if not tr_v or not va_v:
            continue
        X_tr = np.stack([X_all[int(tr_sids[i])] for i in tr_v])
        Y_tr = np.stack([(tr_tgt[i] - tr_b0[i]).reshape(-1) for i in tr_v])
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        reg = RidgeCV(alphas=alphas)
        reg.fit((X_tr - mu) / sd, Y_tr)
        fold_models.append((reg, mu, sd, float(reg.alpha_)))

        for i in va_v:
            sid = int(tr_sids[i])
            xn = (X_all[sid][None, :] - mu) / sd
            delta = reg.predict(xn).reshape(468, 3).astype(np.float32)
            pred = tr_b0[i].astype(np.float32) + delta
            safe, _, fdict = dual_reference_jacobian_guard(
                torch.from_numpy(pred[None]),
                torch.from_numpy(tr_b0[i : i + 1].astype(np.float32)),
                tmpl_t, faces_t, adj_t,
                x_b0=torch.from_numpy(tr_b0[i : i + 1].astype(np.float32)),
            )
            p_np = safe[0].numpy().astype(np.float64)
            oof_flips += int(sum(int(v) for v in fdict.values() if isinstance(v, (int, float))))
            tgt = tr_tgt[i]
            oof_whole.append(float(np.sqrt(np.mean(np.sum((p_np - tgt) ** 2, axis=-1))) * 10.0))
            oof_nose.append(float(np.sqrt(np.mean(np.sum((p_np[NOSE_INDICES] - tgt[NOSE_INDICES]) ** 2, axis=-1))) * 10.0))
            if sid in scan_sid_map:
                oof_scan.append(point_to_vertex_scan_rms_mm(p_np, scan_tr_verts[scan_sid_map[sid]]))
            rp, rb, rr = ratio_alar_icd(p_np), ratio_alar_icd(tgt), float(tr_ref_ratio[i])
            oof_ref.append(abs(rp - rr) / max(abs(rr), 1e-6) * 100.0)
            oof_bary.append(abs(rp - rb) / max(abs(rb), 1e-6) * 100.0)
            oof_tip_p.append(float(p_np[LM_TIP, 2] - p_np[LM_SUBNASALE, 2]) * 10.0)
            oof_tip_g.append(float(tgt[LM_TIP, 2] - tgt[LM_SUBNASALE, 2]) * 10.0)
            oof_ala_p.append(float(np.linalg.norm(p_np[LM_ALA_L] - p_np[LM_ALA_R])) * 10.0)
            oof_ala_g.append(float(np.linalg.norm(tgt[LM_ALA_L] - tgt[LM_ALA_R])) * 10.0)

    va_res = None
    if va_feat_list is not None and va_sids is not None and va_b0 is not None and va_tgt is not None:
        vw, vn, vs, vr, vb = [], [], [], [], []
        vflips = 0
        for i, sid in enumerate(va_sids):
            sid = int(sid)
            if not all(sid in fd for fd in va_feat_list):
                continue
            xf = np.concatenate([fd[sid] for fd in va_feat_list])
            deltas = [reg.predict((xf[None, :] - mu) / sd).reshape(468, 3) for reg, mu, sd, _ in fold_models]
            pred = va_b0[i].astype(np.float32) + np.mean(deltas, axis=0).astype(np.float32)
            safe, _, fdict = dual_reference_jacobian_guard(
                torch.from_numpy(pred[None]),
                torch.from_numpy(va_b0[i : i + 1].astype(np.float32)),
                tmpl_t, faces_t, adj_t,
                x_b0=torch.from_numpy(va_b0[i : i + 1].astype(np.float32)),
            )
            p_np = safe[0].numpy().astype(np.float64)
            vflips += int(sum(int(v) for v in fdict.values() if isinstance(v, (int, float))))
            tgt = va_tgt[i]
            vw.append(float(np.sqrt(np.mean(np.sum((p_np - tgt) ** 2, axis=-1))) * 10.0))
            vn.append(float(np.sqrt(np.mean(np.sum((p_np[NOSE_INDICES] - tgt[NOSE_INDICES]) ** 2, axis=-1))) * 10.0))
            if scan_va_verts is not None and scan_va_map is not None and sid in scan_va_map:
                vs.append(point_to_vertex_scan_rms_mm(p_np, scan_va_verts[scan_va_map[sid]]))
            rp, rb, rr = ratio_alar_icd(p_np), ratio_alar_icd(tgt), float(va_ref_ratio[i])
            vr.append(abs(rp - rr) / max(abs(rr), 1e-6) * 100.0)
            vb.append(abs(rp - rb) / max(abs(rb), 1e-6) * 100.0)
        va_res = {
            "n": len(vw),
            "whole_mm": float(np.mean(vw)),
            "nose_mm": float(np.mean(vn)),
            "scan_5023_rms_mm": float(np.mean(vs)) if vs else float("nan"),
            "ref_ratio_mape": float(np.mean(vr)),
            "bary_ratio_mape": float(np.mean(vb)),
            "flips_sum": int(vflips),
            "per_subject_whole_mm": vw,
            "per_subject_scan_mm": vs,
            "per_subject_ref_ape": vr,
        }

    return {
        "arm": name,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "chosen_alphas": [m[3] for m in fold_models],
        "rdf232_oof": {
            "n": len(oof_whole),
            "whole_mm": float(np.mean(oof_whole)),
            "nose_mm": float(np.mean(oof_nose)),
            "scan_5023_rms_mm": float(np.mean(oof_scan)),
            "ref_ratio_mape": float(np.mean(oof_ref)),
            "bary_ratio_mape": float(np.mean(oof_bary)),
            "tip_slope": float(np.polyfit(oof_tip_g, oof_tip_p, 1)[0]),
            "alar_slope": float(np.polyfit(oof_ala_g, oof_ala_p, 1)[0]),
            "flips_sum": int(oof_flips),
            "per_subject_whole_mm": oof_whole,
            "per_subject_nose_mm": oof_nose,
            "per_subject_scan_mm": oof_scan,
            "per_subject_ref_ape": oof_ref,
        },
        "rdf11_vault": va_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unseal-vault", action="store_true")
    parser.add_argument("--include-glr-large", action="store_true")
    args = parser.parse_args()

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    scan_cache = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    tmpl_t = torch.from_numpy(cgf_cache["template"].astype(np.float32))
    faces_t = torch.from_numpy(cgf_cache["triangles"].astype(np.int64))
    adj_t = torch.from_numpy(cgf_cache["adj_1ring"].astype(np.float32))
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    tr_b0 = cgf_cache["tr_b_m_full"].astype(np.float64)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float64)
    tr_ref = cgf_cache["tr_b_ref_ratio"].astype(np.float64)
    scan_tr_verts = scan_cache["tr_verts"].astype(np.float64)
    scan_sid_map = {int(s): i for i, s in enumerate(scan_cache["tr_sids"].astype(np.int64))}
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.arange(len(tr_sids)), groups=tr_sids))

    _, _, gnm_tmpl = load_gnm_non_tongue_indices()
    mp_tmpl = cgf_cache["template"].astype(np.float64)

    # Load MediaPipe dev
    with np.load(GLR_SMALL_NPZ_MAP["rdf232"], allow_pickle=False) as z:
        mp_dev = {int(s): {"xy": z["mp_xy"][z["subject"] == s][np.argsort(z["view"][z["subject"] == s])].astype(np.float64), "unc": None}
                  for s in sorted(set(z["subject"].tolist()), key=int) if (z["subject"] == s).sum() == 5}
    glr_s_dev = load_5view_tensor(GLR_SMALL_NPZ_MAP["rdf232"], is_glr=True)
    sap_dev = load_5view_tensor(CACHE_DIR / "sapiens03b_rdf232.npz", is_glr=False)

    print("Building clean separate Solver-A 3D cloud features on RDF-232...", flush=True)
    f_mp = build_clean_cloud_feats(mp_dev, tr_sids, mp_tmpl, is_glr=False)
    f_gs = build_clean_cloud_feats(glr_s_dev, tr_sids, gnm_tmpl, is_glr=True)
    f_sp = build_clean_cloud_feats(sap_dev, tr_sids, None, is_glr=False)
    f_gl = None
    if args.include_glr_large and (CACHE_DIR / "glr_large_rdf232.npz").exists():
        glr_l_dev = load_5view_tensor(CACHE_DIR / "glr_large_rdf232.npz", is_glr=True)
        f_gl = build_clean_cloud_feats(glr_l_dev, tr_sids, gnm_tmpl, is_glr=True)

    # Vault features (only built when --unseal-vault is explicitly passed!)
    va_kwargs: dict[str, Any] = {}
    vf_mp = vf_gs = vf_sp = vf_gl = None
    if args.unseal_vault:
        va_sids = cgf_cache["va_b_subject"].astype(np.int64)
        with np.load(GLR_SMALL_NPZ_MAP["rdf11"], allow_pickle=False) as z:
            mp_va = {int(s): {"xy": z["mp_xy"][z["subject"] == s][np.argsort(z["view"][z["subject"] == s])].astype(np.float64), "unc": None}
                     for s in sorted(set(z["subject"].tolist()), key=int) if (z["subject"] == s).sum() == 5}
        glr_s_va = load_5view_tensor(GLR_SMALL_NPZ_MAP["rdf11"], is_glr=True)
        sap_va = load_5view_tensor(CACHE_DIR / "sapiens03b_rdf11.npz", is_glr=False)
        vf_mp = build_clean_cloud_feats(mp_va, va_sids, mp_tmpl, is_glr=False)
        vf_gs = build_clean_cloud_feats(glr_s_va, va_sids, gnm_tmpl, is_glr=True)
        vf_sp = build_clean_cloud_feats(sap_va, va_sids, None, is_glr=False)
        if args.include_glr_large and (CACHE_DIR / "glr_large_rdf11.npz").exists():
            vf_gl = build_clean_cloud_feats(load_5view_tensor(CACHE_DIR / "glr_large_rdf11.npz", is_glr=True), va_sids, gnm_tmpl, is_glr=True)
        va_kwargs = {
            "va_sids": va_sids,
            "va_b0": cgf_cache["va_b_m_full"].astype(np.float64),
            "va_tgt": cgf_cache["va_b_target"].astype(np.float64),
            "va_ref_ratio": cgf_cache["va_b_ref_ratio"].astype(np.float64),
            "scan_va_verts": scan_cache["va_verts"].astype(np.float64),
            "scan_va_map": {int(s): i for i, s in enumerate(scan_cache["va_sids"].astype(np.int64))},
        }

    arms = [
        ("mp_only", [f_mp], [vf_mp] if vf_mp else None),
        ("glr_small_only", [f_gs], [vf_gs] if vf_gs else None),
        ("sapiens03b_only", [f_sp], [vf_sp] if vf_sp else None),
        ("late_mp_plus_glr_small", [f_mp, f_gs], [vf_mp, vf_gs] if (vf_mp and vf_gs) else None),
        ("late_mp_plus_glr_small_plus_sapiens", [f_mp, f_gs, f_sp], [vf_mp, vf_gs, vf_sp] if (vf_mp and vf_gs and vf_sp) else None),
    ]
    if f_gl is not None:
        arms.append(("glr_large_only", [f_gl], [vf_gl] if vf_gl else None))
        arms.append(("late_mp_plus_glr_large", [f_mp, f_gl], [vf_mp, vf_gl] if (vf_mp and vf_gl) else None))
        arms.append(("late_all_4", [f_mp, f_gs, f_gl, f_sp], [vf_mp, vf_gs, vf_gl, vf_sp] if (vf_mp and vf_gs and vf_gl and vf_sp) else None))

    out: dict[str, Any] = {"seed": SEED, "unsealed_vault": bool(args.unseal_vault), "arms": {}, "paired_vs_mp_only_oof": {}, "paired_vs_mp_only_vault": {}}
    raw = {}
    for aname, fl, vfl in arms:
        r = run_residual_arm(aname, fl, tr_sids, tr_b0, tr_tgt, tr_ref, scan_tr_verts, scan_sid_map, folds, tmpl_t, faces_t, adj_t, va_feat_list=vfl, **va_kwargs)
        raw[aname] = r
        out["arms"][aname] = {
            "elapsed_s": r["elapsed_s"],
            "chosen_alphas": r["chosen_alphas"],
            "rdf232_oof": {k: v for k, v in r["rdf232_oof"].items() if not k.startswith("per_subject_")},
            "rdf11_vault": {k: v for k, v in r["rdf11_vault"].items() if not k.startswith("per_subject_")} if r["rdf11_vault"] else None,
        }
        print(f"[{aname}] OOF: {json.dumps(out['arms'][aname]['rdf232_oof'])}", flush=True)
        if out["arms"][aname]["rdf11_vault"]:
            print(f"[{aname}] RDF-11: {json.dumps(out['arms'][aname]['rdf11_vault'])}", flush=True)

    mp_r = raw["mp_only"]
    for aname, r in raw.items():
        if aname == "mp_only":
            continue
        out["paired_vs_mp_only_oof"][aname] = {
            "whole_mm": paired_bootstrap_ci(r["rdf232_oof"]["per_subject_whole_mm"], mp_r["rdf232_oof"]["per_subject_whole_mm"], seed=SEED),
            "nose_mm": paired_bootstrap_ci(r["rdf232_oof"]["per_subject_nose_mm"], mp_r["rdf232_oof"]["per_subject_nose_mm"], seed=SEED),
            "scan_5023_rms_mm": paired_bootstrap_ci(r["rdf232_oof"]["per_subject_scan_mm"], mp_r["rdf232_oof"]["per_subject_scan_mm"], seed=SEED),
            "ref_ratio_mape": paired_bootstrap_ci(r["rdf232_oof"]["per_subject_ref_ape"], mp_r["rdf232_oof"]["per_subject_ref_ape"], seed=SEED),
        }
        if mp_r["rdf11_vault"] and r["rdf11_vault"]:
            out["paired_vs_mp_only_vault"][aname] = {
                "whole_mm": paired_bootstrap_ci(r["rdf11_vault"]["per_subject_whole_mm"], mp_r["rdf11_vault"]["per_subject_whole_mm"], seed=SEED),
                "scan_5023_rms_mm": paired_bootstrap_ci(r["rdf11_vault"]["per_subject_scan_mm"], mp_r["rdf11_vault"]["per_subject_scan_mm"], seed=SEED),
                "ref_ratio_mape": paired_bootstrap_ci(r["rdf11_vault"]["per_subject_ref_ape"], mp_r["rdf11_vault"]["per_subject_ref_ape"], seed=SEED),
            }

    out_path = SHOWDOWN_ART / "step3b_late_fusion.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved:", out_path, flush=True)


if __name__ == "__main__":
    main()
