"""Track 3 — Biological 11.7 mm Iris Limbus (HVID) + Orbital Metric Scale Fusion.

Extracts horizontal/vertical iris diameters from the 478-landmark caches for RDF-232
and evaluates BayesianDualRulerScaleFusion strictly via 5-fold subject-disjoint GroupKFold:
  - Overall whole-face RMSE (mm) vs IPD-only (paired bootstrap 95% CI)
  - Top-25% high/low-IPD outlier subjects RMSE (mm)
  - Exact 0.000 mm fallback when has_iris = 0
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))

from cgf_net import BayesianDualRulerScaleFusion, LM_EYE_OUT_L, LM_EYE_OUT_R, extract_hvid_scale_features
from run_cgf_phase1_stage1_ablation import CACHE_PATH
from sklearn.model_selection import GroupKFold

def make_group_folds(subjects, n_splits=5, seed=20261226):
    uniq = np.unique(subjects)
    perm = np.random.default_rng(seed).permutation(uniq)
    remap = {int(s): i for i, s in enumerate(perm)}
    groups = np.array([remap[int(s)] for s in subjects])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(subjects)), groups=groups))

OUT_DIR = ROOT / "artifacts" / "v9_campaign"
OUT_JSON = OUT_DIR / "track3_hvid_scale.json"


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(CACHE_PATH, allow_pickle=False)
    sids = d["tr_b_subject"].astype(np.int64)
    tgts = d["tr_b_target"].astype(np.float64)

    b0_doc = json.loads((ROOT / "artifacts" / "paper_studies" / "b0_oof_predictions.json").read_text(encoding="utf-8"))
    b0_map = {int(r["subject"]): np.asarray(r["depth4Positions"], dtype=np.float64).reshape(468, 3) for r in b0_doc["rows"]}
    meshes = np.stack([b0_map[int(s)] for s in sids])

    lm_json = ROOT / "research-data" / "realdenseface-train-face-studio-landmarks.json"
    ipd_hvid, iris_conf = extract_hvid_scale_features(lm_json, sids)
    valid_frac = float((iris_conf > 0.2).mean())
    print(f"Extracted HVID from 478 landmarks: valid_frac={valid_frac*100:.1f}%, mean_ipd_hvid={ipd_hvid[iris_conf>0.2].mean():.2f}mm, std={ipd_hvid[iris_conf>0.2].std():.2f}mm")

    folds = make_group_folds(sids, 5, 20261226)
    pred_scaled = meshes.copy()
    scales_oof = np.ones(len(sids), dtype=np.float64)
    alphas = []
    for fi, (tr_i, te_i) in enumerate(folds):
        fus = BayesianDualRulerScaleFusion().fit(meshes[tr_i], tgts[tr_i], ipd_hvid[tr_i], iris_conf[tr_i])
        alphas.append(fus.alpha_hvid)
        ps, sc = fus.apply(meshes[te_i], ipd_hvid[te_i], iris_conf[te_i])
        pred_scaled[te_i] = ps
        scales_oof[te_i] = sc

    # Verify exact 0.000 mm fallback when iris features are absent
    fallback_max_diff = float(np.max(np.abs(fus.apply(meshes, None, None)[0] - meshes)) * 10.0)

    e_base = np.sqrt(np.mean(np.sum((meshes - tgts) ** 2, axis=-1), axis=1)) * 10.0
    e_hvid = np.sqrt(np.mean(np.sum((pred_scaled - tgts) ** 2, axis=-1), axis=1)) * 10.0
    diff = e_hvid - e_base
    rng = np.random.default_rng(20261226)
    boot = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
    ci95 = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]

    # Top-25% extreme true IPD outlier subjects
    tgt_ipd = np.linalg.norm(tgts[:, LM_EYE_OUT_R] - tgts[:, LM_EYE_OUT_L], axis=1) * 10.0
    out_mask = np.abs(tgt_ipd - np.median(tgt_ipd)) >= np.quantile(np.abs(tgt_ipd - np.median(tgt_ipd)), 0.75)

    payload = {
        "track": "Track 3 — Biological 11.7 mm HVID Iris Dual-Ruler Metric Scale Fusion",
        "elapsedSec": round(time.time() - t0, 2),
        "irisValidFractionPct": valid_frac * 100.0,
        "meanAlphaHvid": float(np.mean(alphas)),
        "meanImpliedIpdMm": float(ipd_hvid[iris_conf > 0.2].mean()) if valid_frac > 0 else None,
        "baseWholeRmseMm": float(e_base.mean()),
        "hvidWholeRmseMm": float(e_hvid.mean()),
        "deltaWholeRmseMm": float(diff.mean()),
        "ci95DeltaMm": ci95,
        "outlier25PctBaseMm": float(e_base[out_mask].mean()),
        "outlier25PctHvidMm": float(e_hvid[out_mask].mean()),
        "fallbackMaxDiffMm": fallback_max_diff,
        "promoteToV9": bool(ci95[1] < 0.0),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
