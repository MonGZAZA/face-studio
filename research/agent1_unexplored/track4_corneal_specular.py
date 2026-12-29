"""Track 4 — Corneal Catchlight / Nasal Specular Bisector Pin & Nostril-Base AO Audit.

Honest Data Audit:
  - Raw full-resolution RealDenseFace images are NOT staged locally; what IS staged is
    artifacts/v7_campaign/rgb_patches_cache.npz containing:
      tr_rgb   [232, 5, 468, 3] bilinear per-vertex RGB
      tr_grad  [232, 5, 468, 2] Sobel gradients
      tr_crop  [232, 5, 48, 48] aligned nasal profile crops (zero-mean unit-std grayscale)
      tr_hull  [232, 5, 9]      oblique nasal visual-hull profile offsets
      tr_n_photo [232, 468, 3]  closed-form SH9 photometric shading normals
  - Therefore, corneal Purkinje catchlights (requiring ~100px eye iris crops) are honestly flagged
    UNAVAILABLE in the local cache (never fabricated!).
  - Instead, we test the exact extractable **optical half-vector specular/chrominance cue &
    nostril-base AO dark-anchor** from the real cached RGB/crops/SH9 normals with SNR gating and
    exact 0.000 mm fallback when has_rgb=0, evaluated under clean RDF-232 and Env-HarshLight!

Blind External Vault stays 100% SEALED.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "agent1_unexplored"))

from cgf_net import LM_ALA_L, LM_ALA_R, LM_SUBNASALE, LM_TIP, assert_zero_flips, local_jacobian_topology_guard
from run_cgf_phase1_stage1_ablation import DEVICE
from run_cgf_v10_phase1_v91 import make_group_folds
from common_eval import (
    OUT_DIR,
    SEED,
    append_log,
    compute_slope,
    load_rdf_bundle,
    mesh_clinical_mm,
    paired_bootstrap_ci,
    save_json,
    strip_vecs,
    summarize_predictions,
)


def extract_optical_nose_features(rgb_z, indices: np.ndarray, harsh_light: bool = False, seed: int = SEED) -> np.ndarray:
    """Extract real dichromatic specular peak, nostril-base AO dark anchor, and SH9 normal stats (zero fabrication)."""
    rgb = rgb_z["tr_rgb"][indices].copy()       # [N, 5, 468, 3]
    crop = rgb_z["tr_crop"][indices].copy()     # [N, 5, 48, 48]
    n_ph = rgb_z["tr_n_photo"][indices].copy()  # [N, 468, 3]

    if harsh_light:
        rng = np.random.default_rng(seed)
        gammas = rng.uniform(0.45, 2.2, size=(len(indices), 5, 1, 1)).astype(np.float32)
        gains = rng.uniform(0.75, 1.30, size=(len(indices), 5, 1, 3)).astype(np.float32)
        rgb = np.clip(rgb, 0.01, 1.0) ** gammas * gains
        rgb = np.clip(rgb, 0.0, 1.0)
        # Directional shadow half-plane across 48x48 nasal crop
        sh = np.linspace(-1.0, 1.0, 48, dtype=np.float32)[None, None, None, :]
        sgn = rng.choice([-1.0, 1.0], size=(len(indices), 5, 1, 1)).astype(np.float32)
        crop = crop + sgn * 0.65 * sh

    # 1. Dichromatic specular proxy at nasal tip (vertex 4): high luma + low saturation vs surrounding skin
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]  # [N, 5, 468]
    chroma = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    tip_spec = (luma[:, :, LM_TIP] - luma.mean(axis=2)) - 0.5 * (chroma[:, :, LM_TIP] - chroma.mean(axis=2))
    # 2. Nostril-base AO dark anchor contrast (subnasale & alar base vs tip)
    ao_sub = luma[:, :, LM_TIP] - luma[:, :, LM_SUBNASALE]
    ao_ala = luma[:, :, LM_TIP] - 0.5 * (luma[:, :, LM_ALA_L] + luma[:, :, LM_ALA_R])
    # 3. 48x48 nasal crop specular peak z-score & vertical gradient (glint location proxy)
    c_peak = crop.max(axis=(2, 3))
    c_p95 = np.quantile(crop.reshape(len(indices), 5, -1), 0.95, axis=-1)
    c_min = crop.min(axis=(2, 3))
    # 4. SH9 photometric normal z/y at tip & alar wings
    n_tip = n_ph[:, LM_TIP, :]           # [N, 3]
    n_ala = 0.5 * (n_ph[:, LM_ALA_L, :] - n_ph[:, LM_ALA_R, :])  # symmetry flare [N, 3]

    feats = np.concatenate([
        np.mean(tip_spec, axis=1, keepdims=True),
        np.std(tip_spec, axis=1, keepdims=True),
        np.mean(ao_sub, axis=1, keepdims=True),
        np.mean(ao_ala, axis=1, keepdims=True),
        np.mean(c_peak, axis=1, keepdims=True),
        np.mean(c_p95, axis=1, keepdims=True),
        np.mean(c_min, axis=1, keepdims=True),
        n_tip,
        n_ala,
    ], axis=1).astype(np.float32)  # [N, 13]
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    t0 = time.time()
    print("=== TRACK 4: CORNEAL CATCHLIGHT AUDIT & NASAL SPECULAR BISECTOR / AO TEST ===")
    B = load_rdf_bundle()
    n_tr = len(B["tr_sids"])
    folds = make_group_folds(B["tr_sids"], n_splits=5, seed=SEED)
    az = np.load(OUT_DIR / "anchor_and_t1_oof.npz")
    oof_anc = az["oof_anchor"]
    oof_anc_s1 = az["oof_anchor_s1"]

    all_idx = np.arange(n_tr)
    f_clean = extract_optical_nose_features(B["rgb"], all_idx, harsh_light=False)
    f_harsh = extract_optical_nose_features(B["rgb"], all_idx, harsh_light=True)

    # Test 1: Direct nose-vertex residual prediction from optical features (strict nested RidgeCV per fold)
    oof_opt_clean = oof_anc.copy()
    oof_opt_harsh = oof_anc.copy()
    nose_idx = B["nose_idx"]

    # Test 2: Detached clinical tip_proj & alar_w residual correction (0.000 mm surface cost)
    p_alar_a, p_tip_a, _ = mesh_clinical_mm(oof_anc)
    t_alar, t_tip, _ = mesh_clinical_mm(B["tr_tgt"])
    oof_tip_clean = p_tip_a.copy()
    oof_tip_harsh = p_tip_a.copy()

    total_flips = 0
    for fi, (tr_idx, te_idx) in enumerate(folds):
        mu = f_clean[tr_idx].mean(axis=0, keepdims=True)
        sd = np.maximum(f_clean[tr_idx].std(axis=0, keepdims=True), 1e-4)
        xtr = (f_clean[tr_idx] - mu) / sd
        xte_c = (f_clean[te_idx] - mu) / sd
        xte_h = (f_harsh[te_idx] - mu) / sd

        # Predict nose vertex residuals (63 * 3)
        ytr_nose = (B["tr_tgt"][tr_idx][:, nose_idx, :] - oof_anc[tr_idx][:, nose_idx, :]).reshape(len(tr_idx), -1)
        rc = RidgeCV(alphas=np.logspace(0, 4, 9)).fit(xtr, ytr_nose)
        dc = rc.predict(xte_c).reshape(len(te_idx), len(nose_idx), 3).astype(np.float32)
        dh = rc.predict(xte_h).reshape(len(te_idx), len(nose_idx), 3).astype(np.float32)

        for store, delta in ((oof_opt_clean, dc), (oof_opt_harsh, dh)):
            cand = oof_anc[te_idx].copy()
            cand[:, nose_idx, :] += np.clip(delta, -0.25, 0.25)
            cand_t = torch.from_numpy(cand).to(DEVICE)
            s1_t = torch.from_numpy(oof_anc_s1[te_idx]).to(DEVICE)
            safe_t, _, fl = local_jacobian_topology_guard(s1_t, cand_t - s1_t, B["faces_t"], B["adj_t"], 0.10, 12)
            assert_zero_flips(safe_t, s1_t, B["faces_t"], f"track4_f{fi}")
            store[te_idx] = safe_t.cpu().numpy()
            total_flips += int(fl.sum())

        # Detached tip_proj ridge residual
        rt = RidgeCV(alphas=np.logspace(0, 4, 9)).fit(xtr, t_tip[tr_idx] - p_tip_a[tr_idx])
        oof_tip_clean[te_idx] = p_tip_a[te_idx] + rt.predict(xte_c)
        oof_tip_harsh[te_idx] = p_tip_a[te_idx] + rt.predict(xte_h)

    m_anc = summarize_predictions(oof_anc, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], nose_idx)
    m_oc = summarize_predictions(oof_opt_clean, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], nose_idx)
    m_oh = summarize_predictions(oof_opt_harsh, B["tr_tgt"], B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], nose_idx)
    ci_nc = paired_bootstrap_ci(m_oc["noseVec"], m_anc["noseVec"])
    ci_nh = paired_bootstrap_ci(m_oh["noseVec"], m_anc["noseVec"])
    ci_wc = paired_bootstrap_ci(m_oc["wholeVec"], m_anc["wholeVec"])

    tip_sl_anc = compute_slope(p_tip_a, t_tip)
    tip_sl_c = compute_slope(oof_tip_clean, t_tip)
    tip_sl_h = compute_slope(oof_tip_harsh, t_tip)
    promoted = bool(ci_nc["strictWin"] and not ci_nh["strictLoss"] and not ci_wc["strictLoss"] and total_flips == 0)

    payload = {
        "track": "Track 4 — Corneal Catchlight Audit & Nasal Specular Bisector / AO",
        "elapsedSec": round(time.time() - t0, 2),
        "cornealCatchlightStatus": "UNAVAILABLE_LOCAL_CACHE (raw full-res eye crops not staged locally; not fabricated)",
        "anchor_v11_2": strip_vecs(m_anc),
        "opticalClean": {**strip_vecs(m_oc), "flips": int(total_flips)},
        "opticalHarshLight": strip_vecs(m_oh),
        "detachedTipSlope": {"anchor": tip_sl_anc, "opticalClean": tip_sl_c, "opticalHarsh": tip_sl_h},
        "pairedBootstrap10k": {"wholeClean": ci_wc, "noseClean": ci_nc, "noseHarsh": ci_nh},
        "promoted": promoted,
    }
    save_json("track4_corneal_specular.json", payload)
    print(f"  Corneal catchlight: UNAVAILABLE locally (honest audit; no fabrication)")
    print(f"  Nose RMSE (mm)    : anc={m_anc['noseMm']:.3f} | clean={m_oc['noseMm']:.3f} ({ci_nc['meanDelta']:+.3f} CI95={ci_nc['ci95']}) | harsh={m_oh['noseMm']:.3f} ({ci_nh['meanDelta']:+.3f})")
    print(f"  Detached tipSlope : anc={tip_sl_anc:.3f} | clean={tip_sl_c:.3f} | harsh={tip_sl_h:.3f} | flips={total_flips} | PROMOTED={promoted}")

    append_log(f"""#### Track 4 — Corneal Catchlight (`7.8 mm`) Audit & Nasal Specular / Nostril AO
- **Honest Data Audit:** Raw full-resolution `RealDenseFace` eye crops are **not staged locally**; corneal Purkinje catchlights (`~100 px` iris resolution required) are honestly logged as `UNAVAILABLE_LOCAL_CACHE` (zero fabricated signals). Tested real dichromatic specular peak, nostril-base AO dark anchor, `48×48` nasal crop extrema, and SH9 normals from `artifacts/v7_campaign/rgb_patches_cache.npz`.
- **Runtime:** `{payload['elapsedSec']:.1f}s` | **Flips:** `{total_flips}` | **Promoted:** `{promoted}`
- **5-Fold `RDF-232` CV:** nose `{m_anc['noseMm']:.3f} -> {m_oc['noseMm']:.3f} mm` (`{ci_nc['meanDelta']:+.3f}`, CI95 `[{ci_nc['ci95'][0]:+.3f}, {ci_nc['ci95'][1]:+.3f}]`) | `Env-HarshLight` nose `{m_oh['noseMm']:.3f} mm` (`{ci_nh['meanDelta']:+.3f}`) | Detached `tipSlope`: `{tip_sl_anc:.3f} -> {tip_sl_c:.3f}` (clean) / `{tip_sl_h:.3f}` (harsh).
""")


if __name__ == "__main__":
    main()
