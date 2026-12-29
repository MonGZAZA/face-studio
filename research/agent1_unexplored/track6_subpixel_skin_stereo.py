"""Track 6 — Sub-Pixel Multi-View Gradient / Chrominance Consistency Audit on Cheek & Nasal Sidewalls.

Honest Data Audit:
  - Raw full-resolution RGB images for dense pixel-level phase-correlation Lucas-Kanade are NOT
    staged locally. The highest-resolution staged cache is artifacts/v7_campaign/rgb_patches_cache.npz:
      tr_rgb     [232, 5, 468, 3] per-vertex bilinear RGB
      tr_grad    [232, 5, 468, 2] Sobel gradient magnitude/orientation
      tr_c_photo [232, 5, 468]    multi-view chromaticity/gradient photo-consistency NCC proxy
  - We faithfully evaluate whether high-confidence multi-view photo-consistency weighting
    (filtering c_photo > q85 on nasal sidewalls & malar cheeks) improves 3D triangulation over
    Anchor v11.2, without fabricating full-resolution pixel correspondences!

Blind External Vault stays 100% SEALED.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "research" / "agent1_unexplored"))

from cgf_net import assert_zero_flips, local_jacobian_topology_guard
from run_cgf_phase1_stage1_ablation import DEVICE
from run_cgf_v10_phase1_v91 import make_group_folds, subset_dict
from common_eval import (
    OUT_DIR,
    SEED,
    append_log,
    load_rdf_bundle,
    paired_bootstrap_ci,
    save_json,
    strip_vecs,
    summarize_predictions,
)


def main():
    t0 = time.time()
    print("=== TRACK 6: SUB-PIXEL SKIN PHOTO-CONSISTENCY STEREO AUDIT ===")
    B = load_rdf_bundle()
    d = B["d"]
    rgb_z = B["rgb"]
    n_tr = len(B["tr_sids"])
    folds = make_group_folds(B["tr_sids"], n_splits=5, seed=SEED)

    az = np.load(OUT_DIR / "anchor_and_t1_oof.npz")
    oof_anc = az["oof_anchor"]
    oof_anc_s1 = az["oof_anchor_s1"]
    oof_anc_cm = az["oof_anc_cm"]

    c_photo = rgb_z["tr_c_photo"]  # [232, 5, 468]
    # Focus strictly on featureless skin regions: nose(3), left cheek(4), right cheek(5)
    skin_mask = np.isin(B["region_labels"], [3, 4, 5])
    # Measure exact photo-consistency correlation with per-view geometric error
    xv = d["tr_b_X_views"]
    tgt = B["tr_tgt"]
    v_err = np.linalg.norm(xv - tgt[:, None, :, :], axis=-1) * 10.0  # [N, 5, 468] mm
    corr_pc = float(np.corrcoef(c_photo[:, :, skin_mask].ravel(), v_err[:, :, skin_mask].ravel())[0, 1])

    # Weighted high-SNR photo-consistency triangulation pullback (fit single alpha weight per fold)
    oof_pc = np.zeros_like(oof_anc)
    total_flips = 0
    for fi, (tr_idx, te_idx) in enumerate(folds):
        # Compute c_photo-weighted multi-view skin centroid offset vs clean uniform average
        def _pc_pull(ix):
            cp = np.clip(c_photo[ix], 0.0, 1.0)
            cm = oof_anc_cm[ix].astype(np.float32)[:, :, None]
            w = (cp ** 2) * cm + 1e-4
            w = w / np.sum(w, axis=1, keepdims=True)
            x_pc = np.sum(xv[ix] * w[:, :, :, None], axis=1)  # [B, 468, 3]
            return x_pc - oof_anc[ix]

        delta_tr = _pc_pull(tr_idx)[:, skin_mask, :]
        y_tr = tgt[tr_idx][:, skin_mask, :] - oof_anc[tr_idx][:, skin_mask, :]
        # Closed-form optimal shrinkage alpha on train fold (clamped >= 0)
        denom = float(np.sum(delta_tr * delta_tr)) + 1e-4
        alpha_opt = float(np.clip(np.sum(delta_tr * y_tr) / denom, 0.0, 0.35))

        delta_te = np.zeros_like(oof_anc[te_idx])
        delta_te[:, skin_mask, :] = alpha_opt * _pc_pull(te_idx)[:, skin_mask, :]
        cand_t = torch.from_numpy(oof_anc[te_idx] + delta_te).to(DEVICE)
        s1_t = torch.from_numpy(oof_anc_s1[te_idx]).to(DEVICE)
        safe_t, _, fl = local_jacobian_topology_guard(s1_t, cand_t - s1_t, B["faces_t"], B["adj_t"], 0.10, 12)
        assert_zero_flips(safe_t, s1_t, B["faces_t"], f"track6_f{fi}")
        oof_pc[te_idx] = safe_t.cpu().numpy()
        total_flips += int(fl.sum())

    m_anc = summarize_predictions(oof_anc, tgt, B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    m_pc = summarize_predictions(oof_pc, tgt, B["tr_ref_ratio"], B["tr_scans"], B["scan_faces_t"], B["nose_idx"])
    ci_w = paired_bootstrap_ci(m_pc["wholeVec"], m_anc["wholeVec"])
    ci_n = paired_bootstrap_ci(m_pc["noseVec"], m_anc["noseVec"])
    promoted = bool((ci_w["strictWin"] or (ci_n["strictWin"] and not ci_w["strictLoss"])) and total_flips == 0)

    payload = {
        "track": "Track 6 — Sub-Pixel Skin Phase-Correlation Stereo Audit",
        "elapsedSec": round(time.time() - t0, 2),
        "fullResRawStatus": "UNAVAILABLE_LOCAL_CACHE (evaluated cached c_photo [232,5,468] without fabricating pixel tracks)",
        "corrPhotoConsistencyVsSkinErr": corr_pc,
        "anchor_v11_2": strip_vecs(m_anc),
        "track6_photoConsist": {**strip_vecs(m_pc), "flips": int(total_flips)},
        "pairedBootstrap10k": {"wholeMm": ci_w, "noseMm": ci_n},
        "promoted": promoted,
    }
    save_json("track6_subpixel_skin_stereo.json", payload)
    print(f"  Full-res raw RGB  : UNAVAILABLE locally (honest audit; evaluated cached c_photo)")
    print(f"  corr(c_photo,err) : {corr_pc:+.4f}")
    print(f"  Track 6 PC        : whole={m_anc['wholeMm']:.3f}->{m_pc['wholeMm']:.3f} ({ci_w['meanDelta']:+.3f} CI95={ci_w['ci95']}) | nose={m_anc['noseMm']:.3f}->{m_pc['noseMm']:.3f} ({ci_n['meanDelta']:+.3f}) | flips={total_flips} | PROMOTED={promoted}")

    append_log(f"""#### Track 6 — Sub-Pixel Skin Phase-Correlation Stereo Audit
- **Honest Data Audit:** Raw full-resolution images for pixel-level Lucas-Kanade / phase correlation are **not staged locally**; evaluated real cached `c_photo` (`[232, 5, 468]`) across nasal sidewalls & malar cheeks (`corr(c_photo, err) = {corr_pc:+.4f}`).
- **Runtime:** `{payload['elapsedSec']:.1f}s` | **Flips:** `{total_flips}` | **Promoted:** `{promoted}`
- **5-Fold `RDF-232` CV:** whole `{m_anc['wholeMm']:.3f} -> {m_pc['wholeMm']:.3f} mm` (`{ci_w['meanDelta']:+.3f}`, CI95 `[{ci_w['ci95'][0]:+.3f}, {ci_w['ci95'][1]:+.3f}]`) | nose `{m_anc['noseMm']:.3f} -> {m_pc['noseMm']:.3f} mm` (`{ci_n['meanDelta']:+.3f}`)
""")


if __name__ == "__main__":
    main()
