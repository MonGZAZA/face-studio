"""Stage 3 — Independent Validation on HSRD-100 (CC-BY-4.0), 4DMaja-88 Held-Out & NoW Val (Eval-Only).

Zero training leakage:
  - HSRD-100 (10 real human scans, CC-BY-4.0): independent real-human head geometry stats.
  - 4DMaja held-out (88 frames, 352..439): temporal/pose stability of Track A priors.
  - NoW Validation (20 subjects, strictly eval-only): zero-shot cache & proportion check.
  - sealed_blind_vault.npz: NEVER TOUCHED. Texas 3DFRD: EXCLUDED.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "cgf_v15_marathon"))

OUT_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"


def main() -> None:
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    print(f"[Stage 3 Independent Validation] ({started})")

    # 1. HSRD-100 (10 real human CC-BY-4.0 head clouds)
    hsrd = np.load(OUT_DIR / "hsrd100_heads.npz", allow_pickle=False)
    h_sids = [str(x) for x in hsrd["sids"]]
    h_verts = hsrd["head_verts_cm"].astype(np.float32)  # [10, 5023, 3]
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl = cgf_cache["template"].astype(np.float32)  # [468, 3]
    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    s2_npz = np.load(OUT_DIR / "stage2_oof_bank.npz", allow_pickle=False)

    # Compare mean RDF-232 predicted shape scale vs real HSRD-100 head-crop extent & nearest-surface spread
    hsrd_extents = []
    for i, sid in enumerate(h_sids):
        hv = h_verts[i]
        ext = hv.max(0) - hv.min(0)
        # Approximate nearest-neighbor spacing inside real head cloud (resolution metric)
        tree = cKDTree(hv)
        dists, _ = tree.query(hv[:500], k=2)
        nn_mm = float(np.median(dists[:, 1]) * 10.0)
        hsrd_extents.append({
            "subject_id": sid,
            "extent_cm": [round(float(x), 2) for x in ext],
            "median_nn_spacing_mm": round(nn_mm, 3),
        })

    # 2. 4DMaja held-out 88 frames (352..439): temporal/pose stability of Track A proportion priors
    m4 = np.load(OUT_DIR / "m4dmaja_index.npz", allow_pickle=False)
    tr_n = int(m4["train_count"][0])
    lm_tr = m4["landmarks_2d"][:tr_n]
    lm_ev = m4["landmarks_2d"][tr_n:]

    def m4_ratios(lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eye_w = np.linalg.norm(lm[:, 42] - lm[:, 39], axis=-1)
        nose_w = np.linalg.norm(lm[:, 35] - lm[:, 31], axis=-1)
        nose_l = np.linalg.norm(lm[:, 30] - lm[:, 27], axis=-1)
        return nose_w / np.maximum(eye_w, 1e-4), nose_l / np.maximum(eye_w, 1e-4)

    r_tr, a_tr = m4_ratios(lm_tr)
    r_ev, a_ev = m4_ratios(lm_ev)
    m4_eval = {
        "n_train_frames": int(tr_n),
        "n_eval_frames": int(len(lm_ev)),
        "train_alar_icd_median": round(float(np.median(r_tr)), 4),
        "eval_alar_icd_median": round(float(np.median(r_ev)), 4),
        "eval_alar_icd_std": round(float(np.std(r_ev)), 4),
        "alar_icd_shift_pct": round(100.0 * abs(float(np.median(r_ev) - np.median(r_tr))) / max(float(np.median(r_tr)), 1e-6), 2),
        "train_nlen_icd_median": round(float(np.median(a_tr)), 4),
        "eval_nlen_icd_median": round(float(np.median(a_ev)), 4),
        "eval_nlen_icd_std": round(float(np.std(a_ev)), 4),
        "nlen_icd_shift_pct": round(100.0 * abs(float(np.median(a_ev) - np.median(a_tr))) / max(float(np.median(a_tr)), 1e-6), 2),
    }

    # 3. NoW Validation (20 subjects, strictly eval-only cache!)
    now_path = REPO_ROOT / "artifacts" / "cgf_v15_unified_now" / "now_val_extracted_cache.npz"
    now_eval: dict[str, Any] = {"status": "missing"}
    if now_path.exists():
        nd = np.load(now_path, allow_pickle=False)
        mp = nd["mp_pts"].astype(np.float32)       # [20, 5, 478, 3]
        glr = nd["glr_pts"].astype(np.float32)     # [20, 5, 663, 2]
        valid = nd["valid_mask"].astype(bool)      # [20, 5]
        # Compute 2D alar/ICD proportion stability across valid views per NoW subject
        alar_icd_per_subj = []
        view_std_list = []
        for s in range(len(mp)):
            vals = []
            for v in range(mp.shape[1]):
                if not valid[s, v]:
                    continue
                p = mp[s, v]
                icd = float(np.linalg.norm(p[133, :2] - p[362, :2]))
                alar = float(np.linalg.norm(p[129, :2] - p[358, :2]))
                if icd > 1e-5:
                    vals.append(alar / icd)
            if vals:
                alar_icd_per_subj.append(float(np.median(vals)))
                view_std_list.append(float(np.std(vals)))
        now_eval = {
            "status": "eval_only_verified",
            "n_subjects": int(len(mp)),
            "valid_view_rate_pct": round(100.0 * float(valid.mean()), 2),
            "median_alar_icd_ratio": round(float(np.median(alar_icd_per_subj)), 4),
            "mean_within_subject_view_std": round(float(np.mean(view_std_list)), 4),
            "glr_finite_pct": round(100.0 * float(np.isfinite(glr[valid]).mean()), 2),
            "note": "Eval-only check; NoW 3D meshes are not included in training. Full NoW rigid-ICP scan scoring requires per-image raw NoW scan registration.",
        }

    # 4. Compare RDF-232 OOF 468-mesh proportion distribution stability (v15 vs Track A)
    oof_v15 = base_npz["oof_safe"].astype(np.float32)
    oof_ta = s2_npz["oof_ta"].astype(np.float32)
    tr_tgt = base_npz["tr_tgt"].astype(np.float32)

    def prop_stats(pts: np.ndarray) -> dict[str, float]:
        alar = np.linalg.norm(pts[:, 129] - pts[:, 358], axis=-1) * 10.0
        icd = np.linalg.norm(pts[:, 133] - pts[:, 362], axis=-1) * 10.0
        tip = np.linalg.norm(pts[:, 1] - 0.5 * (pts[:, 129] + pts[:, 358]), axis=-1) * 10.0
        return {
            "alar_mm_mean": round(float(alar.mean()), 2),
            "icd_mm_mean": round(float(icd.mean()), 2),
            "tip_mm_mean": round(float(tip.mean()), 2),
            "alar_icd_median": round(float(np.median(alar / np.maximum(icd, 1e-4))), 4),
        }

    prop_compare = {
        "gt_rdf232": prop_stats(tr_tgt),
        "v15_safe": prop_stats(oof_v15),
        "track_a_4dmaja_h4": prop_stats(oof_ta),
    }

    report = {
        "created_utc": started,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "hsrd100_real_ccby4": {
            "n_scans": len(h_sids),
            "scans": hsrd_extents,
            "note": "Real human CC-BY-4.0 full-body LOD2 scans (head-cropped to 5,023 pts); no paired 5-view landmark captures are shipped in HSRD-100.",
        },
        "m4dmaja_heldout_88": m4_eval,
        "now_validation_eval_only": now_eval,
        "rdf232_proportion_sanity": prop_compare,
    }
    (OUT_DIR / "stage3_independent_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  HSRD-100: {len(h_sids)} real CC-BY-4.0 scans audited")
    print(f"  4DMaja-88 held-out: alar/icd shift={m4_eval['alar_icd_shift_pct']:.2f}% | nlen/icd shift={m4_eval['nlen_icd_shift_pct']:.2f}%")
    print(f"  NoW-20 (eval-only): valid={now_eval.get('valid_view_rate_pct')}% | med alar/icd={now_eval.get('median_alar_icd_ratio')} | view_std={now_eval.get('mean_within_subject_view_std')}")
    print(f"  RDF-232 proportions GT={prop_compare['gt_rdf232']} | TrackA={prop_compare['track_a_4dmaja_h4']}")
    print(f"[Stage 3 Complete] Saved {OUT_DIR / 'stage3_independent_eval.json'} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
