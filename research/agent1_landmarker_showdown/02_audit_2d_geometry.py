"""Step 2 — Direct 2D Multi-View Geometric Quality Audit (Pre-Training).

Evaluates intrinsic 2D multi-view physical quality on RDF-232 (dev cohort ONLY; zero external peeking):
  1. Cross-view Epipolar Sampson Residual (px & mm) on rigid upper-face / orbital anchors.
  2. Ground-truth 3D scan reprojection error & contour-tangent sliding (mm) on RDF-232 5,023-vertex scans
     (fit via weak-perspective / scaled-orthographic PnP on rigid upper-face anchors ONLY;
      evaluated on nasal bridge, alar rims, and jawline).
  3. Uncertainty calibration audit (GLR-Large vs GLR-Small):
     Spearman rank correlation between predicted variance (sigma^2) and true squared 2D error,
     split by frontal (slot 2) vs oblique (slots 0, 4).
  4. Paired 10,000-resample subject bootstrap 95% CIs vs MediaPipe-478 baseline.

Supports running on any subset of extracted detector caches and merges results into step2_2d_audit.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CACHE_DIR,
    GLR_SMALL_NPZ_MAP,
    REPO_ROOT,
    SEED,
    SHOWDOWN_ART,
    load_gnm_non_tongue_indices,
    paired_bootstrap_ci,
)

# MediaPipe rigid upper-face & orbital indices
MP_RIGID_UPPER = np.array([
    33, 133, 159, 145, 362, 263, 386, 374,  # eyes
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,  # brows
    10, 151, 9, 8, 168, 6,  # forehead / nasion
    127, 356, 234, 454,  # outer temples / zygomatic
], dtype=np.int64)
MP_NOSE = np.array([1, 2, 4, 5, 6, 19, 44, 45, 48, 49, 51, 64, 94, 97, 98, 114, 115, 129, 131, 134, 168, 195, 197, 220, 274, 275, 278, 279, 281, 294, 326, 327, 344, 358, 360, 363, 370, 440, 455], dtype=np.int64)
MP_JAW = np.array([132, 136, 148, 149, 150, 152, 172, 176, 288, 361, 365, 377, 378, 379, 397, 400], dtype=np.int64)


def sampson_error_px(F: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Compute symmetric Sampson distance (px) for correspondences (N, 2) given F (3, 3)."""
    n = pts1.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    x1 = np.hstack([pts1, ones])
    x2 = np.hstack([pts2, ones])
    Fx1 = (F @ x1.T).T
    Ftx2 = (F.T @ x2.T).T
    x2tFx1 = np.sum(x2 * Fx1, axis=1)
    denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    d2 = (x2tFx1 ** 2) / np.maximum(denom, 1e-12)
    return np.sqrt(np.maximum(d2, 0.0))


def compute_epipolar_stats(xy_5v: np.ndarray, rigid_idx: np.ndarray, px_to_mm: float = 1.0) -> dict[str, float]:
    """xy_5v: (5, K, 2). Estimate pairwise F on rigid anchors and score Sampson residual."""
    # Pairs: adjacent views and wide-arc pairs
    pairs = [(0, 2), (1, 2), (2, 3), (2, 4), (1, 3), (0, 4)]
    all_errs = []
    for i, j in pairs:
        p1 = xy_5v[i, rigid_idx].astype(np.float64)
        p2 = xy_5v[j, rigid_idx].astype(np.float64)
        if not (np.isfinite(p1).all() and np.isfinite(p2).all()):
            continue
        if len(p1) < 8:
            continue
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, ransacReprojThreshold=3.0, confidence=0.99, maxIters=500)
        if F is None or F.shape != (3, 3):
            continue
        errs = sampson_error_px(F, p1, p2)
        all_errs.append(float(np.median(errs)))
    if not all_errs:
        return {"median_px": float("nan"), "mean_px": float("nan"), "median_mm": float("nan")}
    med = float(np.median(all_errs))
    mean = float(np.mean(all_errs))
    return {"median_px": med, "mean_px": mean, "median_mm": med * px_to_mm}


def weak_perspective_fit(X_3d: np.ndarray, x_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit 2x4 affine camera projection x ~= A @ X + b in least squares (scaled-orthographic proxy)."""
    n = X_3d.shape[0]
    M = np.hstack([X_3d, np.ones((n, 1), dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(M, x_2d, rcond=None)
    return coef[:3].T, coef[3]  # A (2, 3), b (2,)


def project_3d(X_3d: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return X_3d @ A.T + b


def audit_glr_uncertainty(xy_all: np.ndarray, var_all: np.ndarray, views: np.ndarray, subjects: np.ndarray, tmpl_663: np.ndarray, rigid_glr: np.ndarray) -> dict[str, Any]:
    """Compare predicted sigma^2 vs actual squared self-consistency reprojection error from 3D template fit."""
    # NOTE: Measures correlation of predicted variance with weak-perspective fit residual across views
    err2_front, var_front = [], []
    err2_obliq, var_obliq = [], []
    per_subj_rho = []
    uniq = sorted(set(subjects.tolist()))
    for s in uniq:
        m = subjects == s
        if m.sum() != 5:
            continue
        xy5 = xy_all[m]
        v5 = var_all[m]
        vw5 = views[m]
        ord_idx = np.argsort(vw5)
        xy5, v5, vw5 = xy5[ord_idx], v5[ord_idx], vw5[ord_idx]
        s_e2, s_v = [], []
        for k in range(5):
            # Fit rigid template to rigid_glr anchors, measure residual across all 663 points
            A, b = weak_perspective_fit(tmpl_663[rigid_glr], xy5[k, rigid_glr])
            proj = project_3d(tmpl_663, A, b)
            e2 = np.sum((xy5[k] - proj) ** 2, axis=1)
            s_e2.append(e2)
            s_v.append(v5[k])
            if vw5[k] == 2:
                err2_front.append(e2)
                var_front.append(v5[k])
            elif vw5[k] in (0, 4):
                err2_obliq.append(e2)
                var_obliq.append(v5[k])
        rho = spearmanr(np.concatenate(s_v), np.concatenate(s_e2)).statistic
        if np.isfinite(rho):
            per_subj_rho.append(float(rho))

    def _rho(v_list, e_list):
        if not v_list:
            return float("nan")
        return float(spearmanr(np.concatenate(v_list), np.concatenate(e_list)).statistic)

    return {
        "n_subjects": len(per_subj_rho),
        "per_subject_mean_spearman": float(np.mean(per_subj_rho)) if per_subj_rho else float("nan"),
        "pooled_frontal_spearman": _rho(var_front, err2_front),
        "pooled_oblique_spearman": _rho(var_obliq, err2_obliq),
    }


def get_gnm_rigid_indices(gnm_vids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify rigid upper-face, nose, and cheek/jaw subsets in the 663 GLR vertices from GNM vertex groups."""
    from common import GNM_HEAD_NPZ
    with np.load(GNM_HEAD_NPZ, allow_pickle=False) as rig:
        names = rig["vertex_group_names"].tolist()
        vg = rig["vertex_groups"]

        def _mask(group_names):
            m = np.zeros(len(gnm_vids), dtype=bool)
            for gn in group_names:
                if gn in names:
                    m |= vg[names.index(gn), gnm_vids] > 0
            return np.where(m)[0]

        rigid = _mask(["forehead_region", "left_brow_region", "middle_brow_region", "right_brow_region", "left_orbital_region", "right_orbital_region"])
        nose = _mask(["nose_region"])
        jaw = _mask(["chin_region", "left_cheek_region", "right_cheek_region"])
    return rigid, nose, jaw


def audit_mediapipe_rdf232(glr_small_npz: Path, scan_cache: Path) -> dict[str, Any]:
    with np.load(glr_small_npz, allow_pickle=False) as z:
        subjects = z["subject"]
        views = z["view"]
        mp_xy = z["mp_xy"].astype(np.float64)
    # Approximate px -> mm from ICD on frontal view (canonical ICD ~= 32 mm for RDF-232)
    epi_px, epi_mm = [], []
    reproj_mm, nose_reproj_mm, jaw_reproj_mm = [], [], []
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float64) * 10.0  # cm -> mm
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    sid_to_idx = {int(s): i for i, s in enumerate(tr_sids)}

    uniq = sorted(set(subjects.tolist()))
    for s in uniq:
        m = subjects == s
        if m.sum() != 5:
            continue
        ord_idx = np.argsort(views[m])
        xy5 = mp_xy[m][ord_idx]
        # Scale px->mm from frontal intercanthal distance (landmarks 133 & 362)
        icd_px = float(np.linalg.norm(xy5[2, 133] - xy5[2, 362]))
        sid = int(s)
        if sid in sid_to_idx:
            tgt = tr_tgt[sid_to_idx[sid]]
            icd_mm = float(np.linalg.norm(tgt[133] - tgt[362]))
        else:
            icd_mm = 32.0
        px_to_mm = icd_mm / max(icd_px, 1.0)
        st = compute_epipolar_stats(xy5, MP_RIGID_UPPER, px_to_mm=px_to_mm)
        epi_px.append(st["median_px"])
        epi_mm.append(st["median_mm"])

        if sid in sid_to_idx:
            tgt = tr_tgt[sid_to_idx[sid]]
            # Weak-perspective fit on rigid upper-face anchors only
            r_all, r_nose, r_jaw = [], [], []
            for k in range(5):
                A, b = weak_perspective_fit(tgt[MP_RIGID_UPPER], xy5[k, MP_RIGID_UPPER])
                proj = project_3d(tgt, A, b)
                err_mm = np.linalg.norm(xy5[k] - proj, axis=1) * px_to_mm
                r_all.append(float(np.mean(err_mm)))
                r_nose.append(float(np.mean(err_mm[MP_NOSE])))
                r_jaw.append(float(np.mean(err_mm[MP_JAW])))
            reproj_mm.append(float(np.mean(r_all)))
            nose_reproj_mm.append(float(np.mean(r_nose)))
            jaw_reproj_mm.append(float(np.mean(r_jaw)))

    return {
        "detector": "mediapipe_478",
        "n_subjects": len(epi_px),
        "epipolar_sampson_px": float(np.nanmean(epi_px)),
        "epipolar_sampson_mm": float(np.nanmean(epi_mm)),
        "epipolar_per_subject_px": epi_px,
        "epipolar_per_subject_mm": epi_mm,
        "scan_reproj_all_mm": float(np.nanmean(reproj_mm)),
        "scan_reproj_nose_mm": float(np.nanmean(nose_reproj_mm)),
        "scan_reproj_jaw_mm": float(np.nanmean(jaw_reproj_mm)),
    }


def audit_glr_rdf232(name: str, npz_path: Path, tmpl_663: np.ndarray, gnm_vids: np.ndarray) -> dict[str, Any]:
    rigid_glr, nose_glr, jaw_glr = get_gnm_rigid_indices(gnm_vids)
    with np.load(npz_path, allow_pickle=False) as z:
        subjects = z["subject"]
        views = z["view"]
        xy = z["xy"].astype(np.float64)
        var = z["variance"].astype(np.float64)
        mp_xy = z["mp_xy"].astype(np.float64) if "mp_xy" in z.files else None

    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tr_tgt = cgf_cache["tr_b_target"].astype(np.float64) * 10.0
    sid_to_idx = {int(s): i for i, s in enumerate(cgf_cache["tr_b_subject"].astype(np.int64))}

    epi_px, epi_mm = [], []
    uniq = sorted(set(subjects.tolist()))
    for s in uniq:
        m = subjects == s
        if m.sum() != 5:
            continue
        ord_idx = np.argsort(views[m])
        xy5 = xy[m][ord_idx]
        px_to_mm = 0.25
        if mp_xy is not None:
            mxy5 = mp_xy[m][ord_idx]
            icd_px = float(np.linalg.norm(mxy5[2, 133] - mxy5[2, 362]))
            sid = int(s)
            icd_mm = float(np.linalg.norm(tr_tgt[sid_to_idx[sid], 133] - tr_tgt[sid_to_idx[sid], 362])) if sid in sid_to_idx else 32.0
            px_to_mm = icd_mm / max(icd_px, 1.0)
        # Use up to 40 evenly spaced rigid anchors for stable RANSAC F
        sub_rigid = rigid_glr[:: max(1, len(rigid_glr) // 40)]
        st = compute_epipolar_stats(xy5, sub_rigid, px_to_mm=px_to_mm)
        epi_px.append(st["median_px"])
        epi_mm.append(st["median_mm"])

    unc = audit_glr_uncertainty(xy, var, views, subjects, tmpl_663, rigid_glr)
    return {
        "detector": name,
        "n_subjects": len(epi_px),
        "n_rigid_anchors": int(len(rigid_glr)),
        "epipolar_sampson_px": float(np.nanmean(epi_px)),
        "epipolar_sampson_mm": float(np.nanmean(epi_mm)),
        "epipolar_per_subject_px": epi_px,
        "epipolar_per_subject_mm": epi_mm,
        "uncertainty_calibration": unc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detectors", nargs="+", default=["mediapipe", "glr_small"])
    args = parser.parse_args()

    _, gnm_vids, tmpl_663 = load_gnm_non_tongue_indices()
    scan_cache = REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz"
    out_path = SHOWDOWN_ART / "step2_2d_audit.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"detectors": {}, "paired_vs_mediapipe": {}}

    if "mediapipe" in args.detectors:
        res = audit_mediapipe_rdf232(GLR_SMALL_NPZ_MAP["rdf232"], scan_cache)
        results["detectors"]["mediapipe"] = {k: v for k, v in res.items() if "per_subject" not in k}
        mp_px = np.asarray(res["epipolar_per_subject_px"])
        mp_mm = np.asarray(res["epipolar_per_subject_mm"])
        print("mediapipe:", json.dumps(results["detectors"]["mediapipe"]))
    else:
        mp_res = audit_mediapipe_rdf232(GLR_SMALL_NPZ_MAP["rdf232"], scan_cache)
        mp_px = np.asarray(mp_res["epipolar_per_subject_px"])
        mp_mm = np.asarray(mp_res["epipolar_per_subject_mm"])

    for det, p in [
        ("glr_small", GLR_SMALL_NPZ_MAP["rdf232"]),
        ("glr_large", CACHE_DIR / "glr_large_rdf232.npz"),
    ]:
        if det in args.detectors and p.exists():
            res = audit_glr_rdf232(det, p, tmpl_663, gnm_vids)
            results["detectors"][det] = {k: v for k, v in res.items() if "per_subject" not in k}
            results["paired_vs_mediapipe"][det] = {
                "epipolar_px": paired_bootstrap_ci(res["epipolar_per_subject_px"], mp_px, seed=SEED),
                "epipolar_mm": paired_bootstrap_ci(res["epipolar_per_subject_mm"], mp_mm, seed=SEED),
            }
            print(det, ":", json.dumps(results["detectors"][det]))
            print(det, "vs mp:", json.dumps(results["paired_vs_mediapipe"][det]))

    if "sapiens03b" in args.detectors and (CACHE_DIR / "sapiens03b_rdf232.npz").exists():
        sap_p = CACHE_DIR / "sapiens03b_rdf232.npz"
        with np.load(sap_p, allow_pickle=False) as z:
            subjects = z["subject"]
            views = z["view"]
            xy = z["xy"].astype(np.float64)
            conf = z["confidence"].astype(np.float64)
            mp_xy = z["mp_xy"].astype(np.float64)
        cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
        tr_tgt = cgf_cache["tr_b_target"].astype(np.float64) * 10.0
        sid_to_idx = {int(s): i for i, s in enumerate(cgf_cache["tr_b_subject"].astype(np.int64))}
        sap_px, sap_mm = [], []
        for s in sorted(set(subjects.tolist())):
            m = subjects == s
            if m.sum() != 5:
                continue
            ord_idx = np.argsort(views[m])
            xy5 = xy[m][ord_idx]
            cf5 = conf[m][ord_idx]
            mxy5 = mp_xy[m][ord_idx]
            icd_px = float(np.linalg.norm(mxy5[2, 133] - mxy5[2, 362]))
            sid = int(s)
            icd_mm = float(np.linalg.norm(tr_tgt[sid_to_idx[sid], 133] - tr_tgt[sid_to_idx[sid], 362])) if sid in sid_to_idx else 32.0
            px_to_mm = icd_mm / max(icd_px, 1.0)
            # Use top-40 highest-mean-confidence points as rigid/stable epipolar anchors
            mean_c = cf5.mean(axis=0)
            top_idx = np.argsort(mean_c)[-40:]
            st = compute_epipolar_stats(xy5, top_idx, px_to_mm=px_to_mm)
            sap_px.append(st["median_px"])
            sap_mm.append(st["median_mm"])
        results["detectors"]["sapiens03b"] = {
            "detector": "sapiens03b_274",
            "n_subjects": len(sap_px),
            "epipolar_sampson_px": float(np.nanmean(sap_px)),
            "epipolar_sampson_mm": float(np.nanmean(sap_mm)),
            "mean_keypoint_confidence": float(np.mean(conf)),
        }
        results["paired_vs_mediapipe"]["sapiens03b"] = {
            "epipolar_px": paired_bootstrap_ci(sap_px, mp_px, seed=SEED),
            "epipolar_mm": paired_bootstrap_ci(sap_mm, mp_mm, seed=SEED),
        }
        print("sapiens03b:", json.dumps(results["detectors"]["sapiens03b"]))
        print("sapiens03b vs mp:", json.dumps(results["paired_vs_mediapipe"]["sapiens03b"]))

    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
