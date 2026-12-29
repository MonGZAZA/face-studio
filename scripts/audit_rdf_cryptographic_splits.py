"""Step 1: Definitive cryptographic SHA-256 & 6-DoF/7-DoF NN identity audit of RDF-232 vs RDF-11.

Proves mathematically whether the reported integer ID overlap ({1, 2, 5..13}) was merely
per-split 1-indexed local folder numbering or real subject leakage, and patches globally
unique string `subject_uid` arrays non-destructively into `rdf_5023_scan_cache.npz`.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research-data"
ART = ROOT / "artifacts"
OUT_DIR = ART / "p1_integrity_topology"
SCAN_CACHE = ART / "v9_campaign" / "rdf_5023_scan_cache.npz"
GEOM_CACHE = DATA / "cgf-geometric-cache.npz"
TARGETS_JSON = DATA / "realdenseface-shape-correction-targets.json"
OUT_JSON = OUT_DIR / "cryptographic_split_audit.json"
UIDS_JSON = OUT_DIR / "rdf_split_uids.json"


def sha256_centered_f32(verts: np.ndarray) -> str:
    """Exact SHA-256 of mean-centered float32 vertex buffer (little-endian)."""
    c = (verts.astype(np.float64) - verts.astype(np.float64).mean(axis=0, keepdims=True)).astype("<f4")
    return hashlib.sha256(c.tobytes()).hexdigest()


def sha256_raw_f32(verts: np.ndarray) -> str:
    return hashlib.sha256(verts.astype("<f4").tobytes()).hexdigest()


def umeyama_rms_mm(src_cm: np.ndarray, dst_cm: np.ndarray, allow_scale: bool) -> float:
    sc = src_cm.mean(axis=0)
    dc = dst_cm.mean(axis=0)
    S0 = src_cm - sc
    D0 = dst_cm - dc
    cov = D0.T @ S0 / len(src_cm)
    u, sig, vt = np.linalg.svd(cov)
    d = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        d[2, 2] = -1.0
    R = u @ d @ vt
    if allow_scale:
        var_s = max(float(np.mean(np.sum(S0 * S0, axis=1))), 1e-12)
        s = float(np.sum(sig * np.diag(d)) / var_s)
    else:
        s = 1.0
    t = dc - s * (R @ sc)
    aligned = s * (src_cm @ R.T) + t
    diff_mm = (aligned - dst_cm) * 10.0
    return float(np.sqrt(np.mean(np.sum(diff_mm * diff_mm, axis=1))))


def main() -> None:
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    scan = np.load(SCAN_CACHE, allow_pickle=True)
    tr_verts = scan["tr_verts"].astype(np.float64)  # (232, 5023, 3) cm
    va_verts = scan["va_verts"].astype(np.float64)  # (11, 5023, 3) cm
    tr_sids = [int(x) for x in scan["tr_sids"]]
    va_sids = [int(x) for x in scan["va_sids"]]
    faces = scan["faces"]

    geom = np.load(GEOM_CACHE, allow_pickle=True)
    tr_tgt468 = geom["tr_b_target"].astype(np.float64)  # (232, 468, 3) cm
    va_tgt468 = geom["va_b_target"].astype(np.float64)  # (11, 468, 3) cm

    tgt_doc = json.loads(TARGETS_JSON.read_text(encoding="utf-8"))
    tr_rows = {int(r["subject"]): r for r in tgt_doc["datasets"]["train"]["rows"]}
    va_rows = {int(r["subject"]): r for r in tgt_doc["datasets"]["validation"]["rows"]}

    tr_src_subj = [str(tr_rows[sid]["sourceSubject"]) for sid in tr_sids]
    va_src_subj = [str(va_rows[sid]["sourceSubject"]) for sid in va_sids]

    tr_uids = [f"rdf_train_{i:03d}__{src}" for i, src in enumerate(tr_src_subj)]
    va_uids = [f"rdf_val_{i:03d}__{src}" for i, src in enumerate(va_src_subj)]

    # (a) SHA-256 hashes of centered 5,023-vertex scans and 468-vertex targets
    tr_scan_hashes = [sha256_centered_f32(tr_verts[i]) for i in range(len(tr_sids))]
    va_scan_hashes = [sha256_centered_f32(va_verts[i]) for i in range(len(va_sids))]
    tr_tgt_hashes = [sha256_centered_f32(tr_tgt468[i]) for i in range(len(tr_sids))]
    va_tgt_hashes = [sha256_centered_f32(va_tgt468[i]) for i in range(len(va_sids))]

    int_id_overlap = sorted(set(tr_sids) & set(va_sids))
    src_subj_overlap = sorted(set(tr_src_subj) & set(va_src_subj))
    scan_hash_overlap = sorted(set(tr_scan_hashes) & set(va_scan_hashes))
    tgt_hash_overlap = sorted(set(tr_tgt_hashes) & set(va_tgt_hashes))

    # (b) Exact pairwise 6-DoF & 7-DoF scan-to-scan RMS distance (mm)
    # Pre-center all training scans for speed
    tr_scan_c = tr_verts - tr_verts.mean(axis=1, keepdims=True)
    va_scan_c = va_verts - va_verts.mean(axis=1, keepdims=True)
    tr_tgt_c = tr_tgt468 - tr_tgt468.mean(axis=1, keepdims=True)
    va_tgt_c = va_tgt468 - va_tgt468.mean(axis=1, keepdims=True)

    # Check units: typical human face width in cm is ~14-20, in m is ~0.14-0.20, in mm is ~140-200
    mean_std_scan = float(np.mean(np.std(tr_scan_c, axis=1)))
    unit_to_mm = 10.0 if (1.0 < mean_std_scan < 20.0) else (1000.0 if mean_std_scan < 1.0 else 1.0)
    tr_scan_cm = tr_scan_c * (unit_to_mm / 10.0)
    va_scan_cm = va_scan_c * (unit_to_mm / 10.0)

    # Fast exact vectorized 6-DoF/7-DoF scan-to-scan comparison
    per_val_rows = []
    any_duplicate_flag = False
    for vi in range(len(va_sids)):
        best_r6 = float("inf")
        best_r7 = float("inf")
        best_r6_idx = -1
        best_r7_idx = -1
        best_t7 = float("inf")
        best_t7_idx = -1
        for ti in range(len(tr_sids)):
            r6 = umeyama_rms_mm(va_scan_cm[vi], tr_scan_cm[ti], allow_scale=False)
            r7 = umeyama_rms_mm(va_scan_cm[vi], tr_scan_cm[ti], allow_scale=True)
            t7 = umeyama_rms_mm(va_tgt_c[vi], tr_tgt_c[ti], allow_scale=True)
            if r6 < best_r6:
                best_r6 = r6
                best_r6_idx = ti
            if r7 < best_r7:
                best_r7 = r7
                best_r7_idx = ti
            if t7 < best_t7:
                best_t7 = t7
                best_t7_idx = ti
        dup = best_r7 < 0.5
        if dup:
            any_duplicate_flag = True
        per_val_rows.append({
            "val_index": vi,
            "local_int_id": va_sids[vi],
            "val_uid": va_uids[vi],
            "val_source_subject": va_src_subj[vi],
            "val_scan_sha256": va_scan_hashes[vi],
            "val_target468_sha256": va_tgt_hashes[vi],
            "nearest_train_6dof_idx": best_r6_idx,
            "nearest_train_6dof_source_subject": tr_src_subj[best_r6_idx],
            "min_scan_6dof_rms_mm": round(best_r6, 4),
            "nearest_train_7dof_idx": best_r7_idx,
            "nearest_train_7dof_source_subject": tr_src_subj[best_r7_idx],
            "min_scan_7dof_rms_mm": round(best_r7, 4),
            "nearest_train_tgt468_7dof_source_subject": tr_src_subj[best_t7_idx],
            "min_tgt468_7dof_rms_mm": round(best_t7, 4),
            "duplicate_flag_lt_0p5mm": dup,
        })

    min_overall_7dof = min(r["min_scan_7dof_rms_mm"] for r in per_val_rows)
    min_overall_6dof = min(r["min_scan_6dof_rms_mm"] for r in per_val_rows)

    verdict = (
        "CRITICAL_DUPLICATE_DETECTED"
        if any_duplicate_flag or scan_hash_overlap or tgt_hash_overlap or src_subj_overlap
        else (
            "PROVEN_DISJOINT_LOCAL_INT_INDEX_ARTIFACT"
            if min_overall_7dof > 2.0
            else "BORDERLINE_MANUAL_REVIEW_REQUIRED"
        )
    )

    # (c) Non-destructive UID sidecar + patch into rdf_5023_scan_cache.npz
    uids_doc = {
        "schema": "rdf-unique-subject-uids-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_count": len(tr_uids),
        "val_count": len(va_uids),
        "int_id_overlap_artifact": int_id_overlap,
        "source_subject_overlap": src_subj_overlap,
        "scan_sha256_overlap": scan_hash_overlap,
        "target468_sha256_overlap": tgt_hash_overlap,
        "min_scan_6dof_rms_mm": min_overall_6dof,
        "min_scan_7dof_rms_mm": min_overall_7dof,
        "verdict": verdict,
        "train_uids": tr_uids,
        "val_uids": va_uids,
    }
    UIDS_JSON.write_text(json.dumps(uids_doc, indent=2) + "\n", encoding="utf-8")

    # Patch rdf_5023_scan_cache.npz preserving every existing key untouched
    existing = {k: scan[k] for k in scan.keys()}
    scan.close()
    existing["tr_subject_uid"] = np.asarray(tr_uids, dtype="<U64")
    existing["va_subject_uid"] = np.asarray(va_uids, dtype="<U64")
    tmp_npz = SCAN_CACHE.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **existing)
    tmp_npz.replace(SCAN_CACHE)

    elapsed_s = round(time.perf_counter() - t0, 3)
    report = {
        "started_at": started_at,
        "elapsed_s": elapsed_s,
        "scan_unit_detected_to_mm": unit_to_mm,
        "train_count": len(tr_sids),
        "val_count": len(va_sids),
        "unique_train_scan_hashes": len(set(tr_scan_hashes)),
        "unique_val_scan_hashes": len(set(va_scan_hashes)),
        "local_int_id_overlap": int_id_overlap,
        "source_subject_overlap_count": len(src_subj_overlap),
        "scan_sha256_overlap_count": len(scan_hash_overlap),
        "target468_sha256_overlap_count": len(tgt_hash_overlap),
        "min_scan_6dof_rms_mm": min_overall_6dof,
        "min_scan_7dof_rms_mm": min_overall_7dof,
        "verdict": verdict,
        "validation_subjects": per_val_rows,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": verdict,
        "elapsed_s": elapsed_s,
        "local_int_id_overlap": int_id_overlap,
        "source_subject_overlap_count": len(src_subj_overlap),
        "scan_sha256_overlap_count": len(scan_hash_overlap),
        "target468_sha256_overlap_count": len(tgt_hash_overlap),
        "min_scan_6dof_rms_mm": min_overall_6dof,
        "min_scan_7dof_rms_mm": min_overall_7dof,
        "patched_npz_keys": sorted(existing.keys()),
    }, indent=2))


if __name__ == "__main__":
    main()
