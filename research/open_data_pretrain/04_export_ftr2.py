"""Stage 4 — Export winning `FTR2` (`H0 + 4DMaja-Prior + H4`) FP16 binary (< 2 KB) + 10-subject golden fixture."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import Ridge

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "research" / "frontier_lab"))

from run_frontier_hypotheses import precompute_scan_anchors_per_subject, vertex_normals_np

OUT_DIR = REPO_ROOT / "artifacts" / "open_data_pretrain"
FRONTIER_DIR = REPO_ROOT / "artifacts" / "frontier_lab"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    base_npz = np.load(FRONTIER_DIR / "baseline_v15_oof.npz", allow_pickle=False)
    p2b_npz = np.load(FRONTIER_DIR / "phase2b_oof_bank.npz", allow_pickle=False)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    sc = np.load(REPO_ROOT / "artifacts" / "v9_campaign" / "rdf_5023_scan_cache.npz", allow_pickle=False)
    w1_data = np.load(REPO_ROOT / "artifacts" / "cgf_v14_stages" / "stage_w1" / "w1_multienv_dev_cache.npz", allow_pickle=False)
    iris_cache = np.load(REPO_ROOT / "artifacts" / "v10_campaign" / "iris_478_cache.npz", allow_pickle=False)
    m4_npz = np.load(OUT_DIR / "m4dmaja_index.npz", allow_pickle=False)

    oof_v15 = base_npz["oof_safe"].astype(np.float32)
    oof_h0 = p2b_npz["H0"].astype(np.float32)
    tr_sids = base_npz["tr_sids"].astype(np.int64)
    faces = cgf_cache["triangles"].astype(np.int64)
    scan_map = {int(s): i for i, s in enumerate(sc["tr_sids"].astype(np.int64))}
    scans_cm = np.stack([sc["tr_verts"][scan_map[int(s)]] for s in tr_sids]).astype(np.float32)
    scan_faces_t = torch.from_numpy(sc["faces"].astype(np.int64)).to(DEV)

    nrms_v15 = vertex_normals_np(oof_v15, faces)
    cp_v15, _ = precompute_scan_anchors_per_subject(oof_v15, scans_cm, scan_faces_t)
    dz_pred_n = np.sum((cp_v15 - oof_v15) * nrms_v15, axis=-1).astype(np.float32)
    b_mean = dz_pred_n.mean(axis=0).astype(np.float32)  # [468]

    m4_lm = m4_npz["landmarks_2d"][:int(m4_npz["train_count"][0])]
    m4_eye = np.linalg.norm(m4_lm[:, 42] - m4_lm[:, 39], axis=-1)
    m4_ratio = float(np.median(np.linalg.norm(m4_lm[:, 35] - m4_lm[:, 31], axis=-1) / np.maximum(m4_eye, 1e-4)))
    m4_aspect = float(np.median(np.linalg.norm(m4_lm[:, 30] - m4_lm[:, 27], axis=-1) / np.maximum(m4_eye, 1e-4)))

    zcam_e0 = w1_data["env0_clean5_zcam_k"].astype(np.float32)
    ipd_est = iris_cache["tr_ipd_est_mm"].astype(np.float32)[:, None]
    iris_conf = iris_cache["tr_iris_conf"].astype(np.float32)[:, None]
    hvid_r = (iris_cache["tr_hvid_px"] / np.maximum(iris_cache["tr_pupil_ipd_px"], 1.0)).astype(np.float32)
    rdf_alar = np.linalg.norm(oof_h0[:, 129] - oof_h0[:, 358], axis=-1)
    rdf_icd = np.linalg.norm(oof_h0[:, 133] - oof_h0[:, 362], axis=-1)
    rdf_nlen = np.linalg.norm(oof_h0[:, 1] - oof_h0[:, 168], axis=-1)
    dev_r = (rdf_alar / np.maximum(rdf_icd, 1e-4) - m4_ratio)[:, None]
    dev_a = (rdf_nlen / np.maximum(rdf_icd, 1e-4) - m4_aspect)[:, None]
    X_ta = np.concatenate([zcam_e0, ipd_est / 63.0, iris_conf, hvid_r.mean(1, keepdims=True), hvid_r.std(1, keepdims=True), dev_r, dev_a], axis=-1).astype(np.float32)

    y4 = np.zeros((len(tr_sids), 4), dtype=np.float32)
    for i in range(len(tr_sids)):
        mu_p = oof_h0[i].mean(0)
        pc = oof_h0[i] - mu_p
        cc = cp_v15[i] - mu_p
        y4[i, 0] = np.clip(float(np.sum(pc * cc) / max(float(np.sum(pc ** 2)), 1e-8)) - 1.0, -0.15, 0.15)
        y4[i, 1:4] = np.clip((cp_v15[i] - oof_h0[i]).mean(0), -0.8, 0.8)

    mu = X_ta.mean(0).astype(np.float32)
    sd = np.maximum(X_ta.std(0), 1e-5).astype(np.float32)
    reg = Ridge(alpha=80.0).fit(np.clip((X_ta - mu) / sd, -4, 4), y4)
    W = reg.coef_.astype(np.float32)      # [4, 14]
    b = reg.intercept_.astype(np.float32) # [4]

    tensors = [
        ("h0_b_mean", b_mean.astype(np.float16)),
        ("ta_mu", mu.astype(np.float16)),
        ("ta_sd", sd.astype(np.float16)),
        ("ta_W", W.astype(np.float16)),
        ("ta_b", b.astype(np.float16)),
        ("m4_priors", np.asarray([m4_ratio, m4_aspect], dtype=np.float16)),
    ]
    blob = bytearray()
    manifest: dict[str, Any] = {}
    for k, arr in tensors:
        manifest[k] = {"offset": len(blob), "length": int(arr.size), "shape": list(arr.shape), "dtype": "float16"}
        blob.extend(arr.tobytes())
    crc = zlib.crc32(blob) & 0xFFFFFFFF
    header = struct.pack("<4sHII", b"FTR2", 1, crc, len(blob))
    bin_path = OUT_DIR / "ftr2_open_prior_fp16.bin"
    bin_path.write_bytes(header + bytes(blob))
    sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()

    q16 = lambda a: a.astype(np.float16).astype(np.float32)
    bm_q, mu_q, sd_q, W_q, b_q, pr_q = q16(b_mean), q16(mu), q16(sd), q16(W), q16(b), q16(np.asarray([m4_ratio, m4_aspect], dtype=np.float32))
    cases = []
    for i in range(10):
        pin = oof_v15[i].astype(np.float32)
        nin = nrms_v15[i].astype(np.float32)
        p0 = pin + bm_q[:, None] * nin
        alar_i = float(np.linalg.norm(p0[129] - p0[358]))
        icd_i = float(np.maximum(np.linalg.norm(p0[133] - p0[362]), 1e-4))
        nlen_i = float(np.linalg.norm(p0[1] - p0[168]))
        x14 = np.concatenate([X_ta[i, :12], np.asarray([alar_i / icd_i - pr_q[0], nlen_i / icd_i - pr_q[1]], dtype=np.float32)])
        z = np.clip((x14 - mu_q) / sd_q, -4.0, 4.0)
        pv = W_q @ z + b_q
        s = float(np.clip(pv[0], -0.06, 0.06))
        t = np.clip(pv[1:4], -0.4, 0.4)
        mu_p = p0.mean(0, keepdims=True)
        p_out = mu_p + (1.0 + s) * (p0 - mu_p) + t[None, :]
        cases.append({
            "sid": int(tr_sids[i]),
            "x12": X_ta[i, :12].tolist(),
            "p_in": pin.tolist(),
            "n_in": nin.tolist(),
            "p_out": p_out.tolist(),
        })

    meta = {
        "format": "ftr2-open-prior-fp16-v1",
        "createdUtc": started,
        "binFile": bin_path.name,
        "binBytes": len(header) + len(blob),
        "binKb": round((len(header) + len(blob)) / 1024.0, 2),
        "crc32Hex": f"{crc:08x}",
        "sha256": sha,
        "tensors": manifest,
    }
    (OUT_DIR / "ftr2_open_prior_fp16.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT_DIR / "ftr2_golden_10.json").write_text(json.dumps({"cases": cases}), encoding="utf-8")
    print(f"[FTR2 Exported] {bin_path.name}: {meta['binBytes']} B ({meta['binKb']} KB), CRC32={meta['crc32Hex']}")


if __name__ == "__main__":
    main()
