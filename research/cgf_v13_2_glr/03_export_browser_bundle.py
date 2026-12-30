"""Step 3 — Export Browser-Ready Float16 Bundle (<= 0.95 MB) & Golden Parity Fixture.

Writes to artifacts/cgf_v13_2_glr/READY_FOR_BROWSER/:
  - cgf-net-v13.2-glr.bin       (Float16 packed weights, target <= 0.95 MB)
  - cgf-net-v13.2-glr.meta.json (model metadata, SHA-256, conformal Q90, license)
  - tensor_spec.json            (exact byte offsets, shapes, dtypes for TS loader)
  - golden_parity_fixture.json  (3 RDF-232 OOF subjects for Agent 2 Vitest parity)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(r"d:\chom\face-studio")
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
_s2 = import_module("02_train_v13_2_cv")

OUT_DIR = REPO_ROOT / "artifacts" / "cgf_v13_2_glr"
READY_DIR = OUT_DIR / "READY_FOR_BROWSER"
READY_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    frozen_pt = OUT_DIR / "CGF-v13.2-GLR-Frozen.pt"
    ck = torch.load(frozen_pt, map_location="cpu", weights_only=False)
    frozen_sha = sha256_file(frozen_pt)
    b0 = ck["fold_bundles"][0]
    nasal_w = ck["nasal_w"].astype(np.float32)

    # Order tensors deterministically for Float16 packing
    tensors: list[tuple[str, np.ndarray]] = [
        ("x_mu", b0["x_mu"].astype(np.float32)),
        ("x_sd", b0["x_sd"].astype(np.float32)),
        ("U_rrr", b0["U_rrr"].astype(np.float32)),
        ("V_rrr", b0["V_rrr"].astype(np.float32)),
        ("b_rrr", b0["b_rrr"].astype(np.float32)),
        ("n_mu", b0["n_mu"].astype(np.float32)),
        ("n_sd", b0["n_sd"].astype(np.float32)),
        ("s_mu", b0["s_mu"].astype(np.float32)),
        ("s_sd", b0["s_sd"].astype(np.float32)),
        ("nasal_w", nasal_w),
    ]
    for k, v in b0["model_state"].items():
        tensors.append((f"net.{k}", v.numpy().astype(np.float32)))

    blobs = []
    spec = []
    offset = 0
    for name, arr in tensors:
        f16 = arr.astype(np.float16)
        raw = f16.tobytes()
        spec.append({
            "name": name,
            "shape": list(arr.shape),
            "dtype": "float16",
            "byteOffset": offset,
            "byteLength": len(raw),
            "kb": round(len(raw) / 1024.0, 2),
        })
        blobs.append(raw)
        offset += len(raw)

    bin_path = READY_DIR / "cgf-net-v13.2-glr.bin"
    bin_bytes = b"".join(blobs)
    bin_path.write_bytes(bin_bytes)
    bin_mb = len(bin_bytes) / (1024.0 * 1024.0)
    bin_sha = sha256_file(bin_path)

    # Verify Float16 vs FP32 parity on 3 RDF-232 OOF subjects
    me_cache = dict(np.load(OUT_DIR / "v13_2_multienv_dev_cache.npz", allow_pickle=False))
    wgeo_z = np.load(OUT_DIR / "W_geo_canonical_v13_2.npz", allow_pickle=False)
    canon_663 = wgeo_z["canon_663"].astype(np.float32)
    cgf_cache = np.load(REPO_ROOT / "research-data" / "cgf-geometric-cache.npz", allow_pickle=False)
    tmpl_np = cgf_cache["template"].astype(np.float32)
    faces_np = cgf_cache["triangles"].astype(np.int64)
    sh9_npz = np.load(_s2.SH9_PATH, allow_pickle=False)
    tr_sids = cgf_cache["tr_b_subject"].astype(np.int64)
    sh9_map = {int(s): i for i, s in enumerate(sh9_npz["tr_subject"].astype(np.int64))}

    X_geom, X0, zcam, nobs = _s2.build_pose_inv_features(me_cache, "env0_clean5", canon_663)
    idx3 = [0, 1, 2]
    sh9_3 = np.stack([sh9_npz["tr_features"][sh9_map[int(tr_sids[i])]] for i in idx3]).astype(np.float32)
    sh9_sum3 = np.concatenate([sh9_3.mean(axis=1), sh9_3.std(axis=1)], axis=1).astype(np.float32)

    def _run_from_dict(d: dict[str, np.ndarray], sh9_in: np.ndarray | None) -> np.ndarray:
        Xn = np.clip((X_geom[idx3] - d["x_mu"]) / d["x_sd"], -6.0, 6.0)
        z_rrr = torch.from_numpy((Xn @ d["U_rrr"]).astype(np.float32))
        nn_in = torch.from_numpy(np.clip((nobs[idx3] - d["n_mu"]) / d["n_sd"], -5.0, 5.0).astype(np.float32))
        zc_t = torch.from_numpy(zcam[idx3].astype(np.float32))
        nw_t = torch.from_numpy(d["nasal_w"].astype(np.float32))
        V_t = torch.from_numpy(d["V_rrr"].astype(np.float32))
        b_t = torch.from_numpy(d["b_rrr"].astype(np.float32))
        net = _s2.CGFv13_2Net(ck["rank_rrr"], ck["rank_gauge"], 16, sh9_dim=ck["sh9_dim"], use_gauge=True, use_nasal=True)
        sd = {k[4:]: torch.from_numpy(v.astype(np.float32)) for k, v in d.items() if k.startswith("net.")}
        net.load_state_dict(sd)
        net.eval()
        sh_t = None
        if ck["sh9_dim"] > 0:
            if sh9_in is not None:
                sh_t = torch.from_numpy(np.clip((sh9_in - d["s_mu"]) / d["s_sd"], -5.0, 5.0).astype(np.float32))
            else:
                sh_t = torch.zeros((len(idx3), ck["sh9_dim"]), dtype=torch.float32)
        with torch.no_grad():
            d_p, d_g, a_g = net(z_rrr, nn_in, zc_t, nw_t, V_t, b_t, sh9=sh_t)
            pred = X0[idx3] + d_p.numpy() + (a_g.view(-1, 1, 1).numpy() * d_g.numpy())
        pred = _s2.apply_eiv_tip_slope_cal(pred, float(b0["tip_gt_mu"]), float(b0["tip_gain"]), d["nasal_w"].astype(np.float32))
        return pred

    fp32_dict = {name: arr for name, arr in tensors}
    fp16_dict = {name: arr.astype(np.float16).astype(np.float32) for name, arr in tensors}
    out_fp32 = _run_from_dict(fp32_dict, sh9_sum3)
    out_fp16 = _run_from_dict(fp16_dict, sh9_sum3)
    max_diff_mm = float(np.max(np.abs(out_fp16 - out_fp32)) * 10.0)
    safe_fp16, ret_fp16, flips_fp16 = _s2.localized_zero_flip_guard(out_fp16, tmpl_np, faces_np)

    meta = {
        "version": "cgf-net-v13.2-glr",
        "selectedArm": ck["selected_arm"],
        "rankRrr": int(ck["rank_rrr"]),
        "rankGauge": int(ck["rank_gauge"]),
        "sh9Dim": int(ck["sh9_dim"]),
        "tipGain": float(b0["tip_gain"]),
        "tipGtMuMm": float(b0["tip_gt_mu"]),
        "binBytes": len(bin_bytes),
        "binMb": round(bin_mb, 4),
        "binSha256": bin_sha,
        "frozenSha256": frozen_sha,
        "conformalQ90Mm": round(float(ck["conformal_q90_mm"]), 4),
        "fp16VsFp32MaxVertexDiffMm": round(max_diff_mm, 5),
        "goldenGuardRetention": round(ret_fp16, 4),
        "goldenFlips": flips_fp16,
        "license": "Apache-2.0",
    }
    (READY_DIR / "cgf-net-v13.2-glr.meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (READY_DIR / "tensor_spec.json").write_text(json.dumps({"totalBytes": len(bin_bytes), "tensors": spec}, indent=2) + "\n", encoding="utf-8")
    fixture = {
        "description": "Golden parity fixture for CGF-Net v13.2-GLR Float16 browser worker (3 RDF-232 OOF subjects)",
        "subjectIds": [int(tr_sids[i]) for i in idx3],
        "expectedFp16MaxDiffVsFp32Mm": round(max_diff_mm, 5),
        "expectedFlips": flips_fp16,
        "samples": [
            {
                "subjectId": int(tr_sids[i]),
                "zCam": np.round(zcam[i], 6).tolist(),
                "nasalObs": np.round(nobs[i], 6).tolist(),
                "expectedMeshCmFlat": np.round(safe_fp16[k].reshape(-1), 5).tolist(),
            }
            for k, i in enumerate(idx3)
        ],
    }
    (READY_DIR / "golden_parity_fixture.json").write_text(json.dumps(fixture) + "\n", encoding="utf-8")
    print(f"[Step 3 Export] DONE in {time.perf_counter()-t0:.2f}s | bin={bin_mb:.4f} MB ({len(bin_bytes)} B) | fp16MaxDiff={max_diff_mm:.5f} mm | flips={flips_fp16}", flush=True)


if __name__ == "__main__":
    main()
